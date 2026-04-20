# ruff: noqa: E402

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from datasets import Dataset, DatasetDict
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from main import CLI
from pii_model.config import get_label_registry, load_config
from pii_model.core.datasets import get_dataset_schema, load_registered_dataset
from pii_model.pipelines.train import WeightedPIITrainer

LABEL_LIST = get_label_registry(load_config()).label_list


def _build_dataset(rows: list[dict]) -> Dataset:
    columns = {key: [row[key] for row in rows] for key in rows[0]}
    return Dataset.from_dict(columns)


def _build_synthetic_dataset() -> DatasetDict:
    train_rows = [
        {
            "mbert_text_tokens": ["alice", "lives", "on", "main", "street", "560001"],
            "mbert_bio_labels": [
                "B-FIRSTNAME",
                "O",
                "O",
                "B-STREET",
                "I-STREET",
                "B-ZIPCODE",
            ],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["bob", "email", "bob", "example", "com"],
            "mbert_bio_labels": ["B-FIRSTNAME", "O", "B-EMAIL", "I-EMAIL", "I-EMAIL"],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["call", "5551234", "for", "support"],
            "mbert_bio_labels": ["O", "B-PHONENUMBER", "O", "O"],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["john", "works", "at", "acme"],
            "mbert_bio_labels": ["B-FIRSTNAME", "O", "O", "B-COMPANYNAME"],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["jane", "moved", "to", "mg", "road", "bengaluru"],
            "mbert_bio_labels": [
                "B-FIRSTNAME",
                "O",
                "O",
                "B-STREET",
                "I-STREET",
                "B-CITY",
            ],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["mail", "sam", "example", "com", "today"],
            "mbert_bio_labels": ["O", "B-EMAIL", "I-EMAIL", "I-EMAIL", "O"],
            "language": "en",
        },
    ]
    validation_rows = [
        {
            "mbert_text_tokens": ["alice", "email", "alice", "example", "com"],
            "mbert_bio_labels": ["B-FIRSTNAME", "O", "B-EMAIL", "I-EMAIL", "I-EMAIL"],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["visit", "main", "street", "560001"],
            "mbert_bio_labels": ["O", "B-STREET", "I-STREET", "B-ZIPCODE"],
            "language": "en",
        },
        {
            "mbert_text_tokens": ["call", "5551234", "now"],
            "mbert_bio_labels": ["O", "B-PHONENUMBER", "O"],
            "language": "en",
        },
    ]

    return DatasetDict(
        {
            "train": _build_dataset(train_rows),
            "validation": _build_dataset(validation_rows),
        }
    )


def _create_tiny_model(model_dir: Path) -> None:
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "alice",
        "bob",
        "john",
        "jane",
        "sam",
        "lives",
        "works",
        "moved",
        "visit",
        "mail",
        "email",
        "call",
        "for",
        "support",
        "today",
        "now",
        "on",
        "at",
        "to",
        "main",
        "street",
        "mg",
        "road",
        "bengaluru",
        "acme",
        "example",
        "com",
        "5551234",
        "560001",
    ]
    vocab_path = model_dir / "vocab.txt"
    vocab_path.write_text("\n".join(vocab))

    tokenizer = BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    tokenizer.save_pretrained(model_dir)

    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=128,
        num_labels=len(LABEL_LIST),
    )
    model = BertForTokenClassification(config)
    model.save_pretrained(model_dir)


def _fake_compute_metrics(p, label_list, return_full_results=False):
    predictions, labels = p
    prediction_ids = np.argmax(predictions, axis=2)

    true_predictions = []
    true_labels = []
    matches = 0
    total = 0

    for prediction_row, label_row in zip(prediction_ids, labels):
        pred_seq = []
        label_seq = []
        for prediction_id, label_id in zip(prediction_row, label_row):
            if label_id == -100:
                continue
            pred_label = label_list[int(prediction_id)]
            true_label = label_list[int(label_id)]
            pred_seq.append(pred_label)
            label_seq.append(true_label)
            matches += int(pred_label == true_label)
            total += 1
        true_predictions.append(pred_seq)
        true_labels.append(label_seq)

    score = matches / total if total else 0.0
    overall = {
        "precision": score,
        "recall": score,
        "f1": score,
        "accuracy": score,
    }

    if not return_full_results:
        return overall

    return {
        **overall,
        "overall_precision": score,
        "overall_recall": score,
        "overall_f1": score,
        "overall_accuracy": score,
        "entity_metrics": {},
        "seqeval_results": {
            "overall_precision": score,
            "overall_recall": score,
            "overall_f1": score,
            "overall_accuracy": score,
        },
        "predictions": true_predictions,
        "labels": true_labels,
    }


class TrainSmokeTest(unittest.TestCase):
    def test_weighted_loss_ignores_padding_positions(self):
        trainer = object.__new__(WeightedPIITrainer)
        trainer.class_weights = torch.tensor([1.0, 2.0, 3.0])
        trainer.model = type(
            "TrainerModel",
            (),
            {"config": type("Config", (), {"num_labels": 3})()},
        )()
        labels = torch.tensor([[0, -100]])

        class DummyModel(torch.nn.Module):
            def __init__(self, logits):
                super().__init__()
                self._logits = logits
                self.config = type("Config", (), {"num_labels": logits.shape[-1]})()

            def forward(self, **kwargs):
                return {"logits": self._logits}

        logits_a = torch.tensor([[[5.0, -5.0, -5.0], [100.0, -100.0, -100.0]]])
        logits_b = torch.tensor([[[5.0, -5.0, -5.0], [-100.0, 100.0, -100.0]]])

        loss_a = trainer.compute_loss(DummyModel(logits_a), {"labels": labels})
        loss_b = trainer.compute_loss(DummyModel(logits_b), {"labels": labels})

        self.assertAlmostEqual(loss_a.item(), loss_b.item(), places=6)

    def test_ai4privacy_split_is_deterministic(self):
        rows = []
        for idx in range(20):
            rows.append(
                {
                    "id": idx,
                    "mbert_text_tokens": [f"user{idx}", "email", "example", "com"],
                    "mbert_bio_labels": [
                        "B-FIRSTNAME",
                        "O",
                        "B-EMAIL",
                        "I-EMAIL",
                    ],
                    "language": "en",
                }
            )
        dataset = DatasetDict({"train": _build_dataset(rows)})
        schema = get_dataset_schema("ai4privacy")

        with mock.patch("pii_model.core.datasets.load_dataset", return_value=dataset):
            first = load_registered_dataset(
                "ai4privacy/pii-masking-200k",
                schema,
                split_seed=123,
                validation_split_ratio=0.2,
                test_split_ratio=0.2,
            )
            second = load_registered_dataset(
                "ai4privacy/pii-masking-200k",
                schema,
                split_seed=123,
                validation_split_ratio=0.2,
                test_split_ratio=0.2,
            )

        self.assertEqual(set(first.keys()), {"train", "validation", "test"})
        total_rows = len(first["train"]) + len(first["validation"]) + len(first["test"])
        self.assertEqual(total_rows, 20)
        self.assertListEqual(list(first["train"]["id"]), list(second["train"]["id"]))
        self.assertListEqual(
            list(first["validation"]["id"]),
            list(second["validation"]["id"]),
        )
        self.assertListEqual(list(first["test"]["id"]), list(second["test"]["id"]))

    def test_cli_train_runs_end_to_end_with_small_dataset(self):
        dataset = _build_synthetic_dataset()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            model_dir = tmp_path / "tiny-model"
            output_dir = tmp_path / "training-output"
            config_path = tmp_path / "smoke-config.yaml"

            model_dir.mkdir()
            _create_tiny_model(model_dir)

            config = {
                "training": {
                    "model": {
                        "name": str(model_dir),
                        "num_labels": len(LABEL_LIST),
                        "resume_from_checkpoint": None,
                    },
                    "data": {
                        "name": "ai4privacy/pii-masking-200k",
                        "max_length": 64,
                        "subset_size": 4,
                    },
                    "output_dir": str(output_dir),
                    "learning_rate": 5e-4,
                    "per_device_train_batch_size": 2,
                    "batch_size": 2,
                    "per_device_eval_batch_size": 2,
                    "eval_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "num_train_epochs": 1,
                    "epochs": 1,
                    "weight_decay": 0.0,
                    "augmentation_probability": 0.0,
                    "use_weighted_loss": False,
                    "logging_steps": 1,
                    "save_strategy": "no",
                    "eval_strategy": "epoch",
                    "save_total_limit": 1,
                    "load_best_model_at_end": False,
                    "metric_for_best_model": "f1",
                    "push_to_hub": False,
                    "report_to": "none",
                }
            }
            config_path.write_text(yaml.safe_dump(config))

            def fake_load_pii_dataset(dataset_name: str, subset_size: int = -1):
                self.assertEqual(dataset_name, "ai4privacy/pii-masking-200k")
                result = dataset
                if subset_size > 0:
                    result = DatasetDict(
                        {
                            split: split_ds.select(
                                range(min(subset_size, len(split_ds)))
                            )
                            for split, split_ds in dataset.items()
                        }
                    )
                return result

            with (
                mock.patch(
                    "pii_model.pipelines.train.load_registered_dataset",
                    side_effect=lambda dataset_name, schema, subset_size=-1, **kwargs: (
                        fake_load_pii_dataset(dataset_name, subset_size)
                    ),
                ),
                mock.patch(
                    "pii_model.pipelines.train.compute_metrics",
                    side_effect=_fake_compute_metrics,
                ),
            ):
                CLI().train(config=str(config_path))

            training_results = list(output_dir.rglob("training_results.json"))
            self.assertEqual(len(training_results), 1)

            run_dir = training_results[0].parent
            with training_results[0].open() as handle:
                saved_results = json.load(handle)

            self.assertEqual(saved_results["train_samples"], 4)
            self.assertEqual(saved_results["dataset"], "ai4privacy/pii-masking-200k")
            self.assertTrue((run_dir / "config.snapshot.yaml").exists())
            self.assertTrue((run_dir / "metrics.json").exists())
            self.assertTrue((run_dir / "training_curves.png").exists())
            self.assertTrue((run_dir / "training_curves.csv").exists())
            self.assertTrue((run_dir / "analysis_report.json").exists())
            self.assertTrue((run_dir / "analysis_artifacts.json").exists())
            self.assertTrue((run_dir / "MODEL_CARD.md").exists())
            self.assertTrue((run_dir / "DATASET_CARD.md").exists())
            self.assertTrue((run_dir / "consumer_report.md").exists())
            self.assertTrue((run_dir / "developer_report.md").exists())
            self.assertTrue((run_dir / "model" / "config.json").exists())
            self.assertTrue((run_dir / "model" / "tokenizer.json").exists())


if __name__ == "__main__":
    unittest.main()
