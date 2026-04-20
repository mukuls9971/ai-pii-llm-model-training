"""Benchmark pipeline for native-label pretrained models."""

from __future__ import annotations

import re
import time
from pathlib import Path

import psutil
from transformers import (
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from ..config import BenchmarkConfig
from ..core.datasets import (
    get_dataset_schema,
    load_registered_dataset,
    preprocess_dataset,
)
from ..core.labels import LabelRegistry
from ..core.models import get_model_class, get_tokenizer_class, resolve_model_spec
from ..evaluate import compute_metrics, format_metrics_as_table
from ..system_utils import (
    create_run_dir,
    get_gpu_memory_stats,
    get_system_info,
    save_results,
)

GENERIC_LABEL_PATTERN = re.compile(r"^LABEL_\d+$")


def _normalize_model_id2label(id2label: dict) -> list[str]:
    labels = []
    for idx in range(len(id2label)):
        if idx in id2label:
            labels.append(id2label[idx])
        elif str(idx) in id2label:
            labels.append(id2label[str(idx)])
        else:
            labels.append(f"LABEL_{idx}")
    return labels


def _build_label_compatibility(
    registry: LabelRegistry, model_label2id: dict[str, int], model_labels: list[str]
) -> dict:
    requested_labels = []
    matched_labels = []
    unmatched_labels = []
    matched_entities: set[str] = set()
    uses_generic_labels_only = all(
        label == "O" or GENERIC_LABEL_PATTERN.match(label) for label in model_labels
    )

    for entity in registry.entities:
        for prefix in ("B-", "I-"):
            dataset_label = f"{prefix}{entity}"
            requested_labels.append(dataset_label)
            matching_label = registry.find_matching_label(dataset_label, model_label2id)
            if matching_label is None:
                unmatched_labels.append(dataset_label)
                continue
            matched_labels.append(
                {"dataset_label": dataset_label, "model_label": matching_label}
            )
            matched_entities.add(entity)

    return {
        "model_labels": model_labels,
        "uses_generic_labels_only": uses_generic_labels_only,
        "requested_label_count": len(requested_labels),
        "matched_label_count": len(matched_labels),
        "matched_entity_count": len(matched_entities),
        "matched_labels": matched_labels,
        "unmatched_labels": unmatched_labels,
    }


def _build_unscorable_evaluation(compatibility: dict) -> dict:
    if compatibility["uses_generic_labels_only"]:
        reason = (
            "Checkpoint exposes only generic LABEL_* outputs, which indicates a base "
            "model or freshly initialized token-classification head rather than a "
            "native-label NER checkpoint."
        )
    else:
        reason = (
            "Checkpoint label space does not align with the requested benchmark "
            "entities well enough for a meaningful native-label baseline."
        )

    return {
        "status": "not_directly_scorable",
        "reason": reason,
        "precision": None,
        "recall": None,
        "f1": None,
        "accuracy": None,
        "overall_precision": None,
        "overall_recall": None,
        "overall_f1": None,
        "overall_accuracy": None,
        "entity_metrics": {},
        "seqeval_results": {},
        "predictions": [],
        "labels": [],
        "label_compatibility": compatibility,
    }


def _format_unscorable_summary(evaluation: dict) -> str:
    compatibility = evaluation["label_compatibility"]
    return "\n".join(
        [
            "### Baseline Not Directly Scorable",
            f"- Status: `{evaluation['status']}`",
            f"- Reason: {evaluation['reason']}",
            f"- Matched entities: {compatibility['matched_entity_count']}",
            f"- Matched labels: {compatibility['matched_label_count']} / "
            f"{compatibility['requested_label_count']}",
            "",
            "This baseline should be treated as a load/inference sanity check only.",
        ]
    )


def run_benchmark(config: BenchmarkConfig, run_dir: str | None = None) -> dict:
    registry = LabelRegistry(config.entities)
    schema = get_dataset_schema(config.dataset_schema_name)
    model_spec = resolve_model_spec(config.model_name, config.model_registry_key)

    start_time = time.time()
    start_mem = psutil.virtual_memory().used
    system_info = get_system_info()
    run_path = (
        Path(run_dir)
        if run_dir
        else create_run_dir("runs", f"{config.profile_name}-benchmark")
    )

    model = get_model_class(model_spec).from_pretrained(config.model_name)
    tokenizer_class = get_tokenizer_class(model_spec)
    tokenizer = tokenizer_class.from_pretrained(config.model_name)
    dataset = load_registered_dataset(
        config.dataset_name,
        schema,
        subset_size=config.subset_size,
        filter_english=config.filter_english,
        split_seed=config.dataset_split_seed,
        validation_split_ratio=config.validation_split_ratio,
        test_split_ratio=config.test_split_ratio,
    )
    eval_split = dataset.get("test") or dataset.get("validation") or dataset["train"]
    model_label2id = model.config.label2id
    model_label_list = _normalize_model_id2label(model.config.id2label)
    compatibility = _build_label_compatibility(
        registry, model_label2id, model_label_list
    )

    duration = time.time() - start_time
    mem_diff = (psutil.virtual_memory().used - start_mem) / (1024 * 1024)

    if (
        compatibility["uses_generic_labels_only"]
        or not compatibility["matched_entity_count"]
    ):
        metrics = _build_unscorable_evaluation(compatibility)
        summary_markdown = _format_unscorable_summary(metrics)
        throughput = None
    else:
        tokenized_dataset = preprocess_dataset(
            eval_split,
            tokenizer,
            schema,
            registry,
            max_length=config.max_length,
            entity_mapping=config.dataset_label_mapping,
            label_mapper=lambda label: registry.map_label_to_model_id(
                label, model_label2id
            ),
        )

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(run_path / "checkpoints-benchmark"),
                per_device_eval_batch_size=config.batch_size,
                report_to="none",
            ),
            processing_class=tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        )
        output = trainer.predict(tokenized_dataset)
        metrics = compute_metrics(
            (output.predictions, output.label_ids),
            model_label_list,
            return_full_results=True,
        )
        summary_markdown = format_metrics_as_table(metrics)
        throughput = len(tokenized_dataset) / duration if duration else 0

    results = {
        "model": config.model_name,
        "dataset": config.dataset_name,
        "samples_evaluated": len(eval_split),
        "system_info": system_info,
        "system_stats": {
            "duration_seconds": duration,
            "memory_increase_mb": mem_diff,
            "throughput_samples_per_sec": throughput,
            **get_gpu_memory_stats(),
        },
        "evaluation": metrics,
        "summary_markdown": summary_markdown,
    }
    save_results(results, run_path / "benchmark.json")
    return results
