"""Evaluation pipeline using canonical project labels."""

from __future__ import annotations

from pathlib import Path

from transformers import (
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from ..config import EvalConfig
from ..core.datasets import (
    get_dataset_schema,
    load_registered_dataset,
    preprocess_dataset,
)
from ..core.labels import LabelRegistry
from ..core.models import get_model_class, get_tokenizer_class, resolve_model_spec
from ..evaluate import compute_metrics, format_metrics_as_table
from ..system_utils import SystemMonitor, create_run_dir, save_results


def run_evaluation(config: EvalConfig, run_dir: str | None = None) -> dict:
    monitor = SystemMonitor()
    system_info = monitor.start(print_info=True)
    run_path = (
        Path(run_dir)
        if run_dir
        else create_run_dir("runs", f"{config.profile_name}-evaluate")
    )

    registry = LabelRegistry(config.entities)
    schema = get_dataset_schema(config.dataset_schema_name)
    model_spec = resolve_model_spec(
        config.model_name_or_path, config.model_registry_key
    )
    tokenizer_class = get_tokenizer_class(model_spec)
    tokenizer = tokenizer_class.from_pretrained(config.model_name_or_path)
    dataset = load_registered_dataset(
        config.dataset_name,
        schema,
        subset_size=config.subset_size,
        split_seed=config.dataset_split_seed,
        validation_split_ratio=config.validation_split_ratio,
        test_split_ratio=config.test_split_ratio,
    )
    eval_split = dataset.get("test") or dataset.get("validation") or dataset["train"]
    tokenized_dataset = preprocess_dataset(
        eval_split,
        tokenizer,
        schema,
        registry,
        max_length=config.max_length,
        entity_mapping=config.dataset_label_mapping,
    )

    model = get_model_class(model_spec).from_pretrained(
        config.model_name_or_path,
        num_labels=registry.num_labels,
        id2label=registry.id2label,
        label2id=registry.label2id,
        ignore_mismatched_sizes=True,
    )
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(run_path / "checkpoints-eval"),
            per_device_eval_batch_size=config.batch_size,
            report_to="none",
        ),
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda payload: compute_metrics(
            payload, registry.label_list, return_full_results=True
        ),
    )
    output = trainer.predict(tokenized_dataset)
    system_stats = monitor.end()
    metrics = compute_metrics(
        (output.predictions, output.label_ids),
        registry.label_list,
        return_full_results=True,
    )
    results = {
        "model": config.model_name_or_path,
        "dataset": config.dataset_name,
        "samples_evaluated": len(eval_split),
        "system_info": system_info,
        "system_stats": system_stats,
        "evaluation": metrics,
        "summary_markdown": format_metrics_as_table(metrics),
    }
    save_results(results, run_path / "evaluation.json")
    return results
