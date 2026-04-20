"""Training pipeline for config-driven PII model runs."""

from __future__ import annotations

import math
import statistics
import time
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from ..analyze import TrainingAnalyzer
from ..config import TrainConfig
from ..core.datasets import (
    get_dataset_schema,
    load_registered_dataset,
    preprocess_dataset,
)
from ..core.labels import LabelRegistry
from ..core.losses import calculate_class_weights
from ..core.models import get_model_class, get_tokenizer_class, resolve_model_spec
from ..evaluate import compute_metrics
from ..reports.render import write_run_reports
from ..system_utils import (
    SystemMonitor,
    create_run_dir,
    get_model_size_mb,
    save_results,
    save_yaml,
    write_csv,
    write_markdown,
)


class WeightedPIITrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(self.model.device)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights,
            ignore_index=-100,
        )
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def _plot_training_results(log_history: list[dict], output_dir: Path) -> None:
    train_loss = [entry["loss"] for entry in log_history if "loss" in entry]
    eval_loss = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]
    eval_f1 = [entry["eval_f1"] for entry in log_history if "eval_f1" in entry]
    epochs_train = [entry["epoch"] for entry in log_history if "loss" in entry]
    epochs_eval = [entry["epoch"] for entry in log_history if "eval_loss" in entry]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_train, train_loss, label="Train Loss", alpha=0.6)
    if eval_loss:
        plt.plot(epochs_eval, eval_loss, label="Eval Loss", marker="o")
    plt.title("Training & Evaluation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    if eval_f1:
        plt.plot(epochs_eval, eval_f1, label="Eval F1", marker="o", color="green")
        plt.title("Evaluation F1 Score")
        plt.xlabel("Epoch")
        plt.ylabel("F1")
        plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png")
    plt.close()

    curve_rows = []
    for entry in log_history:
        row = {"epoch": entry.get("epoch")}
        for key in ("loss", "eval_loss", "eval_f1", "learning_rate", "grad_norm"):
            if key in entry:
                row[key] = entry[key]
        if len(row) > 1:
            curve_rows.append(row)
    write_csv(curve_rows, output_dir / "training_curves.csv")


def _calculate_class_weights_for_dataset(raw_dataset, schema, registry) -> torch.Tensor:
    label_feature = raw_dataset.features.get(schema.labels_col)
    label_sequences = []
    for sample in raw_dataset:
        decoded = [
            schema.label_decoder(label, label_feature)
            for label in sample[schema.labels_col]
        ]
        label_sequences.append(
            [registry.map_label_string_to_id(label) for label in decoded]
        )
    return calculate_class_weights(label_sequences, registry.num_labels)


def _apply_lora_if_enabled(model, config: TrainConfig):
    if not config.lora.enabled:
        return model
    if not config.lora.target_modules:
        raise ValueError("LoRA is enabled but no target_modules were resolved")
    lora_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        bias="none",
    )
    return get_peft_model(model, lora_config)


def _run_inference_benchmark(model, dataset, model_dir: Path) -> dict[str, float]:
    if dataset is None or len(dataset) == 0:
        return {
            "latency_ms_p50": 0.0,
            "latency_ms_p95": 0.0,
            "throughput_samples_per_sec": 0.0,
            "model_size_mb": get_model_size_mb(model_dir),
            "peak_inference_memory_mb": None,
        }

    device = next(model.parameters()).device
    model.eval()
    latencies = []
    cuda_available = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(mps_backend and mps_backend.is_available())
    if cuda_available:
        torch.cuda.reset_peak_memory_stats()

    for sample in dataset.select(range(min(len(dataset), 20))):
        inputs = {
            key: torch.tensor(value, device=device).unsqueeze(0)
            for key, value in sample.items()
            if key in {"input_ids", "attention_mask", "token_type_ids"}
        }
        start = time.perf_counter()
        with torch.no_grad():
            model(**inputs)
        if cuda_available:
            torch.cuda.synchronize()
        elif mps_available:
            torch.mps.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)

    avg_latency_ms = sum(latencies) / len(latencies)
    throughput = 1000 / avg_latency_ms if avg_latency_ms else 0.0
    peak_memory_mb: float | None = None
    if cuda_available:
        peak_memory_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
    return {
        "latency_ms_p50": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(max(latencies), 2),
        "throughput_samples_per_sec": round(throughput, 2),
        "model_size_mb": get_model_size_mb(model_dir),
        "peak_inference_memory_mb": peak_memory_mb,
    }


def train_model(config: TrainConfig) -> dict:
    monitor = SystemMonitor()
    system_info = monitor.start(print_info=True)

    run_dir = create_run_dir(config.output_root, config.profile_name)
    model_dir = run_dir / "model"
    checkpoints_dir = run_dir / "checkpoints"
    registry = LabelRegistry(config.entities)
    schema = get_dataset_schema(config.dataset_schema_name)
    model_spec = resolve_model_spec(
        config.model_name_or_path, config.model_registry_key
    )

    snapshot = dict(config.resolved_config)
    snapshot.setdefault("model", {})
    snapshot["model"]["registry_key"] = model_spec.key
    snapshot["model"]["tokenizer_class_path"] = model_spec.tokenizer_class_path
    snapshot["model"]["needs_resize"] = model_spec.needs_resize
    snapshot["model"]["lora_target_modules"] = config.lora.target_modules
    save_yaml(snapshot, run_dir / "config.snapshot.yaml")

    raw_datasets = load_registered_dataset(
        config.dataset_name,
        schema,
        subset_size=config.subset_size,
        split_seed=config.dataset_split_seed,
        validation_split_ratio=config.validation_split_ratio,
        test_split_ratio=config.test_split_ratio,
    )

    tokenizer_class = get_tokenizer_class(model_spec)
    tokenizer = tokenizer_class.from_pretrained(config.model_name_or_path)

    tokenized_datasets = {}
    for split_name, dataset in raw_datasets.items():
        augmentation_probability = (
            config.augmentation_probability if split_name == "train" else 0.0
        )
        tokenized_datasets[split_name] = preprocess_dataset(
            dataset,
            tokenizer,
            schema,
            registry,
            max_length=config.max_length,
            augmentation_probability=augmentation_probability,
            entity_mapping=config.dataset_label_mapping,
        )

    model_class = get_model_class(model_spec)
    model = model_class.from_pretrained(
        config.model_name_or_path,
        num_labels=registry.num_labels,
        id2label=registry.id2label,
        label2id=registry.label2id,
        ignore_mismatched_sizes=True,
    )

    if model_spec.needs_resize and len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    model = _apply_lora_if_enabled(model, config)

    steps_per_epoch = max(
        1,
        math.ceil(
            len(tokenized_datasets["train"])
            / (config.per_device_train_batch_size * config.gradient_accumulation_steps)
        ),
    )
    warmup_steps = int(steps_per_epoch * config.num_train_epochs * config.warmup_ratio)

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        eval_strategy=config.eval_strategy,
        save_strategy=config.save_strategy,
        learning_rate=config.learning_rate,
        warmup_steps=warmup_steps,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        save_total_limit=config.save_total_limit,
        logging_steps=config.logging_steps,
        push_to_hub=config.push_to_hub,
        report_to=config.report_to,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    class_weights = None
    if config.use_weighted_loss:
        class_weights = _calculate_class_weights_for_dataset(
            raw_datasets["train"], schema, registry
        )

    trainer = WeightedPIITrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets.get("validation")
        or tokenized_datasets.get("test"),
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=partial(compute_metrics, label_list=registry.label_list),
        class_weights=class_weights,
        callbacks=(
            [EarlyStoppingCallback(config.early_stopping_patience)]
            if config.early_stopping_patience is not None
            else None
        ),
    )

    train_result = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    _plot_training_results(trainer.state.log_history, run_dir)

    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)

    eval_dataset = tokenized_datasets.get("validation") or tokenized_datasets.get(
        "test"
    )
    evaluation_metrics: dict = {}
    predictions = None
    labels = None
    raw_eval = raw_datasets.get("validation") or raw_datasets.get("test")
    eval_tokens = None
    if eval_dataset is not None:
        predictions_output = trainer.predict(eval_dataset)
        full_metrics = compute_metrics(
            (predictions_output.predictions, predictions_output.label_ids),
            registry.label_list,
            return_full_results=True,
        )
        evaluation_metrics = {
            key: value
            for key, value in full_metrics.items()
            if key not in {"predictions", "labels", "seqeval_results"}
        }
        evaluation_metrics["seqeval_results"] = full_metrics.get("seqeval_results", {})
        predictions = full_metrics.get("predictions")
        labels = full_metrics.get("labels")
        if raw_eval is not None:
            eval_tokens = [example.get(schema.tokens_col, []) for example in raw_eval]

    system_stats = monitor.end()
    inference_benchmark = _run_inference_benchmark(model, eval_dataset, model_dir)

    metrics = {
        "run_id": run_dir.name,
        "profile_name": config.profile_name,
        "model": config.model_name_or_path,
        "dataset": config.dataset_name,
        "train_samples": len(tokenized_datasets["train"]),
        "epochs": config.num_train_epochs,
        "max_length": config.max_length,
        "subset_size": config.subset_size,
        "lang_filter": schema.lang_filter,
        "system_info": system_info,
        "system_stats": system_stats,
        "training_metrics": {
            "train_loss": train_result.training_loss,
            "train_runtime": train_result.metrics.get("train_runtime"),
            "train_samples_per_second": train_result.metrics.get(
                "train_samples_per_second"
            ),
            "best_metric": trainer.state.best_metric,
        },
        "evaluation": evaluation_metrics,
        "inference_benchmark": inference_benchmark,
    }

    save_results(metrics, run_dir / "metrics.json")
    save_results(metrics, run_dir / "training_results.json")

    analyzer = TrainingAnalyzer(str(run_dir))
    analyzer.load_training_results()
    analyzer.analyze_training_dynamics(trainer.state.log_history)
    analyzer.analyze_throughput(metrics["training_metrics"], system_stats)
    analyzer.analyze_data_quality(raw_datasets["train"], label_column=schema.labels_col)
    if evaluation_metrics:
        analyzer.analyze_entity_performance(
            evaluation_metrics.get("seqeval_results", {})
        )
        analyzer.analyze_errors(predictions or [], labels or [], tokens=eval_tokens)

    artifacts = {
        "seqeval_results": evaluation_metrics.get("seqeval_results", {}),
        "predictions": predictions,
        "labels": labels,
        "tokens": eval_tokens,
        "data_quality": analyzer.data_quality.to_dict(),
        "log_history": trainer.state.log_history,
    }
    save_results(artifacts, run_dir / "analysis_artifacts.json")
    analyzer.save_report(str(run_dir / "analysis_report.json"))
    ai_prompt = analyzer.generate_ai_prompt()
    write_markdown(ai_prompt, run_dir / "ai_improvement_prompt.txt")

    metrics["analysis"] = analyzer.generate_report()
    metrics["ai_prompt"] = ai_prompt
    save_results(metrics, run_dir / "metrics.json")
    write_run_reports(run_dir, metrics)

    return metrics
