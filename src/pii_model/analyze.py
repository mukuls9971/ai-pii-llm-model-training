"""
Training Analysis Module for PII Detection Models.

Generates comprehensive analysis reports that can be used to prompt AI
for improvement suggestions.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


@dataclass
class EntityPerformance:
    """Performance metrics for a single entity type."""

    name: str
    precision: float
    recall: float
    f1: float
    support: int  # Number of true instances

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "support": self.support,
        }


@dataclass
class ErrorAnalysis:
    """Error analysis results."""

    false_positives: list[dict] = field(default_factory=list)
    false_negatives: list[dict] = field(default_factory=list)
    confusion_pairs: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        # Sort confusion pairs by count
        sorted_confusion = sorted(
            self.confusion_pairs.items(), key=lambda x: x[1], reverse=True
        )[:10]
        return {
            "false_positive_count": len(self.false_positives),
            "false_negative_count": len(self.false_negatives),
            "false_positive_examples": self.false_positives[:5],
            "false_negative_examples": self.false_negatives[:5],
            "top_confusion_pairs": dict(sorted_confusion),
        }


@dataclass
class TrainingDynamics:
    """Training dynamics analysis."""

    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    eval_loss: list[float] = field(default_factory=list)
    eval_f1: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_f1: float = 0.0
    overfitting_detected: bool = False
    plateau_detected: bool = False

    def to_dict(self) -> dict:
        return {
            "best_epoch": self.best_epoch,
            "best_f1": round(self.best_f1, 4),
            "final_train_loss": round(self.train_loss[-1], 4) if self.train_loss else 0,
            "final_eval_loss": round(self.eval_loss[-1], 4) if self.eval_loss else 0,
            "overfitting_detected": self.overfitting_detected,
            "plateau_detected": self.plateau_detected,
            "epochs_trained": len(self.epochs),
        }


@dataclass
class DataQuality:
    """Data quality analysis."""

    total_samples: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    imbalance_ratio: float = 0.0
    rare_entities: list[str] = field(default_factory=list)
    token_length_stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "total_samples": self.total_samples,
            "imbalance_ratio": round(self.imbalance_ratio, 2),
            "rare_entities": self.rare_entities[:5],
            "class_distribution_top10": dict(
                sorted(
                    self.class_distribution.items(), key=lambda x: x[1], reverse=True
                )[:10]
            ),
            "token_length_stats": self.token_length_stats,
        }

    def from_dict(self, data: dict) -> None:
        """Load data quality metrics from a dictionary."""
        self.total_samples = data.get("total_samples", 0)
        self.imbalance_ratio = data.get("imbalance_ratio", 0.0)
        self.rare_entities = data.get("rare_entities", [])
        self.class_distribution = data.get("class_distribution_top10", {})
        self.token_length_stats = data.get("token_length_stats", {})


@dataclass
class ThroughputAnalysis:
    """Throughput and efficiency analysis."""

    train_samples_per_second: float = 0.0
    eval_samples_per_second: float = 0.0
    train_runtime_seconds: float = 0.0
    gpu_memory_used_gb: float = 0.0
    gpu_utilization_percent: float = 0.0
    estimated_full_dataset_hours: float = 0.0

    def to_dict(self) -> dict:
        return {
            "train_samples_per_second": round(self.train_samples_per_second, 2),
            "eval_samples_per_second": round(self.eval_samples_per_second, 2),
            "train_runtime_seconds": round(self.train_runtime_seconds, 2),
            "gpu_memory_used_gb": round(self.gpu_memory_used_gb, 2),
            "gpu_utilization_percent": round(self.gpu_utilization_percent, 1),
            "estimated_full_dataset_hours": round(self.estimated_full_dataset_hours, 2),
        }


class TrainingAnalyzer:
    """Analyzes training outputs and generates AI-promptable reports."""

    def __init__(self, training_dir: str):
        """
        Initialize analyzer with a training output directory.

        Args:
            training_dir: Path to training output directory containing
                         training_results.json and other artifacts.
        """
        self.training_dir = training_dir
        self.training_results: dict = {}
        self.entity_performance: list[EntityPerformance] = []
        self.error_analysis = ErrorAnalysis()
        self.training_dynamics = TrainingDynamics()
        self.data_quality = DataQuality()
        self.throughput = ThroughputAnalysis()

    def load_training_results(self) -> bool:
        """Load training results from JSON file."""
        results_path = os.path.join(self.training_dir, "training_results.json")
        if not os.path.exists(results_path):
            print(f"Training results not found at {results_path}")
            return False

        with open(results_path) as f:
            self.training_results = json.load(f)
        return True

    def analyze_entity_performance(self, seqeval_results: dict) -> None:
        """
        Analyze per-entity performance from seqeval results.

        Args:
            seqeval_results: Results dict from seqeval.compute()
        """
        self.entity_performance = []

        for key, value in seqeval_results.items():
            # Skip overall metrics
            if key.startswith("overall_"):
                continue
            if isinstance(value, dict) and "f1" in value:
                entity = EntityPerformance(
                    name=key,
                    precision=value.get("precision", 0),
                    recall=value.get("recall", 0),
                    f1=value.get("f1", 0),
                    support=value.get("number", 0),
                )
                self.entity_performance.append(entity)

        # Sort by F1 score
        self.entity_performance.sort(key=lambda x: x.f1, reverse=True)

    def analyze_errors(
        self,
        predictions: list[list[str]],
        labels: list[list[str]],
        tokens: list[list[str]] | None = None,
    ) -> None:
        """
        Analyze prediction errors.

        Args:
            predictions: List of predicted label sequences
            labels: List of true label sequences
            tokens: Optional list of token sequences for context
        """
        self.error_analysis = ErrorAnalysis()
        confusion_counter: Counter = Counter()

        for idx, (preds, lbls) in enumerate(zip(predictions, labels)):
            for pos, (pred, lbl) in enumerate(zip(preds, lbls)):
                if pred != lbl:
                    # Track confusion pairs
                    confusion_counter[f"{lbl} → {pred}"] += 1

                    # Get token context if available
                    context = ""
                    if tokens and idx < len(tokens):
                        start = max(0, pos - 2)
                        end = min(len(tokens[idx]), pos + 3)
                        context = " ".join(tokens[idx][start:end])

                    error_info = {
                        "sample_idx": idx,
                        "position": pos,
                        "predicted": pred,
                        "actual": lbl,
                        "context": context,
                    }

                    if lbl == "O" and pred != "O":
                        # False positive: predicted PII but was O
                        self.error_analysis.false_positives.append(error_info)
                    elif lbl != "O" and pred == "O":
                        # False negative: predicted O but was PII
                        self.error_analysis.false_negatives.append(error_info)

        self.error_analysis.confusion_pairs = dict(confusion_counter)

    def analyze_training_dynamics(self, log_history: list[dict]) -> None:
        """
        Analyze training dynamics from trainer log history.

        Args:
            log_history: List of log entries from trainer.state.log_history
        """
        self.training_dynamics = TrainingDynamics()

        for entry in log_history:
            if "loss" in entry and "epoch" in entry:
                epoch = int(entry["epoch"])
                if epoch not in self.training_dynamics.epochs:
                    self.training_dynamics.epochs.append(epoch)
                self.training_dynamics.train_loss.append(entry["loss"])

            if "eval_loss" in entry:
                self.training_dynamics.eval_loss.append(entry["eval_loss"])

            if "eval_f1" in entry:
                f1 = entry["eval_f1"]
                self.training_dynamics.eval_f1.append(f1)
                if f1 > self.training_dynamics.best_f1:
                    self.training_dynamics.best_f1 = f1
                    self.training_dynamics.best_epoch = int(entry.get("epoch", 0))

        # Detect overfitting: eval loss increasing while train loss decreasing
        if len(self.training_dynamics.eval_loss) >= 2:
            last_two_eval = self.training_dynamics.eval_loss[-2:]
            if last_two_eval[-1] > last_two_eval[-2]:
                # Check if train loss is still decreasing
                if len(self.training_dynamics.train_loss) >= 2:
                    last_two_train = self.training_dynamics.train_loss[-2:]
                    if last_two_train[-1] < last_two_train[-2]:
                        self.training_dynamics.overfitting_detected = True

        # Detect plateau: no improvement in last 2 epochs
        if len(self.training_dynamics.eval_f1) >= 3:
            last_three = self.training_dynamics.eval_f1[-3:]
            if max(last_three) - min(last_three) < 0.01:
                self.training_dynamics.plateau_detected = True

    def analyze_data_quality(self, dataset: Any, label_column: str = "labels") -> None:
        """
        Analyze data quality from the training dataset.

        Args:
            dataset: Hugging Face dataset
            label_column: Name of the labels column
        """
        self.data_quality = DataQuality()
        self.data_quality.total_samples = len(dataset)

        # Count label distribution
        label_counter: Counter = Counter()
        token_lengths = []

        for example in dataset:
            labels = example.get(label_column, [])
            if isinstance(labels, list):
                label_counter.update(labels)
                token_lengths.append(len(labels))

        self.data_quality.class_distribution = dict(label_counter)

        # Calculate imbalance ratio
        if label_counter:
            counts = list(label_counter.values())
            self.data_quality.imbalance_ratio = max(counts) / max(min(counts), 1)

            # Find rare entities (< 100 samples)
            self.data_quality.rare_entities = [
                label for label, count in label_counter.items() if count < 100
            ]

        # Token length stats
        if token_lengths:
            self.data_quality.token_length_stats = {
                "min": int(np.min(token_lengths)),
                "max": int(np.max(token_lengths)),
                "mean": float(np.mean(token_lengths)),
                "std": float(np.std(token_lengths)),
            }

    def analyze_throughput(self, training_metrics: dict, system_stats: dict) -> None:
        """
        Analyze throughput and efficiency.

        Args:
            training_metrics: Metrics from training result
            system_stats: System monitoring stats
        """
        self.throughput = ThroughputAnalysis()

        self.throughput.train_samples_per_second = training_metrics.get(
            "train_samples_per_second", 0
        )
        self.throughput.train_runtime_seconds = training_metrics.get("train_runtime", 0)

        if system_stats:
            # Check for nested gpu stats (old format)
            gpu_stats = system_stats.get("gpu")
            if isinstance(gpu_stats, dict):
                self.throughput.gpu_memory_used_gb = gpu_stats.get("memory_used_gb", 0)
                self.throughput.gpu_utilization_percent = gpu_stats.get(
                    "utilization_percent", 0
                )
            else:
                # Check for flat gpu stats (new format from system_utils)
                self.throughput.gpu_memory_used_gb = (
                    system_stats.get("gpu_memory_allocated_mb", 0) / 1024
                )
                # Max memory is more indicative for throughput analysis
                max_gpu = system_stats.get("gpu_max_memory_allocated_mb", 0) / 1024
                if max_gpu > self.throughput.gpu_memory_used_gb:
                    self.throughput.gpu_memory_used_gb = max_gpu

        # Estimate full dataset time (200k samples)
        if self.throughput.train_samples_per_second > 0:
            full_samples = 200000
            seconds = full_samples / self.throughput.train_samples_per_second
            self.throughput.estimated_full_dataset_hours = seconds / 3600

    def generate_ai_prompt(self) -> str:
        """Generate a formatted prompt for AI improvement suggestions."""
        lines = [
            "## PII Model Training Analysis",
            "",
            "### Performance Summary",
        ]

        # Overall metrics from training results
        metrics = self.training_results.get("training_metrics", {})
        best_metric = metrics.get("best_metric", 0)
        lines.append(
            f"- Best F1: {best_metric:.4f}" if best_metric else "- Best F1: N/A"
        )

        # Best and worst entities
        if self.entity_performance:
            best = self.entity_performance[0]
            worst = self.entity_performance[-1]
            lines.append(f"- Best entity: {best.name} (F1={best.f1:.2f})")
            lines.append(f"- Worst entity: {worst.name} (F1={worst.f1:.2f})")

            # Low performing entities
            low_performers = [e for e in self.entity_performance if e.f1 < 0.7]
            if low_performers:
                lines.append("")
                lines.append("### Low Performing Entities (F1 < 0.7)")
                for e in low_performers[:5]:
                    lines.append(
                        f"- {e.name}: F1={e.f1:.2f}, "
                        f"Precision={e.precision:.2f}, Recall={e.recall:.2f}"
                    )

        # Issues detected
        issues = []
        if self.training_dynamics.overfitting_detected:
            issues.append("Overfitting detected: eval loss increasing")
        if self.training_dynamics.plateau_detected:
            issues.append("Training plateau: no improvement in recent epochs")
        if self.data_quality.imbalance_ratio > 20:
            issues.append(
                f"Class imbalance: {self.data_quality.imbalance_ratio:.0f}:1 ratio"
            )
        if self.data_quality.rare_entities:
            count = len(self.data_quality.rare_entities)
            issues.append(f"Rare entities with <100 samples: {count}")

        if issues:
            lines.append("")
            lines.append("### Issues Detected")
            for i, issue in enumerate(issues, 1):
                lines.append(f"{i}. {issue}")

        # Error analysis
        if self.error_analysis.false_positives or self.error_analysis.false_negatives:
            lines.append("")
            lines.append("### Error Analysis")
            lines.append(
                f"- False positives: {len(self.error_analysis.false_positives)}"
            )
            lines.append(
                f"- False negatives: {len(self.error_analysis.false_negatives)}"
            )
            if self.error_analysis.confusion_pairs:
                lines.append("- Top confusion pairs:")
                for pair, count in list(self.error_analysis.confusion_pairs.items())[
                    :3
                ]:
                    lines.append(f"  - {pair}: {count}")

        # Throughput
        lines.append("")
        lines.append("### Training Efficiency")
        lines.append(
            f"- Throughput: {self.throughput.train_samples_per_second:.1f} samples/sec"
        )
        lines.append(f"- GPU memory: {self.throughput.gpu_memory_used_gb:.1f} GB")
        hours = self.throughput.estimated_full_dataset_hours
        lines.append(f"- Estimated full dataset: {hours:.1f} hours")

        # Questions for AI
        lines.append("")
        lines.append("---")
        lines.append("Based on this analysis, please suggest improvements for:")

        questions = []
        if low_performers := [e for e in self.entity_performance if e.f1 < 0.7]:
            names = ", ".join(e.name for e in low_performers[:3])
            questions.append(f"1. Improving performance for: {names}")
        if self.training_dynamics.overfitting_detected:
            questions.append("2. Addressing the overfitting issue")
        if self.data_quality.imbalance_ratio > 20:
            questions.append("3. Handling class imbalance")
        if self.throughput.estimated_full_dataset_hours > 5:
            questions.append("4. Improving training throughput")

        if not questions:
            questions.append("1. Further improving the model performance")
            questions.append("2. Optimizing training efficiency")

        lines.extend(questions)

        return "\n".join(lines)

    def generate_report(self) -> dict:
        """Generate the complete analysis report."""
        # Build summary
        best_entity = None
        worst_entity = None
        if self.entity_performance:
            best_entity = self.entity_performance[0].to_dict()
            worst_entity = self.entity_performance[-1].to_dict()

        training_status = "normal"
        if self.training_dynamics.overfitting_detected:
            training_status = "overfitting_detected"
        elif self.training_dynamics.plateau_detected:
            training_status = "plateau_detected"

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "training_dir": self.training_dir,
            "summary": {
                "model": self.training_results.get("model", "unknown"),
                "dataset": self.training_results.get("dataset", "unknown"),
                "train_samples": self.training_results.get("train_samples", 0),
                "best_f1": self.training_dynamics.best_f1,
                "best_epoch": self.training_dynamics.best_epoch,
                "training_status": training_status,
                "best_entity": best_entity,
                "worst_entity": worst_entity,
            },
            "entity_performance": [e.to_dict() for e in self.entity_performance],
            "error_analysis": self.error_analysis.to_dict(),
            "training_dynamics": self.training_dynamics.to_dict(),
            "data_quality": self.data_quality.to_dict(),
            "throughput": self.throughput.to_dict(),
            "ai_prompt": self.generate_ai_prompt(),
        }

        return report

    def save_report(self, output_path: str | None = None) -> str:
        """
        Save analysis report to JSON file.

        Args:
            output_path: Optional path for output file.
                        Defaults to training_dir/analysis_report.json

        Returns:
            Path to saved report file.
        """
        if output_path is None:
            output_path = os.path.join(self.training_dir, "analysis_report.json")

        report = self.generate_report()

        # Custom encoder to handle numpy types
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer, np.int64)):
                    return int(obj)
                if isinstance(obj, (np.floating, np.float64)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, cls=NumpyEncoder)

        print(f"Analysis report saved to {output_path}")
        return output_path

    def load_analysis_artifacts(self) -> bool:
        """
        Load intermediate analysis artifacts from analysis_artifacts.json.
        These are saved during training to allow full analysis later.
        """
        artifacts_path = os.path.join(self.training_dir, "analysis_artifacts.json")
        if not os.path.exists(artifacts_path):
            return False

        try:
            with open(artifacts_path) as f:
                artifacts = json.load(f)

            if "seqeval_results" in artifacts:
                self.analyze_entity_performance(artifacts["seqeval_results"])

            if "predictions" in artifacts and "labels" in artifacts:
                self.analyze_errors(
                    artifacts["predictions"],
                    artifacts["labels"],
                    tokens=artifacts.get("tokens"),
                )

            if "data_quality" in artifacts:
                self.data_quality.from_dict(artifacts["data_quality"])

            if "log_history" in artifacts:
                self.analyze_training_dynamics(artifacts["log_history"])

            return True
        except Exception as e:
            print(f"Error loading analysis artifacts: {e}")
            return False


def analyze_training_run(
    training_dir: str,
    seqeval_results: dict | None = None,
    predictions: list[list[str]] | None = None,
    labels: list[list[str]] | None = None,
    log_history: list[dict] | None = None,
    dataset: Any = None,
) -> dict:
    """
    Convenience function to run full analysis on a training directory.

    Args:
        training_dir: Path to training output directory
        seqeval_results: Optional seqeval results for per-entity analysis
        predictions: Optional predictions for error analysis
        labels: Optional labels for error analysis
        log_history: Optional trainer log history
        dataset: Optional training dataset for data quality analysis

    Returns:
        Analysis report dict
    """
    analyzer = TrainingAnalyzer(training_dir)

    # Load training results
    if analyzer.load_training_results():
        training_metrics = analyzer.training_results.get("training_metrics", {})
        system_stats = analyzer.training_results.get("system_stats", {})
        analyzer.analyze_throughput(training_metrics, system_stats)

    # Run available analyses
    if seqeval_results:
        analyzer.analyze_entity_performance(seqeval_results)

    if predictions and labels:
        analyzer.analyze_errors(predictions, labels)

    if log_history:
        analyzer.analyze_training_dynamics(log_history)

    if dataset:
        analyzer.analyze_data_quality(dataset)

    # Save and return report
    analyzer.save_report()
    return analyzer.generate_report()
