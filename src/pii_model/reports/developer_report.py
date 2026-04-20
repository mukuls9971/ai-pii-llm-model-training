"""Developer-facing report generation."""

from __future__ import annotations

from typing import Any


def render_developer_report(metrics: dict[str, Any]) -> str:
    analysis = metrics.get("analysis", {})
    throughput = analysis.get("throughput", {})
    training_dynamics = analysis.get("training_dynamics", {})
    prompt = metrics.get("ai_prompt", "")
    overfitting_detected = training_dynamics.get("overfitting_detected", False)
    estimated_hours = throughput.get("estimated_full_dataset_hours", "n/a")
    return "\n".join(
        [
            "# Developer Report",
            "",
            "## Training Dynamics",
            f"- Best F1: `{training_dynamics.get('best_f1', 'n/a')}`",
            f"- Best epoch: `{training_dynamics.get('best_epoch', 'n/a')}`",
            f"- Overfitting detected: `{overfitting_detected}`",
            f"- Plateau detected: `{training_dynamics.get('plateau_detected', False)}`",
            "",
            "## Throughput",
            f"- Train samples/s: `{throughput.get('train_samples_per_second', 'n/a')}`",
            f"- Train runtime: `{throughput.get('train_runtime_seconds', 'n/a')}`",
            f"- Estimated full dataset hours: `{estimated_hours}`",
            "",
            "## AI Improvement Prompt",
            "",
            "```text",
            prompt.strip(),
            "```",
        ]
    )
