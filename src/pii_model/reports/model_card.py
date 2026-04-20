"""MODEL_CARD.md generation."""

from __future__ import annotations

from typing import Any


def render_model_card(summary: dict[str, Any]) -> str:
    train_metrics = summary.get("training_metrics", {})
    return "\n".join(
        [
            "# Model Card",
            "",
            f"- Model: `{summary.get('model')}`",
            f"- Dataset: `{summary.get('dataset')}`",
            f"- Run ID: `{summary.get('run_id')}`",
            f"- Train samples: `{summary.get('train_samples')}`",
            f"- Epochs: `{summary.get('epochs')}`",
            f"- Best metric: `{train_metrics.get('best_metric', 'n/a')}`",
            "",
            "## Intended Use",
            "Fine-tuned token classification model for PII detection "
            "using the configured entity list.",
            "",
            "## Limitations",
            "- Metrics are only as representative as the configured dataset split.",
            "- Rare entities can underperform on low-support examples.",
        ]
    )
