"""DATASET_CARD.md generation."""

from __future__ import annotations

from typing import Any


def render_dataset_card(summary: dict[str, Any], data_quality: dict[str, Any]) -> str:
    rare_entities = ", ".join(data_quality.get("rare_entities", [])) or "none"
    return "\n".join(
        [
            "# Dataset Card",
            "",
            f"- Dataset: `{summary.get('dataset')}`",
            f"- Train samples: `{summary.get('train_samples')}`",
            f"- Max length: `{summary.get('max_length')}`",
            "",
            "## Filters",
            f"- Language filter: `{summary.get('lang_filter', 'none')}`",
            f"- Subset size: `{summary.get('subset_size')}`",
            "",
            "## Distribution",
            f"- Imbalance ratio: `{data_quality.get('imbalance_ratio', 'n/a')}`",
            f"- Rare entities: `{rare_entities}`",
        ]
    )
