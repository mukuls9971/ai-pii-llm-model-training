"""Helpers to write all run-level markdown reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..system_utils import write_markdown
from .consumer_report import render_consumer_report
from .dataset_card import render_dataset_card
from .developer_report import render_developer_report
from .model_card import render_model_card


def write_run_reports(run_dir: str | Path, metrics: dict[str, Any]) -> None:
    run_path = Path(run_dir)
    analysis = metrics.get("analysis", {})
    write_markdown(render_model_card(metrics), run_path / "MODEL_CARD.md")
    write_markdown(
        render_dataset_card(metrics, analysis.get("data_quality", {})),
        run_path / "DATASET_CARD.md",
    )
    write_markdown(render_consumer_report(metrics), run_path / "consumer_report.md")
    write_markdown(render_developer_report(metrics), run_path / "developer_report.md")
