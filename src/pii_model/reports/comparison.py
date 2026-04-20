"""Cross-run comparison report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ..system_utils import (
    ensure_directory,
    save_results,
    utc_timestamp,
    write_csv,
    write_markdown,
)


def _extract_row(run_dir: str | Path, metrics: dict[str, Any]) -> dict[str, Any]:
    evaluation = metrics.get("evaluation", {})
    inference = metrics.get("inference_benchmark", {})
    return {
        "run_id": Path(run_dir).name,
        "model": metrics.get("model"),
        "dataset": metrics.get("dataset"),
        "overall_f1": evaluation.get("overall_f1"),
        "latency_ms_p50": inference.get("latency_ms_p50"),
        "latency_ms_p95": inference.get("latency_ms_p95"),
        "throughput_samples_per_sec": inference.get("throughput_samples_per_sec"),
        "model_size_mb": inference.get("model_size_mb"),
    }


def write_comparison_report(
    run_metrics: Iterable[tuple[str | Path, dict[str, Any]]],
) -> Path:
    rows = [_extract_row(run_dir, metrics) for run_dir, metrics in run_metrics]
    out_dir = ensure_directory(Path("reports") / "comparisons" / utc_timestamp())
    md_lines = [
        "# Run Comparison",
        "",
        "| Run ID | Model | Dataset | F1 | p50 ms | p95 ms | Throughput | Size MB |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['run_id']} | {row['model']} | {row['dataset']} | "
            f"{row['overall_f1'] or 'n/a'} | {row['latency_ms_p50'] or 'n/a'} | "
            f"{row['latency_ms_p95'] or 'n/a'} | "
            f"{row['throughput_samples_per_sec'] or 'n/a'} | "
            f"{row['model_size_mb'] or 'n/a'} |"
        )
    write_markdown("\n".join(md_lines), out_dir / "comparison.md")
    write_csv(rows, out_dir / "comparison.csv")
    save_results({"rows": rows}, out_dir / "comparison.json")
    return out_dir
