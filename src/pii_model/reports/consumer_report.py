"""Consumer-facing report generation."""

from __future__ import annotations

from typing import Any


def render_consumer_report(metrics: dict[str, Any]) -> str:
    inference = metrics.get("inference_benchmark", {})
    evaluation = metrics.get("evaluation", {})
    per_entity = evaluation.get("entity_metrics", {})
    rare_entities = (
        ", ".join(
            metrics.get("analysis", {}).get("data_quality", {}).get("rare_entities", [])
        )
        or "none"
    )
    lines = [
        "# Consumer Report",
        "",
        f"- Overall F1: `{evaluation.get('overall_f1', 'n/a')}`",
        f"- Accuracy: `{evaluation.get('overall_accuracy', 'n/a')}`",
        f"- Latency p50 (ms): `{inference.get('latency_ms_p50', 'n/a')}`",
        f"- Latency p95 (ms): `{inference.get('latency_ms_p95', 'n/a')}`",
        (
            "- Throughput (samples/s): "
            f"`{inference.get('throughput_samples_per_sec', 'n/a')}`"
        ),
        f"- Model size (MB): `{inference.get('model_size_mb', 'n/a')}`",
        "",
        "## Known Weaknesses",
        f"- Rare entities: `{rare_entities}`",
    ]
    if per_entity:
        lines.extend(
            [
                "",
                "## Per-Entity Metrics",
                "",
                "| Entity | F1 | Precision | Recall |",
                "|---|---:|---:|---:|",
            ]
        )
        for entity, values in sorted(per_entity.items()):
            lines.append(
                f"| {entity} | {values.get('f1', 0):.4f} | "
                f"{values.get('precision', 0):.4f} | "
                f"{values.get('recall', 0):.4f} |"
            )
    return "\n".join(lines)
