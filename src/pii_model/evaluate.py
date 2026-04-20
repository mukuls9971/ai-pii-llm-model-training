from typing import Any, Dict, List

import evaluate
import numpy as np
import pandas as pd

seqeval = None


def _get_seqeval():
    global seqeval
    if seqeval is None:
        seqeval = evaluate.load("seqeval")
    return seqeval


def compute_metrics(p, label_list: List[str], return_full_results: bool = False):
    """
    Compute metrics for NER.

    Args:
        p: Tuple of (predictions, labels) from trainer
        label_list: List of label names
        return_full_results: If True, return full seqeval results including
                            per-entity metrics and processed predictions/labels

    Returns:
        dict with overall metrics, or extended dict if return_full_results=True
    """
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    # Remove ignored index (special tokens)
    true_predictions = [
        [label_list[p] for (p, label_id) in zip(prediction, label) if label_id != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [
            label_list[label_id]
            for (p, label_id) in zip(prediction, label)
            if label_id != -100
        ]
        for prediction, label in zip(predictions, labels)
    ]

    results = _get_seqeval().compute(
        predictions=true_predictions, references=true_labels
    )

    overall_metrics = {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

    if return_full_results:
        # Extract per-entity metrics
        entity_metrics = {}
        for key, value in results.items():
            if isinstance(value, dict):
                entity_metrics[key] = value

        return {
            **overall_metrics,
            # Also include overall_* keys for compatibility with eval_script
            "overall_precision": results["overall_precision"],
            "overall_recall": results["overall_recall"],
            "overall_f1": results["overall_f1"],
            "overall_accuracy": results["overall_accuracy"],
            "entity_metrics": entity_metrics,
            "seqeval_results": results,
            "predictions": true_predictions,
            "labels": true_labels,
        }

    return overall_metrics


def format_metrics_as_table(metrics: Dict[str, Any]) -> str:
    """
    Format metrics into a markdown table string.
    """
    # Overall summary
    summary = "### Overall Metrics\n"
    summary += f"- Accuracy: {metrics['overall_accuracy']:.4f}\n"
    summary += f"- Precision: {metrics['overall_precision']:.4f}\n"
    summary += f"- Recall: {metrics['overall_recall']:.4f}\n"
    summary += f"- F1 Score: {metrics['overall_f1']:.4f}\n\n"

    # Entity details
    if "entity_metrics" in metrics:
        df_data = []
        for entity, values in metrics["entity_metrics"].items():
            df_data.append(
                {
                    "Entity": entity,
                    "Precision": values["precision"],
                    "Recall": values["recall"],
                    "F1": values["f1"],
                    "Number": values["number"],
                }
            )

        df = pd.DataFrame(df_data)
        summary += "### Per-Entity Metrics\n"
        summary += df.to_markdown(index=False)

    return summary
