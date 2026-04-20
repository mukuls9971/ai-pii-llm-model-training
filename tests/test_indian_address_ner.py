"""
Evaluate Indian address detection on a locked multilingual fixture set.

Supports:
  1. ai4bharat/IndicNER baseline (LOC-style labels)
  2. Fine-tuned token classifiers with legacy or ADDRESS_* labels

Reports:
  - raw span metrics
  - post-processed span metrics
  - token-level diagnostics
  - per-slice breakdowns for language, script, and PIN presence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pii_model.pipelines.address_postprocess import (
    filter_address_spans,
    group_address_spans,
)

INDICNER_ADDRESS_LABELS = {"B-LOC", "I-LOC"}
ADDRESS_LABEL_KEYWORDS = ("LOC", "STREET", "CITY", "ZIP", "ADDRESS", "PIN")


def _fixture_path() -> Path:
    return Path(__file__).with_name("fixtures") / "indian_address_cases.json"


def load_test_cases() -> list[dict]:
    cases = json.loads(_fixture_path().read_text())
    for case in cases:
        case["address_tokens"] = set(case["address_tokens"])
    return cases


def get_address_labels(id2label: dict[int, str]) -> set[str]:
    all_labels = set(id2label.values())
    found = {label for label in all_labels if label in INDICNER_ADDRESS_LABELS}
    if found:
        return found
    return {
        label
        for label in all_labels
        if any(keyword in label.upper() for keyword in ADDRESS_LABEL_KEYWORDS)
    }


def load_model(model_name: str):
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    model.eval()

    id2label = {
        int(key) if isinstance(key, str) else key: value
        for key, value in model.config.id2label.items()
    }
    address_labels = get_address_labels(id2label)

    print(f"All labels: {sorted(id2label.values())}")
    print(f"Address labels: {sorted(address_labels)}")
    return model, tokenizer, id2label, address_labels


def predict(text: str, model, tokenizer, id2label, address_labels):
    words = text.split()
    inputs = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1)[0]
    pred_ids = torch.argmax(logits, dim=-1)[0]
    word_ids = inputs.word_ids(batch_index=0)

    word_predictions = {}
    for idx, word_id in enumerate(word_ids):
        if word_id is None or word_id in word_predictions:
            continue
        label_id = pred_ids[idx].item()
        label = id2label.get(label_id, "O")
        conf = probs[idx][label_id].item()
        word_predictions[word_id] = (label, conf)

    results = []
    for idx, word in enumerate(words):
        label, conf = word_predictions.get(idx, ("O", 1.0))
        is_addr = label in address_labels
        results.append((word, label, is_addr, conf))
    return results


def extract_raw_spans(predictions: list[tuple[str, str, bool, float]]) -> list[str]:
    spans = []
    current = []
    gap = 0

    for word, _label, is_addr, _conf in predictions:
        if is_addr:
            current.append(word)
            gap = 0
            continue
        if (
            current
            and gap < 1
            and word.lower()
            in {
                "near",
                "opposite",
                "behind",
                ",",
                ".",
            }
        ):
            current.append(word)
            gap += 1
            continue
        if current:
            spans.append(" ".join(current).strip(" ,"))
            current = []
        gap = 0

    if current:
        spans.append(" ".join(current).strip(" ,"))
    return spans


def extract_postprocessed_spans(
    predictions: list[tuple[str, str, bool, float]],
) -> list[str]:
    grouped = group_address_spans(predictions)
    return [span["text"] for span in filter_address_spans(grouped)]


def token_overlap(pred_span: str, gt_span: str) -> float:
    pred_tokens = set(pred_span.lower().split())
    gt_tokens = set(gt_span.lower().split())
    if not gt_tokens:
        return 0.0
    intersection = pred_tokens & gt_tokens
    union = pred_tokens | gt_tokens
    return len(intersection) / len(union) if union else 0.0


def _slice_keys(case: dict) -> list[str]:
    keys = [f"lang:{case['lang']}", f"script:{case['script']}"]
    keys.append("pin:yes" if case["has_pin"] else "pin:no")
    return keys


def evaluate_spans(test_cases: list[dict], model, tokenizer, id2label, address_labels):
    metrics = {}
    for mode in ("raw", "postprocessed"):
        metrics[mode] = {
            "exact": 0,
            "partial": 0,
            "total_gt": 0,
            "total_pred": 0,
            "fp": 0,
            "by_slice": {},
        }

    for case in test_cases:
        predictions = predict(case["text"], model, tokenizer, id2label, address_labels)
        mode_to_spans = {
            "raw": extract_raw_spans(predictions),
            "postprocessed": extract_postprocessed_spans(predictions),
        }
        gt_span = case["address_span"]
        slice_keys = _slice_keys(case)

        for mode, predicted_spans in mode_to_spans.items():
            bucket = metrics[mode]
            for key in slice_keys:
                bucket["by_slice"].setdefault(
                    key,
                    {"exact": 0, "partial": 0, "total_gt": 0, "total_pred": 0, "fp": 0},
                )

            has_gt = bool(gt_span)
            if has_gt:
                bucket["total_gt"] += 1
                for key in slice_keys:
                    bucket["by_slice"][key]["total_gt"] += 1

            bucket["total_pred"] += len(predicted_spans)
            for key in slice_keys:
                bucket["by_slice"][key]["total_pred"] += len(predicted_spans)

            if not has_gt:
                bucket["fp"] += len(predicted_spans)
                for key in slice_keys:
                    bucket["by_slice"][key]["fp"] += len(predicted_spans)
                continue

            matched = False
            for predicted_span in predicted_spans:
                iou = token_overlap(predicted_span, gt_span)
                if predicted_span.lower() == gt_span.lower():
                    bucket["exact"] += 1
                    for key in slice_keys:
                        bucket["by_slice"][key]["exact"] += 1
                    matched = True
                    break
                if iou >= 0.5:
                    bucket["partial"] += 1
                    for key in slice_keys:
                        bucket["by_slice"][key]["partial"] += 1
                    matched = True
                    break

            if not matched and predicted_spans:
                bucket["fp"] += len(predicted_spans)
                for key in slice_keys:
                    bucket["by_slice"][key]["fp"] += len(predicted_spans)

    return metrics


def evaluate_tokens(test_cases: list[dict], model, tokenizer, id2label, address_labels):
    tp = tn = fp = fn = 0

    for idx, case in enumerate(test_cases, start=1):
        predictions = predict(case["text"], model, tokenizer, id2label, address_labels)
        gt_tokens = case["address_tokens"]

        print(f"\n--- Case {idx} [{case['lang']}/{case['script']}] ---")
        print(f"Text: {case['text']}")
        print(f"{'Token':<20} {'GT':<10} {'Pred':<20} {'Conf':>6}  {'Result'}")
        print("-" * 80)

        for word, label, is_addr_pred, conf in predictions:
            is_addr_gt = word in gt_tokens
            if is_addr_gt and is_addr_pred:
                result, tp = "TP", tp + 1
            elif not is_addr_gt and not is_addr_pred:
                result, tn = "TN", tn + 1
            elif not is_addr_gt and is_addr_pred:
                result, fp = "FP", fp + 1
            else:
                result, fn = "FN", fn + 1
            print(
                f"{word:<20} {('ADDR' if is_addr_gt else 'O'):<10} "
                f"{label:<20} {conf:>5.2f}  {result}"
            )

    return tp, tn, fp, fn


def _summary(bucket: dict) -> tuple[float, float, float]:
    detected = bucket["exact"] + bucket["partial"]
    recall = detected / bucket["total_gt"] if bucket["total_gt"] else 0.0
    precision = detected / bucket["total_pred"] if bucket["total_pred"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def print_span_report(title: str, bucket: dict):
    precision, recall, f1 = _summary(bucket)
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    print(f"  Ground truth spans:  {bucket['total_gt']}")
    print(f"  Predicted spans:     {bucket['total_pred']}")
    print(f"  Exact matches:       {bucket['exact']}")
    print(f"  Partial matches:     {bucket['partial']}")
    print(f"  False positives:     {bucket['fp']}")
    print()
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print()
    print(
        f"  {'Slice':<20} {'GT':>4} {'Pred':>6} {'Exact':>7} {'Partial':>9} {'FP':>4}"
    )
    print("  " + "-" * 60)
    for key in sorted(bucket["by_slice"]):
        row = bucket["by_slice"][key]
        print(
            f"  {key:<20} {row['total_gt']:>4} {row['total_pred']:>6} "
            f"{row['exact']:>7} {row['partial']:>9} {row['fp']:>4}"
        )
    print("=" * 72)


def print_token_report(tp: int, tn: int, fp: int, fn: int):
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0

    print("\n" + "=" * 72)
    print("TOKEN-LEVEL RESULTS (diagnostic)")
    print("=" * 72)
    print(f"  TP: {tp:>4}   FP: {fp:>4}")
    print(f"  FN: {fn:>4}   TN: {tn:>4}")
    print()
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Test address NER detection")
    parser.add_argument(
        "--model",
        default="ai4bharat/IndicNER",
        help="HuggingFace model name or local path to fine-tuned model",
    )
    args = parser.parse_args()

    model, tokenizer, id2label, address_labels = load_model(args.model)
    if not address_labels:
        print("ERROR: No address-related labels found in model. Is this a base model?")
        return

    test_cases = load_test_cases()
    span_metrics = evaluate_spans(
        test_cases, model, tokenizer, id2label, address_labels
    )
    print_span_report("RAW SPAN RESULTS", span_metrics["raw"])
    print_span_report("POST-PROCESSED SPAN RESULTS", span_metrics["postprocessed"])

    tp, tn, fp, fn = evaluate_tokens(
        test_cases, model, tokenizer, id2label, address_labels
    )
    print_token_report(tp, tn, fp, fn)


if __name__ == "__main__":
    main()
