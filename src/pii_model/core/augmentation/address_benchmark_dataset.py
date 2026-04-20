"""Build the mixed Indian address benchmark dataset used for Phases 1-4."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import Iterable
from urllib.error import URLError
from urllib.request import urlopen

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .indian_address import LOCALES, build_synthetic_dataset, split_examples

NAAMAPADAM_LABELS = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
]
LINCE_ZIP_URL = (
    "https://ritual.uh.edu/lince/libaccess/"
    "eyJ1c2VybmFtZSI6ICJodWdnaW5nZmFjZSBubHAiLCAidXNlcl9pZCI6IDExMSwgImVtYWlsIjog"
    "ImR1bW15QGVtYWlsLmNvbSJ9/ner_hineng.zip"
)
LINCE_META_REGEX = re.compile(r"^# sent_enum = [0-9]+$")
AI4PRIVACY_LABEL_MAP = {
    "STREET": "ADDRESS_STREET",
    "CITY": "ADDRESS_CITY",
    "ZIPCODE": "ADDRESS_PIN",
}

KNOWN_CITY_TOKENS = {
    token.casefold()
    for locale in LOCALES
    for value in (locale.city_en, locale.city_hi)
    for token in value.split()
}
KNOWN_STATE_TOKENS = {
    token.casefold()
    for locale in LOCALES
    for value in (locale.state_en, locale.state_hi)
    for token in value.split()
}


def _normalize_place_entity(tokens: list[str]) -> str:
    lowered = {token.casefold() for token in tokens}
    if lowered & KNOWN_STATE_TOKENS:
        return "ADDRESS_STATE"
    if lowered & KNOWN_CITY_TOKENS:
        return "ADDRESS_CITY"
    return "ADDRESS_LOCALITY"


def _map_bio_sequence(labels: list[str], *, place_entities: set[str]) -> list[str]:
    mapped: list[str] = []
    idx = 0
    while idx < len(labels):
        label = labels[idx]
        if label == "O":
            mapped.append("O")
            idx += 1
            continue

        if not (label.startswith("B-") or label.startswith("I-")):
            mapped.append("O")
            idx += 1
            continue

        prefix, entity = label.split("-", 1)
        if entity not in place_entities:
            mapped.append("O")
            idx += 1
            continue

        start = idx
        idx += 1
        while idx < len(labels) and labels[idx] == f"I-{entity}":
            idx += 1

        segment_length = idx - start
        mapped.extend([""] * segment_length)
        mapped_entity = place_entities[entity]
        mapped[start] = f"B-{mapped_entity}"
        for offset in range(1, segment_length):
            mapped[start + offset] = f"I-{mapped_entity}"

    return mapped


def _contains_address_labels(labels: Iterable[str]) -> bool:
    return any(label != "O" for label in labels)


def _build_row(
    *,
    tokens: list[str],
    labels: list[str],
    source: str,
    language: str,
    script: str,
    has_pin: bool,
    is_negative: bool,
    source_split: str,
    example_id: str,
) -> dict:
    return {
        "id": example_id,
        "tokens": tokens,
        "labels": labels,
        "source": source,
        "source_split": source_split,
        "language": language,
        "script": script,
        "has_pin": has_pin,
        "is_negative": is_negative,
    }


def build_ai4privacy_rows(train_size: int, seed: int) -> list[dict]:
    raw_rows = load_dataset("ai4privacy/pii-masking-200k", split="train")
    english_rows = raw_rows.filter(lambda row: row.get("language") == "en")
    rng = random.Random(seed)
    selected_indices = list(range(len(english_rows)))
    rng.shuffle(selected_indices)

    rows: list[dict] = []
    for index in selected_indices:
        sample = english_rows[int(index)]
        mapped = []
        for label in sample["mbert_bio_labels"]:
            if label == "O":
                mapped.append("O")
                continue
            prefix, entity = label.split("-", 1)
            mapped_entity = AI4PRIVACY_LABEL_MAP.get(entity)
            mapped.append(f"{prefix}-{mapped_entity}" if mapped_entity else "O")

        if not _contains_address_labels(mapped):
            continue

        rows.append(
            _build_row(
                tokens=list(sample["mbert_text_tokens"]),
                labels=mapped,
                source="ai4privacy",
                source_split="train",
                language="english",
                script="latin",
                has_pin=any("ADDRESS_PIN" in label for label in mapped),
                is_negative=False,
                example_id=f"ai4privacy-train-{sample['id']}",
            )
        )
        if len(rows) >= train_size:
            break

    return rows


def _extract_zip_to_temp(zip_path: str | Path) -> Path:
    tempdir = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tempdir)
    return tempdir


def _load_naamapadam_json(filepath: Path, *, split_name: str) -> list[dict]:
    rows: list[dict] = []
    with filepath.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            sample = json.loads(line)
            raw_labels = []
            for tag in sample["ner"]:
                if isinstance(tag, int) or str(tag).isdigit():
                    raw_labels.append(NAAMAPADAM_LABELS[int(tag)])
                else:
                    raw_labels.append(str(tag))
            tokens = list(sample["words"])
            mapped = []
            idx = 0
            while idx < len(raw_labels):
                label = raw_labels[idx]
                if label == "O":
                    mapped.append("O")
                    idx += 1
                    continue
                if not (label.startswith("B-") or label.startswith("I-")):
                    mapped.append("O")
                    idx += 1
                    continue
                prefix, entity = label.split("-", 1)
                if entity != "LOC":
                    mapped.append("O")
                    idx += 1
                    continue

                start = idx
                idx += 1
                while idx < len(raw_labels) and raw_labels[idx] == "I-LOC":
                    idx += 1
                segment_tokens = tokens[start:idx]
                mapped_entity = _normalize_place_entity(segment_tokens)
                mapped.extend([""] * (idx - start))
                mapped[start] = f"B-{mapped_entity}"
                for offset in range(start + 1, idx):
                    mapped[offset] = f"I-{mapped_entity}"

            if not _contains_address_labels(mapped):
                continue

            rows.append(
                _build_row(
                    tokens=tokens,
                    labels=mapped,
                    source="naamapadam",
                    source_split=split_name,
                    language="hindi",
                    script="devanagari",
                    has_pin=False,
                    is_negative=False,
                    example_id=f"naamapadam-{split_name}-{line_number}",
                )
            )
    return rows


def load_naamapadam_rows(
    *,
    train_size: int,
    seed: int,
) -> dict[str, list[dict]]:
    zip_path = hf_hub_download(
        repo_id="ai4bharat/naamapadam",
        filename="data/hi_IndicNER_v1.0.zip",
        repo_type="dataset",
    )
    extracted = _extract_zip_to_temp(zip_path)
    try:
        split_rows = {
            "train": _load_naamapadam_json(
                extracted / "hi_train.json", split_name="train"
            ),
            "validation": _load_naamapadam_json(
                extracted / "hi_val.json", split_name="validation"
            ),
            "test": _load_naamapadam_json(
                extracted / "hi_test.json", split_name="test"
            ),
        }
    finally:
        shutil.rmtree(extracted, ignore_errors=True)

    rng = random.Random(seed)
    rng.shuffle(split_rows["train"])
    split_rows["train"] = split_rows["train"][:train_size]
    return split_rows


def _load_lince_conll(filepath: Path, *, split_name: str) -> list[dict]:
    def is_empty_line(fields: list[str]) -> bool:
        return all(field.strip() == "" for field in fields)

    rows: list[dict] = []
    with filepath.open(encoding="utf-8") as handle:
        grouped = groupby(
            csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE),
            is_empty_line,
        )
        for index, (is_empty, pack) in enumerate(grouped):
            if is_empty:
                continue
            pack_rows = list(pack)
            if not pack_rows:
                continue

            if LINCE_META_REGEX.match(pack_rows[0][0]):
                pack_rows = pack_rows[1:]
            if not pack_rows or len(pack_rows[0]) < 3:
                continue

            tokens = [row[0] for row in pack_rows]
            raw_labels = [row[2] for row in pack_rows]
            mapped = _map_bio_sequence(
                raw_labels,
                place_entities={"PLACE": "ADDRESS_LOCALITY"},
            )
            if not _contains_address_labels(mapped):
                continue

            rows.append(
                _build_row(
                    tokens=tokens,
                    labels=mapped,
                    source="lince",
                    source_split=split_name,
                    language="hinglish",
                    script="latin",
                    has_pin=False,
                    is_negative=False,
                    example_id=f"lince-{split_name}-{index}",
                )
            )
    return rows


def load_lince_rows() -> dict[str, list[dict]]:
    with tempfile.TemporaryDirectory() as tempdir:
        zip_path = Path(tempdir) / "ner_hineng.zip"
        try:
            with urlopen(LINCE_ZIP_URL, timeout=20) as response:
                zip_path.write_bytes(response.read())
            extracted = _extract_zip_to_temp(zip_path)
            try:
                data_dir = extracted / "ner_hineng"
                return {
                    "train": _load_lince_conll(
                        data_dir / "train.conll", split_name="train"
                    ),
                    "validation": _load_lince_conll(
                        data_dir / "dev.conll", split_name="validation"
                    ),
                    "test": [],
                }
            finally:
                shutil.rmtree(extracted, ignore_errors=True)
        except (TimeoutError, URLError):
            return load_lince_fallback_rows()


def load_lince_fallback_rows() -> dict[str, list[dict]]:
    dataset = load_dataset("CodeMixBench/CodeMixBench", "ner_hineng", split="test")
    rows: list[dict] = []
    for sample in dataset:
        tokens = ast.literal_eval(sample["tokens"])
        raw_labels = ast.literal_eval(sample["answer"])
        mapped = _map_bio_sequence(
            list(raw_labels),
            place_entities={"PLACE": "ADDRESS_LOCALITY"},
        )
        rows.append(
            _build_row(
                tokens=list(tokens),
                labels=mapped,
                source="lince-codemixbench",
                source_split="test",
                language="hinglish",
                script="latin",
                has_pin=False,
                is_negative=not _contains_address_labels(mapped),
                example_id=f"lince-codemixbench-test-{sample['index']}",
            )
        )
    return {
        "train": [],
        "validation": [],
        "test": rows,
    }


def build_synthetic_rows(
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int,
) -> dict[str, list[dict]]:
    total = train_size + validation_size + test_size
    examples = build_synthetic_dataset(total_examples=total, seed=seed)
    split_map = split_examples(examples, train_size, validation_size, test_size)
    rows: dict[str, list[dict]] = {}
    for split_name, items in split_map.items():
        rows[split_name] = [
            _build_row(
                tokens=list(item["tokens"]),
                labels=list(item["labels"]),
                source="synthetic",
                source_split=split_name,
                language=str(item["language"]),
                script=str(item["script"]),
                has_pin=bool(item["has_pin"]),
                is_negative=bool(item["is_negative"]),
                example_id=f"synthetic-{split_name}-{idx}",
            )
            for idx, item in enumerate(items)
        ]
    return rows


def combine_rows(
    sources: dict[str, dict[str, list[dict]]], seed: int
) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    combined = {"train": [], "validation": [], "test": []}
    for split_name in combined:
        for source_rows in sources.values():
            combined[split_name].extend(source_rows.get(split_name, []))
        rng.shuffle(combined[split_name])
    return combined


def write_jsonl(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_report(
    combined: dict[str, list[dict]],
    *,
    seed: int,
    source_sizes: dict[str, dict[str, int]],
    warnings: list[str],
) -> dict:
    report = {
        "seed": seed,
        "source_sizes": source_sizes,
        "warnings": warnings,
        "splits": {},
    }
    for split_name, rows in combined.items():
        label_counter = Counter()
        source_counter = Counter()
        language_counter = Counter()
        script_counter = Counter()
        pin_counter = Counter()
        for row in rows:
            source_counter[row["source"]] += 1
            language_counter[row["language"]] += 1
            script_counter[row["script"]] += 1
            pin_counter["with_pin" if row["has_pin"] else "no_pin"] += 1
            for label in row["labels"]:
                if label == "O":
                    continue
                label_counter[label.split("-", 1)[1]] += 1
        report["splits"][split_name] = {
            "count": len(rows),
            "sources": dict(source_counter),
            "languages": dict(language_counter),
            "scripts": dict(script_counter),
            "pin_buckets": dict(pin_counter),
            "entity_token_counts": dict(label_counter),
        }
    return report


def build_benchmark_dataset(
    output_dir: Path,
    *,
    seed: int = 42,
    ai4privacy_train_size: int = 50000,
    synthetic_train_size: int = 15000,
    synthetic_validation_size: int = 750,
    synthetic_test_size: int = 750,
    naamapadam_train_size: int = 5000,
) -> dict:
    synthetic_rows = build_synthetic_rows(
        train_size=synthetic_train_size,
        validation_size=synthetic_validation_size,
        test_size=synthetic_test_size,
        seed=seed,
    )
    naamapadam_rows = load_naamapadam_rows(train_size=naamapadam_train_size, seed=seed)
    lince_rows = load_lince_rows()
    ai4privacy_rows = {
        "train": build_ai4privacy_rows(train_size=ai4privacy_train_size, seed=seed),
        "validation": [],
        "test": [],
    }
    warnings: list[str] = []
    if not lince_rows["train"]:
        warnings.append(
            "LinCE train/dev could not be fetched from the original host; "
            "used CodeMixBench ner_hineng test as a held-out-only fallback."
        )

    sources = {
        "ai4privacy": ai4privacy_rows,
        "synthetic": synthetic_rows,
        "naamapadam": naamapadam_rows,
        "lince": lince_rows,
    }
    combined = combine_rows(sources, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in combined.items():
        write_jsonl(rows, output_dir / f"{split_name}.jsonl")

    report = build_report(
        combined,
        seed=seed,
        source_sizes={
            source_name: {
                split_name: len(source_rows.get(split_name, []))
                for split_name in ("train", "validation", "test")
            }
            for source_name, source_rows in sources.items()
        },
        warnings=warnings,
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="data/generated/address_benchmark_v1",
        help="Directory to write the mixed benchmark dataset into.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ai4privacy-train-size", type=int, default=50000)
    parser.add_argument("--synthetic-train-size", type=int, default=15000)
    parser.add_argument("--synthetic-validation-size", type=int, default=750)
    parser.add_argument("--synthetic-test-size", type=int, default=750)
    parser.add_argument("--naamapadam-train-size", type=int, default=5000)
    args = parser.parse_args()

    report = build_benchmark_dataset(
        Path(args.output_dir),
        seed=args.seed,
        ai4privacy_train_size=args.ai4privacy_train_size,
        synthetic_train_size=args.synthetic_train_size,
        synthetic_validation_size=args.synthetic_validation_size,
        synthetic_test_size=args.synthetic_test_size,
        naamapadam_train_size=args.naamapadam_train_size,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
