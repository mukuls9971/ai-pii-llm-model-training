"""Synthetic Indian address dataset generator for fast address-model benchmarking."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class AddressLocale:
    city_en: str
    city_hi: str
    state_en: str
    state_hi: str
    locality_en: str
    locality_hi: str
    street_en: str
    street_hi: str
    landmark_en: str
    landmark_hi: str
    building_en: str
    building_hi: str


LOCALES: list[AddressLocale] = [
    AddressLocale(
        city_en="Bengaluru",
        city_hi="बेंगलुरु",
        state_en="Karnataka",
        state_hi="कर्नाटक",
        locality_en="Koramangala",
        locality_hi="कोरमंगला",
        street_en="MG Road",
        street_hi="एमजी रोड",
        landmark_en="Apollo Hospital",
        landmark_hi="अपोलो अस्पताल",
        building_en="Shanti Apartments",
        building_hi="शांति अपार्टमेंट्स",
    ),
    AddressLocale(
        city_en="New Delhi",
        city_hi="नई दिल्ली",
        state_en="Delhi",
        state_hi="दिल्ली",
        locality_en="Connaught Place",
        locality_hi="कनॉट प्लेस",
        street_en="Sansad Marg",
        street_hi="संसद मार्ग",
        landmark_en="Hanuman Mandir",
        landmark_hi="हनुमान मंदिर",
        building_en="Royal Residency",
        building_hi="रॉयल रेजिडेंसी",
    ),
    AddressLocale(
        city_en="Hyderabad",
        city_hi="हैदराबाद",
        state_en="Telangana",
        state_hi="तेलंगाना",
        locality_en="Jubilee Hills",
        locality_hi="जुबली हिल्स",
        street_en="Road No 36",
        street_hi="रोड नंबर 36",
        landmark_en="Apollo Hospital",
        landmark_hi="अपोलो अस्पताल",
        building_en="Lake View Towers",
        building_hi="लेक व्यू टावर्स",
    ),
    AddressLocale(
        city_en="Lucknow",
        city_hi="लखनऊ",
        state_en="Uttar Pradesh",
        state_hi="उत्तर प्रदेश",
        locality_en="Gomti Nagar",
        locality_hi="गोमती नगर",
        street_en="Vibhuti Khand",
        street_hi="विभूति खंड",
        landmark_en="City Mall",
        landmark_hi="सिटी मॉल",
        building_en="Green Heights",
        building_hi="ग्रीन हाइट्स",
    ),
    AddressLocale(
        city_en="Jaipur",
        city_hi="जयपुर",
        state_en="Rajasthan",
        state_hi="राजस्थान",
        locality_en="Malviya Nagar",
        locality_hi="मालवीय नगर",
        street_en="Jawahar Lal Nehru Marg",
        street_hi="जवाहर लाल नेहरू मार्ग",
        landmark_en="World Trade Park",
        landmark_hi="वर्ल्ड ट्रेड पार्क",
        building_en="Pink City Residency",
        building_hi="पिंक सिटी रेजिडेंसी",
    ),
]

PIN_CODES = ["560001", "110001", "500033", "226010", "302017"]
HOUSE_PREFIXES_EN = ["Flat", "Plot", "House", "H.No."]
HOUSE_PREFIXES_HI = ["फ्लैट", "प्लॉट", "मकान नं.", "घर नं."]
LANDMARK_PREFIXES_EN = ["near", "opposite", "behind"]
LANDMARK_PREFIXES_HI = ["के पास", "के सामने", "के पीछे"]
NEGATIVE_SENTENCE_TEMPLATES = [
    "The meeting in {city} was moved to tomorrow",
    "Order number {pin} was marked as shipped",
    "Lunch near {landmark} was excellent",
    "{city} weather is better than expected today",
]

ADDRESS_ENTITIES = {
    "ADDRESS_HOUSE",
    "ADDRESS_BUILDING",
    "ADDRESS_STREET",
    "ADDRESS_LANDMARK",
    "ADDRESS_LOCALITY",
    "ADDRESS_CITY",
    "ADDRESS_STATE",
    "ADDRESS_PIN",
}


def _bio(entity: str, tokens: list[str]) -> list[str]:
    if not tokens:
        return []
    labels = [f"I-{entity}"] * len(tokens)
    labels[0] = f"B-{entity}"
    return labels


def _append_segment(
    tokens: list[str],
    labels: list[str],
    segment_tokens: Iterable[str],
    entity: str | None = None,
) -> None:
    segment_tokens = list(segment_tokens)
    if not segment_tokens:
        return
    tokens.extend(segment_tokens)
    if entity is None:
        labels.extend(["O"] * len(segment_tokens))
    else:
        labels.extend(_bio(entity, segment_tokens))


def _english_address(locale: AddressLocale, pin: str, include_pin: bool) -> dict:
    house_number = str(random.randint(1, 199))
    house_prefix = random.choice(HOUSE_PREFIXES_EN)
    tokens: list[str] = ["Please", "deliver", "to"]
    labels: list[str] = ["O", "O", "O"]
    _append_segment(tokens, labels, [house_prefix, house_number], "ADDRESS_HOUSE")
    _append_segment(tokens, labels, locale.building_en.split(), "ADDRESS_BUILDING")
    _append_segment(tokens, labels, locale.street_en.split(), "ADDRESS_STREET")
    _append_segment(tokens, labels, locale.locality_en.split(), "ADDRESS_LOCALITY")
    _append_segment(tokens, labels, locale.city_en.split(), "ADDRESS_CITY")
    _append_segment(tokens, labels, locale.state_en.split(), "ADDRESS_STATE")
    if include_pin:
        _append_segment(tokens, labels, [pin], "ADDRESS_PIN")
    return {
        "tokens": tokens,
        "labels": labels,
        "language": "english",
        "script": "latin",
        "has_pin": include_pin,
        "is_negative": False,
    }


def _hinglish_address(locale: AddressLocale, pin: str, include_pin: bool) -> dict:
    house_number = str(random.randint(1, 199))
    house_prefix = random.choice(["Flat", "Plot", "ghar", "H.No."])
    landmark_prefix = random.choice(LANDMARK_PREFIXES_EN)
    tokens: list[str] = ["Courier", "yahan", "bhejo"]
    labels: list[str] = ["O", "O", "O"]
    _append_segment(tokens, labels, [house_prefix, house_number], "ADDRESS_HOUSE")
    _append_segment(tokens, labels, locale.locality_en.split(), "ADDRESS_LOCALITY")
    _append_segment(tokens, labels, [landmark_prefix], None)
    _append_segment(tokens, labels, locale.landmark_en.split(), "ADDRESS_LANDMARK")
    _append_segment(tokens, labels, locale.city_en.split(), "ADDRESS_CITY")
    if include_pin:
        _append_segment(tokens, labels, ["pincode"], None)
        _append_segment(tokens, labels, [pin], "ADDRESS_PIN")
    return {
        "tokens": tokens,
        "labels": labels,
        "language": "hinglish",
        "script": "latin",
        "has_pin": include_pin,
        "is_negative": False,
    }


def _hindi_address(locale: AddressLocale, pin: str, include_pin: bool) -> dict:
    house_number = str(random.randint(1, 199))
    house_prefix = random.choice(HOUSE_PREFIXES_HI)
    landmark_prefix = random.choice(LANDMARK_PREFIXES_HI)
    tokens: list[str] = ["पार्सल", "भेजें"]
    labels: list[str] = ["O", "O"]
    _append_segment(tokens, labels, [house_prefix, house_number], "ADDRESS_HOUSE")
    _append_segment(tokens, labels, locale.street_hi.split(), "ADDRESS_STREET")
    _append_segment(tokens, labels, locale.locality_hi.split(), "ADDRESS_LOCALITY")
    _append_segment(tokens, labels, locale.city_hi.split(), "ADDRESS_CITY")
    _append_segment(tokens, labels, locale.state_hi.split(), "ADDRESS_STATE")
    _append_segment(tokens, labels, [landmark_prefix], None)
    _append_segment(tokens, labels, locale.landmark_hi.split(), "ADDRESS_LANDMARK")
    if include_pin:
        _append_segment(tokens, labels, [pin], "ADDRESS_PIN")
    return {
        "tokens": tokens,
        "labels": labels,
        "language": "hindi",
        "script": "devanagari",
        "has_pin": include_pin,
        "is_negative": False,
    }


def _negative_example(locale: AddressLocale, pin: str) -> dict:
    template = random.choice(NEGATIVE_SENTENCE_TEMPLATES)
    text = template.format(city=locale.city_en, pin=pin, landmark=locale.landmark_en)
    tokens = text.split()
    return {
        "tokens": tokens,
        "labels": ["O"] * len(tokens),
        "language": "english",
        "script": "latin",
        "has_pin": pin in text,
        "is_negative": True,
    }


def build_synthetic_dataset(total_examples: int, seed: int) -> list[dict]:
    rng_state = random.getstate()
    random.seed(seed)
    try:
        examples: list[dict] = []
        scripted_builders = (
            _english_address,
            _hinglish_address,
            _hindi_address,
        )
        negative_target = max(1, total_examples // 8)
        no_pin_target = max(1, round(total_examples * 0.4))

        no_pin_remaining = no_pin_target
        negative_remaining = negative_target

        for idx in range(total_examples):
            locale = random.choice(LOCALES)
            pin = random.choice(PIN_CODES)
            slots_left = total_examples - idx
            include_negative = negative_remaining > 0 and (
                negative_remaining >= slots_left or random.random() < 0.12
            )
            if include_negative:
                examples.append(_negative_example(locale, pin))
                negative_remaining -= 1
                continue

            include_pin = True
            if no_pin_remaining > 0 and (
                no_pin_remaining >= slots_left - negative_remaining
                or random.random() < 0.4
            ):
                include_pin = False
                no_pin_remaining -= 1

            builder = scripted_builders[idx % len(scripted_builders)]
            examples.append(builder(locale, pin, include_pin))

        random.shuffle(examples)
        return examples
    finally:
        random.setstate(rng_state)


def split_examples(
    examples: list[dict],
    train_size: int,
    validation_size: int,
    test_size: int,
) -> dict[str, list[dict]]:
    total_requested = train_size + validation_size + test_size
    if total_requested > len(examples):
        raise ValueError("Requested split sizes exceed generated examples")
    return {
        "train": examples[:train_size],
        "validation": examples[train_size : train_size + validation_size],
        "test": examples[
            train_size + validation_size : train_size + validation_size + test_size
        ],
    }


def build_report(split_map: dict[str, list[dict]], seed: int) -> dict:
    entity_counter = Counter()
    script_counter = Counter()
    language_counter = Counter()
    pin_counter = Counter()
    negative_counter = Counter()

    for split_name, examples in split_map.items():
        negative_counter[split_name] = sum(
            1 for example in examples if example["is_negative"]
        )
        for example in examples:
            script_counter[(split_name, example["script"])] += 1
            language_counter[(split_name, example["language"])] += 1
            pin_bucket = "with_pin" if example["has_pin"] else "no_pin"
            pin_counter[(split_name, pin_bucket)] += 1
            for label in example["labels"]:
                if label == "O":
                    continue
                entity_counter[(split_name, label.split("-", 1)[1])] += 1

    return {
        "seed": seed,
        "splits": {
            split_name: {
                "count": len(examples),
                "negatives": negative_counter[split_name],
                "scripts": {
                    script: count
                    for (split, script), count in script_counter.items()
                    if split == split_name
                },
                "languages": {
                    language: count
                    for (split, language), count in language_counter.items()
                    if split == split_name
                },
                "pin_buckets": {
                    bucket: count
                    for (split, bucket), count in pin_counter.items()
                    if split == split_name
                },
                "entity_token_counts": {
                    entity: count
                    for (split, entity), count in entity_counter.items()
                    if split == split_name
                },
            }
            for split_name, examples in split_map.items()
        },
    }


def write_dataset(
    output_dir: Path,
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int,
) -> dict:
    total_examples = train_size + validation_size + test_size
    examples = build_synthetic_dataset(total_examples=total_examples, seed=seed)
    split_map = split_examples(examples, train_size, validation_size, test_size)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, rows in split_map.items():
        path = output_dir / f"{split_name}.jsonl"
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = build_report(split_map, seed=seed)
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="data/generated/indian_address_v1",
        help="Directory to write train/validation/test JSONL files into.",
    )
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--validation-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = write_dataset(
        Path(args.output_dir),
        train_size=args.train_size,
        validation_size=args.validation_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
