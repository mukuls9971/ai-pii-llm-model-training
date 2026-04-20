"""Minimal address span grouping and filtering for Indian address detection."""

from __future__ import annotations

import re
from typing import Iterable

PIN_PATTERN = re.compile(r"^[1-9]\d{5}$")
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

GAP_TOKENS = {
    ",",
    ".",
    "-",
    "/",
    "near",
    "opposite",
    "behind",
    "beside",
    "next",
    "to",
    "ke",
    "पास",
    "में",
    "hai",
    "ka",
    "ki",
    "at",
    "in",
}

STREET_KEYWORDS = {
    "road",
    "rd",
    "street",
    "st",
    "lane",
    "ln",
    "gali",
    "marg",
    "salai",
    "path",
    "sector",
    "plot",
    "flat",
    "house",
    "apartment",
    "apartments",
    "society",
    "tower",
    "block",
    "village",
    "vihar",
    "nagar",
    "colony",
    "mohalla",
}

KNOWN_CITIES = {
    "ahmedabad",
    "andheri",
    "bengaluru",
    "bangalore",
    "bhopal",
    "chandigarh",
    "chennai",
    "connaught place",
    "delhi",
    "gurugram",
    "hyderabad",
    "indore",
    "jaipur",
    "kolkata",
    "lucknow",
    "mumbai",
    "new delhi",
    "noida",
    "pune",
    "thane",
}

KNOWN_STATES = {
    "andhra pradesh",
    "bihar",
    "delhi",
    "gujarat",
    "haryana",
    "karnataka",
    "madhya pradesh",
    "maharashtra",
    "new delhi",
    "rajasthan",
    "tamil nadu",
    "telangana",
    "uttar pradesh",
    "west bengal",
}

ANCHOR_ENTITIES = {
    "STREET",
    "ADDRESS_HOUSE",
    "ADDRESS_BUILDING",
    "ADDRESS_STREET",
    "ADDRESS_LANDMARK",
}

LOCATOR_ENTITIES = {
    "CITY",
    "ZIPCODE",
    "ADDRESS_LOCALITY",
    "ADDRESS_CITY",
    "ADDRESS_DISTRICT",
    "ADDRESS_STATE",
    "ADDRESS_PIN",
}


def validate_zipcode(token: str) -> bool:
    return bool(PIN_PATTERN.match(token.strip()))


def is_known_city(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    return normalized in KNOWN_CITIES


def split_mixed_script_spans(text: str) -> str:
    has_devanagari = bool(DEVANAGARI_PATTERN.search(text))
    has_latin = bool(LATIN_PATTERN.search(text))
    if has_devanagari and has_latin:
        return "mixed"
    if has_devanagari:
        return "devanagari"
    if has_latin:
        return "latin"
    return "other"


def _entity_from_label(label: str) -> str:
    if label.startswith("B-") or label.startswith("I-"):
        return label.split("-", 1)[1]
    return label


def _is_gap_token(word: str) -> bool:
    return word.lower() in GAP_TOKENS or word in GAP_TOKENS


def _has_street_keyword(words: Iterable[str]) -> bool:
    normalized = [word.lower().strip(",.") for word in words]
    return any(word in STREET_KEYWORDS for word in normalized)


def _has_address_number(words: Iterable[str]) -> bool:
    return any(any(ch.isdigit() for ch in word) for word in words)


def group_address_spans(
    predictions: list[tuple[str, str, bool, float]],
    max_gap: int = 1,
) -> list[dict]:
    spans: list[dict] = []
    current: list[tuple[str, str, bool, float]] = []
    gap = 0

    for token in predictions:
        word, _label, is_address, _confidence = token
        if is_address:
            current.append(token)
            gap = 0
            continue
        if current and _is_gap_token(word) and gap < max_gap:
            current.append(token)
            gap += 1
            continue
        if current:
            spans.append(_build_span(current))
            current = []
        gap = 0

    if current:
        spans.append(_build_span(current))

    return spans


def _build_span(tokens: list[tuple[str, str, bool, float]]) -> dict:
    words = [word for word, *_ in tokens]
    labels = [label for _, label, *_ in tokens]
    entities = {_entity_from_label(label) for label in labels if label != "O"}
    text = " ".join(words).strip(" ,")
    has_valid_pin = any(validate_zipcode(word.strip(",.")) for word in words)
    known_city_tokens = [word.strip(",.") for word in words]
    has_known_city = any(
        is_known_city(word) for word in known_city_tokens
    ) or is_known_city(text)
    has_known_state = any(
        " ".join(text.lower().split()).find(state) != -1 for state in KNOWN_STATES
    )
    has_anchor = bool(entities & ANCHOR_ENTITIES) or (
        _has_street_keyword(words) and _has_address_number(words)
    )
    has_locator = (
        bool(entities & LOCATOR_ENTITIES)
        or has_valid_pin
        or has_known_city
        or has_known_state
    )
    return {
        "text": text,
        "words": words,
        "labels": labels,
        "entities": sorted(entities),
        "has_valid_pin": has_valid_pin,
        "has_known_city": has_known_city,
        "has_known_state": has_known_state,
        "has_anchor": has_anchor,
        "has_locator": has_locator,
        "script": split_mixed_script_spans(text),
    }


def filter_address_spans(spans: list[dict]) -> list[dict]:
    return [
        span
        for span in spans
        if span["text"] and span["has_anchor"] and span["has_locator"]
    ]
