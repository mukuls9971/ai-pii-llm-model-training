"""Dataset schemas and preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from datasets import DatasetDict, load_dataset, load_from_disk
from transformers import PreTrainedTokenizer

from .augmentation import augment_tokens
from .labels import LabelRegistry


def _remap_entity_label(label: str, entity_mapping: dict[str, str]) -> str:
    if label == "O" or not entity_mapping:
        return label
    if not (label.startswith("B-") or label.startswith("I-")):
        return label
    prefix, entity = label.split("-", 1)
    return f"{prefix}-{entity_mapping.get(entity, entity)}"


def _decode_bio_string(raw_label: Any, _: Any) -> str:
    return str(raw_label)


def _decode_class_label(raw_label: Any, feature: Any) -> str:
    if (
        feature is not None
        and hasattr(feature, "feature")
        and hasattr(feature.feature, "names")
    ):
        return feature.feature.names[int(raw_label)]
    if feature is not None and hasattr(feature, "names"):
        return feature.names[int(raw_label)]
    return str(raw_label)


@dataclass(frozen=True)
class DatasetSchema:
    key: str
    tokens_col: str
    labels_col: str
    label_decoder: Callable[[Any, Any], str]
    lang_filter: Optional[str]
    has_validation_split: bool
    validation_split_ratio: float


DATASET_SCHEMAS: Dict[str, DatasetSchema] = {
    "ai4privacy": DatasetSchema(
        key="ai4privacy",
        tokens_col="mbert_text_tokens",
        labels_col="mbert_bio_labels",
        label_decoder=_decode_bio_string,
        lang_filter="en",
        has_validation_split=False,
        validation_split_ratio=0.1,
    ),
    "conll2003": DatasetSchema(
        key="conll2003",
        tokens_col="tokens",
        labels_col="ner_tags",
        label_decoder=_decode_class_label,
        lang_filter=None,
        has_validation_split=True,
        validation_split_ratio=0.0,
    ),
    "token_bio": DatasetSchema(
        key="token_bio",
        tokens_col="tokens",
        labels_col="labels",
        label_decoder=_decode_bio_string,
        lang_filter=None,
        has_validation_split=False,
        validation_split_ratio=0.1,
    ),
}


def get_dataset_schema(schema_key: str) -> DatasetSchema:
    if schema_key not in DATASET_SCHEMAS:
        raise KeyError(f"Unsupported dataset schema: {schema_key}")
    return DATASET_SCHEMAS[schema_key]


def load_registered_dataset(
    dataset_name: str,
    schema: DatasetSchema,
    subset_size: int = -1,
    filter_english: Optional[bool] = None,
    split_seed: int = 42,
    validation_split_ratio: Optional[float] = None,
    test_split_ratio: float = 0.0,
) -> DatasetDict:
    dataset = _load_dataset_source(dataset_name)

    should_filter_language = schema.lang_filter is not None
    if filter_english is not None:
        should_filter_language = filter_english and schema.lang_filter is not None
    if should_filter_language:
        dataset = dataset.filter(lambda row: row.get("language") == schema.lang_filter)

    if subset_size > 0:
        dataset = DatasetDict(
            {
                split_name: split.select(range(min(subset_size, len(split))))
                for split_name, split in dataset.items()
            }
        )

    validation_ratio = (
        schema.validation_split_ratio
        if validation_split_ratio is None
        else validation_split_ratio
    )

    if "train" in dataset and "validation" not in dataset and "test" not in dataset:
        train_split = dataset["train"]
        final_splits: dict[str, Any] = {"train": train_split}

        if test_split_ratio > 0:
            split_dataset = train_split.train_test_split(
                test_size=test_split_ratio,
                seed=split_seed,
            )
            train_split = split_dataset["train"]
            final_splits["train"] = train_split
            final_splits["test"] = split_dataset["test"]

        if validation_ratio > 0:
            adjusted_validation_ratio = validation_ratio
            if test_split_ratio > 0 and test_split_ratio < 1.0:
                adjusted_validation_ratio = validation_ratio / (1.0 - test_split_ratio)
            split_dataset = train_split.train_test_split(
                test_size=adjusted_validation_ratio,
                seed=split_seed,
            )
            final_splits["train"] = split_dataset["train"]
            final_splits["validation"] = split_dataset["test"]

        dataset = DatasetDict(final_splits)
    elif "train" in dataset and "validation" not in dataset and validation_ratio > 0:
        split_dataset = dataset["train"].train_test_split(
            test_size=validation_ratio,
            seed=split_seed,
        )
        dataset = DatasetDict(
            {
                **{name: split for name, split in dataset.items() if name != "train"},
                "train": split_dataset["train"],
                "validation": split_dataset["test"],
            }
        )
    elif "train" in dataset and "test" not in dataset and test_split_ratio > 0:
        split_dataset = dataset["train"].train_test_split(
            test_size=test_split_ratio,
            seed=split_seed,
        )
        dataset = DatasetDict(
            {
                **{name: split for name, split in dataset.items() if name != "train"},
                "train": split_dataset["train"],
                "test": split_dataset["test"],
            }
        )

    return dataset


def _load_dataset_source(dataset_name: str) -> DatasetDict:
    dataset_path = Path(dataset_name)
    if dataset_path.exists():
        if dataset_path.is_dir():
            saved_dataset = dataset_path / "dataset_dict.json"
            if saved_dataset.exists():
                loaded = load_from_disk(str(dataset_path))
                if isinstance(loaded, DatasetDict):
                    return loaded
                return DatasetDict({"train": loaded})

            data_files = {
                split: str(candidate)
                for split in ("train", "validation", "test")
                for candidate in (
                    dataset_path / f"{split}.jsonl",
                    dataset_path / f"{split}.json",
                )
                if candidate.exists()
            }
            if data_files:
                return load_dataset("json", data_files=data_files)
        elif dataset_path.suffix in {".jsonl", ".json"}:
            return load_dataset("json", data_files={"train": str(dataset_path)})

    return load_dataset(dataset_name)


def preprocess_dataset(
    dataset,
    tokenizer: PreTrainedTokenizer,
    schema: DatasetSchema,
    label_registry: LabelRegistry,
    max_length: int,
    label_all_tokens: bool = True,
    augmentation_probability: float = 0.0,
    label_mapper: Optional[Callable[[str], int]] = None,
    entity_mapping: Optional[dict[str, str]] = None,
):
    label_mapper = label_mapper or label_registry.map_label_string_to_id
    entity_mapping = entity_mapping or {}
    label_feature = dataset.features.get(schema.labels_col)

    def process_batch(examples):
        tokens_list = examples[schema.tokens_col]
        decoded_labels = []
        for raw_labels in examples[schema.labels_col]:
            decoded_labels.append(
                [
                    _remap_entity_label(
                        schema.label_decoder(raw_label, label_feature),
                        entity_mapping,
                    )
                    for raw_label in raw_labels
                ]
            )

        if augmentation_probability > 0:
            tokens_list = [
                augment_tokens(
                    tokens, labels, augmentation_probability=augmentation_probability
                )
                for tokens, labels in zip(tokens_list, decoded_labels)
            ]

        tokenized = tokenizer(
            tokens_list,
            truncation=True,
            max_length=max_length,
            is_split_into_words=True,
            padding=False,
        )

        aligned_labels = []
        for batch_idx, raw_labels in enumerate(decoded_labels):
            mapped_labels = [label_mapper(label) for label in raw_labels]
            word_ids = tokenized.word_ids(batch_index=batch_idx)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(mapped_labels[word_idx])
                else:
                    label_ids.append(
                        mapped_labels[word_idx] if label_all_tokens else -100
                    )
                previous_word_idx = word_idx
            aligned_labels.append(label_ids)

        tokenized["labels"] = aligned_labels
        return tokenized

    return dataset.map(
        process_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing and aligning labels",
    )
