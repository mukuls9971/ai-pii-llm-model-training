"""Model registry for tokenizer/model loading and LoRA defaults."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import List, Optional, Type

from transformers import AutoModelForTokenClassification, AutoTokenizer


@dataclass(frozen=True)
class ModelSpec:
    key: str
    tokenizer_class_path: Optional[str]
    model_class_path: str
    needs_resize: bool
    lora_target_modules: List[str]


MODEL_REGISTRY = {
    "deberta-v3-xsmall": ModelSpec(
        key="deberta-v3-xsmall",
        tokenizer_class_path="transformers.DebertaV2TokenizerFast",
        model_class_path="transformers.AutoModelForTokenClassification",
        needs_resize=True,
        lora_target_modules=["query_proj", "key_proj", "value_proj", "dense"],
    ),
    "modernbert-base": ModelSpec(
        key="modernbert-base",
        tokenizer_class_path=None,
        model_class_path="transformers.AutoModelForTokenClassification",
        needs_resize=False,
        lora_target_modules=["Wqkv", "Wo"],
    ),
    "xlm-roberta-base": ModelSpec(
        key="xlm-roberta-base",
        tokenizer_class_path=None,
        model_class_path="transformers.AutoModelForTokenClassification",
        needs_resize=False,
        lora_target_modules=["query", "key", "value", "dense"],
    ),
    "muril-base-cased": ModelSpec(
        key="muril-base-cased",
        tokenizer_class_path=None,
        model_class_path="transformers.AutoModelForTokenClassification",
        needs_resize=False,
        lora_target_modules=["query", "key", "value", "dense"],
    ),
    "hing-bert": ModelSpec(
        key="hing-bert",
        tokenizer_class_path=None,
        model_class_path="transformers.AutoModelForTokenClassification",
        needs_resize=False,
        lora_target_modules=["query", "key", "value", "dense"],
    ),
}


def import_string(path: str):
    module_name, attr_name = path.rsplit(".", 1)
    module = import_module(module_name)
    return getattr(module, attr_name)


def resolve_model_spec(
    model_name: str, registry_key: Optional[str] = None
) -> ModelSpec:
    if registry_key and registry_key in MODEL_REGISTRY:
        return MODEL_REGISTRY[registry_key]
    lowered = model_name.lower()
    if "deberta" in lowered:
        return MODEL_REGISTRY["deberta-v3-xsmall"]
    if "modernbert" in lowered:
        return MODEL_REGISTRY["modernbert-base"]
    if "xlm-roberta" in lowered:
        return MODEL_REGISTRY["xlm-roberta-base"]
    if "muril" in lowered:
        return MODEL_REGISTRY["muril-base-cased"]
    if "hing-bert" in lowered:
        return MODEL_REGISTRY["hing-bert"]
    return ModelSpec(
        key=registry_key or "custom",
        tokenizer_class_path=None,
        model_class_path="transformers.AutoModelForTokenClassification",
        needs_resize=False,
        lora_target_modules=[],
    )


def get_tokenizer_class(spec: ModelSpec) -> Type:
    if spec.tokenizer_class_path:
        return import_string(spec.tokenizer_class_path)
    return AutoTokenizer


def get_model_class(spec: ModelSpec) -> Type:
    if spec.model_class_path:
        return import_string(spec.model_class_path)
    return AutoModelForTokenClassification
