"""Config loading, profile composition, and runtime dataclasses."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from .core.labels import LabelRegistry

DEFAULT_PROFILE = "configs/presets/modernbert-on-ai4privacy.yaml"
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_VAR_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


@dataclass
class LoraSettings:
    enabled: bool
    r: int
    alpha: int
    dropout: float
    target_modules: list[str]


@dataclass
class TrainConfig:
    profile_name: str
    config_path: str
    resolved_config: dict[str, Any]
    entities: list[str]
    model_name_or_path: str
    model_registry_key: str
    tokenizer_class_path: Optional[str]
    needs_resize: bool
    dataset_name: str
    dataset_schema_name: str
    dataset_label_mapping: dict[str, str]
    dataset_split_seed: int
    validation_split_ratio: float
    test_split_ratio: float
    max_length: int
    subset_size: int
    output_root: str
    learning_rate: float
    warmup_ratio: float
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    num_train_epochs: int
    weight_decay: float
    augmentation_probability: float
    use_weighted_loss: bool
    gradient_accumulation_steps: int
    logging_steps: int
    save_strategy: str
    eval_strategy: str
    save_total_limit: int
    load_best_model_at_end: bool
    metric_for_best_model: str
    early_stopping_patience: Optional[int]
    push_to_hub: bool
    report_to: str
    resume_from_checkpoint: Optional[str]
    lora: LoraSettings


@dataclass
class EvalConfig:
    profile_name: str
    config_path: str
    resolved_config: dict[str, Any]
    entities: list[str]
    model_name_or_path: str
    model_registry_key: str
    tokenizer_class_path: Optional[str]
    needs_resize: bool
    dataset_name: str
    dataset_schema_name: str
    dataset_label_mapping: dict[str, str]
    dataset_split_seed: int
    validation_split_ratio: float
    test_split_ratio: float
    max_length: int
    subset_size: int
    batch_size: int


@dataclass
class BenchmarkConfig:
    profile_name: str
    config_path: str
    resolved_config: dict[str, Any]
    entities: list[str]
    model_name: str
    model_registry_key: str
    tokenizer_class_path: Optional[str]
    needs_resize: bool
    dataset_name: str
    dataset_schema_name: str
    dataset_label_mapping: dict[str, str]
    dataset_split_seed: int
    validation_split_ratio: float
    test_split_ratio: float
    max_length: int
    subset_size: int
    batch_size: int
    filter_english: bool


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle) or {}


def _expand_env_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default = match.group(2)
        resolved = os.environ.get(var_name)
        if resolved is None:
            if default is not None:
                return default
            raise ValueError(f"Missing required environment variable: {var_name}")
        return resolved

    return ENV_VAR_PATTERN.sub(replace, value)


def _expand_env_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env_values(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_expand_env_values(item) for item in value]
    if isinstance(value, str):
        return _expand_env_string(value)
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_extends(config_path: Path) -> dict[str, Any]:
    loaded = _load_yaml(config_path)
    extends = loaded.pop("extends", [])
    merged: dict[str, Any] = {}
    for extended in extends:
        merged = _deep_merge(
            merged, _resolve_extends((config_path.parent / extended).resolve())
        )
    return _deep_merge(merged, loaded)


def _default_entities() -> list[str]:
    base_config = _expand_env_values(
        _resolve_extends((REPO_ROOT / DEFAULT_PROFILE).resolve())
    )
    return list(base_config["entities"])


def _resolve_source_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _load_resolved_yaml(raw_path: str | Path) -> tuple[Path, dict[str, Any]]:
    source_path = _resolve_source_path(raw_path)
    loaded = _expand_env_values(_resolve_extends(source_path))
    return source_path, loaded


def apply_overrides(
    config: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    for key, value in overrides.items():
        cursor = config
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return config


def infer_dataset_schema_key(dataset_name: str) -> str:
    lowered = dataset_name.lower()
    if "ai4privacy" in lowered:
        return "ai4privacy"
    if "conll2003" in lowered:
        return "conll2003"
    return "ai4privacy"


def infer_model_registry_key(model_name: str) -> str:
    lowered = model_name.lower()
    if "deberta" in lowered:
        return "deberta-v3-xsmall"
    if "modernbert" in lowered:
        return "modernbert-base"
    if "xlm-roberta" in lowered:
        return "xlm-roberta-base"
    return "custom"


def _normalize_legacy_config(
    legacy: dict[str, Any], config_path: str
) -> dict[str, Any]:
    defaults = _resolve_extends((REPO_ROOT / "configs/base.yaml").resolve())
    dataset_defaults = defaults.get("dataset", {})
    train = legacy.get("training", {})
    eval_cfg = legacy.get("evaluation", {})
    benchmark = legacy.get("benchmark", {})
    model = train.get("model", {})
    data = train.get("data", {})
    evaluation_model = eval_cfg.get("model", model)
    evaluation_data = eval_cfg.get("data", data)
    benchmark_model = benchmark.get("model", {})
    benchmark_data = benchmark.get("data", data)

    return {
        "profile_name": Path(config_path).stem,
        "entities": legacy.get("entities")
        or legacy.get("target_entities")
        or _default_entities(),
        "model": {
            "name": model["name"],
            "registry_key": infer_model_registry_key(model["name"]),
            "lora_target_modules": train.get("lora", {}).get("target_modules", []),
        },
        "dataset": {
            "name": data["name"],
            "schema": infer_dataset_schema_key(data["name"]),
            "split_seed": dataset_defaults.get("split_seed", 42),
            "validation_split_ratio": dataset_defaults.get(
                "validation_split_ratio", 0.1
            ),
            "test_split_ratio": dataset_defaults.get("test_split_ratio", 0.0),
        },
        "training": {
            "max_length": data["max_length"],
            "subset_size": data["subset_size"],
            "output_root": train.get("output_dir", defaults["training"]["output_root"]),
            "epochs": train.get("epochs", defaults["training"]["epochs"]),
            "batch_size": train.get("batch_size", defaults["training"]["batch_size"]),
            "eval_batch_size": train.get(
                "eval_batch_size", defaults["training"]["eval_batch_size"]
            ),
            "gradient_accumulation_steps": train.get(
                "gradient_accumulation_steps",
                defaults["training"]["gradient_accumulation_steps"],
            ),
            "learning_rate": train.get(
                "learning_rate", defaults["training"]["learning_rate"]
            ),
            "warmup_ratio": train.get(
                "warmup_ratio", defaults["training"]["warmup_ratio"]
            ),
            "weight_decay": train.get(
                "weight_decay", defaults["training"]["weight_decay"]
            ),
            "augmentation_probability": train.get(
                "augmentation_probability",
                defaults["training"]["augmentation_probability"],
            ),
            "use_weighted_loss": train.get(
                "use_weighted_loss", defaults["training"]["use_weighted_loss"]
            ),
            "logging_steps": train.get(
                "logging_steps", defaults["training"]["logging_steps"]
            ),
            "save_strategy": train.get(
                "save_strategy", defaults["training"]["save_strategy"]
            ),
            "eval_strategy": train.get(
                "eval_strategy", defaults["training"]["eval_strategy"]
            ),
            "save_total_limit": train.get(
                "save_total_limit", defaults["training"]["save_total_limit"]
            ),
            "load_best_model_at_end": train.get(
                "load_best_model_at_end",
                defaults["training"]["load_best_model_at_end"],
            ),
            "metric_for_best_model": train.get(
                "metric_for_best_model",
                defaults["training"]["metric_for_best_model"],
            ),
            "early_stopping_patience": train.get(
                "early_stopping_patience",
                defaults["training"]["early_stopping_patience"],
            ),
            "push_to_hub": train.get(
                "push_to_hub", defaults["training"]["push_to_hub"]
            ),
            "report_to": train.get("report_to", defaults["training"]["report_to"]),
            "resume_from_checkpoint": model.get("resume_from_checkpoint"),
            "lora": {
                "enabled": train.get("lora", {}).get("enabled", False),
                "r": train.get("lora", {}).get("r", 8),
                "alpha": train.get("lora", {}).get("alpha", 16),
                "dropout": train.get("lora", {}).get("dropout", 0.1),
                "target_modules": train.get("lora", {}).get("target_modules", []),
            },
        },
        "evaluation": {
            "model_name": evaluation_model["name"],
            "subset_size": evaluation_data.get(
                "subset_size", defaults["evaluation"]["subset_size"]
            ),
            "batch_size": eval_cfg.get(
                "batch_size", defaults["evaluation"]["batch_size"]
            ),
        },
        "benchmark": {
            "model_name": benchmark_model.get("name", model["name"]),
            "subset_size": benchmark_data.get(
                "subset_size", defaults["benchmark"]["subset_size"]
            ),
            "batch_size": benchmark.get(
                "batch_size", defaults["benchmark"]["batch_size"]
            ),
            "filter_english": benchmark.get(
                "filter_english", defaults["benchmark"]["filter_english"]
            ),
        },
    }


def load_config(
    config_path: str | None = None,
    profile_path: str | None = None,
    overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    source_path, loaded = _load_resolved_yaml(
        profile_path or config_path or DEFAULT_PROFILE
    )
    if "training" in loaded and "model" in loaded["training"]:
        loaded = _normalize_legacy_config(loaded, str(source_path))
    loaded.setdefault("profile_name", source_path.stem)
    if loaded.get("entities") is None:
        loaded["entities"] = _default_entities()

    model = loaded.setdefault("model", {})
    dataset = loaded.setdefault("dataset", {})
    training = loaded.setdefault("training", {})
    evaluation = loaded.setdefault("evaluation", {})
    benchmark = loaded.setdefault("benchmark", {})

    model.setdefault("registry_key", infer_model_registry_key(model["name"]))
    dataset.setdefault("schema", infer_dataset_schema_key(dataset["name"]))
    dataset.setdefault("label_mapping", {})
    dataset.setdefault("split_seed", 42)
    dataset.setdefault("validation_split_ratio", 0.1)
    dataset.setdefault("test_split_ratio", 0.0)
    training.setdefault("output_root", loaded.get("run", {}).get("output_root", "runs"))
    training.setdefault("resume_from_checkpoint", None)
    training.setdefault("warmup_ratio", 0.0)
    training.setdefault("early_stopping_patience", None)
    training.setdefault(
        "lora",
        {"enabled": False, "r": 8, "alpha": 16, "dropout": 0.1, "target_modules": []},
    )
    evaluation.setdefault("model_name", model["name"])
    benchmark.setdefault("model_name", model["name"])

    if overrides:
        apply_overrides(loaded, overrides)
    validate_config(loaded)
    return loaded


def available_servers() -> list[str]:
    servers_dir = REPO_ROOT / "configs/servers"
    if not servers_dir.exists():
        return []
    return sorted(path.stem for path in servers_dir.glob("*.yaml"))


def resolve_server_name(profile_path: str | None = None) -> str:
    if profile_path:
        _, profile = _load_resolved_yaml(profile_path)
        if profile.get("server"):
            return str(profile["server"])

    available = available_servers()
    options = ", ".join(available) if available else "<none>"
    raise ValueError(
        f"No server selected. Add `server:` to the preset. Available servers: {options}"
    )


def validate_server_config(config: dict[str, Any]) -> None:
    required = ["provider", "host", "workdir", "cache_dir", "default_machine"]
    for key in required:
        if not config.get(key):
            raise ValueError(f"Missing required server config field: {key}")


def load_server_config(profile_path: str | None = None) -> dict[str, Any]:
    resolved_server = resolve_server_name(profile_path=profile_path)
    source_path, loaded = _load_resolved_yaml(
        f"configs/servers/{Path(resolved_server).stem}.yaml"
    )
    loaded.setdefault("name", source_path.stem)
    validate_server_config(loaded)
    return loaded


def validate_config(config: dict[str, Any]) -> None:
    required = [
        "profile_name",
        "entities",
        "model",
        "dataset",
        "training",
        "evaluation",
        "benchmark",
    ]
    for key in required:
        if key not in config:
            raise ValueError(f"Missing required config section: {key}")

    registry = LabelRegistry(config["entities"])
    if registry.num_labels != (len(config["entities"]) * 2) + 1:
        raise ValueError("Label registry size mismatch")

    for key in ["name", "registry_key"]:
        if key not in config["model"]:
            raise ValueError(f"Missing model.{key}")
    for key in ["name", "schema"]:
        if key not in config["dataset"]:
            raise ValueError(f"Missing dataset.{key}")
    if not isinstance(config["dataset"].get("label_mapping", {}), dict):
        raise ValueError("dataset.label_mapping must be a dictionary")

    validation_split_ratio = float(config["dataset"].get("validation_split_ratio", 0.0))
    test_split_ratio = float(config["dataset"].get("test_split_ratio", 0.0))
    if not 0.0 <= validation_split_ratio < 1.0:
        raise ValueError("dataset.validation_split_ratio must be between 0 and 1")
    if not 0.0 <= test_split_ratio < 1.0:
        raise ValueError("dataset.test_split_ratio must be between 0 and 1")
    if validation_split_ratio + test_split_ratio >= 1.0:
        raise ValueError(
            "dataset.validation_split_ratio + dataset.test_split_ratio must be < 1"
        )

    warmup_ratio = float(config["training"].get("warmup_ratio", 0.0))
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("training.warmup_ratio must be between 0 and 1")

    early_stopping_patience = config["training"].get("early_stopping_patience")
    if early_stopping_patience is not None and int(early_stopping_patience) < 1:
        raise ValueError("training.early_stopping_patience must be >= 1")


def get_label_registry(config: dict[str, Any]) -> LabelRegistry:
    return LabelRegistry(config["entities"])


def _build_lora_settings(config: dict[str, Any]) -> LoraSettings:
    training = config["training"]
    lora = training["lora"]
    target_modules = lora.get("target_modules") or config["model"].get(
        "lora_target_modules", []
    )
    return LoraSettings(
        enabled=bool(lora.get("enabled", False)),
        r=int(lora.get("r", 8)),
        alpha=int(lora.get("alpha", 16)),
        dropout=float(lora.get("dropout", 0.1)),
        target_modules=list(target_modules),
    )


def get_train_config(
    config: dict[str, Any], config_path: str = DEFAULT_PROFILE
) -> TrainConfig:
    training = config["training"]
    return TrainConfig(
        profile_name=config["profile_name"],
        config_path=config_path,
        resolved_config=config,
        entities=list(config["entities"]),
        model_name_or_path=config["model"]["name"],
        model_registry_key=config["model"]["registry_key"],
        tokenizer_class_path=config["model"].get("tokenizer_class_path"),
        needs_resize=bool(config["model"].get("needs_resize", False)),
        dataset_name=config["dataset"]["name"],
        dataset_schema_name=config["dataset"]["schema"],
        dataset_label_mapping=dict(config["dataset"].get("label_mapping", {})),
        dataset_split_seed=int(config["dataset"].get("split_seed", 42)),
        validation_split_ratio=float(
            config["dataset"].get("validation_split_ratio", 0.1)
        ),
        test_split_ratio=float(config["dataset"].get("test_split_ratio", 0.0)),
        max_length=int(training["max_length"]),
        subset_size=int(training["subset_size"]),
        output_root=str(training["output_root"]),
        learning_rate=float(training["learning_rate"]),
        warmup_ratio=float(training.get("warmup_ratio", 0.0)),
        per_device_train_batch_size=int(training["batch_size"]),
        per_device_eval_batch_size=int(training["eval_batch_size"]),
        num_train_epochs=int(training["epochs"]),
        weight_decay=float(training["weight_decay"]),
        augmentation_probability=float(training["augmentation_probability"]),
        use_weighted_loss=bool(training["use_weighted_loss"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        logging_steps=int(training["logging_steps"]),
        save_strategy=str(training["save_strategy"]),
        eval_strategy=str(training["eval_strategy"]),
        save_total_limit=int(training["save_total_limit"]),
        load_best_model_at_end=bool(training["load_best_model_at_end"]),
        metric_for_best_model=str(training["metric_for_best_model"]),
        early_stopping_patience=(
            None
            if training.get("early_stopping_patience") is None
            else int(training["early_stopping_patience"])
        ),
        push_to_hub=bool(training["push_to_hub"]),
        report_to=str(training["report_to"]),
        resume_from_checkpoint=training.get("resume_from_checkpoint"),
        lora=_build_lora_settings(config),
    )


def get_eval_config(
    config: dict[str, Any], config_path: str = DEFAULT_PROFILE
) -> EvalConfig:
    evaluation = config["evaluation"]
    training = config["training"]
    return EvalConfig(
        profile_name=config["profile_name"],
        config_path=config_path,
        resolved_config=config,
        entities=list(config["entities"]),
        model_name_or_path=evaluation.get("model_name", config["model"]["name"]),
        model_registry_key=config["model"]["registry_key"],
        tokenizer_class_path=config["model"].get("tokenizer_class_path"),
        needs_resize=bool(config["model"].get("needs_resize", False)),
        dataset_name=config["dataset"]["name"],
        dataset_schema_name=config["dataset"]["schema"],
        dataset_label_mapping=dict(config["dataset"].get("label_mapping", {})),
        dataset_split_seed=int(config["dataset"].get("split_seed", 42)),
        validation_split_ratio=float(
            config["dataset"].get("validation_split_ratio", 0.1)
        ),
        test_split_ratio=float(config["dataset"].get("test_split_ratio", 0.0)),
        max_length=int(training["max_length"]),
        subset_size=int(evaluation["subset_size"]),
        batch_size=int(evaluation["batch_size"]),
    )


def get_benchmark_config(
    config: dict[str, Any], config_path: str = DEFAULT_PROFILE
) -> BenchmarkConfig:
    benchmark = config["benchmark"]
    training = config["training"]
    return BenchmarkConfig(
        profile_name=config["profile_name"],
        config_path=config_path,
        resolved_config=config,
        entities=list(config["entities"]),
        model_name=benchmark.get("model_name", config["model"]["name"]),
        model_registry_key=config["model"]["registry_key"],
        tokenizer_class_path=config["model"].get("tokenizer_class_path"),
        needs_resize=bool(config["model"].get("needs_resize", False)),
        dataset_name=config["dataset"]["name"],
        dataset_schema_name=config["dataset"]["schema"],
        dataset_label_mapping=dict(config["dataset"].get("label_mapping", {})),
        dataset_split_seed=int(config["dataset"].get("split_seed", 42)),
        validation_split_ratio=float(
            config["dataset"].get("validation_split_ratio", 0.1)
        ),
        test_split_ratio=float(config["dataset"].get("test_split_ratio", 0.0)),
        max_length=int(training["max_length"]),
        subset_size=int(benchmark["subset_size"]),
        batch_size=int(benchmark["batch_size"]),
        filter_english=bool(benchmark["filter_english"]),
    )
