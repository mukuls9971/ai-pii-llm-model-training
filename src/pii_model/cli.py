"""Primary CLI implementation for the refactored architecture."""

from __future__ import annotations

import json
from pathlib import Path

from .analyze import TrainingAnalyzer
from .config import (
    DEFAULT_PROFILE,
    apply_overrides,
    get_benchmark_config,
    get_eval_config,
    get_train_config,
    load_config,
    validate_config,
)
from .pipelines.benchmark import run_benchmark
from .pipelines.evaluate import run_evaluation
from .pipelines.train import train_model
from .reports.comparison import write_comparison_report
from .reports.render import write_run_reports


class CLI:
    def train(
        self,
        profile: str = DEFAULT_PROFILE,
        config: str | None = None,
        **kwargs,
    ):
        config_path = config or profile
        resolved = load_config(
            config_path=config, profile_path=profile if config is None else None
        )
        if kwargs:
            apply_overrides(resolved, kwargs)
            validate_config(resolved)
        train_config = get_train_config(resolved, config_path=config_path)
        print(f"Starting training with model {train_config.model_name_or_path}")
        print(f"Dataset: {train_config.dataset_name}")
        print(f"Profile: {train_config.profile_name}")
        metrics = train_model(train_config)
        run_id = metrics.get("run_id")
        output_root = Path(train_config.output_root)
        if run_id:
            print(f"RUN_ID={run_id}")
            print(f"RUN_DIR={output_root / run_id}")
        return metrics

    def evaluate(
        self,
        profile: str = DEFAULT_PROFILE,
        config: str | None = None,
        run_dir: str | None = None,
        **kwargs,
    ):
        config_path = config or profile
        resolved = load_config(
            config_path=config, profile_path=profile if config is None else None
        )
        if kwargs:
            apply_overrides(resolved, kwargs)
            validate_config(resolved)
        eval_config = get_eval_config(resolved, config_path=config_path)
        model_dir = (
            Path(run_dir) / "model" if run_dir else Path(eval_config.model_name_or_path)
        )
        eval_config.model_name_or_path = str(model_dir)
        return run_evaluation(eval_config, run_dir=run_dir)

    def benchmark(
        self,
        profile: str = DEFAULT_PROFILE,
        config: str | None = None,
        run_dir: str | None = None,
        **kwargs,
    ):
        config_path = config or profile
        resolved = load_config(
            config_path=config, profile_path=profile if config is None else None
        )
        if kwargs:
            apply_overrides(resolved, kwargs)
            validate_config(resolved)
        benchmark_config = get_benchmark_config(resolved, config_path=config_path)
        return run_benchmark(benchmark_config, run_dir=run_dir)

    def compare(self, *run_dirs: str):
        if not run_dirs:
            raise ValueError("compare requires at least one run directory")
        run_metrics = []
        for run_dir in run_dirs:
            metrics_path = Path(run_dir) / "metrics.json"
            with metrics_path.open() as handle:
                run_metrics.append((run_dir, json.load(handle)))
        out_dir = write_comparison_report(run_metrics)
        print(f"Comparison report written to {out_dir}")
        return str(out_dir)

    def report(self, run_dir: str):
        metrics_path = Path(run_dir) / "metrics.json"
        with metrics_path.open() as handle:
            metrics = json.load(handle)
        write_run_reports(run_dir, metrics)
        print(f"Reports regenerated in {run_dir}")
        return run_dir

    def analyze(self, training_dir: str):
        analyzer = TrainingAnalyzer(training_dir)
        if not analyzer.load_training_results():
            print("Error: Could not load training_results.json")
            return
        training_metrics = analyzer.training_results.get("training_metrics", {})
        system_stats = analyzer.training_results.get("system_stats", {})
        analyzer.analyze_throughput(training_metrics, system_stats)
        if analyzer.load_analysis_artifacts():
            print("Loaded analysis artifacts for complete report.")
        analyzer.save_report()
        print("\n" + "=" * 60)
        print("AI IMPROVEMENT PROMPT")
        print("=" * 60)
        print(analyzer.generate_ai_prompt())
        print("=" * 60 + "\n")
