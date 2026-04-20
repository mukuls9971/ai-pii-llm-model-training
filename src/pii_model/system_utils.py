"""System, run, and serialization utilities."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import psutil
import torch
import yaml


@dataclass
class SystemMonitor:
    start_time: float = field(default=0.0, init=False)
    start_mem: int = field(default=0, init=False)
    start_gpu_mem: float = field(default=0.0, init=False)
    _system_info: Optional[Dict] = field(default=None, init=False)

    def start(self, print_info: bool = True) -> Dict[str, Any]:
        self.start_time = time.time()
        self.start_mem = psutil.virtual_memory().used
        self._system_info = get_system_info()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self.start_gpu_mem = torch.cuda.memory_allocated(0)
        if print_info:
            print_system_info(self._system_info)
        return self._system_info

    def end(self) -> Dict[str, Any]:
        duration = time.time() - self.start_time
        mem_diff = (psutil.virtual_memory().used - self.start_mem) / (1024 * 1024)
        return {
            "duration_seconds": round(duration, 3),
            "memory_increase_mb": round(mem_diff, 2),
            **get_gpu_memory_stats(),
        }


def get_system_info() -> Dict[str, Any]:
    info = {
        "cpu": {
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "cpu_percent": psutil.cpu_percent(interval=0.1),
        },
        "memory": {
            "total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
            "used_percent": psutil.virtual_memory().percent,
        },
        "gpu": {"available": torch.cuda.is_available()},
    }
    if torch.cuda.is_available():
        info["gpu"].update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "device_count": torch.cuda.device_count(),
                "memory_total_gb": round(
                    torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
                ),
                "memory_allocated_gb": round(
                    torch.cuda.memory_allocated(0) / (1024**3), 4
                ),
                "memory_reserved_gb": round(
                    torch.cuda.memory_reserved(0) / (1024**3), 4
                ),
            }
        )
    return info


def get_gpu_memory_stats() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "gpu_memory_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
        "gpu_memory_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 2),
        "gpu_max_memory_allocated_mb": round(
            torch.cuda.max_memory_allocated(0) / (1024**2), 2
        ),
    }


def print_system_info(info: Optional[Dict[str, Any]] = None) -> None:
    info = info or get_system_info()
    print("\n" + "=" * 40)
    print("SYSTEM INFO")
    print("=" * 40)
    print(
        f"  CPU Cores: {info['cpu']['logical_cores']} logical, "
        f"{info['cpu']['physical_cores']} physical"
    )
    print(f"  CPU Usage: {info['cpu']['cpu_percent']}%")
    print(
        f"  Mem: {info['memory']['total_gb']:.1f}GB total, "
        f"{info['memory']['available_gb']:.1f}GB avail "
        f"({info['memory']['used_percent']}% used)"
    )
    if info["gpu"]["available"]:
        print(
            f"  GPU: {info['gpu']['device_name']} "
            f"({info['gpu']['device_count']} device(s))"
        )
        print(f"  GPU Memory: {info['gpu']['memory_total_gb']:.1f} GB total")
    else:
        print("  GPU: Not available (using CPU)")
    print("=" * 40 + "\n")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def slugify(value: str) -> str:
    return "".join(char if char.isalnum() else "-" for char in value).strip("-").lower()


def create_run_dir(output_root: str, profile_name: str) -> Path:
    run_id = f"{utc_timestamp()}_{slugify(profile_name)}"
    run_dir = Path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_results(results: Dict[str, Any], output_path: str | Path) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        json.dump(results, handle, indent=2, default=str)
    print(f"\nResults saved to {output}")
    return str(output)


def save_yaml(data: Dict[str, Any], output_path: str | Path) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return str(output)


def write_markdown(text: str, output_path: str | Path) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    return str(output)


def write_csv(rows: Iterable[Dict[str, Any]], output_path: str | Path) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        output.write_text("")
        return str(output)
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(output)


def get_model_size_mb(path: str | Path) -> float:
    target = Path(path)
    if target.is_file():
        return round(target.stat().st_size / (1024 * 1024), 2)
    total = 0
    for child in target.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return round(total / (1024 * 1024), 2)


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"
    hours = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    return f"{hours}h {mins}m"
