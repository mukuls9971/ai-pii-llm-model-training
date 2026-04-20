"""Remote server orchestration for training runs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import load_server_config

DEFAULT_PROFILE = "configs/presets/modernbert-on-ai4privacy.yaml"
EXIT_CODE_PATTERN = re.compile(r"__TRAIN_EXIT__=(\d+)")
RUN_ID_PATTERN = re.compile(r"^RUN_ID=(.+)$", re.MULTILINE)


def _json(data: dict[str, Any]) -> str:
    return json.dumps(data, separators=(",", ":"))


def _quote(value: str | Path) -> str:
    return shlex.quote(str(value))


@dataclass
class ServerProfile:
    name: str
    provider: str
    host: str
    workdir: str
    cache_dir: str
    default_machine: str
    provider_settings: dict[str, Any]

    @classmethod
    def from_profile(cls, profile_path: str) -> ServerProfile:
        config = load_server_config(profile_path=profile_path)
        provider = str(config["provider"])
        return cls(
            name=str(config["name"]),
            provider=provider,
            host=str(config["host"]),
            workdir=str(config["workdir"]),
            cache_dir=str(config["cache_dir"]),
            default_machine=str(config["default_machine"]),
            provider_settings=dict(config.get(provider, {})),
        )


class CommandExecutor:
    def run(
        self,
        args: list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            args,
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            check=check,
        )

    def ssh(
        self,
        host: str,
        command: str,
        *,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return self.run(["ssh", "-o", "BatchMode=yes", host, command], check=check)

    def rsync(
        self,
        args: list[str],
        *,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return self.run(["rsync", *args], check=check)


class Provider:
    def __init__(self, server: ServerProfile, executor: CommandExecutor) -> None:
        self.server = server
        self.executor = executor

    def status(self) -> dict[str, Any]:
        raise NotImplementedError

    def start(self, machine: str | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def stop(self) -> dict[str, Any]:
        raise NotImplementedError

    def switch(self, machine: str) -> dict[str, Any]:
        raise NotImplementedError


class ManualProvider(Provider):
    def status(self) -> dict[str, Any]:
        state = "running" if _ssh_ready(self.executor, self.server.host) else "stopped"
        return {
            "provider": self.server.provider,
            "state": state,
            "machine": self.server.default_machine,
        }

    def start(self, machine: str | None = None) -> dict[str, Any]:
        if not _ssh_ready(self.executor, self.server.host):
            raise RuntimeError(
                f"Manual server '{self.server.host}' is not reachable over SSH."
            )
        return {
            "provider": self.server.provider,
            "state": "running",
            "machine": machine or self.server.default_machine,
        }

    def stop(self) -> dict[str, Any]:
        return {
            "provider": self.server.provider,
            "state": "manual",
            "machine": self.server.default_machine,
        }

    def switch(self, machine: str) -> dict[str, Any]:
        raise RuntimeError("manual provider does not support machine switching")


class LightningProvider(Provider):
    def _teamspace(self) -> str:
        teamspace = self.server.provider_settings.get("teamspace")
        if not teamspace:
            raise RuntimeError("Missing lightning.teamspace in server config")
        return str(teamspace)

    def _lightning(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.setdefault("COLUMNS", "240")
        return self.executor.run(["uv", "run", "lightning", *args], env=env)

    def _studio(self) -> dict[str, Any]:
        studio_name = self.server.provider_settings.get("studio_name")
        if not studio_name:
            raise RuntimeError("Missing lightning.studio_name in server config")
        result = self._lightning("list", "studios", "--teamspace", self._teamspace())
        lines = [line.rstrip() for line in result.stdout.splitlines() if line.strip()]
        for line in lines:
            if studio_name not in line:
                continue
            columns = [part.strip() for part in line.split("│")[1:-1]]
            if len(columns) < 5:
                continue
            return {
                "name": columns[0],
                "teamspace": columns[1],
                "status": columns[2].lower(),
                "machine": columns[3] or None,
                "cloud_account": columns[4] or None,
            }
        return {}

    def _state(self, studio: dict[str, Any]) -> dict[str, Any]:
        return {
            "provider": "lightning",
            "state": studio.get("status")
            or studio.get("state")
            or studio.get("phase")
            or "unknown",
            "machine": studio.get("machine")
            or studio.get("instance_type")
            or studio.get("spec", {}).get("machine"),
        }

    def status(self) -> dict[str, Any]:
        return self._state(self._studio())

    def start(self, machine: str | None = None) -> dict[str, Any]:
        state = self.status()
        studio_name = str(self.server.provider_settings["studio_name"])
        if state["state"] != "running":
            self._lightning(
                "start",
                "studio",
                studio_name,
                "--teamspace",
                self._teamspace(),
                "--machine",
                machine or self.server.default_machine,
            )
        return self.status()

    def stop(self) -> dict[str, Any]:
        studio_name = str(self.server.provider_settings["studio_name"])
        self._lightning(
            "stop",
            "studio",
            studio_name,
            "--teamspace",
            self._teamspace(),
        )
        return {
            "provider": self.server.provider,
            "state": "stopped",
            "machine": self.server.default_machine,
        }

    def switch(self, machine: str) -> dict[str, Any]:
        studio_name = str(self.server.provider_settings["studio_name"])
        self._lightning(
            "switch",
            "studio",
            studio_name,
            "--teamspace",
            self._teamspace(),
            "--machine",
            machine,
        )
        return self.status()


def _provider_for(server: ServerProfile, executor: CommandExecutor) -> Provider:
    if server.provider == "manual":
        return ManualProvider(server, executor)
    if server.provider == "lightning":
        return LightningProvider(server, executor)
    raise RuntimeError(f"Unknown provider '{server.provider}'")


def _ssh_ready(executor: CommandExecutor, host: str) -> bool:
    result = executor.ssh(host, "true", check=False)
    return result.returncode == 0


class RemoteManager:
    def __init__(
        self,
        profile_path: str = DEFAULT_PROFILE,
        *,
        executor: CommandExecutor | None = None,
        poll_interval_seconds: float = 5.0,
        log_dir: str | Path = "logs",
    ) -> None:
        self.profile_path = profile_path
        self.executor = executor or CommandExecutor()
        self.poll_interval_seconds = poll_interval_seconds
        self.log_dir = Path(log_dir)
        self.server = ServerProfile.from_profile(profile_path)
        self.provider = _provider_for(self.server, self.executor)

    def status(self) -> dict[str, Any]:
        payload = {
            **self.provider.status(),
            "server": self.server.name,
            "host": self.server.host,
            "reachable": _ssh_ready(self.executor, self.server.host),
        }
        if payload["reachable"]:
            payload["disk_used_gb"] = self._disk_used_gb()
            payload["gpu_model"] = self._gpu_model()
        else:
            payload["disk_used_gb"] = None
            payload["gpu_model"] = None
        return payload

    def start(self, machine: str | None = None) -> dict[str, Any]:
        self.provider.start(machine=machine)
        ready_machine = machine or self.server.default_machine
        for _ in range(60):
            if _ssh_ready(self.executor, self.server.host):
                return {
                    "provider": self.server.provider,
                    "host": self.server.host,
                    "machine": ready_machine,
                    "ssh_ready": True,
                }
            time.sleep(self.poll_interval_seconds)
        raise RuntimeError(f"Timed out waiting for SSH on {self.server.host}")

    def stop(self) -> dict[str, Any]:
        return self.provider.stop()

    def switch(self, machine: str) -> dict[str, Any]:
        return self.provider.switch(machine)

    def sync(self) -> dict[str, Any]:
        import tempfile

        local_root = Path(__file__).resolve().parents[2]
        tarball = Path(tempfile.mktemp(suffix=".tar.gz"))
        remote_tar = f"{self.server.workdir}/_sync.tar.gz"
        workdir = _quote(self.server.workdir)

        exclude_patterns = [
            "--exclude=./.git",
            "--exclude=./.venv",
            "--exclude=__pycache__",
            "--exclude=*.pyc",
            "--exclude=./runs",
            "--exclude=./logs",
            "--exclude=*.egg-info",
            "--exclude=./.ruff_cache",
            "--exclude=./_sync.tar.gz",
        ]
        self.executor.run(
            ["tar", "-czf", str(tarball), *exclude_patterns, "-C", str(local_root), "."]
        )

        host = self.server.host
        self.executor.run(["ssh", host, f"mkdir -p {workdir}"])
        self.executor.run(["scp", str(tarball), f"{host}:{remote_tar}"])
        tarball.unlink(missing_ok=True)

        self._remote(
            f"cd {workdir}"
            f" && tar -xzf {_quote(remote_tar)}"
            f" && rm -f {_quote(remote_tar)}"
            " && uv sync"
        )

        return {
            "synced": True,
            "remote_workdir": self.server.workdir,
            "deps_resolved": True,
        }

    def pull(self, run_id: str) -> dict[str, Any]:
        local_path = Path("runs") / run_id
        local_path.mkdir(parents=True, exist_ok=True)
        result = self.executor.rsync(
            [
                "-az",
                "--partial",
                "--stats",
                f"{self.server.host}:{self.server.workdir}/runs/{run_id}/",
                f"{local_path}/",
            ]
        )
        transferred_size = None
        for line in result.stdout.splitlines():
            if line.startswith("Total transferred file size:"):
                transferred_size = line.split(":", 1)[1].strip()
                break
        return {
            "run_id": run_id,
            "local_path": str(local_path.resolve()),
            "transferred_size": transferred_size,
        }

    def ssh_exec(self, command: str) -> str:
        return self._remote(command)

    def bootstrap_ssh(self) -> str:
        lines = []
        if self.server.provider == "lightning":
            studio_name = self.server.provider_settings.get("studio_name")
            if studio_name:
                lines.extend(
                    [
                        "# Provider: lightning",
                        f"# Export LIGHTNING_STUDIO_NAME={studio_name}",
                    ]
                )
        lines.extend(
            [
                f"Host {self.server.host}",
                "  HostName <server-host-from-provider>",
                "  User <user-from-provider>",
                "  IdentityFile ~/.ssh/<key>",
                "  StrictHostKeyChecking accept-new",
                "  ServerAliveInterval 30",
                "  ServerAliveCountMax 3",
                "",
                f"export HF_HOME={self.server.cache_dir}",
                f"export HF_DATASETS_CACHE={self.server.cache_dir}/datasets",
                f"export TRANSFORMERS_CACHE={self.server.cache_dir}/transformers",
            ]
        )
        return "\n".join(lines)

    def train(self, detached: bool = False) -> dict[str, Any]:
        session = f"train-{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
        remote_log = f"{self.server.workdir}/logs/{session}.log"
        self._remote(
            f"mkdir -p {_quote(Path(self.server.workdir) / 'logs')}"
            f" {_quote(Path(self.server.cache_dir) / 'datasets')}"
            f" {_quote(Path(self.server.cache_dir) / 'transformers')}"
        )
        self._remote(
            f"tmux new-session -d -s {_quote(session)} "
            f"{_quote(self._build_train_command(remote_log))}"
        )
        self._write_session_metadata(session, remote_log)

        if detached:
            return {"session": session, "remote_log": remote_log, "detached": True}

        previous_log = ""
        while self._session_exists(session):
            current_log = self._read_remote_log(remote_log)
            self._print_new_log(previous_log, current_log)
            previous_log = current_log
            time.sleep(self.poll_interval_seconds)

        final_log = self._read_remote_log(remote_log)
        self._print_new_log(previous_log, final_log)
        exit_code = self._extract_exit_code(final_log)
        if exit_code != 0:
            raise RuntimeError(f"Remote training failed with exit code {exit_code}")
        run_id = self._extract_run_id(final_log)
        if not run_id:
            raise RuntimeError(
                f"Unable to determine RUN_ID from remote log {remote_log}"
            )
        payload = self.pull(run_id)
        payload["session"] = session
        return payload

    def _remote(self, command: str, *, check: bool = True) -> str:
        return self.executor.ssh(self.server.host, command, check=check).stdout

    def _disk_used_gb(self) -> float | None:
        command = (
            f"TARGET_PATH={_quote(self.server.workdir)} "
            "python3 -c 'import os, shutil; used = shutil.disk_usage("
            'os.environ["TARGET_PATH"]).used; '
            "print(round(used / (1024 ** 3), 2))'"
        )
        output = self._remote(command).strip()
        return float(output) if output else None

    def _gpu_model(self) -> str | None:
        command = (
            "command -v nvidia-smi >/dev/null 2>&1"
            " && nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1"
            " || true"
        )
        output = self._remote(command).strip()
        return output or None

    def _build_train_command(self, remote_log: str) -> str:
        return (
            f"cd {_quote(self.server.workdir)}"
            f" && export HF_HOME={_quote(self.server.cache_dir)}"
            f" HF_DATASETS_CACHE={_quote(Path(self.server.cache_dir) / 'datasets')}"
            " TRANSFORMERS_CACHE="
            f"{_quote(Path(self.server.cache_dir) / 'transformers')}"
            " && export LD_LIBRARY_PATH=$(find .venv/lib -type d "
            "-path '*/site-packages/nvidia/*/lib' | paste -sd :)"
            "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            " && mkdir -p logs"
            f" && (uv run python main.py train --profile {_quote(self.profile_path)}"
            f" 2>&1 | tee {_quote(remote_log)})"
            " ; status=${PIPESTATUS[0]}"
            f" ; echo __TRAIN_EXIT__=$status >> {_quote(remote_log)}"
            " ; exit $status"
        )

    def _write_session_metadata(self, session: str, remote_log: str) -> None:
        metadata_dir = self.log_dir / "remote"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "session": session,
            "server": self.server.name,
            "host": self.server.host,
            "remote_log": remote_log,
        }
        (metadata_dir / f"{session}.json").write_text(_json(payload))

    def _session_exists(self, session: str) -> bool:
        result = self.executor.ssh(
            self.server.host,
            f"tmux has-session -t {_quote(session)}",
            check=False,
        )
        return result.returncode == 0

    def _read_remote_log(self, remote_log: str) -> str:
        command = f"if [ -f {_quote(remote_log)} ]; then cat {_quote(remote_log)}; fi"
        return self._remote(command, check=False)

    def _print_new_log(self, previous: str, current: str) -> None:
        if not current or current == previous:
            return
        if current.startswith(previous):
            delta = current[len(previous) :]
        else:
            delta = current
        if delta:
            print(delta, end="")

    def _extract_exit_code(self, remote_log_text: str) -> int:
        match = EXIT_CODE_PATTERN.search(remote_log_text)
        return int(match.group(1)) if match else 1

    def _extract_run_id(self, remote_log_text: str) -> str | None:
        match = RUN_ID_PATTERN.search(remote_log_text)
        return match.group(1).strip() if match else None


def _manager_from_args(args: argparse.Namespace) -> RemoteManager:
    return RemoteManager(
        profile_path=args.profile,
        poll_interval_seconds=args.poll_interval_seconds,
    )


def _print_json(payload: dict[str, Any]) -> None:
    print(_json(payload))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--poll-interval-seconds", type=float, default=5.0)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status")
    start = subparsers.add_parser("start")
    start.add_argument("--machine")

    subparsers.add_parser("stop")

    switch = subparsers.add_parser("switch")
    switch.add_argument("--machine", required=True)

    subparsers.add_parser("sync")

    train = subparsers.add_parser("train")
    train.add_argument("--detached", action="store_true")

    pull = subparsers.add_parser("pull")
    pull.add_argument("--run-id", required=True)

    ssh_exec = subparsers.add_parser("ssh")
    ssh_exec.add_argument("--cmd", required=True)

    subparsers.add_parser("bootstrap-ssh")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    manager = _manager_from_args(args)

    if args.command == "status":
        _print_json(manager.status())
        return 0
    if args.command == "start":
        _print_json(manager.start(machine=args.machine))
        return 0
    if args.command == "stop":
        _print_json(manager.stop())
        return 0
    if args.command == "switch":
        _print_json(manager.switch(args.machine))
        return 0
    if args.command == "sync":
        _print_json(manager.sync())
        return 0
    if args.command == "train":
        _print_json(manager.train(detached=args.detached))
        return 0
    if args.command == "pull":
        _print_json(manager.pull(args.run_id))
        return 0
    if args.command == "ssh":
        output = manager.ssh_exec(args.cmd)
        if output:
            print(output, end="" if output.endswith("\n") else "\n")
        return 0
    if args.command == "bootstrap-ssh":
        print(manager.bootstrap_ssh())
        return 0
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
