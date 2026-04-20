# ruff: noqa: E402

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pii_model.remote import RemoteManager, ServerProfile


class FakeExecutor:
    def __init__(self, remote_root: Path, run_id: str) -> None:
        self.remote_root = remote_root
        self.run_id = run_id
        self.remote_commit = "abc1234"
        self.branch = "mukul/remote-test"
        self.remote_log_text = ""
        self.session_checks = 0

    def run(self, args, *, cwd=None, env=None, check=True):
        if args[:2] == ["tar", "-czf"]:
            tarball = Path(args[2])
            tarball.write_bytes(b"fake tarball")
            return self._result(args)
        if len(args) >= 3 and args[0] == "ssh":
            return self.ssh(args[1], args[2], check=check)
        if len(args) >= 3 and args[0] == "scp":
            source = Path(args[1])
            host, remote_path = args[2].split(":", 1)
            if host != "pii-remote":
                raise AssertionError(f"Unexpected scp host: {host}")
            target = Path(remote_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            return self._result(args)
        if args[:2] == ["git", "status"]:
            return self._result(args, stdout="")
        if args[:4] == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return self._result(args, stdout=f"{self.branch}\n")
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return self._result(args, stdout=f"{self.remote_commit}\n")
        if args[:3] == ["git", "config", "--get"]:
            return self._result(args, stdout="git@example.com:repo.git\n")
        if args[:2] == ["git", "push"]:
            return self._result(args)
        raise AssertionError(f"Unexpected local command: {args}")

    def ssh(self, host, command, *, check=True):
        if command == "true":
            return self._result(["ssh", host, command])

        if "disk_usage" in command:
            return self._result(["ssh", host, command], stdout="12.5\n")

        if "nvidia-smi" in command:
            return self._result(["ssh", host, command], stdout="Fake GPU\n")

        if command.startswith("mkdir -p "):
            return self._result(["ssh", host, command])

        if "tar -xzf" in command and "uv sync" in command:
            self.remote_root.mkdir(parents=True, exist_ok=True)
            return self._result(["ssh", host, command])

        if "git clone" in command or "git fetch origin" in command:
            return self._result(["ssh", host, command])

        if command.endswith("git rev-parse HEAD"):
            return self._result(
                ["ssh", host, command], stdout=f"{self.remote_commit}\n"
            )

        if command.startswith("tmux new-session -d -s "):
            self._prepare_remote_run()
            self.session_checks = 0
            return self._result(["ssh", host, command])

        if command.startswith("tmux has-session -t "):
            if self.session_checks == 0:
                self.session_checks += 1
                return self._result(["ssh", host, command])
            return self._result(["ssh", host, command], returncode=1, check=check)

        if "cat " in command:
            return self._result(["ssh", host, command], stdout=self.remote_log_text)

        raise AssertionError(f"Unexpected remote command: {command}")

    def rsync(self, args, *, check=True):
        source = args[-2]
        destination = Path(args[-1].rstrip("/"))
        remote_path = Path(source.split(":", 1)[1].rstrip("/"))
        destination.mkdir(parents=True, exist_ok=True)
        for item in remote_path.iterdir():
            target = destination / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        return self._result(
            ["rsync", *args],
            stdout="Number of files: 1\nTotal transferred file size: 123 bytes\n",
        )

    def _prepare_remote_run(self) -> None:
        run_dir = self.remote_root / "runs" / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(f'{{"run_id":"{self.run_id}"}}')
        self.remote_log_text = (
            "remote training started\n"
            f"RUN_ID={self.run_id}\n"
            f"RUN_DIR={run_dir}\n"
            "__TRAIN_EXIT__=0\n"
        )

    def _result(
        self,
        args,
        *,
        stdout="",
        stderr="",
        returncode=0,
        check=True,
    ):
        result = subprocess.CompletedProcess(
            args=args,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
        )
        if check and returncode != 0:
            raise subprocess.CalledProcessError(
                returncode=returncode, cmd=args, output=stdout, stderr=stderr
            )
        return result


class RemoteIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tempdir.name)
        self.remote_root = self.tmp / "remote"
        self.logs_dir = self.tmp / "logs"
        self.run_id = "20990101_000000_remote-smoke"
        self.local_run_dir = ROOT / "runs" / self.run_id
        self.profile_path = self.tmp / "manual-profile.yaml"
        self.profile_path.write_text("server: manual\n")
        self.env = {
            "REMOTE_SSH_ALIAS": "pii-remote",
            "REMOTE_WORKDIR": str(self.remote_root),
            "REMOTE_CACHE_DIR": str(self.tmp / "cache"),
            "REMOTE_DEFAULT_MACHINE": "A10G",
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.local_run_dir, ignore_errors=True)
        self.tempdir.cleanup()

    def test_server_profile_comes_from_preset(self) -> None:
        with mock.patch.dict(os.environ, self.env, clear=False):
            profile = ServerProfile.from_profile(str(self.profile_path))

        self.assertEqual(profile.provider, "manual")
        self.assertEqual(profile.host, "pii-remote")
        self.assertEqual(profile.workdir, str(self.remote_root))
        self.assertEqual(profile.default_machine, "A10G")

    def test_manual_remote_flow_runs_end_to_end(self) -> None:
        executor = FakeExecutor(self.remote_root, self.run_id)
        with mock.patch.dict(os.environ, self.env, clear=False):
            manager = RemoteManager(
                profile_path=str(self.profile_path),
                executor=executor,
                poll_interval_seconds=0.0,
                log_dir=self.logs_dir,
            )

            status = manager.status()
            start = manager.start()
            sync = manager.sync()
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                train = manager.train()
            stop = manager.stop()

        self.assertEqual(status["provider"], "manual")
        self.assertEqual(status["gpu_model"], "Fake GPU")
        self.assertTrue(start["ssh_ready"])
        self.assertTrue(sync["synced"])
        self.assertEqual(sync["remote_workdir"], str(self.remote_root))
        self.assertEqual(train["run_id"], self.run_id)
        self.assertEqual(train["local_path"], str(self.local_run_dir.resolve()))
        self.assertTrue((self.local_run_dir / "metrics.json").exists())
        self.assertEqual(stop["state"], "manual")
        self.assertIn(f"RUN_ID={self.run_id}", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
