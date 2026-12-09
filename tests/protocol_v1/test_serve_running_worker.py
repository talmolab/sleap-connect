"""`serve` on a data dir that already has a running worker, and `stop`'s exit codes.

A small Python child process stands in for the running worker: it takes the
data dir's pidfile (with whatever details a real `serve` would record) and
sleeps, so `stop` / `--replace` really signal and reap a process. The prompt
is driven through `CliRunner` input with `_can_ask` patched to say there's a
terminal; the real-TTY run is in the PR description.
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
from click.testing import CliRunner

from sleap_connect.protocol_v1 import cli as v1_cli
from sleap_connect.protocol_v1 import daemon
from sleap_connect.protocol_v1.runner import open_shared_folders

_FAKE_WORKER = """
import json, os, sys, time
from pathlib import Path
from sleap_connect.protocol_v1 import daemon
daemon.acquire_pidfile(Path(sys.argv[1]), json.loads(sys.argv[2]))
print(os.getpid(), flush=True)
time.sleep(600)
"""


@pytest.fixture
def fake_worker():
    procs = []

    def start(data_dir: Path, **details) -> subprocess.Popen:
        """Start a stand-in worker. `.worker_pid` is the pid in its pidfile: on
        Windows a venv's python.exe is a launcher, so that isn't `Popen.pid`.
        """
        data_dir.mkdir(parents=True, exist_ok=True)
        details.setdefault("background", True)
        proc = subprocess.Popen(
            [sys.executable, "-c", _FAKE_WORKER, str(data_dir), json.dumps(details)],
            stdout=subprocess.PIPE,
            text=True,
        )
        procs.append(proc)
        proc.worker_pid = int(proc.stdout.readline())
        return proc

    yield start
    for proc in procs:
        try:
            psutil.Process(proc.worker_pid).kill()
        except (psutil.NoSuchProcess, AttributeError):
            pass
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@pytest.fixture
def tty(monkeypatch):
    """Pretend stdin and stdout are a terminal, so `serve` asks."""
    monkeypatch.setattr(v1_cli, "_can_ask", lambda: True)


@pytest.fixture
def foreground_serve(monkeypatch):
    """Stub the foreground event loop; record that `serve` got that far."""
    calls = []

    async def _fake_serve_async(*args, **kwargs):
        calls.append((args, kwargs))
        return False

    monkeypatch.setattr(v1_cli, "_serve_async", _fake_serve_async)
    return calls


def _serve(data_dir: Path, *args, input=None):
    return CliRunner().invoke(
        v1_cli.serve,
        ["--data-dir", str(data_dir), "--no-metrics", *args],
        input=input,
    )


def _gone(proc: subprocess.Popen, timeout: float = 15.0) -> bool:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return True


def _invite_code() -> str:
    from sleap_connect.protocol_v1.pair_code import PairInvite, encode_pair_invite

    secret = base64.urlsafe_b64encode(b"abcdefghijklmnop").rstrip(b"=").decode()
    return encode_pair_invite(
        PairInvite(secret=secret, expires_at=time.time() + 3600, ws_port=9631)
    )


class TestServeWithoutATerminal:
    def test_refuses_with_exit_3_and_names_both_flags(self, tmp_path, fake_worker):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, str(tmp_path))

        assert result.exit_code == v1_cli.EXIT_ALREADY_RUNNING == 3, result.output
        assert f"pid {worker.worker_pid}" in result.stdout
        assert "--reuse" in result.stderr and "--replace" in result.stderr
        assert worker.poll() is None
        assert daemon.read_running(data_dir).pid == worker.worker_pid

    def test_help_documents_the_exit_status(self):
        result = CliRunner().invoke(v1_cli.serve, ["--help"])
        assert result.exit_code == 0
        assert "status 3" in " ".join(result.output.split())

    def test_reuse_and_replace_together_is_a_usage_error(self, tmp_path):
        result = _serve(tmp_path, "--reuse", "--replace")
        assert result.exit_code == 2
        # rich-click may colour the flags and box the message.
        plain = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.output).split())
        assert "Cannot combine --reuse and --replace" in plain

    def test_reuse_keeps_the_worker_and_prints_a_pairing_code(
        self, tmp_path, fake_worker
    ):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir, session_folders=[str(tmp_path.resolve())])

        result = _serve(data_dir, "--reuse", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert re.search(r"sleap-[a-z2-7]{20}", result.stdout)
        assert "NOT shared" not in result.stdout
        assert worker.poll() is None

    def test_reuse_from_another_folder_says_it_is_not_shared(
        self, tmp_path, fake_worker
    ):
        started_in = tmp_path / "exp_a"
        here = tmp_path / "exp_b"
        started_in.mkdir()
        here.mkdir()
        data_dir = tmp_path / "state"
        fake_worker(data_dir, session_folders=[str(started_in.resolve())])

        result = _serve(data_dir, "--reuse", str(here))

        assert result.exit_code == 0, result.output
        plain = " ".join(result.stdout.split())
        assert f"{here.resolve()} is NOT shared with this worker" in plain
        assert "add-folder" in plain
        # Reuse never adds the folder by itself.
        assert open_shared_folders(data_dir).list() == []

    def test_a_folder_inside_a_shared_one_counts_as_shared(self, tmp_path, fake_worker):
        inner = tmp_path / "project" / "videos"
        inner.mkdir(parents=True)
        data_dir = tmp_path / "state"
        open_shared_folders(data_dir).add((tmp_path / "project").resolve())
        fake_worker(data_dir)

        result = _serve(data_dir, "--reuse", str(inner))

        assert result.exit_code == 0, result.output
        assert "NOT shared" not in result.stdout

    def test_replace_stops_the_worker_and_serves(
        self, tmp_path, fake_worker, foreground_serve
    ):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, "--replace", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert _gone(worker)
        assert f"Stopped worker (pid {worker.worker_pid})" in result.stdout
        assert len(foreground_serve) == 1

    def test_pair_reuses_the_worker_without_asking(
        self, tmp_path, fake_worker, monkeypatch
    ):
        # Deliberately NOT patching _can_ask: `--pair` must not need --reuse.
        completed = []
        monkeypatch.setattr(
            v1_cli,
            "_complete_pair_invite_sync",
            lambda invite, data_dir, **kw: completed.append(data_dir) or True,
        )
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir, session_folders=[str(tmp_path.resolve())])

        result = _serve(data_dir, "--pair", _invite_code(), str(tmp_path))

        assert result.exit_code == 0, result.output
        assert completed == [data_dir]
        assert "[r] Reuse" not in result.output
        assert worker.poll() is None


class TestServeAsks:
    def test_r_reuses_the_worker(self, tmp_path, fake_worker, tty):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir, session_folders=[str(tmp_path.resolve())])

        result = _serve(data_dir, str(tmp_path), input="r\n")

        assert result.exit_code == 0, result.output
        assert "[r] Reuse / [f] Stop & run foreground / [s] Stop & exit" in (
            result.output
        )
        assert re.search(r"sleap-[a-z2-7]{20}", result.stdout)
        # The status is shown once, before the question.
        assert result.stdout.count("sleap-connect worker: running") == 1
        assert worker.poll() is None

    def test_r_from_another_folder_says_it_is_not_shared(
        self, tmp_path, fake_worker, tty
    ):
        started_in = tmp_path / "exp_a"
        here = tmp_path / "exp_b"
        started_in.mkdir()
        here.mkdir()
        data_dir = tmp_path / "state"
        fake_worker(data_dir, session_folders=[str(started_in.resolve())])

        result = _serve(data_dir, str(here), input="r\n")

        assert result.exit_code == 0, result.output
        assert f"{here.resolve()} is NOT shared" in " ".join(result.stdout.split())
        assert open_shared_folders(data_dir).list() == []

    def test_f_stops_the_worker_and_serves_in_the_foreground(
        self, tmp_path, fake_worker, tty, foreground_serve
    ):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, str(tmp_path), input="f\n")

        assert result.exit_code == 0, result.output
        assert _gone(worker)
        assert len(foreground_serve) == 1
        assert f"Stopped worker (pid {worker.worker_pid})" in result.stdout

    def test_s_stops_the_worker_and_exits_0(
        self, tmp_path, fake_worker, tty, foreground_serve
    ):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, str(tmp_path), input="s\n")

        assert result.exit_code == 0, result.output
        assert _gone(worker)
        assert f"Stopped worker (pid {worker.worker_pid})" in result.stdout
        assert foreground_serve == []
        assert daemon.read_running(data_dir) is None

    @pytest.mark.parametrize(
        "answer", ["", "\n", "  \n"], ids=["eof", "enter", "blank"]
    )
    def test_backing_out_changes_nothing_and_exits_3(
        self, tmp_path, fake_worker, tty, foreground_serve, answer
    ):
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, str(tmp_path), input=answer)

        assert result.exit_code == 3, result.output
        assert "Nothing changed." in result.stderr
        assert worker.poll() is None
        assert foreground_serve == []
        assert daemon.read_running(data_dir).pid == worker.worker_pid

    def test_ctrl_c_at_the_question_changes_nothing_and_exits_3(
        self, tmp_path, fake_worker, tty, monkeypatch
    ):
        def _ctrl_c(*args, **kwargs):
            # What click.prompt turns Ctrl-C (KeyboardInterrupt) into.
            raise v1_cli.click.Abort()

        monkeypatch.setattr(v1_cli.click, "prompt", _ctrl_c)
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, str(tmp_path))

        assert result.exit_code == 3, result.output
        assert "Nothing changed." in result.stderr
        assert worker.poll() is None

    def test_an_unknown_answer_asks_again(self, tmp_path, fake_worker, tty):
        data_dir = tmp_path / "state"
        fake_worker(data_dir, session_folders=[str(tmp_path.resolve())])

        result = _serve(data_dir, str(tmp_path), input="x\nR\n")

        assert result.exit_code == 0, result.output
        assert "Type r, f or s" in result.stderr
        assert re.search(r"sleap-[a-z2-7]{20}", result.stdout)

    def test_background_flag_says_background_in_the_question(
        self, tmp_path, fake_worker, tty
    ):
        data_dir = tmp_path / "state"
        fake_worker(data_dir)

        result = _serve(data_dir, "--background", str(tmp_path), input="\n")

        assert result.exit_code == 3
        assert "[f] Stop & run background" in result.output

    def test_running_jobs_are_named_and_not_canceled(
        self, tmp_path, fake_worker, tty, monkeypatch
    ):
        monkeypatch.setattr(
            v1_cli, "_active_running_jobs_sync", lambda data_dir: ["job_abc"]
        )
        stop_calls = []
        real_stop_running = daemon.stop_running

        def _spy(data_dir, *args, **kwargs):
            stop_calls.append(kwargs.get("cancel_jobs"))
            return real_stop_running(data_dir, *args, **kwargs)

        monkeypatch.setattr(daemon, "stop_running", _spy)
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(data_dir, str(tmp_path), input="s\n")

        assert result.exit_code == 0, result.output
        plain = " ".join(result.stdout.split())
        assert "1 running job (job_abc)" in plain
        assert "stop the worker, not the jobs" in plain
        assert stop_calls == [False]
        assert _gone(worker)


class TestStopExitCodes:
    def _stop(self, *args):
        return CliRunner().invoke(v1_cli.stop_cmd, list(args))

    def test_nothing_running_exits_1(self, tmp_path):
        result = self._stop("--data-dir", str(tmp_path))
        assert result.exit_code == 1
        assert "No worker is running" in result.stdout

    def test_a_stale_pidfile_counts_as_nothing_running(self, tmp_path):
        # A pid that's gone: read_running prunes it.
        daemon.pid_path(tmp_path).write_text(
            json.dumps({"pid": 999999, "started_at": 1.0})
        )
        result = self._stop("--data-dir", str(tmp_path))
        assert result.exit_code == 1
        assert not daemon.pid_path(tmp_path).exists()

    def test_another_hosts_worker_exits_1(self, tmp_path):
        daemon.pid_path(tmp_path).write_text(
            json.dumps(
                {
                    "pid": 999999,
                    "started_at": 1.0,
                    "hostname": "other-node",
                    "last_heartbeat": time.time(),
                }
            )
        )
        result = self._stop("--data-dir", str(tmp_path))
        assert result.exit_code == 1
        assert "other-node" in result.output
        assert daemon.pid_path(tmp_path).exists()

    def test_serve_stop_with_nothing_running_exits_1(self, tmp_path):
        result = CliRunner().invoke(
            v1_cli.serve, ["--stop", "--data-dir", str(tmp_path)]
        )
        assert result.exit_code == 1

    def test_stops_a_running_worker_and_exits_0(self, tmp_path, fake_worker):
        worker = fake_worker(tmp_path)
        result = self._stop("--data-dir", str(tmp_path))
        assert result.exit_code == 0, result.output
        assert _gone(worker)


def _register_other_host_worker(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    daemon.pid_path(data_dir).write_text(
        json.dumps(
            {
                "pid": 999999,
                "started_at": started_at,
                "hostname": "other-node",
                "last_heartbeat": started_at,
            }
        )
    )
    daemon._register(
        data_dir,
        daemon.ServeProcess(pid=999999, started_at=started_at, hostname="other-node"),
    )


class TestStopAll:
    def _stop_all(self):
        return CliRunner().invoke(v1_cli.stop_cmd, ["--all"])

    def test_stops_local_workers_and_skips_other_hosts(self, tmp_path, fake_worker):
        # Registry order is by hash, so put the other host's worker on both
        # sides of the local ones.
        _register_other_host_worker(tmp_path / "nfs-a")
        local_1 = fake_worker(tmp_path / "local-1")
        local_2 = fake_worker(tmp_path / "local-2")
        _register_other_host_worker(tmp_path / "nfs-b")

        result = self._stop_all()

        assert result.exit_code == 0, result.output
        assert _gone(local_1) and _gone(local_2)
        assert result.stdout.count("Skipped the worker") == 2
        assert "other-node" in result.stdout
        # The other host's pidfiles are left alone.
        assert daemon.pid_path(tmp_path / "nfs-a").exists()
        assert daemon.pid_path(tmp_path / "nfs-b").exists()

    def test_exits_1_if_a_local_worker_would_not_stop(
        self, tmp_path, fake_worker, monkeypatch
    ):
        stuck = fake_worker(tmp_path / "stuck")
        ok = fake_worker(tmp_path / "ok")
        real_stop_running = daemon.stop_running

        def _stop_running(data_dir, *args, **kwargs):
            if Path(data_dir).name == "stuck":
                raise TimeoutError("the worker did not exit within 10s")
            return real_stop_running(data_dir, *args, **kwargs)

        monkeypatch.setattr(daemon, "stop_running", _stop_running)

        result = self._stop_all()

        assert result.exit_code == 1, result.output
        assert "Couldn't stop the worker for" in result.stderr
        assert _gone(ok)
        assert stuck.poll() is None

    def test_nothing_running_exits_0(self):
        result = self._stop_all()
        assert result.exit_code == 0
        assert "No running workers found." in result.stdout


class TestCtrlCMessage:
    def test_names_jobs_cancel_not_jobs_stop(self, tmp_path, monkeypatch):
        async def _interrupted(*args, **kwargs):
            return True

        monkeypatch.setattr(v1_cli, "_serve_async", _interrupted)
        monkeypatch.setattr(
            v1_cli, "_active_running_jobs_sync", lambda data_dir: ["job_abc"]
        )

        result = _serve(tmp_path, str(tmp_path))

        assert result.exit_code == 0, result.output
        plain = " ".join(result.stdout.split())
        assert "jobs cancel job_abc" in plain
        assert "jobs stop" not in plain


def test_registry_uses_the_isolated_home():
    # Guard: the fake workers above must never land in the real ~/.sleap-connect.
    assert os.environ["SLEAP_CONNECT_HOME"] in str(daemon.registry_dir())
