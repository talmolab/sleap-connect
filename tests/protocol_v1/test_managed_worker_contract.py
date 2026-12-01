"""The contract between `serve --managed` and SLEAP Desktop.

- `--parent-pid`: the worker stops (exit 0, pidfile released) once the app
  is gone, even when nobody reads its output any more.
- Sharing: only `--share` folders, each a literal path; never the saved ones.
- Flags `--managed` would ignore are usage errors; errors are one plain line.
- `stop --json`: JSON on stdout, exit 0 when nothing ran, 1 only on failure.
- `status --json`: `managed_api`, `gpu_hold`.
- The GPU hold keeps queued jobs waiting while SLEAP Desktop's own job runs.
"""

import asyncio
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

from sleap_connect.jobs.queue import JobQueue
from sleap_connect.jobs.spec import TrainJobSpec
from sleap_connect.jobs.store import JobStore
from sleap_connect.protocol_v1 import cli as v1_cli
from sleap_connect.protocol_v1 import daemon
from sleap_connect.protocol_v1 import job_methods as job_methods_module
from sleap_connect.protocol_v1 import managed
from sleap_connect.protocol_v1.job_methods import JobMethods
from sleap_connect.protocol_v1.runner import open_shared_folders
from sleap_connect.protocol_v1.server import ProtocolV1Server

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")

_CLI = [
    sys.executable,
    "-c",
    "from sleap_connect.cli import cli; cli(prog_name='sleap-connect')",
]

_FAKE_WORKER = """
import json, os, sys, time
from pathlib import Path
from sleap_connect.protocol_v1 import daemon
daemon.acquire_pidfile(Path(sys.argv[1]), json.loads(sys.argv[2]))
print(os.getpid(), flush=True)
time.sleep(600)
"""

_SLEEPER = [sys.executable, "-c", "import time; time.sleep(600)"]


# A managed worker takes ~30s to start on CI's macOS runners.
READY_TIMEOUT = 150.0


def _finish(proc: subprocess.Popen, timeout: float = 90.0) -> str:
    """Wait for `proc` to exit (killing it if it won't); its output."""
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate(timeout=30)
    return out if isinstance(out, str) else (out or b"").decode(errors="replace")


def _wait_for(predicate, timeout=READY_TIMEOUT):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def _managed_args(data_dir: Path, ready: Path, *extra: str) -> list:
    return [
        *_CLI,
        "serve",
        "--foreground",
        "--managed",
        "--no-auto-share-cwd",
        "--local-only",
        "--port",
        "0",
        "--blob-port",
        "0",
        "--data-dir",
        str(data_dir),
        "--no-metrics",
        "--ready-file",
        str(ready),
        *extra,
    ]


@pytest.fixture
def procs():
    started = []
    yield started
    for p in started:
        if p.poll() is None:
            p.kill()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


@pytest.fixture
def fake_worker():
    """A stand-in worker holding a data dir's pidfile (see
    test_serve_running_worker.py). `.worker_pid` is the pid in the pidfile.
    """
    started = []

    def start(data_dir: Path, **details) -> subprocess.Popen:
        data_dir.mkdir(parents=True, exist_ok=True)
        details.setdefault("background", True)
        proc = subprocess.Popen(
            [sys.executable, "-c", _FAKE_WORKER, str(data_dir), json.dumps(details)],
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(proc)
        proc.worker_pid = int(proc.stdout.readline())
        return proc

    yield start
    for proc in started:
        try:
            psutil.Process(proc.worker_pid).kill()
        except (psutil.NoSuchProcess, AttributeError):
            pass
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def _register_other_host_worker(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    daemon.pid_path(data_dir).write_text(
        json.dumps(
            {
                "pid": 999999,
                "started_at": now,
                "hostname": "other-node",
                "last_heartbeat": now,
            }
        )
    )
    daemon._register(
        data_dir,
        daemon.ServeProcess(pid=999999, started_at=now, hostname="other-node"),
    )


@pytest.fixture
def foreground_serve(monkeypatch):
    calls = []

    async def _fake_serve_async(*args, **kwargs):
        calls.append((args, kwargs))
        return False

    monkeypatch.setattr(v1_cli, "_serve_async", _fake_serve_async)
    return calls


def _serve(data_dir: Path, *args, input=None, env=None):
    return CliRunner().invoke(
        v1_cli.serve,
        ["--data-dir", str(data_dir), "--no-metrics", *args],
        input=input,
        env=env,
    )


# --- --parent-pid ----------------------------------------------------------


class TestPidAlive:
    def test_this_process_is_alive(self):
        assert managed.pid_alive(os.getpid()) is True

    def test_an_exited_process_is_gone(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait(timeout=30)
        assert managed.pid_alive(proc.pid) is False

    @pytest.mark.parametrize("pid", [None, 0, -1, True, "123"])
    def test_nonsense_is_not_alive(self, pid):
        assert managed.pid_alive(pid) is False

    @posix_only
    def test_a_process_we_cannot_signal_counts_as_alive(self):
        # pid 1 belongs to root: kill(1, 0) is EPERM for us, i.e. alive.
        if os.geteuid() == 0:
            pytest.skip("root may signal pid 1")
        assert managed.pid_alive(1) is True


class TestParentPid:
    def test_needs_managed(self, tmp_path):
        result = _serve(tmp_path, "--parent-pid", str(os.getpid()))
        assert result.exit_code == 2
        # Not --managed, so rich-click's (possibly coloured) box: strip it.
        plain = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.output).split())
        assert "--parent-pid needs --managed" in plain

    def test_passed_through_to_the_worker(self, tmp_path, foreground_serve, procs):
        parent = subprocess.Popen(_SLEEPER)
        procs.append(parent)
        result = _serve(
            tmp_path,
            "--foreground",
            "--managed",
            "--no-auto-share-cwd",
            "--ready-file",
            str(tmp_path / "ready.json"),
            "--parent-pid",
            str(parent.pid),
        )
        assert result.exit_code == 0, result.output
        kwargs = foreground_serve[0][1]
        assert kwargs["parent_pid"] == parent.pid
        # Its create time, so a reused pid later counts as the parent gone.
        assert kwargs["parent_create_time"] == pytest.approx(
            psutil.Process(parent.pid).create_time()
        )

    @pytest.mark.timeout(400)
    def test_worker_stops_when_the_parent_dies(self, tmp_path, procs):
        parent = subprocess.Popen(_SLEEPER)
        procs.append(parent)
        data_dir, ready = tmp_path / "state", tmp_path / "ready.json"
        worker = subprocess.Popen(
            _managed_args(data_dir, ready, "--parent-pid", str(parent.pid)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(worker)
        assert _wait_for(ready.exists), "managed worker never got ready"
        st = subprocess.run(
            [*_CLI, "status", "--data-dir", str(data_dir), "--json"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert json.loads(st.stdout)["workers"][0]["parent_pid"] == parent.pid

        parent.kill()
        parent.wait(timeout=10)
        started = time.monotonic()
        output, _ = worker.communicate(timeout=90)
        elapsed = time.monotonic() - started

        assert worker.returncode == 0, output
        # Detection is ~1s; the rest is shutdown, slow on CI's macOS runners.
        assert elapsed < 15, f"took {elapsed:.1f}s to notice the parent was gone"
        assert f"Parent process {parent.pid} is gone" in output
        assert "Traceback" not in output
        assert daemon.read_running(data_dir) is None
        assert not daemon.pid_path(data_dir).exists()

    @pytest.mark.timeout(400)
    def test_survives_a_closed_output_pipe(self, tmp_path, procs):
        # The app died: nobody reads stdout/stderr. Writing must not crash the
        # shutdown, and the final flush must not turn exit 0 into 120.
        parent = subprocess.Popen(_SLEEPER)
        procs.append(parent)
        data_dir, ready = tmp_path / "state", tmp_path / "ready.json"
        worker = subprocess.Popen(
            _managed_args(data_dir, ready, "--parent-pid", str(parent.pid)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        procs.append(worker)
        assert _wait_for(ready.exists), "managed worker never got ready"
        worker_pid = json.loads(ready.read_text())["pid"]

        worker.stdout.close()
        parent.kill()
        parent.wait(timeout=10)

        assert worker.wait(timeout=90) == 0
        assert not daemon.pid_path(data_dir).exists()
        assert managed.pid_alive(worker_pid) is False

    def test_without_parent_pid_nothing_watches(self, tmp_path, foreground_serve):
        result = _serve(
            tmp_path,
            "--foreground",
            "--managed",
            "--no-auto-share-cwd",
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 0, result.output
        assert foreground_serve[0][1]["parent_pid"] is None


# --- sharing -----------------------------------------------------------------


class TestManagedSharing:
    @pytest.mark.timeout(400)
    def test_saved_folders_never_leak_into_a_managed_worker(self, tmp_path, procs):
        data_dir, ready = tmp_path / "state", tmp_path / "ready.json"
        saved = tmp_path / "saved"
        saved.mkdir()
        open_shared_folders(data_dir).add(saved.resolve())

        worker = subprocess.Popen(
            _managed_args(data_dir, ready, "--parent-pid", str(os.getpid())),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(worker)
        try:
            assert _wait_for(ready.exists), "managed worker never got ready"
            assert json.loads(ready.read_text())["shared_folders"] == []
            st = subprocess.run(
                [*_CLI, "status", "--data-dir", str(data_dir), "--json"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert st.returncode == 0, st.stdout + st.stderr
            assert json.loads(st.stdout)["workers"][0]["shared_folders"] == []
        finally:
            subprocess.run(
                [*_CLI, "stop", "--data-dir", str(data_dir), "--json"],
                capture_output=True,
                timeout=60,
            )
            _finish(worker)
        # Still saved for the CLI's own workers.
        assert [f.path for f in open_shared_folders(data_dir).list()] == [
            str(saved.resolve())
        ]

    @posix_only  # ":" can't be in a Windows folder name.
    @pytest.mark.timeout(400)
    def test_share_values_are_literal_paths(self, tmp_path, procs):
        data_dir, ready = tmp_path / "state", tmp_path / "ready.json"
        colon = tmp_path / "proj:v2"
        colon.mkdir()

        worker = subprocess.Popen(
            _managed_args(
                data_dir, ready, "--share", str(colon), "--parent-pid", str(os.getpid())
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(worker)
        try:
            assert _wait_for(ready.exists), "managed worker never got ready"
            assert json.loads(ready.read_text())["shared_folders"] == [
                str(colon.resolve())
            ]
        finally:
            subprocess.run(
                [*_CLI, "stop", "--data-dir", str(data_dir), "--json"],
                capture_output=True,
                timeout=60,
            )
            _finish(worker)

    def test_share_with_a_colon_is_not_split(self, tmp_path, foreground_serve):
        folder = tmp_path / "data"
        folder.mkdir()
        # Not a folder as a literal path (no ":label" parsing under --managed).
        result = _serve(
            tmp_path / "state",
            "--foreground",
            "--managed",
            "--no-auto-share-cwd",
            "--share",
            f"{folder}:Label",
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 2
        assert foreground_serve == []


# --- rejected flags and plain errors ------------------------------------------


_MANAGED = ["--foreground", "--managed", "--no-auto-share-cwd"]


class TestManagedRejectsIgnoredFlags:
    @pytest.mark.parametrize(
        "flags, named",
        [
            (["--pair", "sleap2whatever"], "--pair"),
            (["--pair-stdin"], "--pair-stdin"),
            (["--idle-timeout", "4h"], "--idle-timeout"),
            (["--until-jobs-done"], "--until-jobs-done"),
            (["--max-lifetime", "1h"], "--max-lifetime"),
            (["--persistent"], "--persistent"),
            (["--allow-remote-stop"], "--allow-remote-stop"),
            (["--no-allow-remote-stop"], "--allow-remote-stop"),
            (["--reuse"], "--reuse"),
            (["--save-folders"], "--save-folders"),
            (["--background"], "--background"),
        ],
    )
    def test_usage_error_as_one_plain_line(
        self, tmp_path, foreground_serve, flags, named
    ):
        result = _serve(tmp_path, *_MANAGED, *flags, input="sleap2x\n")
        assert result.exit_code == 2, result.output
        assert named in result.stderr
        assert result.stderr.startswith("Error: Cannot combine --managed")
        assert len(result.stderr.strip().splitlines()) == 1
        assert "╭" not in result.stderr and "Usage:" not in result.stderr
        assert foreground_serve == []

    def test_a_stray_pair_env_var_is_ignored(self, tmp_path, foreground_serve):
        result = _serve(
            tmp_path,
            *_MANAGED,
            "--ready-file",
            str(tmp_path / "ready.json"),
            env={"SLEAP_CONNECT_PAIR": "sleap2stale"},
        )
        assert result.exit_code == 0, result.output
        assert foreground_serve[0][1]["invite"] is None

    def test_occupied_data_dir_is_one_plain_line(
        self, tmp_path, fake_worker, foreground_serve, monkeypatch
    ):
        monkeypatch.setattr(v1_cli, "_can_ask", lambda: True)
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(
            data_dir,
            *_MANAGED,
            "--ready-file",
            str(tmp_path / "ready.json"),
            input="s\n",
        )

        assert result.exit_code == 1, result.output
        assert result.stderr.strip() == (
            f"Error: A worker is already running on {data_dir} (pid "
            f"{worker.worker_pid}). Stop it, or start with --replace."
        )
        assert "[r] Reuse" not in result.output
        assert worker.poll() is None
        assert foreground_serve == []
        assert not (tmp_path / "ready.json").exists()

    def test_managed_replace_stops_quietly_and_serves(
        self, tmp_path, fake_worker, foreground_serve, monkeypatch
    ):
        monkeypatch.setattr(v1_cli, "_can_ask", lambda: True)
        data_dir = tmp_path / "state"
        worker = fake_worker(data_dir)

        result = _serve(
            data_dir,
            *_MANAGED,
            "--replace",
            "--ready-file",
            str(tmp_path / "ready.json"),
        )

        assert result.exit_code == 0, result.output
        assert "[r] Reuse" not in result.output
        worker.wait(timeout=15)
        assert len(foreground_serve) == 1

    def test_the_daemon_child_never_asks(
        self, tmp_path, fake_worker, foreground_serve, monkeypatch
    ):
        monkeypatch.setattr(v1_cli, "_can_ask", lambda: True)
        data_dir = tmp_path / "state"
        fake_worker(data_dir)

        result = _serve(
            data_dir, "--ready-file", str(tmp_path / "ready.json"), input="s\n"
        )

        assert result.exit_code == 1, result.output
        assert "[r] Reuse" not in result.output
        assert foreground_serve == []


# --- stop --json -----------------------------------------------------------


def _stop(*args):
    return CliRunner().invoke(v1_cli.stop_cmd, list(args))


class TestStopJson:
    def test_nothing_running_exits_0(self, tmp_path):
        result = _stop("--data-dir", str(tmp_path), "--json")
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == {"stopped": []}
        assert result.stderr == ""

    def test_stale_pidfile_exits_0(self, tmp_path):
        daemon.pid_path(tmp_path).write_text(
            json.dumps({"pid": 999999, "started_at": 1.0})
        )
        result = _stop("--data-dir", str(tmp_path), "--json")
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == {"stopped": []}

    def test_stops_a_worker(self, tmp_path, fake_worker):
        worker = fake_worker(tmp_path)
        result = _stop("--data-dir", str(tmp_path), "--json")
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert [s["pid"] for s in payload["stopped"]] == [worker.worker_pid]
        worker.wait(timeout=15)

    def test_another_hosts_worker_is_a_failure_in_json(self, tmp_path):
        _register_other_host_worker(tmp_path)
        result = _stop("--data-dir", str(tmp_path), "--json")
        assert result.exit_code == 1
        payload = json.loads(result.stdout)
        assert payload["stopped"] == []
        assert "other-node" in payload["failed"][0]["error"]
        assert daemon.pid_path(tmp_path).exists()

    def test_all_reports_stopped_skipped_and_failed(
        self, tmp_path, fake_worker, monkeypatch
    ):
        _register_other_host_worker(tmp_path / "nfs")
        ok = fake_worker(tmp_path / "ok")
        stuck = fake_worker(tmp_path / "stuck")
        real_stop_running = daemon.stop_running

        def _stop_running(data_dir, *args, **kwargs):
            if Path(data_dir).name == "stuck":
                raise TimeoutError("the worker did not exit within 10s")
            return real_stop_running(data_dir, *args, **kwargs)

        monkeypatch.setattr(daemon, "stop_running", _stop_running)

        result = _stop("--all", "--json")

        assert result.exit_code == 1, result.output
        payload = json.loads(result.stdout)
        assert [s["pid"] for s in payload["stopped"]] == [ok.worker_pid]
        assert [s["hostname"] for s in payload["skipped"]] == ["other-node"]
        assert payload["failed"] == [
            {
                "data_dir": str((tmp_path / "stuck").resolve()),
                "error": "the worker did not exit within 10s",
                "pid": stuck.worker_pid,
            }
        ]
        ok.wait(timeout=15)
        assert stuck.poll() is None

    def test_all_skipping_only_other_hosts_exits_0(self, tmp_path):
        _register_other_host_worker(tmp_path / "nfs")
        result = _stop("--all", "--json")
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["stopped"] == []
        assert len(payload["skipped"]) == 1

    def test_all_with_nothing_running(self):
        result = _stop("--all", "--json")
        assert result.exit_code == 0
        assert json.loads(result.stdout) == {"stopped": []}


# --- status --json -----------------------------------------------------------


class TestStatusJson:
    def _status(self, *args):
        return CliRunner().invoke(v1_cli.status, list(args))

    def test_managed_api_is_present(self, tmp_path):
        result = self._status("--data-dir", str(tmp_path), "--json")
        assert result.exit_code == 0
        assert json.loads(result.stdout)["managed_api"] == 1

    def test_gpu_hold_follows_the_lock_file(self, tmp_path):
        lock = managed.gpu_lock_path(tmp_path)
        daemon.acquire_pidfile(
            tmp_path, {"mode": "managed", "gpu_lock_path": str(lock)}
        )
        try:

            def hold():
                out = self._status("--data-dir", str(tmp_path), "--json").stdout
                return json.loads(out)["workers"][0]["gpu_hold"]

            assert hold() is False
            lock.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
            assert hold() is True
            lock.write_text("not json")
            assert hold() is False
        finally:
            daemon.release_pidfile(tmp_path)

    def test_parent_pid_is_reported_for_a_managed_worker_only(self, tmp_path):
        def parent_pid(details):
            daemon.acquire_pidfile(tmp_path, details)
            try:
                out = self._status("--data-dir", str(tmp_path), "--json").stdout
            finally:
                daemon.release_pidfile(tmp_path)
            return json.loads(out)["workers"][0]["parent_pid"]

        assert parent_pid({"mode": "managed", "parent_pid": 4242}) == 4242
        assert parent_pid({"mode": "managed", "parent_pid": None}) is None
        assert parent_pid({"mode": "managed"}) is None
        assert parent_pid({"background": True, "parent_pid": 4242}) is None

    def test_a_non_managed_worker_never_reports_a_hold(self, tmp_path):
        lock = managed.gpu_lock_path(tmp_path)
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
        daemon.acquire_pidfile(tmp_path, {"background": False})
        try:
            out = self._status("--data-dir", str(tmp_path), "--json").stdout
            assert json.loads(out)["workers"][0]["gpu_hold"] is False
        finally:
            daemon.release_pidfile(tmp_path)


# --- GPU hold ------------------------------------------------------------------


class TestGpuHoldFile:
    def test_missing_unreadable_malformed_or_dead_means_no_hold(self, tmp_path):
        lock = tmp_path / "gpu_hold.json"
        assert managed.gpu_hold_active(lock) is False
        for bad in ("", "{", "[]", '{"pid": "1"}', '{"kind": "training"}'):
            lock.write_text(bad)
            assert managed.gpu_hold_active(lock) is False, bad
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait(timeout=30)
        lock.write_text(json.dumps({"pid": dead.pid, "kind": "inference"}))
        assert managed.gpu_hold_active(lock) is False

    def test_a_live_pid_holds(self, tmp_path):
        lock = tmp_path / "gpu_hold.json"
        lock.write_text(
            json.dumps(
                {"pid": os.getpid(), "kind": "training", "started_at": time.time()}
            )
        )
        assert managed.gpu_hold_active(lock) is True

    def test_lives_under_the_data_dir(self, tmp_path):
        assert managed.gpu_lock_path(tmp_path) == (tmp_path / "gpu_hold.json").resolve()


class _FakeCommandBuilder:
    def __init__(self, cmd):
        self._cmd = cmd

    def build_command(self, spec, zmq_ports=None):
        return self._cmd


@pytest.fixture
def no_preflight(monkeypatch):
    monkeypatch.setattr(job_methods_module, "_missing_inputs", lambda spec: [])
    monkeypatch.setattr(managed, "GPU_HOLD_POLL_SECS", 0.05)


async def _state(store, job_id):
    return (await store.get_job(job_id)).state


async def _wait_state(store, job_id, states, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = await _state(store, job_id)
        if state in states:
            return state
        await asyncio.sleep(0.05)
    raise AssertionError(f"{job_id} stuck in {await _state(store, job_id)!r}")


def _methods(store, tmp_path, gpu_hold):
    return JobMethods(
        ProtocolV1Server(node_id="test-node"),
        store,
        JobQueue(max_concurrent=1),
        log_dir=tmp_path / "logs",
        command_builder=_FakeCommandBuilder([sys.executable, "-c", "pass"]),
        gpu_hold=gpu_hold,
    )


@pytest.fixture
async def store(tmp_path):
    async with JobStore(tmp_path / "jobs.sqlite") as store:
        yield store


class TestGpuHoldQueue:
    def _spec(self):
        return TrainJobSpec(config_path="/data/centroid.yaml").to_dict()

    async def test_holds_until_the_file_is_removed(self, store, tmp_path, no_preflight):
        lock = tmp_path / "gpu_hold.json"
        lock.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
        methods = _methods(store, tmp_path, lambda: managed.gpu_hold_active(lock))

        job_id = (await methods.submit({"spec": self._spec()}, conn=None))["job_id"]
        await asyncio.sleep(0.5)
        assert await _state(store, job_id) == "queued"
        status = await methods.status({"job_id": job_id}, conn=None)
        assert status["queue_detail"] == managed.GPU_HOLD_DETAIL
        listed = (await methods.list_jobs({}, conn=None))["jobs"][0]
        assert listed["queue_detail"] == managed.GPU_HOLD_DETAIL

        lock.unlink()
        assert await _wait_state(store, job_id, ("completed", "failed")) == "completed"
        status = await methods.status({"job_id": job_id}, conn=None)
        assert status["queue_detail"] is None

    async def test_releases_when_the_holder_dies(self, store, tmp_path, no_preflight):
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            lock = tmp_path / "gpu_hold.json"
            lock.write_text(json.dumps({"pid": holder.pid, "kind": "inference"}))
            methods = _methods(store, tmp_path, lambda: managed.gpu_hold_active(lock))
            job_id = (await methods.submit({"spec": self._spec()}, conn=None))["job_id"]
            await asyncio.sleep(0.5)
            assert await _state(store, job_id) == "queued"
        finally:
            holder.kill()
            holder.wait(timeout=10)
        assert await _wait_state(store, job_id, ("completed", "failed")) == "completed"

    async def test_a_held_job_can_be_canceled(self, store, tmp_path, no_preflight):
        lock = tmp_path / "gpu_hold.json"
        lock.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
        methods = _methods(store, tmp_path, lambda: managed.gpu_hold_active(lock))
        job_id = (await methods.submit({"spec": self._spec()}, conn=None))["job_id"]
        await asyncio.sleep(0.3)

        await methods.cancel({"job_id": job_id}, conn=None)

        assert await _wait_state(store, job_id, ("canceled",), timeout=5) == "canceled"

    async def test_without_a_hook_the_file_is_ignored(
        self, store, tmp_path, no_preflight
    ):
        # A non-managed worker gets no gpu_hold hook at all.
        lock = tmp_path / "gpu_hold.json"
        lock.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
        methods = _methods(store, tmp_path, None)
        job_id = (await methods.submit({"spec": self._spec()}, conn=None))["job_id"]
        assert await _wait_state(store, job_id, ("completed", "failed")) == "completed"


class TestGpuHoldWiring:
    """Only `--managed` passes a hold hook to the worker."""

    @pytest.mark.parametrize("is_managed", [True, False])
    async def test_hook_only_for_managed(self, tmp_path, monkeypatch, is_managed):
        captured = {}

        async def _fake_start(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop here")

        monkeypatch.setattr(v1_cli, "start_worker_server", _fake_start)
        with pytest.raises(RuntimeError, match="stop here"):
            await v1_cli._serve_async(
                "127.0.0.1",
                0,
                None,
                tmp_path,
                managed=is_managed,
                ready_file=tmp_path / "ready.json",
            )
        assert (captured["gpu_hold"] is not None) is is_managed


# --- case-variant spellings ------------------------------------------------------


def _case_insensitive(tmp_path: Path) -> bool:
    probe = tmp_path / "CaseProbe"
    probe.mkdir(exist_ok=True)
    return (tmp_path / "caseprobe").exists()


class TestCaseVariantSpellings:
    """Path comparisons go through `path_containment` (file identity), so a
    differently-cased spelling of the same folder is the same folder.
    """

    @pytest.fixture(autouse=True)
    def _needs_case_insensitive_fs(self, tmp_path):
        if not _case_insensitive(tmp_path):
            pytest.skip("filesystem is case-sensitive")

    def test_status_dedupes_a_case_variant_shared_folder(self, tmp_path):
        folder = tmp_path / "Project"
        folder.mkdir()
        variant = tmp_path / "PROJECT"
        details = {"mode": "managed", "session_folders": [str(folder), str(variant)]}
        assert v1_cli._active_shared_folders(tmp_path, details) == [str(folder)]

    def test_a_case_variant_share_is_shared_once(self, tmp_path, foreground_serve):
        folder = tmp_path / "Project"
        folder.mkdir()
        result = _serve(
            tmp_path / "state",
            *_MANAGED,
            "--share",
            str(folder),
            "--share",
            str(tmp_path / "PROJECT"),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 0, result.output
        shared = foreground_serve[0][1]["session_folders"]
        assert len(shared) == 1

    def test_a_case_variant_trust_store_dir_is_the_data_dir(
        self, tmp_path, foreground_serve, monkeypatch
    ):
        recorded = {}
        real_acquire = daemon.acquire_pidfile

        def _acquire(data_dir, details=None, **kwargs):
            recorded.update(details or {})
            return real_acquire(data_dir, details, **kwargs)

        monkeypatch.setattr(daemon, "acquire_pidfile", _acquire)
        data_dir = tmp_path / "State"
        data_dir.mkdir()
        result = _serve(
            data_dir,
            *_MANAGED,
            "--trust-store-dir",
            str(tmp_path / "STATE"),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 0, result.output
        assert recorded["mode"] == "managed"
        assert "trust_store_dir" not in recorded

    def test_the_banner_skips_its_own_data_dir_in_any_case(self, tmp_path, capsys):
        data_dir = tmp_path / "State"
        daemon.acquire_pidfile(data_dir, {"background": True})
        try:
            v1_cli._print_running_banner(exclude_data_dir=tmp_path / "STATE")
        finally:
            daemon.release_pidfile(data_dir)
        assert "Active worker" not in capsys.readouterr().err


# --- review round 2 -------------------------------------------------------------


class TestManagedSharesOnlyShareFolders:
    @pytest.mark.parametrize(
        "flags, named",
        [
            (["{folder}"], "FOLDERS"),
            (["--mount", "{folder}"], "--mount"),
            (["--serve-folder", "{folder}"], "--serve-folder"),
            (["--ephemeral"], "--ephemeral"),
            (["--stop"], "--stop"),
        ],
    )
    def test_other_ways_to_share_or_stop_are_usage_errors(
        self, tmp_path, foreground_serve, flags, named
    ):
        folder = tmp_path / "data"
        folder.mkdir()
        args = [f.format(folder=folder) for f in flags]
        result = _serve(tmp_path / "state", *_MANAGED, *args)
        assert result.exit_code == 2, result.output
        assert result.stderr.startswith("Error: Cannot combine --managed with")
        assert named in result.stderr
        assert foreground_serve == []

    def test_managed_never_shares_the_current_folder(
        self, tmp_path, foreground_serve, monkeypatch
    ):
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        # No --no-auto-share-cwd: --managed implies it.
        result = _serve(
            tmp_path / "state",
            "--foreground",
            "--managed",
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 0, result.output
        kwargs = foreground_serve[0][1]
        assert kwargs["session_folders"] == []
        assert foreground_serve[0][0][4] is None  # serve_folder

    def test_share_inside_the_data_dir_is_refused(self, tmp_path, foreground_serve):
        data_dir = tmp_path / "state"
        inside = data_dir / "job-runs"
        inside.mkdir(parents=True)
        result = _serve(
            data_dir,
            *_MANAGED,
            "--share",
            str(inside),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 2, result.output
        assert "is inside a folder that is never shared" in result.stderr
        assert foreground_serve == []
        assert not (tmp_path / "ready.json").exists()

    def test_share_inside_a_credentials_folder_is_refused(
        self, tmp_path, foreground_serve, monkeypatch
    ):
        ssh = tmp_path / "home" / ".ssh"
        (ssh / "keys").mkdir(parents=True)
        monkeypatch.setattr(v1_cli, "sensitive_excluded_paths", lambda: [ssh])
        result = _serve(
            tmp_path / "state",
            *_MANAGED,
            "--share",
            str(ssh / "keys"),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 2, result.output
        assert "never shared" in result.stderr

    def test_share_of_a_case_variant_credentials_folder_is_refused(
        self, tmp_path, foreground_serve, monkeypatch
    ):
        if not _case_insensitive(tmp_path):
            pytest.skip("filesystem is case-sensitive")
        ssh = tmp_path / "home" / ".ssh"
        ssh.mkdir(parents=True)
        monkeypatch.setattr(v1_cli, "sensitive_excluded_paths", lambda: [ssh])
        result = _serve(
            tmp_path / "state",
            *_MANAGED,
            "--share",
            str(tmp_path / "home" / ".SSH"),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 2, result.output
        assert "never shared" in result.stderr


class TestParseErrorsArePlain:
    """A newer app may pass a flag an older worker lacks: argument-parsing
    errors must be one plain line too (exit 2), with stdout empty or JSON.
    """

    @pytest.mark.parametrize(
        "cmd, args, as_json",
        [
            ("serve", ["--managed", "--bogus"], False),
            ("serve", ["--managed", "--parent-pid", "abc"], False),
            ("status", ["--json", "--bogus"], True),
            ("pair", ["--json", "--ttl", "abc"], True),
            ("stop", ["--json", "--bogus"], True),
        ],
    )
    def test_one_plain_line(self, tmp_path, cmd, args, as_json):
        command = {
            "serve": v1_cli.serve,
            "status": v1_cli.status,
            "pair": v1_cli.pair,
            "stop": v1_cli.stop_cmd,
        }[cmd]
        result = CliRunner().invoke(command, [*args, "--data-dir", str(tmp_path)])
        assert result.exit_code == 2, result.output
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith("Error: "), result.stderr
        assert "╭" not in result.stderr and "Usage:" not in result.stderr
        if as_json:
            assert json.loads(result.stdout) == {"error": lines[0][len("Error: ") :]}
        else:
            assert result.stdout == ""

    def test_through_the_top_level_command(self, tmp_path, monkeypatch):
        from sleap_connect import cli as top
        from sleap_connect import home

        monkeypatch.setattr(home, "migrate_legacy_home", lambda: None)
        result = CliRunner().invoke(
            top.cli, ["serve", "--managed", "--bogus", "--data-dir", str(tmp_path)]
        )
        assert result.exit_code == 2, result.output
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith("Error: No such option")
        assert "--bogus" in lines[0]
        assert result.stdout == ""

    def test_without_machine_flags_the_box_stays(self, tmp_path):
        result = CliRunner().invoke(v1_cli.status, ["--bogus"])
        assert result.exit_code == 2
        assert "Error: No such option" not in result.stderr.splitlines()[:1]


class TestParentPidChecks:
    @pytest.mark.parametrize("pid", [0, 1])
    def test_reserved_pids_are_refused(self, tmp_path, foreground_serve, pid):
        result = _serve(
            tmp_path, *_MANAGED, "--parent-pid", str(pid), "--ready-file", "r.json"
        )
        assert result.exit_code == 2, result.output
        assert "can't be the app's process" in result.stderr
        assert foreground_serve == []

    def test_own_pid_is_refused(self, tmp_path, foreground_serve):
        result = _serve(
            tmp_path,
            *_MANAGED,
            "--parent-pid",
            str(os.getpid()),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 2, result.output
        assert "can't be the app's process" in result.stderr

    def test_a_pid_that_does_not_exist_is_refused_before_binding(
        self, tmp_path, foreground_serve
    ):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait(timeout=30)
        result = _serve(
            tmp_path / "state",
            *_MANAGED,
            "--parent-pid",
            str(gone.pid),
            "--ready-file",
            str(tmp_path / "ready.json"),
        )
        assert result.exit_code == 2, result.output
        assert f"--parent-pid {gone.pid} is not a running process" in result.stderr
        assert foreground_serve == []
        assert not (tmp_path / "ready.json").exists()
        assert daemon.read_running(tmp_path / "state") is None

    def test_a_reused_pid_counts_as_gone(self):
        me = psutil.Process(os.getpid()).create_time()
        assert managed.same_process_alive(os.getpid(), me) is True
        assert managed.same_process_alive(os.getpid(), me - 3600) is False
        assert managed.same_process_alive(os.getpid(), None) is True

    @pytest.mark.timeout(400)
    def test_worker_stops_when_the_parent_exits_normally(self, tmp_path, procs):
        go = tmp_path / "go"
        parent = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import os, sys, time\n"
                "while not os.path.exists(sys.argv[1]): time.sleep(0.05)",
                str(go),
            ]
        )
        procs.append(parent)
        data_dir, ready = tmp_path / "state", tmp_path / "ready.json"
        worker = subprocess.Popen(
            _managed_args(data_dir, ready, "--parent-pid", str(parent.pid)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(worker)
        assert _wait_for(ready.exists), "managed worker never got ready"
        go.touch()
        assert parent.wait(timeout=30) == 0
        output, _ = worker.communicate(timeout=90)
        assert worker.returncode == 0, output
        assert f"Parent process {parent.pid} is gone" in output
        assert not daemon.pid_path(data_dir).exists()


class TestGpuLockIsOnlyARegularFile:
    @posix_only
    @pytest.mark.timeout(30)
    def test_a_fifo_is_no_hold_and_never_blocks(self, tmp_path):
        lock = tmp_path / "gpu_hold.json"
        os.mkfifo(lock)
        assert managed.gpu_hold_active(lock) is False

    @posix_only
    @pytest.mark.timeout(30)
    def test_status_json_does_not_hang_on_a_fifo(self, tmp_path):
        lock = managed.gpu_lock_path(tmp_path)
        os.mkfifo(lock)
        daemon.acquire_pidfile(
            tmp_path, {"mode": "managed", "gpu_lock_path": str(lock)}
        )
        try:
            out = CliRunner().invoke(
                v1_cli.status, ["--data-dir", str(tmp_path), "--json"]
            )
        finally:
            daemon.release_pidfile(tmp_path)
        assert json.loads(out.stdout)["workers"][0]["gpu_hold"] is False

    @posix_only
    def test_a_symlink_is_no_hold(self, tmp_path):
        real = tmp_path / "real.json"
        real.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
        lock = tmp_path / "gpu_hold.json"
        lock.symlink_to(real)
        assert managed.gpu_hold_active(real) is True
        assert managed.gpu_hold_active(lock) is False
        # The path the worker watches isn't resolved through the link either.
        assert managed.gpu_lock_path(tmp_path) == tmp_path.resolve() / "gpu_hold.json"

    def test_an_oversized_file_is_no_hold(self, tmp_path):
        lock = tmp_path / "gpu_hold.json"
        lock.write_text(
            json.dumps({"pid": os.getpid(), "kind": "training", "pad": "x" * 5000})
        )
        assert managed.gpu_hold_active(lock) is False

    def test_a_holder_started_after_the_lock_is_a_reused_pid(self, tmp_path):
        lock = tmp_path / "gpu_hold.json"
        me = psutil.Process(os.getpid()).create_time()
        lock.write_text(
            json.dumps({"pid": os.getpid(), "kind": "training", "started_at": me - 600})
        )
        assert managed.gpu_hold_active(lock) is False
        lock.write_text(
            json.dumps({"pid": os.getpid(), "kind": "training", "started_at": me + 5})
        )
        assert managed.gpu_hold_active(lock) is True

    async def test_a_held_job_waiting_on_a_fifo_lock_can_be_canceled(
        self, store, tmp_path, no_preflight
    ):
        if sys.platform == "win32":
            pytest.skip("no FIFOs on Windows")
        lock = tmp_path / "gpu_hold.json"
        os.mkfifo(lock)
        methods = _methods(store, tmp_path, lambda: managed.gpu_hold_active(lock))
        job_id = (
            await methods.submit(
                {"spec": TrainJobSpec(config_path="/x.yaml").to_dict()}, conn=None
            )
        )["job_id"]
        # A FIFO is no hold: the job runs instead of sticking.
        assert await _wait_state(store, job_id, ("completed", "failed")) == "completed"


class TestJobsCliShowsTheHold:
    def _setup(self, data_dir: Path, hold: bool):
        from sleap_connect.protocol_v1.identity import WorkerIdentity
        from sleap_connect.protocol_v1.runner import identity_path

        WorkerIdentity(identity_path(data_dir))

        async def _seed():
            async with JobStore(data_dir / "jobs.sqlite") as s:
                await s.create_job("job_held", TrainJobSpec(config_path="/x.yaml"))

        asyncio.run(_seed())
        lock = managed.gpu_lock_path(data_dir)
        if hold:
            lock.write_text(json.dumps({"pid": os.getpid(), "kind": "training"}))
        daemon.acquire_pidfile(
            data_dir, {"mode": "managed", "gpu_lock_path": str(lock)}
        )

    def _jobs(self, data_dir: Path, *args):
        from sleap_connect.protocol_v1.jobs_cli import jobs

        result = CliRunner().invoke(jobs, ["--data-dir", str(data_dir), *args])
        return result, " ".join(result.output.split())

    @pytest.mark.parametrize("hold", [True, False])
    def test_list_queue_and_show(self, tmp_path, hold, monkeypatch):
        from sleap_connect.protocol_v1 import jobs_cli

        # The queue view asks the running worker; this test process isn't one.
        monkeypatch.setattr(
            jobs_cli, "_worker_queue_positions", lambda data_dir: (None, None)
        )
        self._setup(tmp_path, hold)
        try:
            listed, listed_text = self._jobs(tmp_path)
            queue, queue_text = self._jobs(tmp_path, "queue")
            shown, shown_text = self._jobs(tmp_path, "show", "job_held")
        finally:
            daemon.release_pidfile(tmp_path)
        for result in (listed, queue, shown):
            assert result.exit_code == 0, result.output
        phrase = "waiting for a local job on this computer to finish"
        for text in (listed_text, queue_text, shown_text):
            assert (phrase in text) is hold


class TestStatusJsonSqliteHardening:
    """`status --json` reads `jobs.sqlite` read-only (safe under write locks) and
    never emits raw tracebacks on unexpected sqlite/runtime exceptions.
    """

    def test_status_json_reads_counts_during_concurrent_write_lock(self, tmp_path):
        import sqlite3

        db = tmp_path / "jobs.sqlite"

        async def _seed():
            async with JobStore(db) as s:
                await s.create_job("j-run", TrainJobSpec(config_path="/x.yaml"))
                await s.update_state("j-run", "running")
                await s.create_job("j-q", TrainJobSpec(config_path="/x.yaml"))

        asyncio.run(_seed())
        daemon.acquire_pidfile(tmp_path, {"mode": "managed"})
        writer = sqlite3.connect(db)
        try:
            writer.execute("PRAGMA busy_timeout=5000")
            writer.execute("BEGIN IMMEDIATE")
            writer.execute(
                "INSERT INTO jobs (job_id, spec_json, state, created_at, updated_at) "
                "VALUES ('j-uncommitted', ?, 'queued', 0, 0)",
                (TrainJobSpec(config_path="/x.yaml").to_json(),),
            )
            res = CliRunner().invoke(
                v1_cli.status, ["--data-dir", str(tmp_path), "--json"]
            )
        finally:
            writer.rollback()
            writer.close()
            daemon.release_pidfile(tmp_path)

        assert res.exit_code == 0, res.output
        assert "Traceback" not in res.stdout and "Traceback" not in res.stderr
        payload = json.loads(res.stdout)
        assert payload["managed_api"] == managed.MANAGED_API_VERSION
        assert payload["workers"][0]["jobs"] == {"running": 1, "queued": 1}

    def test_status_json_handles_empty_jobs_db_without_mutating_it(self, tmp_path):
        db = tmp_path / "jobs.sqlite"
        db.touch()
        daemon.acquire_pidfile(tmp_path, {"mode": "managed"})
        try:
            res = CliRunner().invoke(
                v1_cli.status, ["--data-dir", str(tmp_path), "--json"]
            )
        finally:
            daemon.release_pidfile(tmp_path)

        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert payload["workers"][0]["jobs"] == {"running": 0, "queued": 0}
        assert db.stat().st_size == 0

    def test_status_json_emits_pure_json_on_unexpected_sqlite_error(
        self, tmp_path, monkeypatch
    ):
        import sqlite3

        daemon.acquire_pidfile(tmp_path, {"mode": "managed"})

        async def _boom(_store_path):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(v1_cli, "_job_counts", _boom)
        try:
            (tmp_path / "jobs.sqlite").touch()
            res = CliRunner().invoke(
                v1_cli.status, ["--data-dir", str(tmp_path), "--json"]
            )
        finally:
            daemon.release_pidfile(tmp_path)

        assert res.exit_code == 1
        assert "Traceback" not in res.stdout
        assert "Traceback" not in res.stderr
        payload = json.loads(res.stdout)
        assert "error" in payload
        assert "database is locked" in payload["error"]
        stderr_lines = res.stderr.strip().splitlines()
        assert len(stderr_lines) == 1 and stderr_lines[0].startswith("Error: ")
