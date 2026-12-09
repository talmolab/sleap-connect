"""Tests for background `serve`, `serve --stop`, the serve pidfile, and the
running-worker registry.
"""

import re
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from sleap_connect.protocol_v1 import daemon

_CLI = [
    sys.executable,
    "-c",
    "from sleap_connect.cli import cli; cli(prog_name='sleap-connect')",
]

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_cli(*args, timeout=90, cwd=None, env=None):
    return subprocess.run(
        [*_CLI, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd,
        env=None if env is None else {**os.environ, **env},
    )


def _serve_args(data_dir, port, *, background=True):
    args = [
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--blob-port",
        str(_free_port()),
        "--data-dir",
        str(data_dir),
        "--local-only",
        "--no-metrics",
    ]
    if background:
        args.append("--background")
    return args


def _wait_for(predicate, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def _accepts_connections(port, host="127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def _plain(output: str) -> str:
    """CLI output with colors, rich-click's box borders and line wrapping
    removed, so a message can be matched however wide the terminal is.

    Box borders are trimmed from each line's ends only: on Windows Rich draws
    the box in ASCII ("|", "+", "-"), and "-" also appears inside "--host".
    """
    import re

    text = re.sub(r"\x1b\[[0-9;]*m", "", output)
    lines = (line.strip().strip("│|").strip() for line in text.splitlines())
    return " ".join(" ".join(lines).split())


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


def _non_loopback_ip():
    """This machine's address on its network (no packets are sent), or None."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        except OSError:
            return None
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


class TestPidfile:
    def test_acquire_records_this_process(self, tmp_path):
        me = daemon.acquire_pidfile(tmp_path)
        assert me.pid == os.getpid()
        assert daemon.read_running(tmp_path) == me

    def test_reacquiring_from_the_same_process_is_allowed(self, tmp_path):
        daemon.acquire_pidfile(tmp_path)
        assert daemon.acquire_pidfile(tmp_path).pid == os.getpid()

    def test_refuses_while_another_live_process_holds_it(self, tmp_path):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            daemon.pid_path(tmp_path).write_text(
                json.dumps(
                    {
                        "pid": other.pid,
                        "started_at": psutil.Process(other.pid).create_time(),
                    }
                )
            )
            with pytest.raises(daemon.AlreadyRunningError) as exc:
                daemon.acquire_pidfile(tmp_path)
            assert exc.value.running.pid == other.pid
        finally:
            other.kill()
            other.wait()

    def test_a_dead_processes_pidfile_is_cleared(self, tmp_path):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        started_at = psutil.Process(dead.pid).create_time()
        dead.wait()
        daemon.pid_path(tmp_path).write_text(
            json.dumps({"pid": dead.pid, "started_at": started_at})
        )
        assert daemon.read_running(tmp_path) is None
        assert not daemon.pid_path(tmp_path).exists()
        assert daemon.acquire_pidfile(tmp_path).pid == os.getpid()

    def test_a_reused_pid_is_not_mistaken_for_the_worker(self, tmp_path):
        # Our own PID, but a start time from long before we existed.
        daemon.pid_path(tmp_path).write_text(
            json.dumps({"pid": os.getpid(), "started_at": 1.0})
        )
        assert daemon.read_running(tmp_path) is None

    def test_a_corrupt_pidfile_is_cleared(self, tmp_path):
        daemon.pid_path(tmp_path).write_text("{not json")
        assert daemon.read_running(tmp_path) is None
        assert not daemon.pid_path(tmp_path).exists()

    def test_release_leaves_another_processes_pidfile_alone(self, tmp_path):
        daemon.pid_path(tmp_path).write_text(json.dumps({"pid": 1, "started_at": 1.0}))
        daemon.release_pidfile(tmp_path)
        assert daemon.pid_path(tmp_path).exists()

    def test_records_extra_details(self, tmp_path):
        daemon.acquire_pidfile(tmp_path, {"port": 8765, "background": True})
        details = daemon.read_details(tmp_path)
        assert details["port"] == 8765
        assert details["background"] is True
        assert details["pid"] == os.getpid()

    # Bound ports are only known once listening; `pair`/`status` read them here.
    def test_update_details_adds_to_this_processes_pidfile(self, tmp_path):
        daemon.acquire_pidfile(tmp_path, {"port": 0, "host": "127.0.0.1"})
        daemon.update_details(tmp_path, {"port": 54321, "blob_port": 54322})
        details = daemon.read_details(tmp_path)
        assert details["port"] == 54321 and details["blob_port"] == 54322
        assert details["host"] == "127.0.0.1"
        assert daemon.read_running(tmp_path).pid == os.getpid()

    # Another worker's pidfile is never rewritten.
    def test_update_details_leaves_another_processes_pidfile_alone(self, tmp_path):
        tmp_path.mkdir(exist_ok=True)
        other = {"pid": os.getpid() + 1, "started_at": 1.0, "port": 9631}
        daemon.pid_path(tmp_path).write_text(json.dumps(other))
        daemon.update_details(tmp_path, {"port": 1})
        assert daemon.read_details(tmp_path) == other


class TestRegistry:
    def test_acquire_lists_the_worker_and_release_unlists_it(self, tmp_path):
        me = daemon.acquire_pidfile(tmp_path)
        assert daemon.list_running() == [(tmp_path.resolve(), me)]
        entry = daemon.registry_path(tmp_path)
        pid, started_at, since, data_dir = entry.read_text().rstrip("\n").split("\t")
        assert int(pid) == os.getpid()
        assert float(started_at) == me.started_at
        assert since  # e.g. "Oct 29 14:02"
        assert data_dir == str(tmp_path.resolve())

        daemon.release_pidfile(tmp_path)
        assert daemon.list_running() == []
        assert not entry.exists()

    def test_lives_under_sleap_connect_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SLEAP_CONNECT_HOME", str(tmp_path / "home"))
        assert daemon.registry_path(tmp_path).parent == tmp_path / "home" / "running"

    def test_dead_entries_are_dropped(self, tmp_path):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        started_at = psutil.Process(dead.pid).create_time()
        dead.wait()
        entry = daemon.registry_path(tmp_path)
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(f"{dead.pid}\t{started_at}\tOct 29 14:02\t{tmp_path}\n")
        assert daemon.list_running() == []
        assert not entry.exists()

    def test_corrupt_entries_are_dropped(self, tmp_path):
        entry = daemon.registry_path(tmp_path)
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text("garbage")
        assert daemon.list_running() == []
        assert not entry.exists()

    def test_stale_pidfile_also_drops_the_registry_entry(self, tmp_path):
        daemon.acquire_pidfile(tmp_path)
        # Pretend this worker's pidfile is left over from a process long gone.
        daemon.pid_path(tmp_path).write_text(
            json.dumps({"pid": os.getpid(), "started_at": 1.0})
        )
        assert daemon.read_running(tmp_path) is None
        assert not daemon.registry_path(tmp_path).exists()


class TestServeArgv:
    def test_round_trips_every_option(self, tmp_path):
        argv = daemon.serve_argv(
            host="127.0.0.1",
            port=9000,
            blob_port=9005,
            data_dir=tmp_path,
            mounts=("/a:lab", "/b"),
            iroh=False,
            metrics=True,
        )
        assert argv == [
            "serve",
            "--host", "127.0.0.1",
            "--port", "9000",
            "--data-dir", str(tmp_path),
            "--blob-port", "9005",
            "--mount", "/a:lab",
            "--mount", "/b",
            "--local-only",
            "--metrics",
            "--foreground",
        ]  # fmt: skip

    def test_omits_blob_port_when_defaulted(self, tmp_path):
        argv = daemon.serve_argv(
            host="127.0.0.1",
            port=9000,
            blob_port=None,
            data_dir=tmp_path,
            mounts=(),
            iroh=True,
            metrics=False,
        )
        assert "--blob-port" not in argv
        assert "--remote" in argv

    # The background child must stay local-only, not fall back to the network.
    def test_passes_local_only(self, tmp_path):
        argv = daemon.serve_argv(
            host="127.0.0.1",
            port=9000,
            blob_port=None,
            data_dir=tmp_path,
            mounts=(),
            iroh=False,
            metrics=False,
            local_only=True,
        )
        assert "--local-only" in argv
        assert argv[argv.index("--host") + 1] == "127.0.0.1"

    def test_passes_the_folder_serve_was_started_in(self, tmp_path):
        argv = daemon.serve_argv(
            host="127.0.0.1",
            port=9000,
            blob_port=None,
            data_dir=tmp_path,
            mounts=(),
            iroh=True,
            metrics=False,
            serve_folder=tmp_path / "project",
        )
        i = argv.index("--serve-folder")
        assert argv[i + 1] == str(tmp_path / "project")

    def test_passes_no_auto_share_cwd(self, tmp_path):
        argv = daemon.serve_argv(
            host="127.0.0.1",
            port=9000,
            blob_port=None,
            data_dir=tmp_path,
            no_auto_share_cwd=True,
        )
        assert "--no-auto-share-cwd" in argv


class TestDaemonize:
    """End-to-end, against a real detached `serve` child."""

    def test_returns_once_listening_and_stop_shuts_it_down(self, tmp_path):
        port = _free_port()
        started = _run_cli(*_serve_args(tmp_path, port))
        assert started.returncode == 0, started.stdout + started.stderr
        assert "running in the background" in started.stdout
        assert "sleap-connect status" in started.stdout
        assert "sleap-connect stop" in started.stdout
        # Not at a terminal: the startup-file reminder is never added.
        assert "new-terminal reminder" not in started.stdout

        try:
            running = daemon.read_running(tmp_path)
            assert running is not None
            # Ready means ready: listening by the time --background returns.
            assert _accepts_connections(port)
            # Fully detached: its own session, not our child process group.
            if sys.platform != "win32":
                assert os.getsid(running.pid) == running.pid
            assert not daemon.ready_path(tmp_path).exists()
            # Listed for `status` and the new-terminal reminder.
            assert [p.pid for _, p in daemon.list_running()] == [running.pid]
            status = _run_cli("status", "--data-dir", str(tmp_path))
            assert status.returncode == 0, status.stdout + status.stderr
            assert f"pid {running.pid}" in status.stdout
        finally:
            stopped = _run_cli("stop", "--data-dir", str(tmp_path))

        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        assert f"Stopped worker (pid {running.pid})" in stopped.stdout
        assert daemon.read_running(tmp_path) is None
        assert not daemon.pid_path(tmp_path).exists()
        assert daemon.list_running() == []
        assert not _accepts_connections(port)
        assert "Listening." in daemon.log_path(tmp_path).read_text()

    def test_prints_a_pairing_code_that_pairs_with_it(self, tmp_path):
        """Setup is one command: `serve` prints a code the worker accepts,
        and the code isn't written to the background worker's log.
        """
        import asyncio
        import re

        import websockets

        from sleap_connect.auth.keypair import (
            generate_keypair,
            pair_claim_payload,
            public_key_to_b64,
            sign_nonce,
        )
        from sleap_connect.protocol_v1.envelope import Hello, Req, parse_envelope
        from sleap_connect.protocol_v1.pair_code import decode_pair_code

        port = _free_port()
        started = _run_cli(*_serve_args(tmp_path, port))
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            codes = re.findall(r"sleap-[a-z2-7]{20,}", started.stdout)
            assert len(codes) == 1, started.stdout
            assert "sleap-connect pair" in started.stdout
            ticket = decode_pair_code(codes[0])

            async def claim():
                priv, public_key = generate_keypair()
                node_id = public_key_to_b64(public_key)
                async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                    await ws.send(
                        Hello(
                            proto={"min": 2, "max": 2},
                            agent={"name": "t", "version": "0", "platform": "t"},
                            node_id=node_id,
                            nonce="n",
                        ).to_json()
                    )
                    server_hello = parse_envelope(await ws.recv())
                    sig = sign_nonce(
                        priv, pair_claim_payload(server_hello.nonce, ticket.secret)
                    )
                    await ws.send(
                        Req(
                            id=1,
                            method="pair.claim",
                            params={
                                "secret": ticket.secret,
                                "node_id": node_id,
                                "sig": sig,
                            },
                        ).to_json()
                    )
                    return parse_envelope(await ws.recv())

            assert asyncio.run(claim()).result == {}
            assert codes[0] not in daemon.log_path(tmp_path).read_text()
        finally:
            _run_cli("stop", "--data-dir", str(tmp_path))

    @pytest.mark.timeout(150)
    def test_reinvoking_serve_shows_status_and_replace_restarts(self, tmp_path):
        started = _run_cli(*_serve_args(tmp_path, _free_port()))
        assert started.returncode == 0, started.stdout + started.stderr
        assert "until_jobs_done" not in started.stdout
        assert "objc[" not in started.stderr
        first_pid = daemon.read_running(tmp_path).pid
        try:
            # Without a TTY, a bare re-invocation shows the running worker, asks
            # for --reuse / --replace, and exits 3 without touching it.
            second = _run_cli(*_serve_args(tmp_path, _free_port()), "--daemonize")
            assert second.returncode == 3, second.stdout + second.stderr
            assert f"pid {first_pid}" in second.stdout
            assert "--reuse" in second.stderr and "--replace" in second.stderr
            assert daemon.read_running(tmp_path).pid == first_pid

            foreground = _run_cli(
                *_serve_args(tmp_path, _free_port(), background=False), "--foreground"
            )
            assert foreground.returncode == 3, foreground.stdout + foreground.stderr
            assert f"pid {first_pid}" in foreground.stdout
            assert daemon.read_running(tmp_path).pid == first_pid

            # `--replace` stops the old worker and starts a fresh one without prompting.
            replaced = _run_cli(*_serve_args(tmp_path, _free_port()), "--replace")
            assert replaced.returncode == 0, replaced.stdout + replaced.stderr
            new_pid = daemon.read_running(tmp_path).pid
            assert new_pid != first_pid
        finally:
            _run_cli("stop", "--data-dir", str(tmp_path))

    def test_reports_a_child_that_fails_to_start(self, tmp_path):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            started = _run_cli(*_serve_args(tmp_path, port))

        assert started.returncode != 0
        assert "exited during startup" in started.stderr
        stderr = started.stderr.lower()
        assert "address already in use" in stderr or "only one usage" in stderr
        assert daemon.read_running(tmp_path) is None

    @pytest.mark.timeout(150)
    def test_shares_the_folder_given_as_an_argument(self, tmp_path):
        from sleap_connect.protocol_v1.runner import open_shared_folders

        data_dir, project, elsewhere = (
            tmp_path / n for n in ("state", "project", "cwd")
        )
        project.mkdir()
        elsewhere.mkdir()
        # Default is session-only: does NOT persist into shared_folders.json.
        started = _run_cli(
            *_serve_args(data_dir, _free_port()), "project", cwd=tmp_path
        )
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            assert open_shared_folders(data_dir).list() == []
            assert str(project.resolve()) in started.stdout
        finally:
            _run_cli("stop", "--data-dir", str(data_dir))

        # Passing --save-folders persists the shared folder.
        saved = _run_cli(
            *_serve_args(data_dir, _free_port()),
            "project",
            "--save-folders",
            cwd=tmp_path,
        )
        assert saved.returncode == 0, saved.stdout + saved.stderr
        try:
            shared = [Path(f.path) for f in open_shared_folders(data_dir).list()]
            assert shared == [project.resolve()]
        finally:
            _run_cli("stop", "--data-dir", str(data_dir))

    def test_rejects_a_folder_argument_that_isnt_a_folder(self, tmp_path):
        started = _run_cli(
            *_serve_args(tmp_path, _free_port()), str(tmp_path / "missing"), "--yes"
        )
        assert started.returncode == 2
        assert "not a folder" in started.stderr
        assert daemon.read_running(tmp_path) is None

    # --local-only must listen on loopback only, for both the WS and blob ports.
    def test_local_only_listens_on_loopback_only(self, tmp_path):
        import re

        from sleap_connect.protocol_v1.pair_code import decode_pair_code

        lan_ip = _non_loopback_ip()
        port, blob_port = _free_port(), _free_port()
        started = _run_cli(
            "serve",
            "--background",
            "--local-only",
            "--port",
            str(port),
            "--blob-port",
            str(blob_port),
            "--data-dir",
            str(tmp_path),
            "--no-metrics",
        )
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            assert _accepts_connections(port)
            assert _accepts_connections(blob_port)
            if lan_ip is not None:
                assert not _accepts_connections(port, lan_ip)
                assert not _accepts_connections(blob_port, lan_ip)
            codes = re.findall(r"sleap-[a-z2-7]{20,}", started.stdout)
            assert len(codes) == 1, started.stdout
            assert decode_pair_code(codes[0]).addrs == [f"ws://127.0.0.1:{port}"]
            assert f"ssh -L {port}:127.0.0.1:{port}" in started.stdout
            details = daemon.read_details(tmp_path)
            assert details["local_only"] is True and details["iroh"] is False
            status = _run_cli("status", "--data-dir", str(tmp_path))
            assert f"This machine only (127.0.0.1:{port})" in status.stdout
            assert "until_jobs_done" not in status.stdout
        finally:
            _run_cli("stop", "--data-dir", str(tmp_path))

    # `--host ::1` crashed at startup, and `--port 0` put port 0 in the code.
    @pytest.mark.skipif(not _ipv6_loopback_available(), reason="no IPv6 loopback")
    def test_local_only_on_ipv6_loopback_with_os_chosen_ports(self, tmp_path):
        import re

        from sleap_connect.protocol_v1.pair_code import decode_pair_code

        started = _run_cli(
            "serve",
            "--background",
            "--local-only",
            "--host",
            "::1",
            "--port",
            "0",
            "--blob-port",
            "0",
            "--data-dir",
            str(tmp_path),
            "--no-metrics",
        )
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            details = daemon.read_details(tmp_path)
            port, blob_port = details["port"], details["blob_port"]
            assert port and blob_port
            assert _accepts_connections(port, "::1")
            assert _accepts_connections(blob_port, "::1")
            codes = re.findall(r"sleap-[a-z2-7]{20,}", started.stdout)
            assert decode_pair_code(codes[0]).addrs == [f"ws://[::1]:{port}"]
            assert f"ssh -L {port}:[::1]:{port}" in started.stdout
            status = _run_cli("status", "--data-dir", str(tmp_path))
            assert f"This machine only ([::1]:{port})" in _plain(status.stdout)
        finally:
            _run_cli("stop", "--data-dir", str(tmp_path))

    # Asking for both is a contradiction, so it's refused before anything starts.
    def test_local_only_refuses_iroh_and_a_network_host(self, tmp_path):
        wide = {"COLUMNS": "200"}
        both = _run_cli(
            "serve", "--local-only", "--iroh", "--data-dir", str(tmp_path), env=wide
        )
        assert both.returncode == 2
        assert "turns iroh off" in _plain(both.stderr)
        host = _run_cli(
            "serve",
            "--local-only",
            "--host",
            "0.0.0.0",
            "--data-dir",
            str(tmp_path),
            env=wide,
        )
        assert host.returncode == 2
        assert "loopback" in _plain(host.stderr).lower()
        assert daemon.read_running(tmp_path) is None

    def test_stop_with_nothing_running(self, tmp_path):
        result = _run_cli("stop", "--data-dir", str(tmp_path))
        assert result.returncode == 1
        assert "No worker is running" in result.stdout


@posix_only
class TestForegroundSigterm:
    def test_sigterm_shuts_down_cleanly(self, tmp_path):
        ready = tmp_path / "ready.json"
        proc = subprocess.Popen(
            [
                *_CLI,
                *_serve_args(tmp_path, _free_port(), background=False),
                "--ready-file",
                str(ready),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert _wait_for(ready.exists), "serve never reported ready"
            assert daemon.read_running(tmp_path).pid == proc.pid
            proc.send_signal(signal.SIGTERM)
            output, _ = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()

        assert proc.returncode == 0, output
        assert "Traceback" not in output
        assert not daemon.pid_path(tmp_path).exists()

    def test_sigint_shuts_down_immediately_with_clean_message(self, tmp_path):
        port = _free_port()
        proc = subprocess.Popen(
            [*_CLI, *_serve_args(tmp_path, port, background=False)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert _wait_for(lambda: _accepts_connections(port)), "serve never listened"
            # Wait briefly so stdout flushes `Listening. Press Ctrl-C to stop.`
            time.sleep(0.2)
            t0 = time.monotonic()
            proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=15)
            elapsed = time.monotonic() - t0
        finally:
            if proc.poll() is None:
                proc.kill()

        assert proc.returncode == 0, stdout + stderr
        assert elapsed < 3.0, f"SIGINT took too long ({elapsed:.2f}s)"
        assert "objc[" not in stderr
        assert "Listening. Press Ctrl-C to stop." in stdout
        assert stdout.rstrip().endswith("Stopped worker.")
        assert not daemon.pid_path(tmp_path).exists()


class TestNewUxFeatures:
    """Tests for Windows flags, NFS host safety, silent share, SLURM, ephemeral, idempotent serve, and --pair."""

    def test_pidfile_records_hostname_and_protects_remote_host_nfs_lock(self, tmp_path):
        daemon.pid_path(tmp_path).write_text(
            json.dumps({"pid": 999999, "started_at": 1.0, "hostname": "other-slurm-node"})
        )
        running = daemon.read_running(tmp_path)
        assert running is not None
        assert daemon.is_different_host(running) is True
        # Must NOT delete the remote host's pidfile!
        assert daemon.pid_path(tmp_path).exists()

        with pytest.raises(daemon.DifferentHostRunningError, match="other-slurm-node"):
            daemon.acquire_pidfile(tmp_path)

        with pytest.raises(daemon.DifferentHostRunningError, match="other-slurm-node"):
            daemon.stop_running(tmp_path)

    def test_windows_daemon_and_job_spawn_use_create_no_window(self, tmp_path, monkeypatch):
        from sleap_connect.jobs import process as jobs_process
        from sleap_connect.jobs.store import JobStore
        import asyncio

        CREATE_NO_WINDOW = 0x08000000
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", CREATE_NO_WINDOW, raising=False)
        monkeypatch.setattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", CREATE_NEW_PROCESS_GROUP, raising=False
        )

        captured_daemon = {}

        class _FakeProc:
            pid = os.getpid()
            returncode = 0

            def poll(self):
                return None

        def _fake_popen_daemon(cmd, **kwargs):
            captured_daemon.update(kwargs)
            daemon.write_ready(daemon.ready_path(tmp_path), {"pid": os.getpid()})
            return _FakeProc()

        monkeypatch.setattr(daemon.subprocess, "Popen", _fake_popen_daemon)
        daemon.spawn_daemon(["serve"], tmp_path, ready_timeout=2.0)
        assert captured_daemon["creationflags"] == (
            CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        )

        captured_job = {}

        def _fake_popen_job(cmd, **kwargs):
            captured_job.update(kwargs)
            return _FakeProc()

        monkeypatch.setattr(jobs_process.subprocess, "Popen", _fake_popen_job)

        async def _spawn_job():
            async with JobStore(tmp_path / "jobs.sqlite") as store:
                from sleap_connect.jobs.spec import TrainJobSpec

                await store.create_job("j1", TrainJobSpec(config_path="/x.yaml"))
                await jobs_process.spawn_detached(
                    ["echo", "hi"], job_id="j1", store=store, log_path=tmp_path / "j1.log"
                )

        asyncio.run(_spawn_job())
        assert captured_job["creationflags"] == (
            CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        )
        assert "start_new_session" not in captured_job

    def test_serve_session_only_cwd_and_explicit_reuse_does_not_mutate_folders(
        self, tmp_path
    ):
        from sleap_connect.protocol_v1.runner import open_shared_folders

        data_dir = tmp_path / "state"
        folder_a = tmp_path / "exp_a"
        folder_b = tmp_path / "exp_b"
        folder_a.mkdir()
        folder_b.mkdir()
        port = _free_port()

        first = _run_cli(*_serve_args(data_dir, port), cwd=folder_a)
        assert first.returncode == 0, first.stdout + first.stderr
        try:
            # Session-only CWD sharing does NOT persist into shared_folders.json.
            assert open_shared_folders(data_dir).list() == []
            assert str(folder_a.resolve()) in first.stdout

            # Without a TTY, a bare re-invocation prints the worker's status and
            # refuses (exit 3) without mutating shared_folders.json.
            reinvoked = _run_cli(
                "serve",
                "--background",
                "--data-dir",
                str(data_dir),
                "--no-metrics",
                cwd=folder_b,
            )
            assert reinvoked.returncode == 3, reinvoked.stdout + reinvoked.stderr
            assert "running in the background" in reinvoked.stdout
            assert "--reuse" in reinvoked.stderr
            assert "--replace" in reinvoked.stderr
            assert open_shared_folders(data_dir).list() == []

            # Explicit --reuse prints a fresh pairing code and NEVER silently appends CWD.
            reused = _run_cli(
                "serve",
                "--background",
                "--reuse",
                "--data-dir",
                str(data_dir),
                "--no-metrics",
                cwd=folder_b,
            )
            assert reused.returncode == 0, reused.stdout + reused.stderr
            assert "running in the background" in reused.stdout
            assert re.search(r"sleap-[a-z2-7]{20}", reused.stdout)
            # ...but says that folder_b is not shared, and how to share it.
            assert f"{folder_b.resolve()} is NOT shared" in _plain(reused.stdout)
            assert "add-folder" in reused.stdout
            assert open_shared_folders(data_dir).list() == []
        finally:
            _run_cli("stop", "--data-dir", str(data_dir))

    def test_serve_never_auto_installs_shell_hook_or_notice_scripts(self, tmp_path):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        data_dir = tmp_path / "state"
        port = _free_port()
        env = {
            "HOME": str(fake_home),
            "SHELL": "/bin/zsh",
            "SLEAP_CONNECT_HOME": str(fake_home / ".sleap-connect"),
        }
        started = _run_cli(*_serve_args(data_dir, port), env=env)
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            assert not (fake_home / ".zshrc").exists()
            # Notice scripts are not written unless `shell-hook` was installed.
            assert not (fake_home / ".sleap-connect" / "shell" / "notice.sh").exists()
        finally:
            _run_cli("stop", "--data-dir", str(data_dir), env=env)

    @posix_only
    def test_slurm_env_auto_foregrounds_and_ephemeral_inherits_trust(self, tmp_path):
        from sleap_connect.protocol_v1.runner import (
            open_shared_folders,
            open_trust_store,
        )

        base_dir = tmp_path / "base"
        slurm_tmp = tmp_path / "slurm_tmp"
        project = tmp_path / "project"
        slurm_tmp.mkdir()
        project.mkdir()
        open_trust_store(base_dir).add_trusted("trusted-client-node", {"device_name": "Mac"})
        open_shared_folders(base_dir).add(project.resolve())

        port = _free_port()
        blob_port = _free_port()
        proc = subprocess.Popen(
            [
                *_CLI,
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--blob-port",
                str(blob_port),
                "--data-dir",
                str(base_dir),
                "--no-iroh",
                "--no-metrics",
                "--ephemeral",
            ],
            cwd=project,
            env={
                **os.environ,
                "SLURM_JOB_ID": "12345",
                "SLURM_TMPDIR": str(slurm_tmp),
                "SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert _wait_for(
                lambda: _accepts_connections(port), timeout=50.0
            ), f"serve never listened (rc={proc.poll()})"
            # Isolated runtime dir was created inside SLURM_TMPDIR and base_dir has no pidfile.
            assert daemon.read_running(base_dir) is None
            ephem_dirs = list(slurm_tmp.glob("sleap-connect-12345-*"))
            assert len(ephem_dirs) == 1
            proc.send_signal(signal.SIGTERM)
            output, _ = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()

        assert proc.returncode == 0, output
        assert "Detected SLURM environment" in output
        assert "(SLURM 12345)" in output
        assert "1 (Mac)" in output
        assert "Paired:" in output
        # Ephemeral runtime directory is cleaned up on exit.
        assert list(slurm_tmp.glob("sleap-connect-12345-*")) == []

    def test_serve_pair_registers_invite_secret_via_flag_and_env(self, tmp_path):
        import base64
        from sleap_connect.protocol_v1.pair_code import PairInvite, encode_pair_invite
        from sleap_connect.protocol_v1.pairing import PendingPairings
        from sleap_connect.protocol_v1.runner import pairing_path

        secret = base64.urlsafe_b64encode(b"abcdefghijklmnop").rstrip(b"=").decode()
        invite_code = encode_pair_invite(
            PairInvite(secret=secret, expires_at=time.time() + 3600, ws_port=9631)
        )
        data_dir = tmp_path / "state"
        port = _free_port()
        started = _run_cli(
            *_serve_args(data_dir, port),
            env={"SLEAP_CONNECT_PAIR": invite_code, "SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK": "1"},
        )
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            assert PendingPairings(path=pairing_path(data_dir)).is_pending(secret) is True
        finally:
            _run_cli("serve", "--stop", "--data-dir", str(data_dir))

    def test_cli_prefix_detects_uvx_cache(self, monkeypatch):
        from sleap_connect.jobs import sleap_nn as sleap_nn_module
        from sleap_connect.protocol_v1 import cli as v1_cli

        monkeypatch.setattr(
            sys, "executable", "/Users/u/.cache/uv/archive-v0/abc/bin/python"
        )
        # Running a prerelease pins the floor so `uvx` doesn't pull stable 0.0.8.
        monkeypatch.setattr(sleap_nn_module, "sleap_connect_version", lambda: "0.1.0a0")
        assert v1_cli._cli_prefix() == 'uvx --from "sleap-connect>=0.1.0a0" sleap-connect'

        # Running a stable release keeps the short `uvx sleap-connect` prefix.
        monkeypatch.setattr(sleap_nn_module, "sleap_connect_version", lambda: "0.1.0")
        assert v1_cli._cli_prefix() == "uvx sleap-connect"

        monkeypatch.setattr(sys, "executable", "/usr/local/bin/python")
        monkeypatch.setattr(v1_cli.shutil, "which", lambda name: "/usr/local/bin/sleap-connect")
        assert v1_cli._cli_prefix() == "sleap-connect"


class TestManagedWorker:
    """End-to-end live subprocess tests for Desktop-managed worker support (Wave 2)."""

    def test_managed_zero_folders_ready_file_status_pair_clients_and_stop_json(
        self, tmp_path
    ):
        import asyncio

        import websockets

        from sleap_connect.auth.keypair import (
            generate_keypair,
            pair_claim_payload,
            public_key_to_b64,
            sign_nonce,
        )
        from sleap_connect.protocol_v1.envelope import Hello, Req, parse_envelope
        from sleap_connect.protocol_v1.errors import AUTH_FORBIDDEN
        from sleap_connect.protocol_v1.identity import WorkerIdentity
        from sleap_connect.protocol_v1.pair_code import decode_pair_code
        from sleap_connect.protocol_v1.runner import identity_path

        data_dir = tmp_path / "state"
        cwd_dir = tmp_path / "secret_cwd"
        cwd_dir.mkdir()
        cwd_file = cwd_dir / "private.txt"
        cwd_file.write_text("must-not-be-shared")
        ready = tmp_path / "ready.json"
        port, blob_port = _free_port(), _free_port()

        proc = subprocess.Popen(
            [
                *_CLI,
                "serve",
                "--foreground",
                "--managed",
                "--no-auto-share-cwd",
                "--local-only",
                "--port",
                str(port),
                "--blob-port",
                str(blob_port),
                "--data-dir",
                str(data_dir),
                "--worker-name",
                "Desktop Mac",
                "--no-metrics",
                "--ready-file",
                str(ready),
            ],
            cwd=cwd_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert _wait_for(ready.exists), "managed serve never wrote ready file"
            ready_info = json.loads(ready.read_text(encoding="utf-8"))
            expected_node_id = WorkerIdentity(identity_path(data_dir)).node_id
            # The worker reports its own Python pid. On Windows a venv's
            # python.exe is a launcher, so that isn't `proc.pid` there.
            worker_pid = daemon.read_running(data_dir).pid
            if sys.platform != "win32":
                assert worker_pid == proc.pid
            assert ready_info == {
                "pid": worker_pid,
                "node_id": expected_node_id,
                "worker_name": "Desktop Mac",
                "address": f"ws://127.0.0.1:{port}",
                "port": port,
                "blob_port": blob_port,
                "network_scope": "local",
                "relay_host": None,
                "mode": "managed",
                "shared_folders": [],
                "gpu_lock_path": str((data_dir / "gpu_hold.json").resolve()),
            }

            details = daemon.read_details(data_dir)
            assert details["mode"] == "managed"
            assert details["background"] is False
            assert details["shutdown_policy"] == "manual"

            # `status --json` (both global and scoped) emits pure JSON matching contract.
            st_global = _run_cli("status", "--json")
            assert st_global.returncode == 0, st_global.stdout + st_global.stderr
            assert st_global.stderr == ""
            workers = json.loads(st_global.stdout)["workers"]
            assert len(workers) == 1
            w = workers[0]
            assert w["data_dir"] == str(data_dir.resolve())
            assert w["pid"] == worker_pid
            assert w["mode"] == "managed"
            assert w["background"] is False
            assert w["worker_name"] == "Desktop Mac"
            assert w["node_id"] == expected_node_id
            assert w["network_scope"] == "local"
            assert w["relay_host"] is None
            assert w["port"] == port
            assert w["blob_port"] == blob_port
            assert w["shutdown_policy"] == "manual"
            assert w["shared_folders"] == []
            assert w["paired_devices"] == []
            assert w["jobs"] == {"running": 0, "queued": 0}

            # `pair --json` emits pure JSON with `code` and `expires_at`.
            paired_out = _run_cli("pair", "--data-dir", str(data_dir), "--json")
            assert paired_out.returncode == 0, paired_out.stdout + paired_out.stderr
            assert paired_out.stderr == ""
            ticket_json = json.loads(paired_out.stdout)
            assert ticket_json["node_id"] == expected_node_id
            assert ticket_json["addrs"] == [f"ws://127.0.0.1:{port}"]
            assert ticket_json["code"].startswith("sleap-")
            assert isinstance(ticket_json["expires_at"], (int, float))
            decoded = decode_pair_code(ticket_json["code"])
            assert decoded.secret == ticket_json["secret"]

            # Live WebSocket pairing, lifecycle check, remote stop rejection, and FS jailing.
            async def _exercise_ws():
                priv, pub = generate_keypair()
                client_id = public_key_to_b64(pub)
                async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                    await ws.send(
                        Hello(
                            proto={"min": 2, "max": 2},
                            agent={
                                "name": "sleap-app",
                                "device_name": "Remote MacBook",
                                "version": "0.2.0",
                                "platform": "tauri",
                            },
                            node_id=client_id,
                            nonce="client-nonce-1",
                        ).to_json()
                    )
                    server_hello = parse_envelope(await ws.recv())
                    sig = sign_nonce(
                        priv,
                        pair_claim_payload(server_hello.nonce, ticket_json["secret"]),
                    )
                    await ws.send(
                        Req(
                            id=1,
                            method="pair.claim",
                            params={
                                "secret": ticket_json["secret"],
                                "node_id": client_id,
                                "sig": sig,
                            },
                        ).to_json()
                    )
                    assert parse_envelope(await ws.recv()).result == {}

                    await ws.send(Req(id=2, method="worker.info", params={}).to_json())
                    info_res = parse_envelope(await ws.recv()).result
                    assert info_res["lifecycle"]["mode"] == "managed"
                    assert info_res["lifecycle"]["shutdown_policy"] == "manual"
                    assert info_res["lifecycle"]["remote_stop_allowed"] is False

                    # Remote paired client CANNOT kill a managed worker!
                    await ws.send(
                        Req(
                            id=3,
                            method="worker.shutdown",
                            params={"cancel_jobs": False},
                        ).to_json()
                    )
                    shut_res = parse_envelope(await ws.recv())
                    assert shut_res.error is not None
                    assert shut_res.error["code"] == AUTH_FORBIDDEN

                    # Zero shared folders + CWD is strictly jailed!
                    await ws.send(Req(id=4, method="fs.mounts", params={}).to_json())
                    mounts_res = parse_envelope(await ws.recv()).result
                    assert mounts_res == {"mounts": [], "serve_folder": None}

                    await ws.send(
                        Req(
                            id=5, method="fs.stat", params={"path": str(cwd_file)}
                        ).to_json()
                    )
                    stat_res = parse_envelope(await ws.recv()).result
                    assert stat_res["error_code"] == "PATH_NOT_ALLOWED"
                return client_id

            client_id = asyncio.run(_exercise_ws())

            # `clients --json` returns the newly paired client as pure JSON.
            clients_out = _run_cli("clients", "--data-dir", str(data_dir), "--json")
            assert clients_out.returncode == 0, clients_out.stdout + clients_out.stderr
            assert clients_out.stderr == ""
            clients_data = json.loads(clients_out.stdout)
            assert len(clients_data["clients"]) == 1
            assert clients_data["clients"][0]["node_id"] == client_id
            assert clients_data["clients"][0]["name"] == "Remote MacBook"
            assert clients_data["clients"][0]["platform"] == "tauri"
            assert clients_data["clients"][0]["app_version"] == "0.2.0"

            # `stop --cancel-jobs --json` stops via local-admin RPC cleanly
            # even though remote_stop_allowed is False and parent hasn't reaped yet.
            stopped = _run_cli(
                "stop", "--cancel-jobs", "--data-dir", str(data_dir), "--json"
            )
            assert stopped.returncode == 0, stopped.stdout + stopped.stderr
            assert stopped.stderr == ""
            assert json.loads(stopped.stdout) == {
                "stopped": [
                    {
                        "data_dir": str(data_dir.resolve()),
                        "pid": worker_pid,
                        "surviving_jobs": [],
                    }
                ]
            }
            output, _ = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        assert proc.returncode == 0, output
        assert "Traceback" not in output
        assert "Managed worker ready:" in output
        assert "Sharing: none" in output
        assert "Managed worker stopped." in output
        # No large ASCII pairing-code box or CLI backgrounding tip in managed mode!
        assert not re.search(r"sleap-[a-z2-7]{20}", output)
        assert "--background" not in output
        assert daemon.read_running(data_dir) is None

    def test_managed_with_explicit_share_folders_and_os_ports(self, tmp_path):
        from sleap_connect.protocol_v1.runner import open_shared_folders

        data_dir = tmp_path / "state"
        cwd_dir = tmp_path / "cwd_ignored"
        folder_a = tmp_path / "exp_a"
        folder_b = tmp_path / "exp_b"
        for d in (cwd_dir, folder_a, folder_b):
            d.mkdir()
        ready = tmp_path / "ready.json"

        proc = subprocess.Popen(
            [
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
                "--share",
                str(folder_a),
                "--share",
                # --managed takes --share values as literal paths (no :LABEL).
                str(folder_b),
                "--no-metrics",
                "--ready-file",
                str(ready),
            ],
            cwd=cwd_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert _wait_for(ready.exists), "managed serve never wrote ready file"
            info = json.loads(ready.read_text(encoding="utf-8"))
            assert info["mode"] == "managed"
            assert info["port"] > 0 and info["blob_port"] > 0
            assert info["address"] == f"ws://127.0.0.1:{info['port']}"
            expected_folders = [str(folder_a.resolve()), str(folder_b.resolve())]
            assert info["shared_folders"] == expected_folders
            assert str(cwd_dir.resolve()) not in info["shared_folders"]
            # Session-only: shared_folders.json remains untouched.
            assert open_shared_folders(data_dir).list() == []

            st = _run_cli("status", "--data-dir", str(data_dir), "--json")
            assert st.returncode == 0, st.stdout + st.stderr
            w = json.loads(st.stdout)["workers"][0]
            assert w["shared_folders"] == expected_folders
            assert w["port"] == info["port"]
            assert w["blob_port"] == info["blob_port"]

            if sys.platform != "win32":
                proc.send_signal(signal.SIGTERM)
            else:
                _run_cli("stop", "--data-dir", str(data_dir), "--json")
            output, _ = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        assert proc.returncode == 0, output
        assert daemon.read_running(data_dir) is None

    def test_managed_rejects_background_and_fails_when_data_dir_occupied(self, tmp_path):
        data_dir = tmp_path / "state"
        bad = _run_cli(
            "serve", "--managed", "--background", "--data-dir", str(data_dir)
        )
        assert bad.returncode == 2
        assert "--managed" in _plain(bad.stderr)

        # Start a regular background CLI worker first, then verify `--managed`
        # fails non-zero instead of silently exiting 0 or writing ready_file!
        started = _run_cli(*_serve_args(data_dir, _free_port()))
        assert started.returncode == 0, started.stdout + started.stderr
        try:
            ready2 = tmp_path / "should_not_exist.json"
            conflict = _run_cli(
                "serve",
                "--foreground",
                "--managed",
                "--no-auto-share-cwd",
                "--local-only",
                "--port",
                str(_free_port()),
                "--blob-port",
                str(_free_port()),
                "--data-dir",
                str(data_dir),
                "--no-metrics",
                "--ready-file",
                str(ready2),
            )
            assert conflict.returncode != 0
            assert "already running" in conflict.stderr.lower()
            assert not ready2.exists()
        finally:
            stopped = _run_cli("stop", "--data-dir", str(data_dir), "--json")
            assert stopped.returncode == 0, stopped.stdout + stopped.stderr
            stopped_data = json.loads(stopped.stdout)["stopped"]
            assert len(stopped_data) == 1
            assert stopped_data[0]["data_dir"] == str(data_dir.resolve())
            assert stopped_data[0]["surviving_jobs"] == []
