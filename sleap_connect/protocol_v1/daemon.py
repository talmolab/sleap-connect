"""Background-process and lifecycle support for `sleap-connect serve` and `stop`.

Features:
- Clean re-exec detachment (`--background` / `-d`) with `ready_timeout` orphan kill.
- Strips `SLEAP_CONNECT_PAIR` from child environment (H3 remediation).
- Periodic `last_heartbeat` mtime updates + `--force-stale` for NFS shared `$HOME`.
- Graceful stop via loopback `auth.local` + `worker.shutdown` RPC (works on Windows
  and supports `--cancel-jobs` cleanly) with SIGTERM / terminate fallback.
- Global running-worker registry (`~/.sleap-connect/running/*.run`) with `0o700`/`0o600`
  permissions and automatic dead-PID / stale-NFS pruning.
"""

import asyncio
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import psutil

from sleap_connect.jobs.process import is_alive
from sleap_connect.protocol_v1.security import (
    atomic_write_secret,
    ensure_dir_0700,
    restrict_file_0600,
)

DEFAULT_READY_TIMEOUT_SECS = 60.0
DEFAULT_STOP_TIMEOUT_SECS = 15.0
# Remote-host pidfiles that record `last_heartbeat` older than this are treated as stale.
STALE_HEARTBEAT_SECS = 180.0
HEARTBEAT_INTERVAL_SECS = 30.0

_POLL_INTERVAL_SECS = 0.1
_LOG_TAIL_LINES = 20


def pid_path(data_dir: Path) -> Path:
    """Where a running `serve` records its PID and start time."""
    return data_dir / "serve.pid"


def log_path(data_dir: Path) -> Path:
    """Where a background `serve` writes its stdout/stderr."""
    return data_dir / "serve.log"


def sleap_home() -> Path:
    """Per-user sleap-connect state (`~/.sleap-connect` or `$SLEAP_CONNECT_HOME`)."""
    from sleap_connect.home import home_dir

    return home_dir()


def registry_dir() -> Path:
    """Where every running `serve` lists itself."""
    return sleap_home() / "running"


def registry_path(data_dir: Path) -> Path:
    """`data_dir`'s entry in the running-worker registry."""
    key = hashlib.sha256(str(Path(data_dir).resolve()).encode()).hexdigest()[:16]
    return registry_dir() / f"{key}.run"


def ready_path(data_dir: Path) -> Path:
    """Where a background `serve` child reports it is listening."""
    return data_dir / "serve.ready"


@dataclass
class ServeProcess:
    """A `serve` process recorded in a --data-dir's pidfile."""

    pid: int
    started_at: float
    hostname: Optional[str] = None


def is_different_host(running: ServeProcess) -> bool:
    """Whether `running` was recorded by a different host (e.g. shared NFS home)."""
    return bool(running.hostname and running.hostname != socket.gethostname())


class AlreadyRunningError(RuntimeError):
    """Another `serve` is already running against this --data-dir."""

    def __init__(self, running: ServeProcess):
        self.running = running
        super().__init__(f"a worker is already running (pid {running.pid})")


class DifferentHostRunningError(AlreadyRunningError):
    """Another host holds this --data-dir (e.g. over shared NFS $HOME)."""

    def __init__(self, running: ServeProcess):
        self.running = running
        RuntimeError.__init__(
            self,
            f"a worker is already running on host {running.hostname!r} "
            f"(pid {running.pid})",
        )


def read_running(
    data_dir: Path, *, force_stale: bool = False
) -> Optional[ServeProcess]:
    """Return the live `serve` process for `data_dir`, if there is one.

    Auto-prunes dead local PIDs. For remote-host pidfiles (shared NFS `$HOME`),
    auto-prunes if `last_heartbeat` is recorded and older than
    `STALE_HEARTBEAT_SECS`, or when `force_stale=True`.
    """
    path = pid_path(data_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        hostname = data.get("hostname")
        if hostname is not None and not isinstance(hostname, str):
            hostname = None
        recorded = ServeProcess(
            pid=int(data["pid"]),
            started_at=float(data["started_at"]),
            hostname=hostname,
        )
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):
        path.unlink(missing_ok=True)
        return None

    if is_different_host(recorded):
        if force_stale:
            path.unlink(missing_ok=True)
            registry_path(data_dir).unlink(missing_ok=True)
            return None
        heartbeat = data.get("last_heartbeat")
        if isinstance(heartbeat, (int, float)):
            if time.time() - float(heartbeat) > STALE_HEARTBEAT_SECS:
                path.unlink(missing_ok=True)
                registry_path(data_dir).unlink(missing_ok=True)
                return None
        return recorded

    if is_alive(recorded.pid, recorded.started_at):
        return recorded
    path.unlink(missing_ok=True)
    registry_path(data_dir).unlink(missing_ok=True)
    return None


def read_details(data_dir: Path) -> dict:
    """The extra details a running `serve` recorded in its pidfile."""
    try:
        data = json.loads(pid_path(data_dir).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def acquire_pidfile(
    data_dir: Path,
    details: Optional[dict] = None,
    *,
    force_stale: bool = False,
) -> ServeProcess:
    """Record the current process as `data_dir`'s running `serve`."""
    ensure_dir_0700(data_dir)
    host = socket.gethostname()
    now = time.time()
    me = ServeProcess(
        pid=os.getpid(), started_at=psutil.Process().create_time(), hostname=host
    )
    payload = json.dumps(
        {
            **(details or {}),
            "pid": me.pid,
            "started_at": me.started_at,
            "hostname": host,
            "last_heartbeat": now,
        }
    )
    path = pid_path(data_dir)

    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            running = read_running(data_dir, force_stale=force_stale)
            if running is None:
                continue
            if is_different_host(running):
                raise DifferentHostRunningError(running)
            if running.pid == me.pid:
                return me
            raise AlreadyRunningError(running)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        restrict_file_0600(path)
        _register(data_dir, me)
        return me

    running = read_running(data_dir, force_stale=force_stale)
    if running is not None and is_different_host(running):
        raise DifferentHostRunningError(running)
    raise AlreadyRunningError(running or me)


def update_details(data_dir: Path, updates: dict) -> None:
    """Atomically merge `updates` into this process's pidfile."""
    path = pid_path(data_dir)
    data = read_details(data_dir)
    if data.get("pid") != os.getpid():
        return
    merged = {**data, **updates, "last_heartbeat": time.time()}
    for attempt in range(5):
        try:
            atomic_write_secret(path, json.dumps(merged), mode=0o600)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def touch_heartbeat(data_dir: Path) -> None:
    """Refresh `last_heartbeat` in this process's pidfile (for NFS staleness detection)."""
    try:
        update_details(data_dir, {"last_heartbeat": time.time()})
    except OSError:
        pass


def release_pidfile(data_dir: Path) -> None:
    """Remove `data_dir`'s pidfile (and registry entry), if owned by this process."""
    path = pid_path(data_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data["pid"]) == os.getpid() and data.get("hostname") in (
            None,
            socket.gethostname(),
        ):
            path.unlink(missing_ok=True)
            registry_path(data_dir).unlink(missing_ok=True)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass


def _register(data_dir: Path, me: ServeProcess) -> None:
    """List `me` in the running-worker registry (`0o700` dir, `0o600` file)."""
    since = time.strftime("%b %d %H:%M", time.localtime(me.started_at))
    line = f"{me.pid}\t{me.started_at}\t{since}\t{Path(data_dir).resolve()}\n"
    path = registry_path(data_dir)
    try:
        ensure_dir_0700(sleap_home())
        ensure_dir_0700(path.parent)
        atomic_write_secret(path, line, mode=0o600)
    except OSError:
        pass


def list_running(*, force_stale: bool = False) -> List[Tuple[Path, ServeProcess]]:
    """Every live `serve` in the registry, as (data dir, process).

    Auto-prunes dead local PIDs and stale NFS heartbeats.
    """
    found = []
    try:
        entries = sorted(registry_dir().glob("*.run"))
    except OSError:
        return []
    for entry in entries:
        try:
            pid, started_at, _since, data_dir_str = (
                entry.read_text(encoding="utf-8").rstrip("\n").split("\t")
            )
            data_dir = Path(data_dir_str)
            details = read_details(data_dir)
            hostname = details.get("hostname")
            if hostname is not None and not isinstance(hostname, str):
                hostname = None
            process = ServeProcess(
                pid=int(pid), started_at=float(started_at), hostname=hostname
            )
        except (OSError, ValueError):
            entry.unlink(missing_ok=True)
            continue

        if is_different_host(process):
            if force_stale:
                entry.unlink(missing_ok=True)
                pid_path(data_dir).unlink(missing_ok=True)
                continue
            heartbeat = details.get("last_heartbeat")
            if isinstance(heartbeat, (int, float)) and (
                time.time() - float(heartbeat) > STALE_HEARTBEAT_SECS
            ):
                entry.unlink(missing_ok=True)
                pid_path(data_dir).unlink(missing_ok=True)
                continue
            found.append((data_dir, process))
        elif is_alive(process.pid, process.started_at):
            found.append((data_dir, process))
        else:
            entry.unlink(missing_ok=True)
            pid_path(data_dir).unlink(missing_ok=True)
    return found


def write_ready(path: Path, info: dict) -> None:
    """Report (atomically, `0o600`) that this `serve` child is listening."""
    atomic_write_secret(path, json.dumps(info), mode=0o600)


def serve_argv(
    *,
    host: str,
    port: int,
    blob_port: Optional[int],
    data_dir: Path,
    mounts: Sequence[str] = (),
    iroh: bool = False,
    metrics: bool = True,
    serve_folder: Optional[Path] = None,
    local_only: bool = False,
    network_scope: Optional[str] = None,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    base_data_dir: Optional[Path] = None,
    session_folders: Sequence[str] = (),
    save_folders: bool = False,
    no_auto_share_cwd: bool = False,
    relay_urls: Sequence[str] = (),
    relay_token: Optional[str] = None,
    allow_labels_domains: Sequence[str] = (),
    allow_dev_origin: bool = False,
    until_jobs_done: bool = False,
    idle_timeout: Optional[str] = None,
    max_lifetime: Optional[str] = None,
    persistent: bool = False,
    allow_remote_stop: Optional[bool] = None,
) -> List[str]:
    """Build the `serve` arguments that reproduce these options in a background child."""
    argv = ["serve", "--host", host, "--port", str(port), "--data-dir", str(data_dir)]
    if blob_port is not None:
        argv += ["--blob-port", str(blob_port)]
    for mount in mounts:
        argv += ["--mount", mount]
    for folder in session_folders:
        argv += ["--share", folder]
    if save_folders:
        argv.append("--save-folders")
    if no_auto_share_cwd:
        argv.append("--no-auto-share-cwd")
    if serve_folder is not None:
        argv += ["--serve-folder", str(serve_folder)]
    if worker_name is not None:
        argv += ["--worker-name", worker_name]
    if ephemeral:
        argv.append("--ephemeral")
    if base_data_dir is not None:
        argv += ["--trust-store-dir", str(base_data_dir)]

    # Network exposure scope
    scope = network_scope
    if scope is None:
        scope = "local" if (local_only or not iroh) else "remote"
    if scope == "local":
        argv.append("--local-only")
    elif scope == "lan":
        argv.append("--lan")
    elif scope == "remote":
        argv.append("--remote")

    for url in relay_urls:
        argv += ["--relay-url", url]
    if relay_token is not None:
        argv += ["--relay-token", relay_token]
    for dom in allow_labels_domains:
        argv += ["--allow-labels-domain", dom]
    if allow_dev_origin:
        argv.append("--allow-dev-origin")

    argv.append("--metrics" if metrics else "--no-metrics")

    if persistent:
        argv.append("--persistent")
    elif idle_timeout is not None:
        argv += ["--idle-timeout", idle_timeout]
    elif until_jobs_done:
        argv.append("--until-jobs-done")

    if max_lifetime is not None:
        argv += ["--max-lifetime", max_lifetime]
    if allow_remote_stop is True:
        argv.append("--allow-remote-stop")
    elif allow_remote_stop is False:
        argv.append("--no-allow-remote-stop")

    argv.append("--foreground")
    return argv


class DaemonStartError(RuntimeError):
    """A background `serve` child failed to come up."""

    def __init__(self, message: str, log_tail: str):
        self.log_tail = log_tail
        super().__init__(message)


def spawn_daemon(
    argv: Sequence[str],
    data_dir: Path,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_SECS,
) -> dict:
    """Start `sleap-connect <argv>` detached and wait until it reports ready.

    Strips `SLEAP_CONNECT_PAIR` from the child's environment (H3) and kills the
    child if it fails to report ready within `ready_timeout` (M3 — no orphans).
    """
    ensure_dir_0700(data_dir)
    ready = ready_path(data_dir)
    ready.unlink(missing_ok=True)
    log = log_path(data_dir)

    cmd = [
        sys.executable,
        "-c",
        "from sleap_connect.cli import cli; cli(prog_name='sleap-connect')",
        *argv,
        "--ready-file",
        str(ready),
    ]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    # Never leak invite secrets into background daemon or its child training jobs.
    env.pop("SLEAP_CONNECT_PAIR", None)

    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        popen_kwargs["start_new_session"] = True

    log_start = log.stat().st_size if log.exists() else 0
    with open(log, "ab", buffering=0) as log_file:
        restrict_file_0600(log)
        log_file.write(
            f"\n--- serve --background starting at {time.ctime()} ---\n".encode()
        )
        child = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            close_fds=True,
            **popen_kwargs,
        )

    deadline = time.monotonic() + ready_timeout
    while time.monotonic() < deadline:
        if ready.exists():
            info = json.loads(ready.read_text(encoding="utf-8"))
            ready.unlink(missing_ok=True)
            return info
        if child.poll() is not None:
            raise DaemonStartError(
                f"the worker exited during startup (exit code {child.returncode})",
                _read_log_tail(log, log_start),
            )
        time.sleep(_POLL_INTERVAL_SECS)

    # Kill orphan child on startup timeout (M3 remediation).
    try:
        child.terminate()
        try:
            child.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=2.0)
    except OSError:
        pass
    raise DaemonStartError(
        f"the worker (pid {child.pid}) didn't report ready within "
        f"{ready_timeout:.0f}s and was stopped",
        _read_log_tail(log, log_start),
    )


def _read_log_tail(log: Path, start: int) -> str:
    try:
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode(errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.strip().splitlines()[-_LOG_TAIL_LINES:])


def _try_graceful_rpc_shutdown(data_dir: Path, *, cancel_jobs: bool) -> bool:
    """Attempt a graceful `worker.shutdown` RPC over loopback using `admin.token`."""
    try:
        from sleap_connect.protocol_v1.jobs_cli import _call_worker

        replies = asyncio.run(
            _call_worker(data_dir, [("worker.shutdown", {"cancel_jobs": cancel_jobs})])
        )
        return bool(replies and replies[0].error is None)
    except BaseException:
        return False


def _wait_for_exit(
    proc: psutil.Process, running: ServeProcess, timeout: float
) -> bool:
    """Wait up to `timeout` seconds for `proc` to exit (treating zombies as exited).

    When a foreground/managed worker is spawned as a child of a supervisor (e.g.
    Desktop `sleap-app`) and stopped by a separate `sleap-connect stop` process,
    the exited worker stays in `STATUS_ZOMBIE` until its parent reaps it;
    `psutil.Process.wait()` alone would hang until timeout on POSIX.
    """
    deadline = time.monotonic() + timeout
    while True:
        if not is_alive(running.pid, running.started_at):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            proc.wait(timeout=min(_POLL_INTERVAL_SECS, remaining))
            return True
        except psutil.TimeoutExpired:
            continue
        except psutil.NoSuchProcess:
            return True


def stop_running(
    data_dir: Path,
    timeout: float = DEFAULT_STOP_TIMEOUT_SECS,
    *,
    cancel_jobs: bool = False,
    force_stale: bool = False,
) -> Optional[ServeProcess]:
    """Stop `data_dir`'s running `serve`, if any, and wait for it to exit.

    Tries a graceful loopback `worker.shutdown` RPC first when `cancel_jobs=True`
    or on Windows (so `--ephemeral` cleanup and store shutdown run cleanly even
    without POSIX SIGTERM), then falls back to SIGTERM (POSIX) or `terminate()`.
    """
    running = read_running(data_dir, force_stale=force_stale)
    if running is None:
        return None
    if is_different_host(running):
        raise DifferentHostRunningError(running)

    try:
        proc = psutil.Process(running.pid)
    except psutil.NoSuchProcess:
        pid_path(data_dir).unlink(missing_ok=True)
        registry_path(data_dir).unlink(missing_ok=True)
        return None

    # Graceful RPC shutdown for --cancel-jobs or Windows.
    if cancel_jobs or sys.platform == "win32":
        if _try_graceful_rpc_shutdown(data_dir, cancel_jobs=cancel_jobs):
            if _wait_for_exit(proc, running, min(timeout, 5.0)):
                return running

    if sys.platform == "win32":
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            return running
    else:
        try:
            os.kill(running.pid, signal.SIGTERM)
        except ProcessLookupError:
            return running

    if not _wait_for_exit(proc, running, timeout):
        raise TimeoutError(
            f"the worker (pid {running.pid}) did not exit within {timeout:.0f}s"
        )

    if sys.platform == "win32":
        from sleap_connect.protocol_v1.iroh_live import iroh_live_path, remove_iroh_live

        remove_iroh_live(iroh_live_path(data_dir))
        pid_path(data_dir).unlink(missing_ok=True)
        registry_path(data_dir).unlink(missing_ok=True)
    return running
