"""Background-process support for `sleap-connect serve` (`--daemonize` / `--stop`).

`serve --daemonize` re-executes `serve` as a fresh, fully detached child
process rather than `os.fork()`-ing the current one: forking a process that
may already hold threads (or, later, an event loop) is unsafe, and `fork`
doesn't exist on Windows at all. A clean re-exec works the same way on every
platform.

The parent then *blocks until the child is actually listening* — the child
writes a small "ready" file once `start_worker_server` has returned — so a
`serve --daemonize` that returns 0 means the worker really is up, and a
child that dies during startup (port already in use, bad --data-dir, ...)
surfaces as a non-zero exit plus the tail of its log, not as a silent
"started" followed by nothing listening.

Every `serve` (foreground or daemonized) also holds a pidfile under its
--data-dir, so two workers can never run against the same data dir at once —
they would share one SQLite job store and both try to reattach the same
running jobs on startup. The pidfile records the process's own start time
alongside its PID (the same PID-reuse guard as `jobs.process.is_alive`), so
a stale pidfile left by a crash or reboot is detected and cleared rather
than blocking the next start forever.

Each running `serve` is also listed in a per-user registry
(`~/.sleap-connect/running/`, one small file per --data-dir), so `sleap-connect
status` and the new-terminal reminder (`shell_hook.py`) can find every
running worker without knowing which --data-dir it was started with. The
registry file is a single tab-separated line, readable from plain shell.
"""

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

# How long `serve --daemonize` waits for the child to report ready. Generous:
# with --iroh, startup includes binding an iroh endpoint and reaching its
# relay, which can take several seconds on a slow or captive network.
DEFAULT_READY_TIMEOUT_SECS = 60.0

# How long `serve --stop` waits for the worker to exit after asking it to.
DEFAULT_STOP_TIMEOUT_SECS = 15.0

_POLL_INTERVAL_SECS = 0.1

# How many trailing lines of the child's log to show when startup fails.
_LOG_TAIL_LINES = 20


def pid_path(data_dir: Path) -> Path:
    """Where a running `serve` records its PID and start time."""
    return data_dir / "serve.pid"


def log_path(data_dir: Path) -> Path:
    """Where a daemonized `serve` writes its stdout/stderr."""
    return data_dir / "serve.log"


def sleap_home() -> Path:
    """Per-user sleap-connect state shared by every --data-dir.

    `~/.sleap-connect`, or `$SLEAP_CONNECT_HOME` if set (tests point it at a
    temporary folder so they never touch the real one). See `home.py`.
    """
    from sleap_connect.home import home_dir

    return home_dir()


def registry_dir() -> Path:
    """Where every running `serve` lists itself (see the module docstring)."""
    return sleap_home() / "running"


def registry_path(data_dir: Path) -> Path:
    """`data_dir`'s entry in the running-worker registry."""
    key = hashlib.sha256(str(Path(data_dir).resolve()).encode()).hexdigest()[:16]
    return registry_dir() / f"{key}.run"


def ready_path(data_dir: Path) -> Path:
    """Where a daemonized `serve` child reports it is listening."""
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


def read_running(data_dir: Path) -> Optional[ServeProcess]:
    """Return the live `serve` process for `data_dir`, if there is one.

    A pidfile whose process is gone (or whose PID now belongs to a different
    process, per the recorded start time) is stale: it is removed, and this
    returns None.

    When the pidfile was written by a *different* host (for example on a
    shared NFS ``$HOME`` across SLURM nodes), we cannot check its PID
    locally — return the recorded process untouched rather than clobbering
    a live worker's SQLite store.
    """
    path = pid_path(data_dir)
    try:
        data = json.loads(path.read_text())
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
        # Truncated or hand-edited — no way to tell what it referred to.
        path.unlink(missing_ok=True)
        return None

    if is_different_host(recorded):
        return recorded

    if is_alive(recorded.pid, recorded.started_at):
        return recorded
    path.unlink(missing_ok=True)
    registry_path(data_dir).unlink(missing_ok=True)
    return None


def read_details(data_dir: Path) -> dict:
    """The extra details a running `serve` recorded in its pidfile.

    Whatever `acquire_pidfile` was given (address, ports, ...); empty if
    there is no readable pidfile.
    """
    try:
        data = json.loads(pid_path(data_dir).read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def acquire_pidfile(data_dir: Path, details: Optional[dict] = None) -> ServeProcess:
    """Record the current process as `data_dir`'s running `serve`.

    Also lists it in the per-user running-worker registry.

    Args:
        data_dir: The worker's --data-dir.
        details: Extra JSON-able facts to record alongside the PID (shown
            by `sleap-connect status`, read back with `read_details`).

    Raises:
        DifferentHostRunningError: if another host holds this `--data-dir`.
        AlreadyRunningError: if another live `serve` already holds it.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    me = ServeProcess(
        pid=os.getpid(), started_at=psutil.Process().create_time(), hostname=host
    )
    payload = json.dumps(
        {
            **(details or {}),
            "pid": me.pid,
            "started_at": me.started_at,
            "hostname": host,
        }
    )
    path = pid_path(data_dir)

    # Two attempts: the first can only fail on an existing file, which is
    # either a live worker (raise) or stale (`read_running` removes it).
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            running = read_running(data_dir)
            if running is None:
                continue
            if is_different_host(running):
                raise DifferentHostRunningError(running)
            if running.pid == me.pid:
                return me
            raise AlreadyRunningError(running)
        with os.fdopen(fd, "w") as f:
            f.write(payload)
        _register(data_dir, me)
        return me

    # Lost a race with another starting worker between removal and re-create.
    running = read_running(data_dir)
    if running is not None and is_different_host(running):
        raise DifferentHostRunningError(running)
    raise AlreadyRunningError(running or me)


def update_details(data_dir: Path, updates: dict) -> None:
    """Add `updates` to the details in this process's pidfile.

    For facts only known once the worker is listening (the ports the OS
    actually bound). Does nothing if the pidfile isn't this process's.
    Written to a temporary file and swapped in, so a concurrent
    `read_running` never sees a half-written (and so "stale") file.
    """
    path = pid_path(data_dir)
    data = read_details(data_dir)
    if data.get("pid") != os.getpid():
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({**data, **updates}))
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows: a reader has the pidfile open for a moment.
            if attempt == 4:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def release_pidfile(data_dir: Path) -> None:
    """Remove `data_dir`'s pidfile (and registry entry), but only if it is
    this process's.
    """
    path = pid_path(data_dir)
    try:
        data = json.loads(path.read_text())
        if int(data["pid"]) == os.getpid() and data.get("hostname") in (
            None,
            socket.gethostname(),
        ):
            path.unlink(missing_ok=True)
            registry_path(data_dir).unlink(missing_ok=True)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass


def _register(data_dir: Path, me: ServeProcess) -> None:
    """List `me` in the running-worker registry.

    One tab-separated line — pid, start time (Unix seconds), start time as
    shown to people, data dir — so the shell reminder can read it with a
    plain `read` instead of a JSON parser. Best effort: a worker that can't
    write here still runs; it just isn't listed.
    """
    since = time.strftime("%b %d %H:%M", time.localtime(me.started_at))
    line = f"{me.pid}\t{me.started_at}\t{since}\t{Path(data_dir).resolve()}\n"
    path = registry_path(data_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(line)
        os.replace(tmp, path)
    except OSError:
        pass


def list_running() -> List[Tuple[Path, ServeProcess]]:
    """Every live `serve` in the registry, as (data dir, process).

    Entries whose process is gone (a crash, a reboot) are removed.
    """
    found = []
    try:
        entries = sorted(registry_dir().glob("*.run"))
    except OSError:
        return []
    for entry in entries:
        try:
            pid, started_at, _since, data_dir = (
                entry.read_text().rstrip("\n").split("\t")
            )
            details = read_details(Path(data_dir))
            hostname = details.get("hostname")
            if hostname is not None and not isinstance(hostname, str):
                hostname = None
            process = ServeProcess(
                pid=int(pid), started_at=float(started_at), hostname=hostname
            )
        except (OSError, ValueError):
            entry.unlink(missing_ok=True)
            continue
        if is_different_host(process) or is_alive(process.pid, process.started_at):
            found.append((Path(data_dir), process))
        else:
            entry.unlink(missing_ok=True)
    return found


def write_ready(path: Path, info: dict) -> None:
    """Report (atomically) that this `serve` child is listening."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(info))
    os.replace(tmp, path)


def serve_argv(
    *,
    host: str,
    port: int,
    blob_port: Optional[int],
    data_dir: Path,
    mounts: Sequence[str],
    iroh: bool,
    metrics: bool,
    serve_folder: Optional[Path] = None,
    local_only: bool = False,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    base_data_dir: Optional[Path] = None,
) -> List[str]:
    """Build the `serve` arguments that reproduce these options in a child."""
    argv = ["serve", "--host", host, "--port", str(port), "--data-dir", str(data_dir)]
    if blob_port is not None:
        argv += ["--blob-port", str(blob_port)]
    for mount in mounts:
        argv += ["--mount", mount]
    if serve_folder is not None:
        argv += ["--serve-folder", str(serve_folder)]
    if worker_name is not None:
        argv += ["--worker-name", worker_name]
    if ephemeral:
        argv.append("--ephemeral")
    if base_data_dir is not None:
        argv += ["--trust-store-dir", str(base_data_dir)]
    argv.append("--iroh" if iroh else "--no-iroh")
    argv.append("--metrics" if metrics else "--no-metrics")
    if local_only:
        argv.append("--local-only")
    argv.append("--foreground")
    return argv


class DaemonStartError(RuntimeError):
    """A daemonized `serve` child failed to come up."""

    def __init__(self, message: str, log_tail: str):
        self.log_tail = log_tail
        super().__init__(message)


def spawn_daemon(
    argv: Sequence[str],
    data_dir: Path,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_SECS,
) -> dict:
    """Start `sleap-connect <argv>` detached and wait until it reports ready.

    Args:
        argv: `serve` arguments, as built by `serve_argv`.
        data_dir: The child's --data-dir (holds its log and ready file).
        ready_timeout: Seconds to wait for the child to report ready.

    Returns:
        The child's ready info (pid, node_id, address, blob_port, ...).

    Raises:
        DaemonStartError: if the child exits before reporting ready, or
            doesn't report ready within `ready_timeout` (in which case it is
            left running — it may just be slow — and `serve --stop` stops it).
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    ready = ready_path(data_dir)
    ready.unlink(missing_ok=True)
    log = log_path(data_dir)

    # `-c` rather than `-m sleap_connect.cli`: running cli.py as `__main__` would
    # import it a second time (as `sleap_connect.cli`) the moment anything else
    # imports it.
    cmd = [
        sys.executable,
        "-c",
        "from sleap_connect.cli import cli; cli(prog_name='sleap-connect')",
        *argv,
        "--ready-file",
        str(ready),
    ]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    popen_kwargs: dict = {}
    if sys.platform == "win32":
        # CREATE_NO_WINDOW (not DETACHED_PROCESS): uv's venv trampoline
        # (`Scripts\python.exe`) spawns the real `python.exe` (CUI), which
        # allocates a blank visible Windows Terminal window when its parent
        # has DETACHED_PROCESS. CREATE_NO_WINDOW suppresses console creation
        # across the child tree while CREATE_NEW_PROCESS_GROUP detaches it
        # from the parent's Ctrl-C signals.
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        # Own session: no controlling terminal, so closing the terminal or
        # dropping the SSH session that launched it doesn't SIGHUP it.
        popen_kwargs["start_new_session"] = True

    log_start = log.stat().st_size if log.exists() else 0
    with open(log, "ab", buffering=0) as log_file:
        log_file.write(
            f"\n--- serve --daemonize starting at {time.ctime()} ---\n".encode()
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
            info = json.loads(ready.read_text())
            ready.unlink(missing_ok=True)
            return info
        if child.poll() is not None:
            raise DaemonStartError(
                f"the worker exited during startup (exit code {child.returncode})",
                _read_log_tail(log, log_start),
            )
        time.sleep(_POLL_INTERVAL_SECS)

    raise DaemonStartError(
        f"the worker (pid {child.pid}) didn't report ready within "
        f"{ready_timeout:.0f}s; it is still running and may just be slow",
        _read_log_tail(log, log_start),
    )


def _read_log_tail(log: Path, start: int) -> str:
    """The last few lines this run appended to `log`."""
    try:
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode(errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.strip().splitlines()[-_LOG_TAIL_LINES:])


def stop_running(
    data_dir: Path, timeout: float = DEFAULT_STOP_TIMEOUT_SECS
) -> Optional[ServeProcess]:
    """Stop `data_dir`'s running `serve`, if any, and wait for it to exit.

    On POSIX this sends SIGTERM, which `serve` handles as a clean shutdown
    (closing the job store, removing its iroh live-info file and pidfile).
    Running training jobs are not affected: they run in their own process
    sessions and are reattached by the next `serve`. Windows has no
    deliverable equivalent for a process with no console, so there it is
    terminated outright and its leftover state files are removed here.

    Returns:
        The process that was stopped, or None if none was running.

    Raises:
        TimeoutError: if it is still running after `timeout` seconds.
    """
    running = read_running(data_dir)
    if running is None:
        return None
    if is_different_host(running):
        raise DifferentHostRunningError(running)

    proc = psutil.Process(running.pid)
    if sys.platform == "win32":
        proc.terminate()
    else:
        os.kill(running.pid, signal.SIGTERM)

    try:
        proc.wait(timeout=timeout)
    except psutil.TimeoutExpired:
        raise TimeoutError(
            f"the worker (pid {running.pid}) did not exit within {timeout:.0f}s"
        ) from None

    if sys.platform == "win32":
        from sleap_connect.protocol_v1.iroh_live import iroh_live_path, remove_iroh_live

        remove_iroh_live(iroh_live_path(data_dir))
        pid_path(data_dir).unlink(missing_ok=True)
        registry_path(data_dir).unlink(missing_ok=True)
    return running
