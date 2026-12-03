"""Detached subprocess spawning, liveness checks, and reattach-on-restart.

The core idea: a job's ``sleap-nn`` subprocess must survive the worker
process itself dying or restarting (a training run can take hours; a worker
crash mid-run shouldn't kill the run too). This module provides:

- `spawn_detached`: starts a subprocess in its own session (immune to the
  worker's own signals/lifetime) with its stdout/stderr redirected to a log
  *file* rather than an in-process pipe — a pipe's read end only exists for
  the process that created it, but a file on disk can be tailed by anyone,
  including a brand new worker process after a restart. The command runs
  under `_exit_code_wrapper.py`, which records its exit code next to the
  log (`read_exit_code`) — the only way a *restarted* worker, no longer the
  job's parent, can tell whether it succeeded.
- `is_alive`: checks whether a recorded PID is still the *same* process we
  spawned (not a different process that happens to have recycled the PID),
  using the OS-reported process start time as a fingerprint.
- `reattach_all`: called once at worker startup, before accepting new jobs.
  Reconciles the job store's belief ("this job is running") against reality
  (is its subprocess actually still alive?).
- `send_stop_signal` / `send_cancel_signal`: graceful vs. hard job
  termination, matching the exact signal/process-group convention already
  established in `job_executor.py` (SIGINT for graceful stop, SIGTERM
  escalating to SIGKILL for hard cancel, `os.killpg` so distributed-worker
  child processes exit too, Windows fallback to `terminate()`/`kill()`) —
  reimplemented here with `asyncio` escalation instead of a thread, to match
  the rest of this module.

Does not touch `job_coordinator.py` / `job_executor.py` — wiring this into
actual job submission is a follow-up change.
"""

import asyncio
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import subprocess

import psutil

from sleap_connect.jobs.store import JobStore

# Grace period after SIGTERM before escalating to SIGKILL — matches
# job_executor.py's `_CANCEL_GRACE_SECS`.
_CANCEL_GRACE_SECS = 5

# asyncio only holds a *weak* reference to a task once nothing else does —
# a fire-and-forget task like the SIGKILL escalation below can be garbage
# collected mid-`sleep()` with no warning. Keep a strong reference here for
# its lifetime; the done-callback discards it once it finishes.
_background_tasks: set = set()

# How much clock skew to tolerate when comparing a process's recorded start
# time against its live-queried one. `psutil.Process.create_time()` has
# sub-second precision that can vary slightly by measurement method; this is
# generous enough to absorb that without being so loose it'd accept a
# different process that happened to start within the same second.
_START_TIME_TOLERANCE_SECS = 2.0

# How long `kill_job` waits for SIGKILLed processes to be gone before
# returning, so the CLI doesn't report a job ended while it's still exiting.
_KILL_WAIT_SECS = 3.0

_EXIT_CODE_WRAPPER = Path(__file__).with_name("_exit_code_wrapper.py")


# How often `JobProcess.wait` checks whether the job has exited.
_POLL_INTERVAL_SECS = 0.2


class JobProcess:
    """A spawned job, watched by polling rather than through asyncio.

    asyncio's subprocess transport kills a child that's still running when
    the transport is torn down, which on Linux happens when the worker's
    process exits: every `serve` restart killed the job's wrapper (leaving
    sleap-nn running orphaned, and the next worker finding the job "lost").
    A plain `subprocess.Popen` never kills its child, so the job outlives the
    worker and is reattached by the next one, as intended.

    Offers the part of `asyncio.subprocess.Process` the worker uses: `pid`,
    `returncode`, `await wait()` and `kill()`.
    """

    def __init__(self, popen: subprocess.Popen):
        self._popen = popen

    @property
    def pid(self) -> int:
        return self._popen.pid

    @property
    def returncode(self) -> Optional[int]:
        """The exit code once the job has exited, else None."""
        return self._popen.poll()

    async def wait(self) -> int:
        """Wait for the job to exit and return its exit code."""
        while self._popen.poll() is None:
            await asyncio.sleep(_POLL_INTERVAL_SECS)
        return self._popen.returncode

    def kill(self) -> None:
        """Kill the job's top process and reap it, so no zombie is left."""
        self._popen.kill()
        self._popen.wait()


# Allowlist of safe environment variable names/prefixes inherited by detached
# job subprocesses (C2 remediation: prevents leaking AWS_*, HF_TOKEN,
# WANDB_API_KEY, SLEAP_CONNECT_PAIR, SSH_*, etc. into training jobs).
_SAFE_ENV_EXACT = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TMPDIR",
        "TEMP",
        "TMP",
        "TERM",
        "TZ",
        "VIRTUAL_ENV",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONUNBUFFERED",
        "PYTHONIOENCODING",
        "PYTHONHOME",
        "SYSTEMROOT",
        "COMSPEC",
        "PATHEXT",
        "WINDIR",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMW6432",
        "USERNAME",
        "COMPUTERNAME",
        "SYSTEMDRIVE",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "WANDB_MODE",
        "WANDB_PROJECT",
        "WANDB_ENTITY",
        "WANDB_DIR",
        "WANDB_BASE_URL",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "HF_ENDPOINT",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "TORCH_HOME",
        "MPLCONFIGDIR",
        "KMP_DUPLICATE_LIB_OK",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    }
)
_SAFE_ENV_PREFIXES = (
    "LC_",
    "CUDA_",
    "NVIDIA_",
    "NCCL_",
    "CUDNN_",
    "TORCH_",
    "PYTORCH_",
    "OMP_",
    "MKL_",
    "OPENBLAS_",
    "NUMEXPR_",
    "CONDA_",
    "UV_",
    "XDG_",
    "DYLD_",
    "SLURM_",
    "PBS_",
)
# Sensitive credentials blocked even when they match a broad allowlisted prefix
# (e.g. `UV_PUBLISH_TOKEN`, `UV_INDEX_*_PASSWORD`, `UV_AUTH_*`).
_BLOCKED_ENV_EXACT = frozenset(
    {
        "UV_PUBLISH_TOKEN",
        "UV_PUBLISH_PASSWORD",
        "UV_PUBLISH_USERNAME",
        "UV_GITHUB_TOKEN",
    }
)
_BLOCKED_ENV_PREFIXES = (
    "UV_AUTH_",
    "UV_PUBLISH_",
)
_BLOCKED_ENV_SUFFIXES = (
    "_TOKEN",
    "_PASSWORD",
    "_PASSWD",
    "_SECRET",
    "_API_KEY",
    "_PRIVATE_KEY",
    "_CREDENTIALS",
)


def _is_blocked_env_key(upper: str) -> bool:
    return (
        upper in _BLOCKED_ENV_EXACT
        or any(upper.startswith(prefix) for prefix in _BLOCKED_ENV_PREFIXES)
        or any(upper.endswith(suffix) for suffix in _BLOCKED_ENV_SUFFIXES)
    )


def scrub_job_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Filter environment variables to a safe allowlist for job subprocesses."""
    source = os.environ if base_env is None else base_env
    safe: Dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if _is_blocked_env_key(upper):
            continue
        if upper in _SAFE_ENV_EXACT or any(
            upper.startswith(prefix) for prefix in _SAFE_ENV_PREFIXES
        ):
            safe[key] = value
    return safe


def exit_code_path(log_path: Union[str, Path]) -> Path:
    """Where a job's exit code is recorded, next to its log file."""
    return Path(log_path).with_suffix(".exit")


def read_exit_code(log_path: Union[str, Path]) -> Optional[int]:
    """The recorded exit code of the job logging to `log_path`, if it has
    exited and recorded one (see `_exit_code_wrapper.py`).
    """
    try:
        return int(exit_code_path(log_path).read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


async def spawn_detached(
    cmd: Sequence[str],
    *,
    job_id: str,
    store: JobStore,
    log_path: Union[str, Path],
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
) -> JobProcess:
    """Spawn a job's subprocess, detached, and record it in the job store.

    The subprocess is started in its own session (`start_new_session=True`
    — POSIX `setsid`-equivalent) so it isn't tied to the worker's own
    process group and survives the worker exiting. Its combined
    stdout/stderr are redirected to `log_path` rather than a pipe, so the
    job's output remains readable (e.g. by `reattach_all` or a `job.log`
    tailer) even after the spawning worker process is gone.

    Records `pid` / the subprocess's own start time / `log_path` on the job
    via `store.set_process_info` immediately after spawning, before the
    caller awaits it — if the *worker* dies between spawn and that call
    landing, `reattach_all` has nothing to find, and the job is correctly
    treated as lost rather than silently orphaned with no record at all.
    But if the *worker survives* and `set_process_info` itself fails (e.g. a
    transient SQLite error), the subprocess is already running and we have
    no other way to find it later — so that case kills the just-spawned
    process before re-raising, rather than leaving an orphan that
    `reattach_all` can never discover.

    Args:
        cmd: Full command to execute (e.g. ``["sleap-nn", "train", ...]``).
        job_id: The job this subprocess belongs to. Must already exist in
            `store`.
        store: The JobStore to record process info in.
        log_path: Where to redirect the subprocess's stdout/stderr.
        cwd: Working directory for the subprocess.
        env: Environment variables for the subprocess.

    Returns:
        The spawned job (`JobProcess`).
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exit_path = exit_code_path(log_path)
    exit_path.unlink(missing_ok=True)

    popen_kwargs: dict = {}
    if sys.platform == "win32":
        # `start_new_session=True` is ignored on Windows; CREATE_NO_WINDOW +
        # CREATE_NEW_PROCESS_GROUP avoids blank console popups and keeps jobs
        # alive if the worker exits.
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        popen_kwargs["start_new_session"] = True

    effective_env = scrub_job_env() if env is None else env

    with open(log_path, "ab", buffering=0) as log_file:
        # Popen, not asyncio's subprocess support: see `JobProcess`.
        process = JobProcess(
            subprocess.Popen(
                [sys.executable, str(_EXIT_CODE_WRAPPER), str(exit_path), "--", *cmd],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=effective_env,
                **popen_kwargs,
            )
        )
    # `log_file` is closed here in the parent, but the child received its own
    # dup'd file descriptor at spawn time (standard POSIX/Windows subprocess
    # semantics) and keeps writing to it independently.

    try:
        started_at = psutil.Process(process.pid).create_time()
    except psutil.NoSuchProcess:
        # Already exited: a command that ends at once (an immediate error, or
        # a test's no-op). On Windows its PID is gone straight away (POSIX
        # keeps a zombie until it's waited on). Nothing is left to orphan,
        # and the caller's wait() still reports its exit status, so record it
        # and carry on rather than failing the job with a misleading error.
        started_at = time.time()
    try:
        await store.set_process_info(job_id, process.pid, started_at, str(log_path))
    except Exception:
        logging.warning(
            f"[jobs] Failed to record process info for job {job_id} "
            f"(pid {process.pid}) — killing the just-spawned process to "
            f"avoid an untracked orphan"
        )
        try:
            process.kill()
        except ProcessLookupError:
            pass
        raise

    return process


def is_alive(pid: int, started_at: float) -> bool:
    """Check whether `pid` is still the same process recorded at `started_at`.

    A bare `pid` existence check isn't enough: PIDs get reused by the OS, so
    an old, long-dead job's PID could now belong to an unrelated process. We
    additionally compare the process's own reported start time (recorded at
    spawn time in `spawn_detached`) to rule that out.

    Args:
        pid: The process ID to check.
        started_at: The process's recorded start time (`psutil.Process.
            create_time()` at spawn time).

    Returns:
        True if a process with this PID exists, we can read its start time,
        and that start time matches (within `_START_TIME_TOLERANCE_SECS`);
        False otherwise — including when the PID exists but now belongs to
        a different user's process we don't have permission to inspect
        (`psutil.AccessDenied`), plausible on a shared multi-user machine
        after PID reuse. We can't confirm it's ours, so treat it the same as
        "not alive" rather than letting the exception propagate — this is
        called in a loop by `reattach_all` over every "running" job, and one
        permission error shouldn't abort reconciling the rest.
    """
    try:
        proc = psutil.Process(pid)
        actual_started_at = proc.create_time()
        # An exited process nobody has reaped yet (no longer this worker's
        # child, and a container's init may never reap it) has finished.
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False

    return abs(actual_started_at - started_at) <= _START_TIME_TOLERANCE_SECS


async def reattach_all(store: JobStore) -> Dict[str, str]:
    """Reconcile the job store against reality at worker startup.

    For every job the store believes is still "running": if its recorded
    subprocess is genuinely still alive, leave it running (the caller is
    expected to resume tailing its `log_path` for progress — this function
    only determines the *true* state, it doesn't re-establish log tailing
    itself). If not — the worker crashed, or the machine rebooted, and the
    job's subprocess died with it despite being detached — mark the job
    "failed" so it doesn't sit "running" forever with nothing actually
    running behind it.

    Call this once, before the worker starts accepting new job submissions.

    Args:
        store: The JobStore to reconcile.

    Returns:
        A dict of ``{job_id: outcome}`` for every job that was "running",
        where outcome is one of ``"reattached"`` (still running),
        ``"exited"`` (finished while no worker was running, with a recorded
        exit code — still stored as "running", for the caller to finalize
        from `read_exit_code`), or ``"marked_failed"``.
    """
    outcomes: Dict[str, str] = {}

    for record in await store.list_jobs():
        if record.state != "running":
            continue

        if (
            record.pid is not None
            and record.process_started_at is not None
            and is_alive(record.pid, record.process_started_at)
        ):
            outcomes[record.job_id] = "reattached"
            continue

        if record.log_path is not None and read_exit_code(record.log_path) is not None:
            outcomes[record.job_id] = "exited"
            continue

        await store.update_state(
            record.job_id,
            "failed",
            error=(
                "worker restarted and this job's subprocess was no longer "
                "running (crash, reboot, or the process was otherwise lost)"
            ),
        )
        outcomes[record.job_id] = "marked_failed"

    return outcomes


def send_stop_signal(pid: int) -> None:
    """Ask a job's process group to stop gracefully (SIGINT; terminate() on Windows).

    Mirrors `job_executor.py`'s `stop_running_job` exactly — same signal
    choice, same `os.killpg` (so distributed-worker child processes exit
    alongside the main one, allowing sleap-nn to save a checkpoint), same
    Windows fallback.

    Args:
        pid: PID of the job's subprocess (the process group leader, since
            it was spawned with `start_new_session=True`).
    """
    try:
        if sys.platform == "win32":
            for proc in _windows_job_processes(pid):
                proc.terminate()
        else:
            pgid = os.getpgid(pid)
            logging.info(f"Sending SIGINT to process group {pgid} (graceful stop)")
            os.killpg(pgid, signal.SIGINT)
    except (ProcessLookupError, psutil.NoSuchProcess):
        pass


def send_cancel_signal(pid: int, started_at: Optional[float] = None) -> None:
    """Hard-cancel a job's process group (SIGTERM, escalating to SIGKILL).

    Guards against PID reuse up front when `started_at` is provided, and
    passes the effective start time into `_escalate_to_sigkill` so leftovers
    in the group can still be cleaned up without signalling a reused PID.
    """
    try:
        if started_at is not None and not is_alive(pid, started_at):
            return
        if sys.platform == "win32":
            for proc in _windows_job_processes(pid):
                proc.kill()
            return

        pgid = os.getpgid(pid)
        effective_started_at = (
            started_at if started_at is not None else psutil.Process(pid).create_time()
        )
        logging.info("Sending SIGTERM to process group %d (hard cancel)", pgid)
        os.killpg(pgid, signal.SIGTERM)
        task = asyncio.create_task(_escalate_to_sigkill(pid, effective_started_at))
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
    except (ProcessLookupError, psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def _windows_job_processes(pid: int) -> list:
    """The job's own processes under its `_exit_code_wrapper` (Windows has
    no process groups to signal). Falls back to `pid` itself if it has no
    children, e.g. it already exited them.
    """
    wrapper = psutil.Process(pid)
    return wrapper.children(recursive=True) or [wrapper]


async def _escalate_to_sigkill(pid: int, started_at: float) -> None:
    await asyncio.sleep(_CANCEL_GRACE_SECS)
    # Every process left in the job's group, not just the wrapper: the
    # wrapper exits as soon as sleap-nn's main process does, and a child of
    # it that outlived SIGTERM (a data-loader or DDP worker) would otherwise
    # be left running, holding the GPU.
    survivors = job_processes(pid, started_at)
    if survivors:
        logging.warning(
            f"{len(survivors)} process(es) of process group {pid} did not exit "
            f"after SIGTERM ({_CANCEL_GRACE_SECS}s), escalating to SIGKILL"
        )
    for proc in survivors:
        try:
            proc.kill()
        except psutil.Error:
            pass


def job_processes(pid: int, started_at: float) -> List[psutil.Process]:
    """The live processes of the job whose wrapper is `pid`, started at
    `started_at` (as recorded by `spawn_detached`).

    On POSIX, every process in the job's process group (its ID is the
    wrapper's PID: the job was spawned in its own session), including any
    left behind after the wrapper itself exited. Guarded against PID reuse:
    if `pid` now belongs to a different process, the OS can't have reused it
    while the job's group still existed, so the job is gone and this returns
    []. Processes started before the job are never counted.

    On Windows (no process groups), the wrapper and its descendants, while
    the wrapper is alive.
    """
    if sys.platform == "win32":
        if not is_alive(pid, started_at):
            return []
        try:
            wrapper = psutil.Process(pid)
            return [wrapper, *wrapper.children(recursive=True)]
        except psutil.Error:
            return []

    try:
        leader = psutil.Process(pid)
        if (
            leader.status() != psutil.STATUS_ZOMBIE
            and abs(leader.create_time() - started_at) > _START_TIME_TOLERANCE_SECS
        ):
            return []  # PID reused: not our job
    except psutil.NoSuchProcess:
        pass  # wrapper gone; members of its group may not be
    except psutil.AccessDenied:
        return []

    members = []
    for proc in psutil.process_iter():
        try:
            if (
                os.getpgid(proc.pid) == pid
                and proc.status() != psutil.STATUS_ZOMBIE
                and proc.create_time() >= started_at - _START_TIME_TOLERANCE_SECS
            ):
                members.append(proc)
        except (OSError, psutil.Error):
            continue
    return members


def kill_job(pid: int, started_at: float) -> int:
    """End a job's processes without a worker: SIGTERM, then SIGKILL whatever
    is left after `_CANCEL_GRACE_SECS`. Blocking; for the CLI.

    Uses `job_processes`, so a reused PID is never signalled.

    Returns:
        How many of the job's processes were still running.
    """
    procs = job_processes(pid, started_at)
    for proc in procs:
        try:
            proc.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=_CANCEL_GRACE_SECS)
    # Anything that outlived SIGTERM, or was started while it was sent.
    survivors = [*alive, *job_processes(pid, started_at)]
    for proc in survivors:
        try:
            proc.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(survivors, timeout=_KILL_WAIT_SECS)
    return len(procs)
