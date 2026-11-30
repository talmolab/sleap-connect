"""Helpers for `serve --managed`, the worker SLEAP Desktop runs and supervises.

- `pid_alive`: whether a process still exists (for `--parent-pid`).
- The GPU hold: while the desktop app runs a training or inference job on
  this computer, it writes `gpu_lock_path(data_dir)` as
  `{"pid": int, "kind": "training"|"inference", "started_at": unix_seconds}`.
  While that file names a live process, the managed worker doesn't start
  queued jobs. A missing, unreadable or malformed file, or a dead pid, means
  no hold.
"""

import json
import os
import stat
from pathlib import Path
from typing import Optional

import psutil

# Bumped when the contract with SLEAP Desktop changes (`status --json`).
MANAGED_API_VERSION = 1

GPU_LOCK_FILENAME = "gpu_hold.json"

# How often a held job re-checks whether it may start.
GPU_HOLD_POLL_SECS = 1.0

GPU_HOLD_DETAIL = "Waiting for a local job on this computer to finish"

# The lock is a few dozen bytes of JSON; anything bigger isn't one.
GPU_LOCK_MAX_BYTES = 4096

# A process started more than this after a lock's `started_at`, or after the
# create time recorded for `--parent-pid`, is a different process that reused
# the pid.
PID_REUSE_TOLERANCE_SECS = 2.0


def pid_alive(pid: Optional[int]) -> bool:
    """Whether process `pid` still exists.

    POSIX: `kill(pid, 0)` semantics, where a process we may not signal
    (EPERM) still counts as alive. Windows: `OpenProcess` and its exit code.
    Both through psutil. A zombie counts as gone. For a reused pid, see
    `same_process_alive`.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        if not psutil.pid_exists(pid):
            return False
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, OSError):
        return True


def process_create_time(pid: Optional[int]) -> Optional[float]:
    """When process `pid` started (unix seconds), or None if unknown/gone."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return None


def same_process_alive(pid: Optional[int], create_time: Optional[float]) -> bool:
    """Whether `pid` is alive and still the process that started at
    `create_time` (if known): a reused pid counts as gone.
    """
    if not pid_alive(pid):
        return False
    if create_time is None:
        return True
    now = process_create_time(pid)
    if now is None:
        return True  # Alive but its start time isn't readable: trust the pid.
    return abs(now - create_time) <= PID_REUSE_TOLERANCE_SECS


def _read_small_regular_file(path: Path) -> Optional[bytes]:
    """The bytes of `path` if it's a small regular file.

    Never follows a symlink and never blocks: a FIFO or device at the path
    reads as None.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size > GPU_LOCK_MAX_BYTES:
        return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        # Swapped for something else between lstat and open?
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size > GPU_LOCK_MAX_BYTES:
            return None
        return os.read(fd, GPU_LOCK_MAX_BYTES + 1)[: GPU_LOCK_MAX_BYTES + 1]
    except OSError:
        return None
    finally:
        os.close(fd)


def gpu_lock_path(data_dir: Path) -> Path:
    """Where SLEAP Desktop writes its GPU hold for the worker on `data_dir`."""
    # Resolve the folder only: a symlink at the lock path itself must stay a
    # symlink (it means "no hold"), not be followed.
    return Path(data_dir).expanduser().resolve() / GPU_LOCK_FILENAME


def read_gpu_hold(path: Optional[Path]) -> Optional[dict]:
    """The hold recorded at `path` if it names a live process, else None.

    Only a small regular file counts (not a symlink, FIFO or device). A
    holder process that started after the lock's `started_at` reused a dead
    holder's pid, so the lock is stale.
    """
    if path is None:
        return None
    raw = _read_small_regular_file(Path(path))
    if raw is None or len(raw) > GPU_LOCK_MAX_BYTES:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    pid = data.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool):
        return None
    if not pid_alive(pid):
        return None
    started_at = data.get("started_at")
    if isinstance(started_at, (int, float)) and not isinstance(started_at, bool):
        created = process_create_time(pid)
        if created is not None and created > started_at + PID_REUSE_TOLERANCE_SECS:
            return None
    return data


def gpu_hold_active(path: Optional[Path]) -> bool:
    return read_gpu_hold(path) is not None
