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
from pathlib import Path
from typing import Optional

import psutil

# Bumped when the contract with SLEAP Desktop changes (`status --json`).
MANAGED_API_VERSION = 1

GPU_LOCK_FILENAME = "gpu_hold.json"

# How often a held job re-checks whether it may start.
GPU_HOLD_POLL_SECS = 1.0

GPU_HOLD_DETAIL = "Waiting for a local job on this computer to finish"


def pid_alive(pid: Optional[int]) -> bool:
    """Whether process `pid` still exists.

    POSIX: `kill(pid, 0)` semantics, where a process we may not signal
    (EPERM) still counts as alive. Windows: `OpenProcess` and its exit code.
    Both through psutil. A zombie counts as gone. A reused pid is an
    accepted risk.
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


def gpu_lock_path(data_dir: Path) -> Path:
    """Where SLEAP Desktop writes its GPU hold for the worker on `data_dir`."""
    return (Path(data_dir).expanduser() / GPU_LOCK_FILENAME).resolve()


def read_gpu_hold(path: Optional[Path]) -> Optional[dict]:
    """The hold recorded at `path` if it names a live process, else None."""
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    pid = data.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool):
        return None
    return data if pid_alive(pid) else None


def gpu_hold_active(path: Optional[Path]) -> bool:
    return read_gpu_hold(path) is not None
