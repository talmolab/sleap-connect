"""The per-user sleap-connect folder (`~/.sleap/connect`), and importing the old ones.

sleap-connect keeps the worker's identity, paired devices, shared folders, jobs
and logs (under `protocol_v1/`), the running-worker registry (`running/`), the
shell reminder scripts (`shell/`) and the legacy commands' `config.toml` in one
folder. It lives in the shared per-user SLEAP folder, next to the other tools:

    ~/.sleap/            root ($SLEAP_HOME moves it)
      <version>/         legacy SLEAP (<= 1.6): never touched
      models/            sleap-nn's model cache
      connect/           this folder ($SLEAP_CONNECT_HOME moves it)
      app/               the SLEAP desktop app

The layout is specified in sleap-io's docs (`docs/sleap-home.md`, module
`sleap_io.home`). sleap-connect does not depend on sleap-io, so the constants
below are a copy of that spec; `tests/test_home.py` checks them against the
table there and, when sleap-io is installed, against `sleap_io.home` itself.

Before this layout the folder was `~/.sleap-connect`, and before the rename
`~/.sleap-rtc`. `migrate_legacy_home` imports the newest of those the first time
sleap-connect runs:

- A single rename on one file system moves it, so an interruption leaves either
  the old or the new state, and of two processes starting at once only one can
  move it (the other sees the result).
- An existing `~/.sleap/connect` always wins: nothing is merged or overwritten.
- With `$SLEAP_HOME` or `$SLEAP_CONNECT_HOME` set, nothing is imported, linked or
  used from the old locations.
- While a worker started from the old folder still runs, or when the rename
  fails (another disk, a file held open on Windows), the old folder stays in use
  (`home_dir` returns it) and the import is tried again next time.
- Afterwards the old name becomes a link to the new folder (a symlink on
  macOS/Linux, a directory junction on Windows), so absolute paths recorded
  before the move (job logs in `jobs.sqlite`, the shell reminder, older
  sleap-app versions reading `~/.sleap-connect/config.toml`) keep working.
- Nothing is ever deleted, and legacy SLEAP's own folders in `~/.sleap` are
  never touched.
"""

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

# ---- the layout (copy of sleap-io's docs/sleap-home.md; keep in step) ----

LAYOUT_VERSION = 1
ROOT_DIR_NAME = ".sleap"
ROOT_ENV = "SLEAP_HOME"
DIR_NAME = "connect"
APP_DIR_NAME = "app"
SENSITIVE_FOLDERS = (DIR_NAME, APP_DIR_NAME)
# Older per-user folders, newest first.
LEGACY_DIR_NAMES = (".sleap-connect", ".sleap-rtc")
APP_LEGACY_DIR_NAMES = (".sleap-app",)

# Points this folder elsewhere (tests use a temporary one). The old name is
# still accepted.
HOME_ENV = "SLEAP_CONNECT_HOME"
LEGACY_HOME_ENV = "SLEAP_RTC_HOME"

# Written into the old folder just before it is moved (so it moves with it):
# the old paths that should become links to the new folder. Removed once done.
IMPORT_MARKER = ".imported-from.json"

# Secret files re-tightened to 0600 after an import (relative to the folder).
_SECRET_FILES = ("protocol_v1/identity.json", "protocol_v1/admin.token")


def env_flag(name: str) -> Optional[str]:
    """`$SLEAP_CONNECT_<name>`, or the old `$SLEAP_RTC_<name>`, if set."""
    return os.environ.get(f"SLEAP_CONNECT_{name}") or os.environ.get(
        f"SLEAP_RTC_{name}"
    )


class HomeBlockedError(RuntimeError):
    """Something that isn't a folder is where an override puts this folder."""


def env_path(name: str) -> Optional[Path]:
    """The folder an environment variable names; None if it's unset or blank."""
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def _override() -> Optional[Path]:
    """This folder itself, if its own variable is set (not `$SLEAP_HOME`)."""
    return env_path(HOME_ENV) or env_path(LEGACY_HOME_ENV)


def _active_override() -> Optional[str]:
    """The variable that decides where this folder is, if one is set.

    While one is (`$SLEAP_HOME` included, whatever its value), the old folders
    are neither imported, linked nor used.
    """
    for name in (HOME_ENV, LEGACY_HOME_ENV, ROOT_ENV):
        if env_path(name) is not None:
            return name
    return None


def sleap_root() -> Path:
    """The shared per-user SLEAP folder: `$SLEAP_HOME`, else `~/.sleap`."""
    return env_path(ROOT_ENV) or Path.home() / ROOT_DIR_NAME


def default_home_dir() -> Path:
    """Where this folder lives once imported: `<sleap_root()>/connect`."""
    return sleap_root() / DIR_NAME


def app_dir() -> Path:
    """The SLEAP desktop app's folder (`<sleap_root()>/app`), for exclusion lists."""
    return sleap_root() / APP_DIR_NAME


def legacy_home_dirs() -> List[Path]:
    """The old folders (`~/.sleap-connect`, `~/.sleap-rtc`), newest first."""
    return [Path.home() / name for name in LEGACY_DIR_NAMES]


def _is_link(path: Path) -> bool:
    """A symlink, or (Windows) a directory junction."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    tag = getattr(st, "st_reparse_tag", 0)
    return tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _is_empty_dir(path: Path) -> bool:
    try:
        return path.is_dir() and not any(path.iterdir())
    except OSError:
        return False


def _in_the_way(new: Path) -> Optional[Path]:
    """Something that isn't a folder where the layout needs one, if any."""
    for p in (new.parent, new):
        if os.path.lexists(p) and not p.is_dir():
            return p
    return None


def _source(new: Path) -> Optional[Path]:
    """The newest old folder that still holds the state (not a link to `new`)."""
    for old in legacy_home_dirs():
        if old.is_dir() and not _same(old, new):
            return old
    return None


def home_dir() -> Path:
    """This folder: `$SLEAP_CONNECT_HOME`, else `$SLEAP_HOME/connect`, else
    `~/.sleap/connect`.

    With neither variable set, and while an old folder is still waiting to be
    imported (see `migrate_legacy_home`), that old folder is returned instead, so
    a worker started from it, and every command talking to that worker, keep using
    it. If something that isn't a folder blocks `~/.sleap/connect`, the old folder
    (or, with none, `~/.sleap-connect`) is used.
    """
    override = _override()
    if override is not None:
        return override
    new = default_home_dir()
    if _active_override() is not None:
        return new
    if _in_the_way(new) is not None:
        return _source(new) or legacy_home_dirs()[0]
    if new.is_dir() and not _is_empty_dir(new):
        return new
    return _source(new) or new


def check_override() -> None:
    """Raise `HomeBlockedError` if an override points somewhere that can't be a
    folder. (Without one, `home_dir` falls back to the old name instead.)
    """
    name = _active_override()
    if name is None:
        return
    folder = home_dir()
    for p in (folder, *folder.parents):
        if os.path.isdir(p):
            return
        if os.path.lexists(p):
            raise HomeBlockedError(
                f"{p} is not a folder, so sleap-connect can't keep its settings in "
                f"{folder} (set by ${name}). Move it aside or change ${name}."
            )


def ensure_home_dir() -> Path:
    """Create `home_dir()` with owner-only `0o700` permissions on POSIX.

    A missing `~/.sleap` is created with default permissions: it also holds
    legacy SLEAP's preferences and the model cache, which aren't secret.

    Raises:
        HomeBlockedError: An override puts it where it can't be created.
    """
    check_override()
    p = home_dir()
    p.mkdir(parents=True, exist_ok=True)
    _chmod(p, 0o700)
    return p


def _chmod(path: Path, mode: int) -> None:
    if sys.platform == "win32":
        return
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def pending_migration() -> bool:
    """Whether an old folder is waiting to be imported into `~/.sleap/connect`."""
    if _active_override() is not None:
        return False
    new = default_home_dir()
    if _in_the_way(new) is not None:
        return False
    if new.is_dir() and not _is_empty_dir(new):
        return False
    return _source(new) is not None


def _running_worker(folder: Path) -> Optional[int]:
    """The pid of a live worker whose data dir is inside `folder`, if any."""
    from sleap_connect.path_containment import is_within
    from sleap_connect.protocol_v1 import daemon

    data_dirs = [folder / "protocol_v1"]
    try:
        entries = sorted((folder / "running").glob("*.run"))
    except OSError:
        entries = []
    for entry in entries:
        try:
            data_dir = Path(
                entry.read_text(encoding="utf-8").rstrip("\n").split("\t")[3]
            )
        except (OSError, IndexError):
            continue
        if is_within(data_dir, folder) and data_dir not in data_dirs:
            data_dirs.append(data_dir)
    for data_dir in data_dirs:
        running = daemon.read_running(data_dir)
        if running is not None:
            return running.pid
    return None


def make_dir_link(link: Path, target: Path) -> bool:
    """Make `link` point at the folder `target`; False if that isn't possible.

    A symlink on macOS/Linux. On Windows a directory junction, which (unlike a
    symlink) needs no special rights.
    """
    try:
        if sys.platform == "win32":
            try:
                import _winapi

                _winapi.CreateJunction(str(target), str(link))
            except (ImportError, AttributeError):
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                    check=True,
                    capture_output=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        else:
            link.symlink_to(target, target_is_directory=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def _finish_import(new: Path) -> None:
    """The steps after the move. Safe to repeat: an interrupted import finishes
    the next time sleap-connect starts.
    """
    marker = new / IMPORT_MARKER
    try:
        old_paths = json.loads(marker.read_text(encoding="utf-8"))["link"]
    except FileNotFoundError:
        return
    except (OSError, ValueError, KeyError, TypeError):
        old_paths = []

    _chmod(new, 0o700)
    for rel in _SECRET_FILES:
        if (new / rel).is_file():
            _chmod(new / rel, 0o600)
    try:
        for entry in (new / "running").glob("*.run"):
            _chmod(entry, 0o600)
    except OSError:
        pass

    for raw in old_paths:
        old = Path(raw)
        if not os.path.lexists(old):
            make_dir_link(old, new)

    # The shell reminder's startup-file block names the old folder's path.
    try:
        from sleap_connect.protocol_v1 import shell_hook

        shell_hook.repoint_blocks()
    except OSError:
        pass

    try:
        marker.unlink()
    except OSError:
        pass


def migrate_legacy_home() -> Optional[str]:
    """Import `~/.sleap-connect` (or `~/.sleap-rtc`) into `~/.sleap/connect`, once.

    Returns:
        A line to tell the user, or None if there was nothing to say. When the
        import has to wait (a worker still runs from the old folder, the rename
        failed, something is in the way), the line says why; `home_dir` keeps
        returning the old folder until it succeeds.
    """
    if _active_override() is not None:
        check_override()
        return None
    new = default_home_dir()
    blocker = _in_the_way(new)
    if blocker is not None:
        return (
            f"{blocker} is not a folder, so sleap-connect keeps its settings in "
            f"{home_dir()}. Move it aside to use {new}."
        )
    if new.is_dir() and not _is_empty_dir(new):
        _finish_import(new)
        return None

    src = _source(new)
    if src is None:
        return None

    pid = _running_worker(src)
    if pid is not None:
        return (
            f"A worker started from {src} is still running (pid {pid}); "
            f"sleap-connect keeps using that folder and moves it to {new} "
            "once the worker has stopped."
        )

    error: Optional[OSError] = None
    for attempt in range(_MOVE_ATTEMPTS):
        try:
            _move(src, new)
        except OSError as e:
            error = e
            if new.is_dir() and not _is_empty_dir(new):
                return None  # another sleap-connect process imported it first
            # Windows refuses a rename while another process touches the folder
            # (a second sleap-connect starting at the same moment, a virus
            # scanner); that clears up quickly.
            time.sleep(0.05 * (attempt + 1))
            continue
        _finish_import(new)
        return (
            f"Moved sleap-connect's settings from {src} to {new} "
            "(paired devices, shared folders and jobs come along)."
        )

    if not _is_link(src):
        try:
            (src / IMPORT_MARKER).unlink()
        except OSError:
            pass
    reason = (error.strerror or str(error)) if error is not None else "unknown"
    return (
        f"Couldn't move {src} to {new} ({reason}); sleap-connect "
        "keeps using the old folder and tries again next time."
    )


_MOVE_ATTEMPTS = 3


def _move(src: Path, new: Path) -> None:
    """The one step that moves the state: a rename (or, for a link the user
    made to keep the folder elsewhere, a second link to the same place).
    """
    new.parent.mkdir(parents=True, exist_ok=True)
    if new.is_dir():  # empty: someone made it, nothing was put in it yet
        new.rmdir()
    if _is_link(src):
        if not make_dir_link(new, src.resolve()):
            raise OSError(f"couldn't create a link at {new}")
        return
    try:
        fd = os.open(src / IMPORT_MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass  # written by an earlier or concurrent attempt; same content
    else:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"link": [str(src)]}, f)
    os.rename(src, new)
