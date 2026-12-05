"""The folders this worker shares with its paired devices.

Security invariants (H4 & H5):
- Persisted folders live in `shared_folders.json` (written atomically `0o600`),
  re-read live when modified.
- Session-only folders (e.g., auto-shared `cwd` and explicit CLI folders passed
  to `serve`) are held in memory on `SharedFolderFileManager` and NOT silently
  persisted into `shared_folders.json` unless the user explicitly opts in.
- Sensitive user paths (`~/.sleap/connect`, `~/.sleap/app` and their old names
  `~/.sleap-connect`, `~/.sleap-rtc`, `~/.sleap-app`, `~/.ssh`, `~/.aws`,
  `~/.gnupg`, `~/.kube`, `~/.netrc`, `~/.git-credentials`, `~/.config/gcloud`,
  `data_dir`, `trust_store_dir`, and `extra_excluded_dirs`) are ALWAYS hard-excluded,
  even when `$HOME` is shared.
- `fs.stat` NEVER resolves or exposes paths or symlinks outside allowed mounts.
"""

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from sleap_connect.config import MountConfig
from sleap_connect.path_containment import excluded_by_any, is_within, same_path
from sleap_connect.protocol_v1.security import (
    atomic_write_secret,
    sensitive_excluded_paths,
)
from sleap_connect.worker.file_manager import FileManager


@dataclass(frozen=True)
class SharedFolder:
    """One shared folder."""

    path: str
    label: str
    added_at: float


def resolve_folder(raw: Union[str, Path], base: Optional[Path] = None) -> Path:
    """`raw` as an absolute, resolved path; relative paths are against `base` (default: cwd)."""
    path = Path(os.path.expanduser(str(raw)))
    if not path.is_absolute():
        path = (base or Path.cwd()) / path
    return path.resolve()


_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def parse_mount(raw: str) -> Tuple[str, Optional[str]]:
    """Split a `--mount` value, "PATH" or "PATH:LABEL", into (path, label or None)."""
    head = raw[:2] if _WINDOWS_DRIVE.match(raw) else ""
    path, sep, label = raw[len(head) :].rpartition(":")
    if not sep or not path or "/" in label or "\\" in label:
        return raw, None
    return head + path, label or None


def is_broad(path: Path) -> bool:
    """Whether sharing `path` would share the whole home folder or more."""
    home = Path.home().resolve()
    return path == Path(path.anchor) or is_within(home, path)


class SharedFolders:
    """The persisted shared-folder list, stored as JSON under the worker's data dir."""

    def __init__(self, path: Union[str, Path]):
        """Open the list at `path` (created on first `add`)."""
        self._path = Path(path)
        self._cached: List[SharedFolder] = []
        self._cached_at: Optional[Tuple[int, int, int]] = None

    def list(self) -> List[SharedFolder]:
        """Every persisted shared folder, oldest first. Re-read only if changed."""
        try:
            st = os.stat(self._path)
        except OSError:
            self._cached, self._cached_at = [], None
            return []
        key = (st.st_mtime_ns, st.st_size, st.st_ino)
        if key != self._cached_at:
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                self._cached = [SharedFolder(**f) for f in data.get("folders", [])]
            except (OSError, ValueError, TypeError):
                self._cached = []
            self._cached_at = key
        return list(self._cached)

    def find(self, path: Path) -> Optional[SharedFolder]:
        """The shared folder containing `path` (resolved), if any."""
        for folder in self.list():
            if is_within(path, folder.path):
                return folder
        return None

    def add(self, path: Path, label: Optional[str] = None) -> SharedFolder:
        """Persist `path` (already resolved). Re-adding keeps it as is."""
        folders = self.list()
        for folder in folders:
            if same_path(folder.path, path):
                return folder
        taken = {f.label for f in folders}
        base = label or path.name or str(path)
        label, n = base, 2
        while label in taken:
            label, n = f"{base} ({n})", n + 1
        folder = SharedFolder(path=str(path), label=label, added_at=time.time())
        self._write([*folders, folder])
        return folder

    def remove(
        self, target: str, base: Optional[Path] = None
    ) -> Optional[SharedFolder]:
        """Unshare the folder whose label is `target`, or whose path it names."""
        folders = self.list()
        match = next((f for f in folders if f.label == target), None)
        if match is None:
            path = resolve_folder(target, base)
            match = next((f for f in folders if same_path(f.path, path)), None)
        if match is not None:
            self._write([f for f in folders if f is not match])
        return match

    def _write(self, folders: List[SharedFolder]) -> None:
        atomic_write_secret(
            self._path,
            json.dumps({"folders": [asdict(f) for f in folders]}, indent=2),
            mode=0o600,
        )


def make_session_folder(
    path: Path,
    label: Optional[str] = None,
    existing_labels: Sequence[str] = (),
) -> SharedFolder:
    """Build an in-memory session-only `SharedFolder` entry."""
    resolved = Path(path).resolve()
    taken = set(existing_labels)
    base = label or resolved.name or str(resolved)
    final_label, n = base, 2
    while final_label in taken:
        final_label, n = f"{base} ({n})", n + 1
    return SharedFolder(path=str(resolved), label=final_label, added_at=time.time())


class SharedFolderFileManager(FileManager):
    """A `FileManager` backed by persisted + session-only shared folders.

    Hard-excludes `data_dir`, `extra_excluded_dirs`, and all sensitive home
    subpaths (`~/.sleap/connect`, `~/.sleap/app`, `~/.sleap-connect`,
    `~/.sleap-rtc`, `~/.sleap-app`, `~/.ssh`, `~/.aws`,
    `~/.gnupg`, `~/.kube`, `~/.netrc`, `~/.git-credentials`, `~/.config/gcloud`).
    """

    def __init__(
        self,
        shared: SharedFolders,
        data_dir: Path,
        serve_folder: Optional[Path] = None,
        extra_excluded_dirs: Sequence[Path] = (),
        session_folders: Sequence[SharedFolder] = (),
    ):
        """Wrap `shared` (+ optional `session_folders`) for the `fs.*` methods."""
        self._shared = shared
        self._data_dir = Path(data_dir).resolve()
        self._extra_excluded_dirs = tuple(
            Path(d).resolve() for d in extra_excluded_dirs
        )
        self._serve_folder = Path(serve_folder).resolve() if serve_folder else None
        self._session_folders: List[SharedFolder] = list(session_folders)
        super().__init__()

    def _excluded_dirs(self) -> List[Path]:
        return [
            self._data_dir,
            *self._extra_excluded_dirs,
            *sensitive_excluded_paths(),
        ]

    def _is_excluded(self, resolved: Path) -> bool:
        return excluded_by_any(resolved, self._excluded_dirs())

    def all_shared_folders(self) -> List[SharedFolder]:
        """Persisted shared folders plus session-only folders (deduplicated by path)."""
        persisted = self._shared.list()
        seen_paths = {Path(f.path).resolve() for f in persisted}
        taken_labels = {f.label for f in persisted}
        combined = list(persisted)
        for sf in self._session_folders:
            sp = Path(sf.path).resolve()
            if sp in seen_paths:
                continue
            seen_paths.add(sp)
            if sf.label in taken_labels:
                sf = make_session_folder(sp, sf.label, list(taken_labels))
            taken_labels.add(sf.label)
            combined.append(sf)
        return combined

    @property
    def mounts(self) -> list:  # type: ignore[override]
        """All active shared folders (persisted + session-only), read live."""
        return [
            MountConfig(path=f.path, label=f.label) for f in self.all_shared_folders()
        ]

    @mounts.setter
    def mounts(self, _value) -> None:
        pass

    @property
    def serve_folder(self) -> Optional[str]:
        """The folder `serve` started in, if it's currently shared."""
        if self._serve_folder is None:
            return None
        for folder in self.all_shared_folders():
            if is_within(self._serve_folder, folder.path):
                return str(self._serve_folder)
        return None

    def stat_path(self, path: str) -> dict:
        """`fs.stat`: strictly jailed to allowed shared folders (no symlink oracle).

        Never resolves or exposes symlink targets or existence outside allowed
        mounts or inside excluded directories.
        """
        try:
            resolved = Path(path).resolve()
        except (OSError, ValueError):
            return {
                "path": path,
                "error": "Access denied: path is outside configured mounts",
                "error_code": "PATH_NOT_ALLOWED",
            }
        if not self._is_path_allowed(resolved):
            return {
                "path": path,
                "error": "Access denied: path is outside configured mounts",
                "error_code": "PATH_NOT_ALLOWED",
            }
        return super().stat_path(path)

    def _is_path_allowed(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except (OSError, ValueError):
            return False
        if self._is_excluded(resolved):
            return False
        return super()._is_path_allowed(resolved)
