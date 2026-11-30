"""Is this path inside that folder? One answer for every allow and deny check.

Every "may a paired device touch this path" decision in sleap-connect — shared
folders (`fs.*`), `media.frame`, job paths, blob registration and serving —
comes down to "is path P inside folder R". Comparing `Path.resolve()` strings
gets that wrong wherever the filesystem treats two different spellings as the
same entry, because `resolve()` keeps the caller's spelling of names that
exist:

- case-insensitive volumes (the macOS default, NTFS, some Linux mounts):
  `~/.SSH/id_rsa` is `~/.ssh/id_rsa`;
- Unicode normalisation (APFS/HFS+ accept NFC and NFD for the same name);
- Windows short names (`PROGRA~1`), trailing dots/spaces and `::$DATA`
  stream suffixes;
- macOS firmlinks (`/System/Volumes/Data/Users/...`), bind mounts and hard
  links.

So containment is decided by file identity: P is inside R if P (after
resolving symlinks) or one of its existing ancestors is the same file as R
(`st_dev`/`st_ino`, as `os.path.samefile`). That follows whatever name rules
the filesystem really uses, and never folds names on a case-sensitive one.

Paths that don't exist yet (job outputs) and roots that don't exist yet (an
excluded `~/.kube` on a machine without one) can't be compared by identity.
For those, the deepest *existing* ancestor of the root is compared by
identity and only the missing remainder is compared by name:

- allow side (`is_within`, `within_any`): the platform's own path equality,
  so a missing shared folder never admits a differently-spelled path;
- deny side (`excluded_by_any`): a deliberately loose comparison (Unicode
  NFC + casefold, trailing dots/spaces dropped, NTFS stream suffix dropped).
  On a case-sensitive filesystem this errs toward blocking: with no
  `~/.kube`, a job may not write `~/.KUBE/...` either.
"""

import os
import unicodedata
from pathlib import Path, PurePath
from typing import Iterable, List, Optional, Tuple, Union

PathLike = Union[str, "os.PathLike[str]"]

__all__ = ["excluded_by_any", "is_within", "same_path", "within_any"]


def _stat(path: PathLike) -> Optional[os.stat_result]:
    try:
        return os.stat(path)
    except (OSError, ValueError):
        return None


def _same(a: os.stat_result, b: os.stat_result) -> bool:
    # Some filesystems (FAT, some network shares) report inode 0 for
    # everything; identity is meaningless there, so never call them equal.
    return a.st_ino != 0 and a.st_ino == b.st_ino and a.st_dev == b.st_dev


def _resolve(path: PathLike) -> Path:
    return Path(path).resolve()


def _root_path(root: PathLike) -> Path:
    # Callers pass resolved roots; resolve anything else so a `..` after a
    # symlink can't make the lexical fast path below look at the wrong folder.
    path = Path(root)
    if not path.is_absolute() or ".." in path.parts:
        return path.resolve()
    return path


def _fold(name: str) -> str:
    """A name as loosely as any filesystem might match it (deny side only)."""
    name = unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())
    if os.name == "nt":
        name = name.split(":", 1)[0]  # `secret::$DATA` / alternate streams
    stripped = name.rstrip(" .")  # Win32 drops trailing dots and spaces
    return stripped or name


class _Target:
    """A resolved path plus (lazily) the identity of each of its ancestors."""

    def __init__(self, path: PathLike):
        self.path = _resolve(path)
        self._chain: Optional[List[Tuple[int, os.stat_result]]] = None

    def chain(self) -> List[Tuple[int, os.stat_result]]:
        """`(depth, stat)` for the path and each existing ancestor, deepest first."""
        if self._chain is None:
            chain = []
            for ancestor in (self.path, *self.path.parents):
                st = _stat(ancestor)
                if st is not None:
                    chain.append((len(ancestor.parts), st))
            self._chain = chain
        return self._chain


def _root_anchor(root: Path) -> Tuple[Optional[os.stat_result], Tuple[str, ...]]:
    """Identity of `root`'s deepest existing ancestor (or itself) + the missing rest."""
    missing: List[str] = []
    cur = root
    while True:
        st = _stat(cur)
        if st is not None:
            return st, tuple(reversed(missing))
        parent = cur.parent
        if parent == cur:
            return None, tuple(reversed(missing))
        missing.append(cur.name)
        cur = parent


def _names_match(rest: Tuple[str, ...], missing: Tuple[str, ...], fold: bool) -> bool:
    if len(rest) < len(missing):
        return False
    if not missing:
        return True
    head = rest[: len(missing)]
    if fold:
        return all(_fold(a) == _fold(b) for a, b in zip(head, missing))
    return PurePath(*head) == PurePath(*missing)


def _contains(target: _Target, root: PathLike, fold: bool) -> bool:
    path = target.path
    root_path = _root_path(root)
    if path == root_path or path.is_relative_to(root_path):
        return True
    anchor, missing = _root_anchor(root_path)
    if anchor is None:
        # Nothing of the root exists, not even its drive: names are all we have.
        return fold and _names_match(path.parts, root_path.parts, fold=True)
    parts = path.parts
    for depth, st in target.chain():
        if _same(st, anchor) and _names_match(parts[depth:], missing, fold):
            return True
    return False


def is_within(path: PathLike, root: PathLike) -> bool:
    """Whether `path` (symlinks resolved) is `root` or inside it.

    Allow-side semantics: identity for what exists, exact names for the rest.
    """
    return _contains(_Target(path), root, fold=False)


def within_any(path: PathLike, roots: Iterable[PathLike]) -> bool:
    """Whether `path` is inside any of `roots` (allow side; see `is_within`)."""
    target = _Target(path)
    return any(_contains(target, root, fold=False) for root in roots)


def excluded_by_any(path: PathLike, roots: Iterable[PathLike]) -> bool:
    """Whether `path` falls under any excluded root, however it is spelled.

    Deny-side semantics: identity for what exists; for a part of a root that
    doesn't exist yet, any spelling a filesystem *might* treat as the same
    name counts (errs toward blocking).
    """
    target = _Target(path)
    return any(_contains(target, root, fold=True) for root in roots)


def same_path(a: PathLike, b: PathLike) -> bool:
    """Whether `a` and `b` name the same folder/file (or the same missing path)."""
    ra, rb = _resolve(a), _resolve(b)
    if ra == rb:
        return True
    sa, sb = _stat(ra), _stat(rb)
    return sa is not None and sb is not None and _same(sa, sb)
