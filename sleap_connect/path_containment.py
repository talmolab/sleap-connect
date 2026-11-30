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

Identity can be unusable: an inode of 0 (FAT, some network shares, and on
Windows any entry CPython can't open, which it stats from the parent's
directory listing) or a stat that fails other than "not found" (an
unreadable intermediate directory). Then the allow side admits only lexical
containment, and the deny side compares the whole path by folded names, so
an unknown identity never opens a hole in an exclusion.
"""

import os
import unicodedata
from pathlib import Path, PurePath
from typing import Iterable, List, Optional, Tuple, Union

PathLike = Union[str, "os.PathLike[str]"]

__all__ = ["excluded_by_any", "is_within", "same_path", "within_any"]


def _raw_stat(path: PathLike) -> os.stat_result:
    return os.stat(path)


def _probe(path: PathLike) -> Tuple[Optional[os.stat_result], bool]:
    """`(stat or None, whether the identity answer can be trusted)`.

    Trusted: the entry exists with a real file id, or it plainly doesn't
    exist (ENOENT/ENOTDIR). Not trusted: it exists but reports inode 0, or
    stat failed some other way (permission denied, share offline, ...).
    Python on Windows returns `st_ino == 0` even for local NTFS entries it
    can't open (access denied / sharing violation: CPython then reads the
    parent directory listing, which carries no file id).
    """
    try:
        st = _raw_stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None, True
    except (OSError, ValueError):
        return None, False
    return st, st.st_ino != 0


def _stat(path: PathLike) -> Optional[os.stat_result]:
    return _probe(path)[0]


def _same(a: os.stat_result, b: os.stat_result) -> bool:
    # Inode 0 (FAT/network shares, or Windows entries CPython couldn't open)
    # carries no identity; never call two such entries the same.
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
        self._uncertain = False

    def chain(self) -> List[Tuple[int, os.stat_result]]:
        """`(depth, stat)` for the path and each existing ancestor, deepest first."""
        if self._chain is None:
            chain = []
            for ancestor in (self.path, *self.path.parents):
                st, trusted = _probe(ancestor)
                self._uncertain = self._uncertain or not trusted
                if st is not None:
                    chain.append((len(ancestor.parts), st))
            self._chain = chain
        return self._chain

    def uncertain(self) -> bool:
        """Whether some ancestor's identity couldn't be established."""
        self.chain()
        return self._uncertain


def _root_anchor(
    root: Path,
) -> Tuple[Optional[os.stat_result], Tuple[str, ...], bool]:
    """`root`'s deepest existing ancestor (or itself), the missing rest, and
    whether that answer can be trusted (see `_probe`).
    """
    missing: List[str] = []
    trusted_so_far = True
    cur = root
    while True:
        st, trusted = _probe(cur)
        trusted_so_far = trusted_so_far and trusted
        if st is not None:
            return st, tuple(reversed(missing)), trusted_so_far
        parent = cur.parent
        if parent == cur:
            return None, tuple(reversed(missing)), trusted_so_far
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
    anchor, missing, root_trusted = _root_anchor(root_path)
    if anchor is not None:
        parts = path.parts
        for depth, st in target.chain():
            if _same(st, anchor) and _names_match(parts[depth:], missing, fold):
                return True
    if not fold:
        return False  # allow side: no identity, no admission
    if anchor is not None and root_trusted and not target.uncertain():
        return False
    # Deny side with identity unusable (inode 0, unreadable ancestor, nothing
    # of the root exists): compare the whole path by folded names instead,
    # against the root as given and as resolved. Errs toward blocking.
    return _names_match(path.parts, root_path.parts, fold=True) or _names_match(
        path.parts, _resolve(root_path).parts, fold=True
    )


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
