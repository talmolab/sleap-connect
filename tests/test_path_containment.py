"""Unit tests for `sleap_connect.path_containment` (the one containment check)."""

import os
from pathlib import Path

from sleap_connect.path_containment import (
    excluded_by_any,
    is_within,
    same_path,
    within_any,
)


def _case_insensitive(base):
    (base / "CaseProbe").mkdir(exist_ok=True)
    other = base / "caseprobe"
    return other.exists() and os.path.samefile(base / "CaseProbe", other)


def test_lexical_and_identity(tmp_path):
    root = tmp_path / "root"
    (root / "a").mkdir(parents=True)
    assert is_within(root, root)
    assert is_within(root / "a" / "b" / "c", root)
    assert not is_within(tmp_path / "rootx", root)
    assert not is_within(tmp_path, root)
    assert within_any(root / "a", [tmp_path / "zzz", root])
    assert not within_any(root / "a", [])
    assert excluded_by_any(root / "a" / "new", [root / "a"])
    assert not excluded_by_any(root / "b", [root / "a"])
    assert not excluded_by_any(root / "b", [])
    assert same_path(root / "a", root / "a" / ".." / "a")
    assert not same_path(root, root / "a")


def test_case_variants_follow_the_filesystem(tmp_path):
    root = tmp_path / "Root"
    root.mkdir()
    variant = tmp_path / "ROOT" / "x"
    insensitive = _case_insensitive(tmp_path)
    assert is_within(variant, root) is insensitive
    assert same_path(tmp_path / "ROOT", root) is insensitive
    # Deny side: an existing excluded root is matched by identity only.
    assert excluded_by_any(variant, [root]) is insensitive


def test_missing_excluded_root_matched_by_folded_name(tmp_path):
    missing = tmp_path / ".kube"
    assert excluded_by_any(tmp_path / ".KUBE" / "config", [missing])
    assert excluded_by_any(tmp_path / ".kube." / "config", [missing])
    assert not excluded_by_any(tmp_path / ".kubex" / "config", [missing])
    # Allow side never folds a missing root: only the platform's own path
    # equality applies (case-insensitive on Windows, exact elsewhere).
    assert within_any(tmp_path / "SHARED" / "x", [tmp_path / "shared"]) is (
        os.name == "nt"
    )


def test_symlinked_path_is_resolved_before_comparison(tmp_path):
    shared = tmp_path / "shared"
    outside = tmp_path / "outside"
    shared.mkdir()
    outside.mkdir()
    link = shared / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        return
    assert not is_within(link / "secret", shared)
    assert excluded_by_any(link / "secret", [outside])


def _zero_inode(monkeypatch):
    import sleap_connect.path_containment as pc

    real = pc._raw_stat

    def fake(p):
        st = real(p)
        return os.stat_result((st.st_mode, 0, 0, *tuple(st)[3:]))

    monkeypatch.setattr(pc, "_raw_stat", fake)


def test_zero_inode_is_not_identity(tmp_path, monkeypatch):
    """Filesystems that report st_ino == 0 must not make everything 'the same'."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _zero_inode(monkeypatch)
    assert not is_within(b / "x", a)
    assert not excluded_by_any(b / "x", [a])
    assert not same_path(a, b)
    assert is_within(a / "x", a)  # lexical containment still works


def test_zero_inode_deny_side_folds_whole_path(tmp_path, monkeypatch):
    """Without identity, the deny side compares folded names (errs toward
    blocking); the allow side stays strict.
    """
    secret = tmp_path / "Secret"
    (secret / "k").mkdir(parents=True)
    (tmp_path / "Shared").mkdir()
    _zero_inode(monkeypatch)
    variant = tmp_path / "SECRET" / "k"
    assert excluded_by_any(variant, [secret])
    assert excluded_by_any(tmp_path / "secret." / "new", [secret])
    assert not excluded_by_any(tmp_path / "Shared" / "k", [secret])
    assert not excluded_by_any(tmp_path / "Secrets" / "k", [secret])
    assert not within_any(tmp_path / "SHARED" / "k", [tmp_path / "Shared"]) or (
        os.name == "nt"  # pathlib's own equality is case-insensitive there
    )


def test_unreadable_ancestor_is_not_a_hole(tmp_path, monkeypatch):
    """A stat failure other than 'not found' on an ancestor of the request
    must not let a variant spelling of an excluded dir through.
    """
    import sleap_connect.path_containment as pc

    secret = tmp_path / "Secret"
    secret.mkdir()
    (tmp_path / "Other").mkdir()
    real = pc._raw_stat

    def fake(p):
        if "SECRET" in Path(p).parts or "Other" in Path(p).parts:
            raise PermissionError(13, "Permission denied", str(p))
        return real(p)

    monkeypatch.setattr(pc, "_raw_stat", fake)
    assert excluded_by_any(tmp_path / "SECRET" / "k", [secret])
    assert not is_within(tmp_path / "SECRET" / "k", secret) or os.name == "nt"
    # An unreadable but unrelated folder is not thereby excluded.
    assert not excluded_by_any(tmp_path / "Other" / "k", [secret])


def test_root_with_dotdot_after_symlink_is_resolved(tmp_path):
    """A root written as `shared/link/..` means what the OS means by it.

    POSIX applies `..` after following `link`, so it is the link target's
    parent (`elsewhere`), not `shared`. Win32 collapses `..` lexically before
    following links (GetFullPathName), so on Windows it really is `shared`.
    """
    shared = tmp_path / "shared"
    elsewhere = tmp_path / "elsewhere" / "deep"
    shared.mkdir()
    elsewhere.mkdir(parents=True)
    try:
        (shared / "link").symlink_to(elsewhere, target_is_directory=True)
    except (OSError, NotImplementedError):
        return
    root = str(shared / "link") + os.sep + ".."
    windows = os.name == "nt"
    assert is_within(shared / "file", root) is windows
    assert is_within(tmp_path / "elsewhere" / "file", root) is not windows
