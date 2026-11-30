"""Unit tests for `sleap_connect.path_containment` (the one containment check)."""

import os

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


def test_zero_inode_is_not_identity(tmp_path, monkeypatch):
    """Filesystems that report st_ino == 0 must not make everything 'the same'."""
    import sleap_connect.path_containment as pc

    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    real_stat = os.stat

    def fake_stat(p, *args, **kwargs):
        st = real_stat(p, *args, **kwargs)
        return os.stat_result((st.st_mode, 0, 0, *tuple(st)[3:]))

    monkeypatch.setattr(pc.os, "stat", fake_stat)
    assert not is_within(b / "x", a)
    assert not excluded_by_any(b / "x", [a])
    assert not same_path(a, b)


def test_root_with_dotdot_after_symlink_is_resolved(tmp_path):
    """`shared/link/..` is the symlink target's parent, not `shared`."""
    shared = tmp_path / "shared"
    elsewhere = tmp_path / "elsewhere" / "deep"
    shared.mkdir()
    elsewhere.mkdir(parents=True)
    try:
        (shared / "link").symlink_to(elsewhere, target_is_directory=True)
    except (OSError, NotImplementedError):
        return
    root = str(shared / "link") + os.sep + ".."
    assert not is_within(shared / "file", root)
    assert is_within(tmp_path / "elsewhere" / "file", root)
