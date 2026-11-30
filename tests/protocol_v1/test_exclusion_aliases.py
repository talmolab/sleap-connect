"""Hard-excluded folders must stay excluded however a request spells them.

`Path.resolve()` keeps the caller's letter case and Unicode normalisation for
names that already exist on case-/normalisation-insensitive volumes (the
macOS default, NTFS), so a lexical `is_relative_to` check let `fs.read
~/.SSH/id_rsa` through while `~/.ssh` was excluded. These tests spell every
excluded root in ways the filesystem treats as the same folder and check that
every entry point (`fs.read`, `fs.list`, `fs.stat`, `media.frame`,
`JobPathPolicy.check`/`allows`) refuses them, while legitimate folders stay
allowed.

Case-variant tests run only where the temp filesystem really is
case-insensitive (detected at test time, not from the platform name).
"""

from __future__ import annotations

import os
import shutil
import unicodedata
from pathlib import Path
from typing import List, Tuple

import pytest

import sleap_connect.path_containment as path_containment
from sleap_connect.jobs.spec import TrackJobSpec, TrainJobSpec
from sleap_connect.protocol_v1.errors import ProtocolError
from sleap_connect.protocol_v1.job_paths import JobPathPolicy
from sleap_connect.protocol_v1.media import MediaMethods
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.shared_folders import (
    SharedFolderFileManager,
    SharedFolders,
)

# (relative path of a secret inside an excluded root, is the root a directory)
SECRETS: Tuple[Tuple[str, bool], ...] = (
    (".ssh/id_rsa", True),
    (".aws/credentials", True),
    (".gnupg/secring.gpg", True),
    (".kube/config", True),
    (".netrc", False),
    (".git-credentials", False),
    (".config/gcloud/credentials.db", True),
    (".sleap-connect/identity.key", True),
    (".sleap-rtc/identity.json", True),
    ("worker-data/trust.sqlite", True),  # data_dir
    ("trust-store/devices.sqlite", True),  # trust_store_dir
    ("worker-data/url_cache/c.slp", True),  # url cache
)


def _probe_dir(base: Path) -> Path:
    probe = base / "CaseProbe"
    probe.mkdir(exist_ok=True)
    return probe


def _case_insensitive(base: Path) -> bool:
    probe = _probe_dir(base)
    other = base / "caseprobe"
    return other.exists() and os.path.samefile(probe, other)


def _normalisation_insensitive(base: Path) -> bool:
    nfc = unicodedata.normalize("NFC", "café-probe")
    nfd = unicodedata.normalize("NFD", nfc)
    (base / nfc).mkdir(exist_ok=True)
    other = base / nfd
    return other.exists() and os.path.samefile(base / nfc, other)


def _variant(home: Path, rel: str) -> Path:
    """`home/rel` with the part under `home` swapped to the other letter case."""
    return home / rel.swapcase()


def _mixed(home: Path, rel: str) -> Path:
    """`home/rel` with only the first letter of each part capitalized."""
    parts = [p[:1] + p[1:2].upper() + p[2:] for p in Path(rel).parts]
    return home.joinpath(*parts)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake `$HOME` holding every excluded root, with `$HOME` itself shared."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("SLEAP_CONNECT_HOME", str(home / ".sleap-connect"))
    monkeypatch.delenv("SLEAP_RTC_HOME", raising=False)
    assert Path.home() == home

    for rel, is_dir in SECRETS:
        p = home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"SECRET {rel}")
        if is_dir:
            # A media-suffixed file in every excluded dir, so `media.frame`
            # gets past its extension allowlist if the path check lets it.
            (p.parent / "frame.png").write_bytes(b"not really a png")
    (home / "Data").mkdir()
    (home / "Data" / "labels.slp").write_text("legit")
    (home / "Data" / "frame.png").write_bytes(b"not really a png")

    data_dir = home / "worker-data"
    trust_dir = home / "trust-store"
    url_cache = data_dir / "url_cache"
    runs_dir = data_dir / "job-runs"

    store = SharedFolders(tmp_path / "shared.json")
    store.add(home.resolve())
    fm = SharedFolderFileManager(
        store, data_dir, extra_excluded_dirs=[trust_dir, url_cache]
    )
    policy = JobPathPolicy(
        lambda: [m.path for m in fm.mounts],
        runs_dir,
        data_dir=data_dir,
        extra_excluded_dirs=[trust_dir, url_cache],
    )
    return {
        "home": home,
        "tmp": tmp_path,
        "fm": fm,
        "policy": policy,
        "store": store,
        "data_dir": data_dir,
        "runs_dir": runs_dir,
    }


def _assert_denied(world, path: Path) -> None:
    fm, policy = world["fm"], world["policy"]
    read = fm.read_file(str(path))
    assert "content_base64" not in read, f"fs.read served {path}"
    assert read.get("error_code") in ("ACCESS_DENIED", "PATH_NOT_ALLOWED"), read
    st = fm.stat_path(str(path))
    assert st.get("error_code") in ("ACCESS_DENIED", "PATH_NOT_ALLOWED"), st
    assert not fm._is_path_allowed(path), f"fm allowed {path}"
    assert not policy.allows(str(path)), f"JobPathPolicy allowed {path}"
    with pytest.raises(ProtocolError) as exc:
        policy.check(TrackJobSpec(data_path=str(path)))
    assert exc.value.code == "job.path_not_shared"


def _variants(home: Path) -> List[Path]:
    out = []
    for rel, _ in SECRETS:
        out.append(_variant(home, rel))
        out.append(_mixed(home, rel))
    return out


# ---------------------------------------------------------------------------
# Case-insensitive volumes (macOS default, Windows)
# ---------------------------------------------------------------------------


class TestCaseVariantSpellings:
    @pytest.fixture(autouse=True)
    def _need_case_insensitive(self, tmp_path):
        if not _case_insensitive(tmp_path):
            pytest.skip("temp filesystem is case-sensitive")

    def test_every_excluded_root_denied_in_any_case(self, world):
        for path in _variants(world["home"]):
            assert path.exists(), f"{path} should alias an excluded file"
            _assert_denied(world, path)

    def test_fs_list_refuses_case_variant_excluded_dirs(self, world):
        home, fm = world["home"], world["fm"]
        for rel, is_dir in SECRETS:
            if not is_dir:
                continue
            folder = _variant(home, str(Path(rel).parent))
            listing = fm.list_directory(str(folder))
            assert listing.get("error_code") == "ACCESS_DENIED", (folder, listing)
            assert listing["entries"] == []

    async def test_media_frame_refuses_case_variant_excluded_dirs(self, world):
        home = world["home"]
        media = MediaMethods(ProtocolV1Server(node_id="w"), path_policy=world["policy"])
        for rel, is_dir in SECRETS:
            if not is_dir:
                continue
            frame = _variant(home, str(Path(rel).parent / "frame.png"))
            with pytest.raises(ProtocolError) as exc:
                await media.frame({"path": str(frame)}, conn=None)
            assert exc.value.code == "fs.forbidden", frame
            assert "outside shared folders" in str(exc.value), frame

    def test_nonexistent_output_under_case_variant_excluded_dir(self, world):
        home, policy = world["home"], world["policy"]
        for out in (
            home / ".SSH" / "new" / "authorized_keys",
            home / ".Config" / "GCloud" / "x" / "out.slp",
            home / "WORKER-DATA" / "URL_CACHE" / "evil.slp",
            home / "Trust-Store" / "new.slp",
        ):
            assert not out.exists()
            assert not policy.allows(str(out)), out
            with pytest.raises(ProtocolError) as exc:
                policy.check(
                    TrackJobSpec(
                        data_path=str(home / "Data" / "labels.slp"),
                        output_path=str(out),
                    )
                )
            assert exc.value.code == "job.path_not_shared", out

    def test_symlink_in_shared_folder_to_case_variant_excluded_dir(self, world):
        home, fm = world["home"], world["fm"]
        link = home / "Data" / "innocent"
        try:
            link.symlink_to(home / ".SSH", target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("cannot create symlinks here")
        _assert_denied(world, link / "id_rsa")
        names = {e["name"] for e in fm.list_directory(str(home / "Data"))["entries"]}
        assert "innocent" not in names
        assert fm.list_directory(str(link)).get("error_code") == "ACCESS_DENIED"

    def test_case_variant_legit_paths_still_allowed(self, world):
        home, fm, policy = world["home"], world["fm"], world["policy"]
        for path in (home / "DATA" / "labels.slp", home / "data" / "LABELS.SLP"):
            assert fm.read_file(str(path)).get("content_base64"), path
            assert fm.stat_path(str(path)).get("type") == "file", path
            assert policy.allows(str(path)), path
            policy.check(TrackJobSpec(data_path=str(path)))
        # runs_dir (inside data_dir) is still writable whatever the spelling.
        world["runs_dir"].mkdir(parents=True)
        assert policy.allows(str(home / "Worker-Data" / "JOB-RUNS" / "j1" / "a.slp"))

    def test_shared_root_spelled_differently_allows_its_contents(self, world):
        """Allow and deny use the same containment: a shared folder registered
        as `~/Data` admits `~/DATA/...`, and the reverse.
        """
        home, tmp = world["home"], world["tmp"]
        store = SharedFolders(tmp / "only-data.json")
        store.add(home / "DATA")  # registered with a different case
        fm = SharedFolderFileManager(store, world["data_dir"])
        policy = JobPathPolicy(
            lambda: [m.path for m in fm.mounts],
            world["runs_dir"],
            data_dir=world["data_dir"],
        )
        target = home / "Data" / "labels.slp"
        assert fm.read_file(str(target)).get("content_base64")
        assert policy.allows(str(target))
        assert store.find(target.resolve()) is not None
        # ...but a sibling outside it is still refused.
        assert not fm._is_path_allowed(home / "Other")
        assert not policy.allows(str(home / "DataX" / "a.slp"))

    def test_excluded_dir_passed_with_different_case(self, world):
        """An exclusion configured as `~/TRUST-STORE` still covers `~/trust-store`."""
        home = world["home"]
        fm = SharedFolderFileManager(
            world["store"],
            world["data_dir"],
            extra_excluded_dirs=[home / "TRUST-STORE"],
        )
        assert not fm._is_path_allowed(home / "trust-store" / "devices.sqlite")


# ---------------------------------------------------------------------------
# Unicode normalisation (APFS / HFS+ treat NFC and NFD names as the same)
# ---------------------------------------------------------------------------


def test_nfd_spelling_of_excluded_dir_denied(world, tmp_path):
    if not _normalisation_insensitive(tmp_path):
        pytest.skip("temp filesystem is normalisation-sensitive")
    home = world["home"]
    nfc = unicodedata.normalize("NFC", "café-keys")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    (home / nfc).mkdir()
    (home / nfc / "k").write_text("SECRET")
    fm = SharedFolderFileManager(
        world["store"], world["data_dir"], extra_excluded_dirs=[home / nfc]
    )
    policy = JobPathPolicy(
        lambda: [str(home)], world["runs_dir"], extra_excluded_dirs=[home / nfc]
    )
    alias = home / nfd / "k"
    assert alias.exists()
    assert "content_base64" not in fm.read_file(str(alias))
    assert not policy.allows(str(alias))


# ---------------------------------------------------------------------------
# Any filesystem
# ---------------------------------------------------------------------------


def test_exact_spellings_still_denied(world):
    for rel, _ in SECRETS:
        _assert_denied(world, world["home"] / rel)


def test_symlink_in_shared_folder_into_excluded_dir(world):
    home, fm = world["home"], world["fm"]
    link = home / "Data" / "keys"
    try:
        link.symlink_to(home / ".ssh", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here")
    _assert_denied(world, link / "id_rsa")
    names = {e["name"] for e in fm.list_directory(str(home / "Data"))["entries"]}
    assert "keys" not in names


def test_hardlink_of_excluded_file_into_shared_folder(world):
    """A hard link is the same file: `~/Data/notes` -> `~/.netrc` is refused."""
    home = world["home"]
    alias = home / "Data" / "notes"
    try:
        os.link(home / ".netrc", alias)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create hard links here")
    _assert_denied(world, alias)


def test_nonexistent_excluded_root_variants_denied(world, tmp_path):
    """A not-yet-existing excluded dir (e.g. `~/.kube` on a fresh machine)
    can't be compared by identity; a job must still not create it under a
    variant spelling that a case-insensitive filesystem would map onto it.

    Only the *missing* part of an excluded root is compared loosely: on a
    case-sensitive filesystem that errs toward blocking (`~/.KUBE` is refused
    while `~/.kube` doesn't exist), but an *existing* folder spelled with
    other case (`Worker-Data` vs the real `worker-data`) is a different
    folder there and stays allowed.
    """
    home, policy = world["home"], world["policy"]
    shutil.rmtree(home / ".kube")
    shutil.rmtree(world["data_dir"] / "url_cache")

    def denied(out):
        assert not policy.allows(str(out)), out
        with pytest.raises(ProtocolError):
            policy.check(
                TrainJobSpec(
                    config_content="data_config: {}\n",
                    labels_content="eA==",
                    output_dir=str(out),
                )
            )

    for out in (
        home / ".kube" / "config",
        home / ".KUBE" / "config",
        home / ".Kube." / "config",
        home / "worker-data" / "url_cache" / "evil.slp",
        home / "worker-data" / "URL_CACHE" / "evil.slp",
    ):
        denied(out)

    # `Worker-Data` (existing `worker-data`, other case) + missing `URL_CACHE`.
    other_case = home / "Worker-Data" / "URL_CACHE" / "evil.slp"
    if _case_insensitive(tmp_path):
        denied(other_case)
    else:
        assert policy.allows(str(other_case))


def test_legitimate_folders_still_allowed(world):
    home, fm, policy = world["home"], world["fm"], world["policy"]
    target = home / "Data" / "labels.slp"
    assert fm.read_file(str(target)).get("content_base64")
    assert policy.allows(str(target))
    policy.check(TrackJobSpec(data_path=str(target)))
    names = {e["name"] for e in fm.list_directory(str(home))["entries"]}
    assert "Data" in names
    for hidden in (".ssh", ".aws", ".netrc", ".sleap-connect", "worker-data"):
        assert hidden not in names
    # Look-alike names that are NOT excluded roots stay allowed.
    for name in (".sshd-notes", ".ssh_backup", "ssh", ".config-old"):
        (home / name).mkdir()
        assert policy.allows(str(home / name / "f.slp")), name
        assert fm._is_path_allowed(home / name), name
    (home / ".config" / "other-tool").mkdir()
    assert policy.allows(str(home / ".config" / "other-tool" / "x"))
    # Brand-new output paths in a shared folder are allowed.
    assert policy.allows(str(home / "Data" / "new" / "out.slp"))


def test_case_twin_on_case_sensitive_fs_not_blocked(world, tmp_path):
    """On a genuinely case-sensitive filesystem, `~/.SSH` next to an existing
    `~/.ssh` is a different folder and is not blocked.
    """
    if _case_insensitive(tmp_path):
        pytest.skip("temp filesystem is case-insensitive")
    home, fm, policy = world["home"], world["fm"], world["policy"]
    (home / ".SSH").mkdir()
    (home / ".SSH" / "notes.txt").write_text("not a secret")
    assert fm.read_file(str(home / ".SSH" / "notes.txt")).get("content_base64")
    assert policy.allows(str(home / ".SSH" / "notes.txt"))


# ---------------------------------------------------------------------------
# Identity unavailable: inode 0 (FAT, some SMB shares, Windows entries CPython
# can't open) or an ancestor stat fails with something other than "not found"
# ---------------------------------------------------------------------------


def _patch_stat(monkeypatch, fake):
    monkeypatch.setattr(path_containment, "_raw_stat", fake)


def test_inode_zero_filesystem_variants_denied_siblings_allowed(world, monkeypatch):
    real = path_containment._raw_stat

    def zero_inode(p):
        st = real(p)
        return os.stat_result((st.st_mode, 0, 0, *tuple(st)[3:]))

    _patch_stat(monkeypatch, zero_inode)
    home, fm, policy = world["home"], world["fm"], world["policy"]
    for path in _variants(home):
        _assert_denied(world, path)
    for rel, _ in SECRETS:
        _assert_denied(world, home / rel)
    # Legitimate folders, including look-alikes, are still allowed.
    target = home / "Data" / "labels.slp"
    assert fm.read_file(str(target)).get("content_base64")
    assert policy.allows(str(target))
    for name in (".ssh_backup", "ssh", ".config-old"):
        assert policy.allows(str(home / name / "f.slp")), name
        assert fm._is_path_allowed(home / name), name


def test_inode_zero_allow_side_stays_strict(world, monkeypatch):
    """Without identity, a shared folder admits only its exact spelling."""
    home, tmp = world["home"], world["tmp"]
    store = SharedFolders(tmp / "only-data.json")
    store.add(home / "Data")
    fm = SharedFolderFileManager(store, world["data_dir"])
    real = path_containment._raw_stat

    def zero_inode(p):
        st = real(p)
        return os.stat_result((st.st_mode, 0, 0, *tuple(st)[3:]))

    _patch_stat(monkeypatch, zero_inode)
    assert fm._is_path_allowed(home / "Data" / "labels.slp")
    if os.name != "nt":  # pathlib equality is case-insensitive on Windows
        assert not fm._is_path_allowed(home / "DATA" / "labels.slp")


def test_unreadable_ancestor_does_not_open_a_hole(world, monkeypatch):
    """If stat on the variant-spelled ancestor fails (e.g. EACCES), identity
    can't place it, but the request must still be refused.
    """
    real = path_containment._raw_stat
    home = world["home"]
    variants = {".SSH", ".Config", "WORKER-DATA"}

    def flaky(p):
        if variants & set(Path(p).parts):
            raise PermissionError(13, "Permission denied", str(p))
        return real(p)

    _patch_stat(monkeypatch, flaky)
    for path in (
        home / ".SSH" / "id_rsa",
        home / ".Config" / "gcloud" / "credentials.db",
        home / "WORKER-DATA" / "url_cache" / "c.slp",
    ):
        _assert_denied(world, path)
    assert world["policy"].allows(str(home / "Data" / "labels.slp"))
