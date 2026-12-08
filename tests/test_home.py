"""The per-user folder (`~/.sleap/connect`) and importing `~/.sleap-connect` / `~/.sleap-rtc`.

Every test here runs against a temporary home folder (`fake_home`), never the
real one.
"""

import errno
import json
import os
import stat
import sys
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

from sleap_connect import home

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows locking")

# A verbatim copy of the layout table in sleap-io's `docs/sleap-home.md`
# (layout version 1). sleap-connect doesn't depend on sleap-io, so the spec is
# copied here; update both together.
SPEC = {
    "LAYOUT_VERSION": 1,
    "ROOT_DIR_NAME": ".sleap",
    "ROOT_ENV": "SLEAP_HOME",
    "FOLDERS": {
        "models": "sleap-nn",
        "connect": "sleap-connect",
        "app": "sleap-app",
        "io": "sleap-io",
    },
    "SENSITIVE_FOLDERS": ("connect", "app"),
    "LEGACY_DIR_NAMES": {
        "connect": (".sleap-connect", ".sleap-rtc"),
        "app": (".sleap-app",),
    },
    "FOLDER_ENVS": {
        "models": ("SLEAP_NN_MODEL_CACHE",),
        "connect": ("SLEAP_CONNECT_HOME", "SLEAP_RTC_HOME"),
    },
}


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """A fake home folder, with no folder override set."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for name in (
        "SLEAP_CONNECT_HOME",
        "SLEAP_RTC_HOME",
        "SLEAP_HOME",
        "ZDOTDIR",
        "XDG_CONFIG_HOME",
    ):
        monkeypatch.delenv(name, raising=False)
    # PowerShell reports the real profile whatever $HOME says.
    from sleap_connect.protocol_v1 import shell_hook

    monkeypatch.setattr(
        shell_hook, "_powershell_profiles", lambda: [tmp_path / "profile.ps1"]
    )
    assert Path.home() == tmp_path
    return tmp_path


def _new(fake_home: Path) -> Path:
    return fake_home / ".sleap" / "connect"


def _old_home(fake_home, name=".sleap-connect"):
    old = fake_home / name
    (old / "protocol_v1").mkdir(parents=True)
    (old / "protocol_v1" / "identity.json").write_text('{"k": 1}')
    (old / "config.toml").write_text("[[path_mappings]]\n")
    return old


def _legacy_sleap(fake_home):
    """What legacy SLEAP (<= 1.6) leaves in ~/.sleap: a version folder, and in
    its oldest releases loose YAML files."""
    root = fake_home / ".sleap"
    (root / "1.6.3").mkdir(parents=True)
    files = {
        root / "1.6.3" / "preferences.yaml": "palette: standard\n",
        root / "1.6.3" / "shortcuts.yaml": "frame next: Right\n",
        root / "preferences.yaml": "old: true\n",
    }
    for path, text in files.items():
        path.write_text(text)
    return {path: (text, path.stat().st_mtime_ns) for path, text in files.items()}


def _start_old_worker(monkeypatch, old):
    """Make this test process stand in for a worker started from the old
    folder: its pidfile and registry entry live under it.
    """
    from sleap_connect.protocol_v1 import daemon

    monkeypatch.setenv("SLEAP_CONNECT_HOME", str(old))
    daemon.acquire_pidfile(old / "protocol_v1")
    monkeypatch.delenv("SLEAP_CONNECT_HOME")


def _stop_old_worker(monkeypatch, old):
    from sleap_connect.protocol_v1 import daemon

    monkeypatch.setenv("SLEAP_CONNECT_HOME", str(old))
    daemon.release_pidfile(old / "protocol_v1")
    monkeypatch.delenv("SLEAP_CONNECT_HOME")


class TestImportShim:
    def test_old_module_names_are_the_same_modules(self):
        import sleap_connect
        import sleap_rtc
        import sleap_rtc.protocol_v1.daemon as old_daemon
        from sleap_connect.protocol_v1 import daemon as new_daemon

        assert sleap_rtc is sleap_connect
        assert old_daemon is new_daemon


class TestLayout:
    def test_constants_match_the_spec(self):
        assert home.LAYOUT_VERSION == SPEC["LAYOUT_VERSION"]
        assert home.ROOT_DIR_NAME == SPEC["ROOT_DIR_NAME"]
        assert home.ROOT_ENV == SPEC["ROOT_ENV"]
        assert home.DIR_NAME in SPEC["FOLDERS"]
        assert SPEC["FOLDERS"][home.DIR_NAME] == "sleap-connect"
        assert home.APP_DIR_NAME in SPEC["FOLDERS"]
        assert home.SENSITIVE_FOLDERS == SPEC["SENSITIVE_FOLDERS"]
        assert home.LEGACY_DIR_NAMES == SPEC["LEGACY_DIR_NAMES"]["connect"]
        assert home.APP_LEGACY_DIR_NAMES == SPEC["LEGACY_DIR_NAMES"]["app"]
        assert (home.HOME_ENV, home.LEGACY_HOME_ENV) == SPEC["FOLDER_ENVS"]["connect"]

    def test_spec_copy_matches_sleap_io(self):
        """When sleap-io is installed (`sleap-connect[nn]`), it must agree."""
        sio_home = pytest.importorskip("sleap_io.home")
        assert sio_home.LAYOUT_VERSION == SPEC["LAYOUT_VERSION"]
        assert sio_home.ROOT_DIR_NAME == SPEC["ROOT_DIR_NAME"]
        assert sio_home.ROOT_ENV == SPEC["ROOT_ENV"]
        assert sio_home.FOLDERS == SPEC["FOLDERS"]
        assert sio_home.SENSITIVE_FOLDERS == SPEC["SENSITIVE_FOLDERS"]
        assert sio_home.LEGACY_DIR_NAMES == SPEC["LEGACY_DIR_NAMES"]
        assert sio_home.FOLDER_ENVS == SPEC["FOLDER_ENVS"]


class TestResolution:
    def test_defaults_to_dot_sleap_connect(self, fake_home):
        assert home.sleap_root() == fake_home / ".sleap"
        assert home.home_dir() == fake_home / ".sleap" / "connect"
        assert home.app_dir() == fake_home / ".sleap" / "app"

    def test_sleap_home_moves_the_root(self, fake_home, monkeypatch):
        monkeypatch.setenv("SLEAP_HOME", str(fake_home / "root"))
        assert home.home_dir() == fake_home / "root" / "connect"

    def test_folder_overrides_win(self, fake_home, monkeypatch):
        monkeypatch.setenv("SLEAP_HOME", str(fake_home / "root"))
        monkeypatch.setenv("SLEAP_RTC_HOME", str(fake_home / "old-override"))
        assert home.home_dir() == fake_home / "old-override"
        monkeypatch.setenv("SLEAP_CONNECT_HOME", str(fake_home / "new-override"))
        assert home.home_dir() == fake_home / "new-override"

        monkeypatch.setenv("SLEAP_RTC_NO_SHELL_HOOK", "1")
        assert home.env_flag("NO_SHELL_HOOK") == "1"

    @pytest.mark.parametrize("blank", ["", "  ", "\t"])
    def test_blank_overrides_count_as_unset(self, fake_home, monkeypatch, blank):
        for name in ("SLEAP_CONNECT_HOME", "SLEAP_RTC_HOME", "SLEAP_HOME"):
            monkeypatch.setenv(name, blank)
        assert home.home_dir() == _new(fake_home)
        old = _old_home(fake_home)
        assert home.pending_migration() and home.home_dir() == old
        monkeypatch.setenv("SLEAP_RTC_HOME", str(fake_home / "x"))
        assert home.home_dir() == fake_home / "x"

    def test_whitespace_around_overrides_is_dropped(self, fake_home, monkeypatch):
        from sleap_connect.protocol_v1.security import sensitive_excluded_paths

        monkeypatch.setenv("SLEAP_CONNECT_HOME", f"  {fake_home / 'x'} ")
        assert home.home_dir() == fake_home / "x"
        assert fake_home / "x" in sensitive_excluded_paths()

    def test_resolving_creates_nothing(self, fake_home):
        home.home_dir()
        home.pending_migration()
        assert list(fake_home.iterdir()) == []

    def test_old_folder_is_used_until_imported(self, fake_home):
        old = _old_home(fake_home)
        assert home.pending_migration()
        assert home.home_dir() == old

    def test_empty_new_folder_does_not_hide_the_old_one(self, fake_home):
        old = _old_home(fake_home)
        _new(fake_home).mkdir(parents=True)
        assert home.home_dir() == old

    def test_ensure_home_dir(self, fake_home):
        p = home.ensure_home_dir()
        assert p == _new(fake_home) and p.is_dir()
        if sys.platform != "win32":
            assert stat.S_IMODE(p.stat().st_mode) == 0o700

    def test_default_data_dir_follows_the_folder(self, fake_home, monkeypatch):
        from sleap_connect.protocol_v1.runner import default_data_dir

        assert default_data_dir() == _new(fake_home) / "protocol_v1"
        monkeypatch.setenv("SLEAP_CONNECT_HOME", str(fake_home / "x"))
        assert default_data_dir() == fake_home / "x" / "protocol_v1"


class TestMigration:
    def test_moves_everything_once(self, fake_home):
        old = _old_home(fake_home)

        message = home.migrate_legacy_home()

        new = _new(fake_home)
        assert str(new) in message and str(old) in message
        assert (new / "protocol_v1" / "identity.json").read_text() == '{"k": 1}'
        assert (new / "config.toml").exists()
        assert not (new / home.IMPORT_MARKER).exists()
        assert home.home_dir() == new
        assert not home.pending_migration()
        assert home.migrate_legacy_home() is None

    def test_imports_sleap_rtc_when_that_is_all_there_is(self, fake_home):
        _old_home(fake_home, ".sleap-rtc")
        assert home.migrate_legacy_home() is not None
        assert (_new(fake_home) / "config.toml").exists()
        assert (fake_home / ".sleap-rtc" / "config.toml").exists()  # via the link

    def test_newest_old_folder_wins_and_the_other_is_left_alone(self, fake_home):
        _old_home(fake_home, ".sleap-connect")
        rtc = _old_home(fake_home, ".sleap-rtc")
        (rtc / "config.toml").write_text("older\n")

        home.migrate_legacy_home()

        assert (_new(fake_home) / "config.toml").read_text() == "[[path_mappings]]\n"
        assert not home._is_link(rtc)
        assert (rtc / "config.toml").read_text() == "older\n"

    def test_leaves_a_link_for_old_paths(self, fake_home):
        old = _old_home(fake_home)
        home.migrate_legacy_home()
        assert home._is_link(old)
        assert os.path.samefile(old, _new(fake_home))
        # An absolute path recorded before the move still works.
        assert (old / "protocol_v1" / "identity.json").read_text() == '{"k": 1}'

    def test_nothing_to_do_without_an_old_folder(self, fake_home):
        assert home.migrate_legacy_home() is None
        assert list(fake_home.iterdir()) == []

    def test_existing_destination_wins(self, fake_home):
        old = _old_home(fake_home)
        new = _new(fake_home)
        new.mkdir(parents=True)
        (new / "config.toml").write_text("newer\n")

        message = home.migrate_legacy_home()
        assert str(old) in message and "not imported or used" in message
        assert home.migrate_legacy_home() is None  # said once

        assert (new / "config.toml").read_text() == "newer\n"
        assert not (new / "protocol_v1").exists()
        assert (old / "config.toml").read_text() == "[[path_mappings]]\n"
        assert not home._is_link(old)
        assert home.home_dir() == new

    def test_empty_destination_counts_as_absent(self, fake_home):
        _old_home(fake_home)
        _new(fake_home).mkdir(parents=True)
        assert home.migrate_legacy_home() is not None
        assert (_new(fake_home) / "config.toml").exists()

    def test_file_in_the_way_is_left_alone(self, fake_home):
        old = _old_home(fake_home)
        (fake_home / ".sleap").mkdir()
        _new(fake_home).write_text("not a folder")

        message = home.migrate_legacy_home()

        assert "is not a folder" in message
        assert _new(fake_home).read_text() == "not a folder"
        assert home.home_dir() == old
        assert (old / "config.toml").exists()

    def test_sleap_root_that_is_a_file_is_left_alone(self, fake_home):
        (fake_home / ".sleap").write_text("something else")

        message = home.migrate_legacy_home()

        assert "is not a folder" in message
        assert (fake_home / ".sleap").read_text() == "something else"
        # A fresh install falls back to the old name.
        assert home.home_dir() == fake_home / ".sleap-connect"
        assert home.ensure_home_dir() == fake_home / ".sleap-connect"

    def test_skipped_with_a_folder_override(self, fake_home, monkeypatch):
        old = _old_home(fake_home)
        monkeypatch.setenv("SLEAP_CONNECT_HOME", str(fake_home / "elsewhere"))
        assert home.migrate_legacy_home() is None
        assert not home.pending_migration()
        assert old.is_dir() and not home._is_link(old)
        assert not (fake_home / ".sleap").exists()

    @pytest.mark.parametrize("state", ["missing", "empty", "in use"])
    @pytest.mark.parametrize("root", ["root", ".sleap"])
    def test_sleap_home_keeps_the_old_folder_out(
        self, fake_home, monkeypatch, root, state
    ):
        """`$SLEAP_HOME` is an override, whatever its value: nothing is moved,
        linked or used from the old locations."""
        old = _old_home(fake_home)
        monkeypatch.setenv("SLEAP_HOME", str(fake_home / root))
        new = fake_home / root / "connect"
        if state != "missing":
            new.mkdir(parents=True)
        if state == "in use":
            # An import interrupted before $SLEAP_HOME was set isn't finished.
            missing = fake_home / ".sleap-rtc"
            (new / home.IMPORT_MARKER).write_text(json.dumps({"link": [str(missing)]}))
        before = sorted(fake_home.rglob("*"))

        assert home.home_dir() == new
        assert not home.pending_migration()
        assert home.migrate_legacy_home() is None
        assert home.home_dir() == new

        assert sorted(fake_home.rglob("*")) == before
        assert old.is_dir() and not home._is_link(old)
        assert home.ensure_home_dir() == new
        assert not (new / "config.toml").exists()

    @pytest.mark.parametrize("blocker", ["root", "root/connect"])
    def test_blocked_sleap_home_is_an_error(self, fake_home, monkeypatch, blocker):
        _old_home(fake_home)
        path = fake_home / blocker
        path.parent.mkdir(exist_ok=True)
        path.write_text("not a folder")
        monkeypatch.setenv("SLEAP_HOME", str(fake_home / "root"))

        assert home.home_dir() == fake_home / "root" / "connect"
        for call in (home.migrate_legacy_home, home.ensure_home_dir):
            with pytest.raises(home.HomeBlockedError) as e:
                call()
            assert str(e.value).startswith(f"{path} is not a folder")
            assert "$SLEAP_HOME" in str(e.value)
        assert path.read_text() == "not a folder"

    def test_blocked_connect_home_is_an_error(self, fake_home, monkeypatch):
        (fake_home / "x").write_text("not a folder")
        monkeypatch.setenv("SLEAP_CONNECT_HOME", str(fake_home / "x"))
        with pytest.raises(home.HomeBlockedError, match="SLEAP_CONNECT_HOME"):
            home.migrate_legacy_home()

    def test_waits_while_a_worker_runs_from_the_old_folder(
        self, fake_home, monkeypatch
    ):
        old = _old_home(fake_home)
        _start_old_worker(monkeypatch, old)
        try:
            message = home.migrate_legacy_home()
            assert str(os.getpid()) in message and "still running" in message
            assert not _new(fake_home).exists()
            assert home.home_dir() == old
            assert not (old / home.IMPORT_MARKER).exists()
        finally:
            _stop_old_worker(monkeypatch, old)

        assert "Moved" in home.migrate_legacy_home()
        assert home.home_dir() == _new(fake_home)

    def test_failed_rename_keeps_the_old_folder(self, fake_home):
        old = _old_home(fake_home)
        (fake_home / ".sleap").mkdir()
        if sys.platform == "win32":
            # A file another process holds open (no FILE_SHARE_DELETE) blocks
            # renaming its folder.
            held = open(old / "protocol_v1" / "identity.json", "rb")
            undo = held.close
        else:
            os.chmod(fake_home, 0o555)  # can't take the old folder out of home

            def undo():
                os.chmod(fake_home, 0o755)

        try:
            if sys.platform != "win32" and os.access(fake_home, os.W_OK):
                pytest.skip("running as root: permissions don't block the rename")
            message = home.migrate_legacy_home()
            assert message.startswith("Couldn't move")
            assert home.home_dir() == old
        finally:
            undo()
        assert not (old / home.IMPORT_MARKER).exists()
        assert (old / "config.toml").exists()
        # Next time it works.
        assert "Moved" in home.migrate_legacy_home()

    def test_interrupted_before_the_rename(self, fake_home):
        """A marker written but the rename never happened: start over."""
        old = _old_home(fake_home)
        (old / home.IMPORT_MARKER).write_text(json.dumps({"link": [str(old)]}))
        assert home.home_dir() == old
        assert "Moved" in home.migrate_legacy_home()
        assert home._is_link(old)
        assert not (_new(fake_home) / home.IMPORT_MARKER).exists()

    def test_interrupted_after_the_rename(self, fake_home):
        """Moved, but the process died before linking and cleaning up: the next
        start finishes the job."""
        old = _old_home(fake_home)
        (old / home.IMPORT_MARKER).write_text(json.dumps({"link": [str(old)]}))
        (fake_home / ".sleap").mkdir()
        os.rename(old, _new(fake_home))

        assert home.home_dir() == _new(fake_home)
        assert home.migrate_legacy_home().startswith("Finished moving")
        assert home.migrate_legacy_home() is None

        assert home._is_link(old)
        assert (old / "config.toml").exists()
        assert not (_new(fake_home) / home.IMPORT_MARKER).exists()

    def test_already_imported_does_nothing(self, fake_home):
        _old_home(fake_home)
        home.migrate_legacy_home()
        before = sorted(p.name for p in _new(fake_home).iterdir())
        for _ in range(3):
            assert home.migrate_legacy_home() is None
        assert sorted(p.name for p in _new(fake_home).iterdir()) == before

    def test_concurrent_starts_import_once(self, fake_home):
        old = _old_home(fake_home)
        for i in range(50):
            (old / "protocol_v1" / f"job-{i}.log").write_text(str(i))
        results = []
        barrier = threading.Barrier(8)

        def start():
            barrier.wait()
            results.append(home.migrate_legacy_home())

        threads = [threading.Thread(target=start) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # One rename moves the folder. (On Windows, renames of the same folder
        # to the same name that were already in flight also report success:
        # they act on the folder already moved, so more than one start may say
        # "Moved", but nothing is copied, merged or lost.)
        assert any(r and r.startswith("Moved") for r in results)
        # A start that saw the import half done finishes it.
        done = ("Moved", "Finished moving")
        assert all(r is None or r.startswith(done) for r in results), results
        new = _new(fake_home)
        assert sorted(p.name for p in (new / "protocol_v1").iterdir()) == sorted(
            ["identity.json"] + [f"job-{i}.log" for i in range(50)]
        )
        assert home._is_link(old)
        assert not (new / home.IMPORT_MARKER).exists()

    def _linked_old_home(self, fake_home, tmp_path_factory):
        elsewhere = tmp_path_factory.mktemp("bigdisk") / "connect"
        elsewhere.mkdir()
        (elsewhere / "config.toml").write_text("x\n")
        assert home.make_dir_link(fake_home / ".sleap-connect", elsewhere)
        return elsewhere

    def test_old_folder_that_is_a_link_is_not_imported(
        self, fake_home, tmp_path_factory
    ):
        elsewhere = self._linked_old_home(fake_home, tmp_path_factory)
        old = fake_home / ".sleap-connect"

        assert not home.pending_migration()
        assert home.home_dir() == _new(fake_home)
        assert home.migrate_legacy_home() is None

        note = home.linked_folder_note()
        assert "is a link" in note and str(elsewhere.resolve()) in note
        home.linked_folder_note_seen()  # not recorded: nothing to record it in
        assert not (fake_home / ".sleap").exists()
        assert home._is_link(old) and os.path.samefile(old, elsewhere)
        assert [p.name for p in elsewhere.iterdir()] == ["config.toml"]
        # Said until it was seen, even once the new folder is in use.
        (home.ensure_home_dir() / "config.toml").write_text("new\n")
        assert home.linked_folder_note() == note
        home.linked_folder_note_seen()
        assert home.linked_folder_note() is None

    @pytest.mark.parametrize("how", ["link", "SLEAP_CONNECT_HOME", "SLEAP_HOME"])
    def test_linked_old_folder_still_in_use(
        self, fake_home, tmp_path_factory, monkeypatch, how
    ):
        """What the note suggests (or any override) also ends it."""
        elsewhere = self._linked_old_home(fake_home, tmp_path_factory)
        if how == "link":
            (fake_home / ".sleap").mkdir()
            assert home.make_dir_link(_new(fake_home), elsewhere)
        else:
            monkeypatch.setenv(how, str(elsewhere))
        assert home.migrate_legacy_home() is None
        assert home.linked_folder_note() is None

    def test_older_real_folder_is_imported_past_a_link(
        self, fake_home, tmp_path_factory
    ):
        elsewhere = self._linked_old_home(fake_home, tmp_path_factory)
        _old_home(fake_home, ".sleap-rtc")
        assert home.migrate_legacy_home().startswith("Moved")
        assert "is a link" in home.linked_folder_note()
        assert (_new(fake_home) / "protocol_v1" / "identity.json").exists()
        assert [p.name for p in elsewhere.iterdir()] == ["config.toml"]

    def test_new_folder_linked_to_the_old_one(self, fake_home):
        """The user's own arrangement: used as it is, with nothing to say."""
        old = _old_home(fake_home)
        (fake_home / ".sleap").mkdir()
        assert home.make_dir_link(_new(fake_home), old)
        assert home.migrate_legacy_home() is None
        assert home.home_dir() == _new(fake_home)
        assert (old / "config.toml").exists()

    def test_new_folder_that_is_a_link_to_an_empty_one_is_kept(self, fake_home):
        old = _old_home(fake_home)
        (fake_home / ".sleap").mkdir()
        (fake_home / "empty").mkdir()
        assert home.make_dir_link(_new(fake_home), fake_home / "empty")

        assert "is a link to an empty folder" in home.migrate_legacy_home()

        assert home._is_link(_new(fake_home))
        assert home.home_dir() == old and (old / "config.toml").exists()

    def test_old_path_that_cannot_be_linked_is_reported(self, fake_home, monkeypatch):
        old = _old_home(fake_home)
        monkeypatch.setattr(home, "make_dir_link", lambda link, target: False)

        message = home.migrate_legacy_home()

        assert message.startswith("Moved")
        assert f"old path {old} couldn't be made a link" in message
        assert not old.exists()
        # The import counts as done.
        assert (_new(fake_home) / "config.toml").exists()
        assert not (_new(fake_home) / home.IMPORT_MARKER).exists()
        assert home.migrate_legacy_home() is None

    def test_old_path_that_exists_again_is_reported(self, fake_home):
        """Interrupted after the rename; an older SLEAP then recreated the old
        folder."""
        new = _new(fake_home)
        new.mkdir(parents=True)
        old = fake_home / ".sleap-connect"
        (new / home.IMPORT_MARKER).write_text(json.dumps({"link": [str(old)]}))
        _old_home(fake_home)

        message = home.migrate_legacy_home()

        assert f"{old} exists again" in message
        assert (old / "config.toml").exists() and not home._is_link(old)
        assert not (new / home.IMPORT_MARKER).exists()

    @pytest.mark.parametrize("marker", ["", "{", "[]", '{"link": 5}', '{"link": "ab"}'])
    def test_unreadable_marker_still_finishes(self, fake_home, marker):
        new = _new(fake_home)
        new.mkdir(parents=True)
        (new / "config.toml").write_text("x\n")
        (new / home.IMPORT_MARKER).write_text(marker)

        assert home.migrate_legacy_home().startswith("Finished moving")

        assert (fake_home / ".sleap-connect" / "config.toml").exists()  # linked
        assert not (new / home.IMPORT_MARKER).exists()
        assert home.migrate_legacy_home() is None

    def test_shell_startup_file_that_is_not_utf8(self, fake_home, monkeypatch):
        from sleap_connect.protocol_v1 import shell_hook

        (fake_home / "rc").write_bytes(b"# caf\xe9\n")
        monkeypatch.setattr(shell_hook, "candidate_files", lambda: [fake_home / "rc"])
        _old_home(fake_home)
        message = home.migrate_legacy_home()
        assert message.startswith("Moved") and "shell reminder" in message
        assert not (_new(fake_home) / home.IMPORT_MARKER).exists()
        assert home.migrate_legacy_home() is None

    def test_another_disk(self, fake_home, monkeypatch):
        old = _old_home(fake_home)
        calls = []

        def rename(src, dst):
            calls.append(src)
            raise OSError(errno.EXDEV, "Invalid cross-device link")

        monkeypatch.setattr(os, "rename", rename)
        message = home.migrate_legacy_home()
        assert "different disks" in message and "$SLEAP_CONNECT_HOME" in message
        assert len(calls) == 1  # trying again can't help
        assert home.home_dir() == old
        assert not (old / home.IMPORT_MARKER).exists()

    def test_worker_recorded_by_another_machine(self, fake_home):
        """A shared home folder: say where it runs and how to clear it."""
        old = _old_home(fake_home)
        (old / "protocol_v1" / "serve.pid").write_text(
            json.dumps({"pid": 1, "started_at": 1.0, "hostname": "node-17"})
        )
        message = home.migrate_legacy_home()
        assert "node-17" in message and "--force-stale" in message
        assert home.home_dir() == old

    @posix_only
    def test_secrets_stay_owner_only(self, fake_home):
        old = _old_home(fake_home)
        os.chmod(old, 0o755)
        os.chmod(old / "protocol_v1" / "identity.json", 0o644)
        (old / "running").mkdir()
        (old / "running" / "abc.run").write_text("1\t2\t3\t/x\n")
        os.chmod(old / "running" / "abc.run", 0o644)

        home.migrate_legacy_home()

        new = _new(fake_home)
        assert stat.S_IMODE(new.stat().st_mode) == 0o700
        for f in ("protocol_v1/identity.json", "running/abc.run"):
            assert stat.S_IMODE((new / f).stat().st_mode) == 0o600, f

    @posix_only
    def test_repoints_the_shell_reminder(self, fake_home, monkeypatch):
        from sleap_connect.protocol_v1 import shell_hook

        old = _old_home(fake_home)
        # A block written before the move: it names the old folder's script.
        monkeypatch.setenv("SLEAP_CONNECT_HOME", str(old))
        shell_hook.install("zsh")
        monkeypatch.delenv("SLEAP_CONNECT_HOME")
        zshrc = fake_home / ".zshrc"
        assert str(old / "shell") in zshrc.read_text()

        home.migrate_legacy_home()

        text = zshrc.read_text()
        assert text.count(shell_hook.BEGIN_MARKER) == 1
        assert str(_new(fake_home) / "shell" / "notice.sh") in text
        assert ".sleap-connect" not in text


class TestLegacySleap:
    """Legacy SLEAP (<= 1.6) owns ~/.sleap/<version>/ and, in its oldest
    releases, loose YAML files at the top of ~/.sleap."""

    def test_import_never_touches_legacy_files(self, fake_home):
        before = _legacy_sleap(fake_home)
        root_mode = (fake_home / ".sleap").stat().st_mode
        _old_home(fake_home)

        home.migrate_legacy_home()
        home.ensure_home_dir()

        for path, (text, mtime) in before.items():
            assert path.read_text() == text
            assert path.stat().st_mtime_ns == mtime
        assert (fake_home / ".sleap").stat().st_mode == root_mode
        assert sorted(p.name for p in (fake_home / ".sleap").iterdir()) == [
            "1.6.3",
            "connect",
            "preferences.yaml",
        ]

    def test_fresh_install_next_to_legacy_sleap(self, fake_home):
        _legacy_sleap(fake_home)
        assert home.migrate_legacy_home() is None
        assert home.ensure_home_dir() == _new(fake_home)

    def test_legacy_sleap_writing_alongside_changes_nothing(self, fake_home):
        _old_home(fake_home)
        home.migrate_legacy_home()
        # Legacy SLEAP upgrades and writes its new version folder.
        (fake_home / ".sleap" / "1.7.0").mkdir()
        (fake_home / ".sleap" / "1.7.0" / "preferences.yaml").write_text("x\n")
        assert home.migrate_legacy_home() is None
        assert home.home_dir() == _new(fake_home)
        assert (home.home_dir() / "config.toml").exists()


def _plain(output: str) -> str:
    """CLI output with colors, rich-click's box borders and line wrapping
    removed, so a message can be matched however wide the terminal is.
    """
    import re

    text = re.sub(r"\x1b\[[0-9;]*m", "", output)
    text = re.sub(r"[│╭╮╰╯─]", " ", text)
    return " ".join(text.split())


class TestCli:
    def test_says_what_moved(self, fake_home):
        from sleap_connect.cli import cli

        _old_home(fake_home)
        result = CliRunner().invoke(cli, ["shell-hook", "status"])
        assert result.exit_code == 0, result.output
        assert "Moved sleap-connect's settings" in _plain(result.output)
        assert _new(fake_home).is_dir()

    def test_commands_keep_working_while_an_old_worker_runs(
        self, fake_home, monkeypatch
    ):
        from sleap_connect.cli import cli

        old = _old_home(fake_home)
        _start_old_worker(monkeypatch, old)
        try:
            result = CliRunner().invoke(cli, ["folders"])
            assert result.exit_code == 0, result.output
            assert "still running" in _plain(result.output)
            assert not _new(fake_home).exists()
        finally:
            _stop_old_worker(monkeypatch, old)

    @pytest.mark.parametrize("flag", ["--managed", "--json", None])
    def test_blocked_sleap_home_is_one_clear_error(self, fake_home, monkeypatch, flag):
        from sleap_connect.cli import cli
        from sleap_connect.protocol_v1 import cli as v1_cli

        # If this ever gets as far as `serve`, it must not start a worker.
        monkeypatch.setattr(v1_cli.serve, "callback", lambda **kwargs: None)
        (fake_home / "root").mkdir()
        blocker = fake_home / "root" / "connect"
        blocker.write_text("not a folder")
        monkeypatch.setenv("SLEAP_HOME", str(fake_home / "root"))
        command = {"--managed": ["serve"], "--json": ["status"], None: ["folders"]}
        result = CliRunner().invoke(cli, command[flag] + ([flag] if flag else []))

        assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
        if flag is None:
            assert "is not a folder" in _plain(result.output)
            return
        (line,) = result.stderr.strip().splitlines()
        assert line.startswith(f"Error: {blocker} is not a folder")
        if flag == "--json":
            assert json.loads(result.stdout) == {"error": line[len("Error: ") :]}

    @pytest.mark.parametrize(
        "args, as_json, managed",
        [
            (["status", "--json"], True, False),
            (["jobs", "--limit", "3", "show", "abc", "--json"], True, False),
            (["clients", "--json"], True, False),
            (["serve", "--managed", "--parent-pid", "1"], False, True),
            (["serve", "--managed", "--a-newer-flag"], False, True),
            # Values, not flags:
            (["status", "--data-dir", "--json"], False, False),
            (["jobs", "show", "--", "--json"], False, False),
            (["add-folder", "--", "--managed"], False, False),
            (["no-such-command", "--json"], False, False),
            ([], False, False),
        ],
    )
    def test_given_options(self, args, as_json, managed):
        import rich_click

        from sleap_connect import cli as top

        ctx = rich_click.Context(top.cli)
        ctx.meta["sleap_connect.args"] = args
        given = top._given_options(ctx)
        assert bool(given.get("as_json")) == as_json
        assert bool(given.get("managed")) == managed

    def test_linked_old_folder_is_said_until_seen(
        self, fake_home, tmp_path_factory, monkeypatch
    ):
        from sleap_connect import cli as top
        from sleap_connect.protocol_v1 import cli as v1_cli

        elsewhere = tmp_path_factory.mktemp("bigdisk")
        assert home.make_dir_link(fake_home / ".sleap-connect", elsewhere)
        (home.ensure_home_dir() / "config.toml").write_text("in use\n")
        monkeypatch.setattr(v1_cli.serve, "callback", lambda **kwargs: None)

        def run(*args, terminal=False):
            monkeypatch.setattr(top, "_in_a_terminal", lambda: terminal)
            return CliRunner().invoke(top.cli, list(args))

        for _ in range(2):  # the app's commands never use it up
            result = run("status", "--json", terminal=True)
            assert "is a link" in json.loads(result.stdout)["notice"]
            assert result.stderr == ""
            result = run("serve", "--managed", terminal=True)
            (line,) = result.stderr.strip().splitlines()
            assert "is a link" in line
            assert "is a link" in _plain(run("folders").stderr)  # e.g. a script

        assert "is a link" in _plain(run("folders", terminal=True).stderr)
        assert "is a link" not in _plain(run("folders", terminal=True).output)
        assert "notice" not in json.loads(run("status", "--json").stdout)

    @pytest.mark.parametrize("note", ["a note", None])
    async def test_ready_file_carries_the_note(self, tmp_path, monkeypatch, note):
        from sleap_connect.protocol_v1 import cli as v1_cli

        class Stop(Exception):
            pass

        def write_ready(path, info):
            assert info.get("notice") == note
            assert "notice" in info or note is None
            raise Stop

        monkeypatch.setattr(v1_cli, "linked_folder_note", lambda: note)
        monkeypatch.setattr(v1_cli.daemon, "write_ready", write_ready)
        monkeypatch.setenv("SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK", "1")
        with pytest.raises(Stop):
            await v1_cli._serve_async(
                "127.0.0.1", 0, None, tmp_path, managed=True, ready_file=tmp_path / "r"
            )


class TestSleapShareToken:
    """The sleap-share Python client's fallback token file is never shared."""

    @pytest.mark.parametrize(
        "folder",
        [
            ".config/sleap-share",
            "Library/Application Support/sleap-share",
            "AppData/Local/sleap-share/sleap-share",
        ],
    )
    def test_default_places(self, fake_home, folder):
        assert self._excluded(fake_home / folder / "credentials")
        assert not self._excluded(fake_home / folder / ".." / ".." / "other")

    @pytest.mark.parametrize(
        "name", ["XDG_CONFIG_HOME", "LOCALAPPDATA", "WIN_PD_OVERRIDE_LOCAL_APPDATA"]
    )
    def test_moved_config_folder(self, fake_home, monkeypatch, name):
        monkeypatch.setenv(name, str(fake_home / "cfg"))
        assert self._excluded(fake_home / "cfg" / "sleap-share" / "credentials")
        assert not self._excluded(fake_home / "cfg" / "other")

    def _excluded(self, path):
        from sleap_connect.path_containment import excluded_by_any
        from sleap_connect.protocol_v1.security import sensitive_excluded_paths

        return excluded_by_any(path, sensitive_excluded_paths())
