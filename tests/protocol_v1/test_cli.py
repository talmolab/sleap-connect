"""Tests for the protocol v1 CLI additions (pair, status, doctor section).

`serve`'s CLI wrapper itself (argument parsing, printing) isn't separately
covered here — it deliberately loops forever until Ctrl-C, and the
substantive behavior it wraps (start_worker_server) already has thorough
integration tests in test_runner.py. Testing the CLI wrapper would mean
either signal-based interruption or timeouts that add flakiness for little
additional coverage.
"""

import os
import json

from click.testing import CliRunner

from sleap_connect.protocol_v1.cli import (
    pair,
    print_doctor_section,
)
from sleap_connect.protocol_v1.pair_code import decode_pair_code
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.runner import identity_path
from sleap_connect.protocol_v1.shared_folders import parse_mount


class TestParseMount:
    """Tests for `parse_mount`, the `--mount PATH[:LABEL]` parser."""

    def test_bare_path(self):
        assert parse_mount("/data/videos") == ("/data/videos", None)

    def test_path_with_explicit_label(self):
        assert parse_mount("/data/videos:Lab Data") == ("/data/videos", "Lab Data")

    def test_windows_drive_is_part_of_the_path(self):
        assert parse_mount("C:\\data\\videos") == ("C:\\data\\videos", None)
        assert parse_mount("C:\\data:lab") == ("C:\\data", "lab")

    def test_relative_path(self):
        assert parse_mount("videos:lab") == ("videos", "lab")


class TestPairCommand:
    """Tests for the `sleap-connect pair` command."""

    def test_warns_when_no_worker_is_running(self, tmp_path):
        result = CliRunner().invoke(pair, ["--data-dir", str(tmp_path)])

        assert result.exit_code == 0
        text = " ".join(result.output.split())
        assert "No worker is running, so a device can't connect with this code" in text
        assert "sleap-connect serve" in text

    def test_no_warning_while_a_reachable_worker_runs(self, tmp_path, monkeypatch):
        from sleap_connect.protocol_v1 import cli as v1_cli

        monkeypatch.setattr(v1_cli.daemon, "read_running", lambda d: object())

        result = CliRunner().invoke(
            pair, ["--data-dir", str(tmp_path), "--addr", "ws://10.0.0.1:9631"]
        )

        assert result.exit_code == 0
        assert "⚠" not in result.output and "No worker is running" not in result.output

    def test_warns_for_a_no_iroh_worker_without_addr(self, tmp_path, monkeypatch):
        from sleap_connect.protocol_v1 import cli as v1_cli

        monkeypatch.setattr(v1_cli.daemon, "read_running", lambda d: object())

        result = CliRunner().invoke(pair, ["--data-dir", str(tmp_path)])

        text = " ".join(result.output.split())
        assert "--lan" in text and "--remote" in text

    def test_prints_a_one_line_pairing_code_by_default(self, tmp_path):
        runner = CliRunner()

        result = runner.invoke(pair, ["--data-dir", str(tmp_path)])

        assert result.exit_code == 0
        lines = [line for line in result.output.splitlines() if line.strip()]
        code_lines = [line for line in lines if line.startswith("sleap1")]
        assert len(code_lines) == 1, result.output
        decode_pair_code(code_lines[0])  # doesn't raise

    def test_json_flag_prints_a_ticket_as_json(self, tmp_path):
        runner = CliRunner()

        result = runner.invoke(pair, ["--data-dir", str(tmp_path), "--json"])

        assert result.exit_code == 0
        assert "node_id" in result.output
        assert "secret" in result.output

    def test_creates_an_identity_if_none_exists_yet(self, tmp_path):
        runner = CliRunner()

        runner.invoke(pair, ["--data-dir", str(tmp_path)])

        assert identity_path(tmp_path).exists()

    def test_printed_ticket_is_claimable_by_a_separate_instance(self, tmp_path):
        # Simulates: `sleap-connect pair` mints it, a running `serve` process
        # (a different PendingPairings instance, same data dir) claims it.
        runner = CliRunner()
        result = runner.invoke(pair, ["--data-dir", str(tmp_path)])

        code = next(
            line for line in result.output.splitlines() if line.startswith("sleap1")
        )
        ticket = decode_pair_code(code)

        from sleap_connect.protocol_v1.runner import pairing_path

        claimer = PendingPairings(path=pairing_path(tmp_path))
        assert claimer.claim(ticket.secret) is True

    def test_respects_addr_option(self, tmp_path):
        runner = CliRunner()

        result = runner.invoke(
            pair,
            [
                "--data-dir",
                str(tmp_path),
                "--json",
                "--addr",
                "ws://192.168.1.42:9631",
                "--addr",
                "ws://100.64.0.1:9631",
            ],
        )

        json_start = result.output.index("{")
        json_end = result.output.rindex("}") + 1
        ticket = json.loads(result.output[json_start:json_end])
        assert ticket["addrs"] == ["ws://192.168.1.42:9631", "ws://100.64.0.1:9631"]


class TestDoctorSection:
    """Tests for print_doctor_section."""

    def test_reports_not_yet_generated_before_any_identity_exists(
        self, tmp_path, capsys
    ):
        print_doctor_section(data_dir=tmp_path)

        captured = capsys.readouterr()
        assert "not yet generated" in captured.out

    def test_reports_the_node_id_once_an_identity_exists(self, tmp_path, capsys):
        from sleap_connect.protocol_v1.identity import WorkerIdentity

        identity = WorkerIdentity(identity_path(tmp_path))

        print_doctor_section(data_dir=tmp_path)

        captured = capsys.readouterr()
        assert identity.node_id in captured.out

    def test_reports_paired_client_count(self, tmp_path, capsys):
        from sleap_connect.protocol_v1.runner import open_trust_store

        open_trust_store(tmp_path).add_trusted("some-node-id")

        print_doctor_section(data_dir=tmp_path)

        captured = capsys.readouterr()
        assert "Paired clients: 1" in captured.out


class TestStatusCommand:
    def _run(self, *args):
        from click.testing import CliRunner

        from sleap_connect.protocol_v1.cli import status

        return CliRunner().invoke(status, list(args))

    def test_not_running_exits_1_with_how_to_start(self, tmp_path):
        result = self._run("--data-dir", str(tmp_path))

        assert result.exit_code == 1
        assert "not running" in result.output
        assert "sleap-connect serve" in result.output

    def test_reports_a_running_worker(self, tmp_path):
        import asyncio

        from sleap_connect.jobs.spec import TrainJobSpec
        from sleap_connect.jobs.store import JobStore
        from sleap_connect.protocol_v1 import daemon
        from sleap_connect.protocol_v1.runner import (
            open_shared_folders,
            open_trust_store,
        )

        folder = tmp_path / "data"
        folder.mkdir()
        open_shared_folders(tmp_path).add(folder)
        open_trust_store(tmp_path).add_trusted("node-a", {"device_name": "lab-imac"})

        async def _seed():
            async with JobStore(tmp_path / "jobs.sqlite") as store:
                await store.create_job("job-1", TrainJobSpec(config_path="/x.yaml"))

        asyncio.run(_seed())
        # This test process stands in for the running worker.
        daemon.acquire_pidfile(
            tmp_path,
            {"host": "0.0.0.0", "port": 8765, "iroh": True, "background": True},
        )
        try:
            result = self._run("--data-dir", str(tmp_path))
        finally:
            daemon.release_pidfile(tmp_path)

        assert result.exit_code == 0, result.output
        assert f"running in the background (pid {os.getpid()}" in result.output
        assert "Access:" in result.output
        assert "Remote via relay.sleap.ai" in result.output
        assert str(folder) in result.output
        assert "1 (lab-imac)" in result.output
        assert "0 running, 1 queued" in result.output
        assert "serve.log" in result.output
        assert "stop --data-dir " in result.output
        assert str(tmp_path) in result.output

    def test_finds_workers_through_the_registry(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon

        daemon.acquire_pidfile(tmp_path, {"background": False})
        try:
            result = self._run()
        finally:
            daemon.release_pidfile(tmp_path)

        assert result.exit_code == 0, result.output
        assert "running in a terminal" in result.output
        assert "serve.log" not in result.output


class TestClientsCommand:
    def test_lists_paired_devices(self, tmp_path):
        from sleap_connect.protocol_v1.cli import clients
        from sleap_connect.protocol_v1.runner import open_trust_store

        store = open_trust_store(tmp_path)
        store.add_trusted(
            "node-aaaaaaaaaaaa1",
            {"device_name": "Lab iMac", "platform": "tauri", "version": "0.1.2"},
        )
        store.add_trusted(
            "node-bbbbbbbbbbbb2", {"device_name": "Chrome on macOS", "platform": "web"}
        )

        result = CliRunner().invoke(clients, ["--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        assert "Lab iMac" in result.output and "desktop 0.1.2" in result.output
        assert "Chrome on macOS" in result.output and "browser" in result.output
        assert "2 paired devices." in result.output

    def test_no_devices_yet(self, tmp_path):
        from sleap_connect.protocol_v1.cli import clients

        result = CliRunner().invoke(clients, ["--data-dir", str(tmp_path)])
        assert "No paired devices yet" in result.output


class TestClientsRemove:
    def _store(self, tmp_path):
        from sleap_connect.protocol_v1.runner import open_trust_store

        store = open_trust_store(tmp_path)
        store.add_trusted("aaaa1111", {"device_name": "Rig 1", "platform": "tauri"})
        store.add_trusted("aaaa2222", {"device_name": "Rig 2", "platform": "web"})
        store.add_trusted("bbbb3333", {"device_name": "Lab iMac", "platform": "tauri"})
        store.add_trusted("cccc4444")  # unnamed, from the old allowlist
        return store

    def _run(self, tmp_path, *args, input=None):
        from sleap_connect.protocol_v1.cli import clients

        return CliRunner().invoke(
            clients, ["remove", *args, "--data-dir", str(tmp_path)], input=input
        )

    def test_by_name_any_case_after_confirming(self, tmp_path):
        store = self._store(tmp_path)
        result = self._run(tmp_path, "lab imac", input="y\n")
        assert result.exit_code == 0, result.output
        assert 'Removed "Lab iMac"' in result.output
        assert "bbbb3333" not in store.list_trusted()

    def test_declining_removes_nothing(self, tmp_path):
        store = self._store(tmp_path)
        result = self._run(tmp_path, "Rig 1", input="n\n")
        assert "Nothing removed." in result.output
        assert len(store.list_trusted()) == 4

    def test_by_id_prefix_with_yes(self, tmp_path):
        store = self._store(tmp_path)
        result = self._run(tmp_path, "cccc", "--yes")
        assert result.exit_code == 0, result.output
        assert 'Removed "(unnamed)"' in result.output
        assert "cccc4444" not in store.list_trusted()

    def test_ambiguous_prefix_lists_matches_and_removes_nothing(self, tmp_path):
        store = self._store(tmp_path)
        result = self._run(tmp_path, "aaaa", "--yes")
        assert result.exit_code != 0
        assert "matches 2 devices" in result.output
        assert "Rig 1" in result.output and "Rig 2" in result.output
        assert len(store.list_trusted()) == 4

    def test_unknown_target(self, tmp_path):
        self._store(tmp_path)
        result = self._run(tmp_path, "nope", "--yes")
        assert result.exit_code != 0
        assert 'No paired device matches "nope"' in result.output

    def test_all_removes_devices_and_unused_pairing_codes(self, tmp_path):
        from sleap_connect.protocol_v1.pairing import PendingPairings
        from sleap_connect.protocol_v1.runner import pairing_path

        store = self._store(tmp_path)
        ticket = PendingPairings(path=pairing_path(tmp_path)).create("worker", [])
        result = self._run(tmp_path, "--all", input="y\n")
        assert result.exit_code == 0, result.output
        assert (
            "Remove ALL 4 paired devices and invalidate 1 unused pairing code?"
            in result.output
        )
        assert "Removed 4 devices; invalidated 1 pairing code." in result.output
        assert store.list_trusted() == set()
        assert (
            PendingPairings(path=pairing_path(tmp_path)).claim(ticket.secret) is False
        )

    def test_needs_a_target_or_all(self, tmp_path):
        self._store(tmp_path)
        assert self._run(tmp_path).exit_code != 0
        assert self._run(tmp_path, "Rig 1", "--all").exit_code != 0

    def test_listing_still_works_without_a_subcommand(self, tmp_path):
        from sleap_connect.protocol_v1.cli import clients

        self._store(tmp_path)
        result = CliRunner().invoke(clients, ["--data-dir", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert "4 paired devices." in result.output


class TestLocalOnly:
    """`serve --local-only`: nothing listens on the network, and `pair`,
    `status` and `doctor` say so (talmolab/sleap-connect#122, item 5).
    """

    def _running_local_only(self, tmp_path, **details):
        from sleap_connect.protocol_v1 import daemon

        # This test process stands in for a running `serve --local-only`.
        daemon.acquire_pidfile(
            tmp_path,
            {
                "host": "127.0.0.1",
                "port": 9700,
                "blob_port": None,
                "iroh": False,
                "local_only": True,
                "background": True,
                **details,
            },
        )

    def test_resolve_network_scope(self):
        import click
        import pytest

        from sleap_connect.protocol_v1.cli import _resolve_network_scope

        # Default: local-only on 127.0.0.1
        assert _resolve_network_scope(
            host=None, local_only=False, lan=False, remote=False, iroh=None
        ) == ("127.0.0.1", "local")
        assert _resolve_network_scope(
            host=None, local_only=True, lan=False, remote=False, iroh=None
        ) == ("127.0.0.1", "local")
        assert _resolve_network_scope(
            host="::1", local_only=True, lan=False, remote=False, iroh=None
        ) == ("::1", "local")
        assert _resolve_network_scope(
            host="localhost", local_only=False, lan=True, remote=False, iroh=None
        ) == ("localhost", "lan")
        assert _resolve_network_scope(
            host=None, local_only=False, lan=False, remote=True, iroh=None
        ) == ("127.0.0.1", "remote")
        # Non-loopback host is ALWAYS refused (H6).
        with pytest.raises(click.UsageError, match="loopback"):
            _resolve_network_scope(
                host="0.0.0.0", local_only=False, lan=False, remote=False, iroh=None
            )
        with pytest.raises(click.UsageError, match="turns iroh off"):
            _resolve_network_scope(
                host=None, local_only=True, lan=False, remote=False, iroh=True
            )
        with pytest.raises(click.UsageError, match="at most one"):
            _resolve_network_scope(
                host=None, local_only=True, lan=True, remote=False, iroh=None
            )

    # The pairing code must point at the loopback address a tunnel forwards.
    def test_pair_code_carries_the_loopback_address(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon

        self._running_local_only(tmp_path)
        try:
            result = CliRunner().invoke(pair, ["--data-dir", str(tmp_path)])
        finally:
            daemon.release_pidfile(tmp_path)

        assert result.exit_code == 0, result.output
        code = next(
            line for line in result.output.splitlines() if line.startswith("sleap1")
        )
        assert decode_pair_code(code).addrs == ["ws://127.0.0.1:9700"]
        text = " ".join(result.output.split())
        assert "Local-only by default." in text
        assert "ssh -L 9700:127.0.0.1:9700 -L 9701:127.0.0.1:9701" in text
        assert "Paste a sleap1 code instead" in text
        # Not the --no-iroh advice to add this machine's network IP.
        assert "--no-iroh" not in text

    # An explicit --addr still wins over the loopback default.
    def test_pair_addr_option_overrides_the_loopback_address(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon

        self._running_local_only(tmp_path)
        try:
            result = CliRunner().invoke(
                pair,
                ["--data-dir", str(tmp_path), "--addr", "ws://127.0.0.1:19631"],
            )
        finally:
            daemon.release_pidfile(tmp_path)

        code = next(
            line for line in result.output.splitlines() if line.startswith("sleap1")
        )
        assert decode_pair_code(code).addrs == ["ws://127.0.0.1:19631"]

    # `status` must not suggest a local-only worker is on the network.
    def test_status_says_this_machine_only(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon
        from sleap_connect.protocol_v1.cli import status

        self._running_local_only(tmp_path)
        try:
            result = CliRunner().invoke(status, ["--data-dir", str(tmp_path)])
        finally:
            daemon.release_pidfile(tmp_path)

        assert result.exit_code == 0, result.output
        assert "Access:" in result.output
        assert "This machine only (127.0.0.1:9700)" in result.output
        assert "until_jobs_done" not in result.output

    # `doctor` reports who can reach the running worker.
    def test_doctor_says_this_machine_only(self, tmp_path, capsys):
        from sleap_connect.protocol_v1 import daemon

        self._running_local_only(tmp_path, blob_port=9800)
        try:
            print_doctor_section(data_dir=tmp_path)
        finally:
            daemon.release_pidfile(tmp_path)

        out = " ".join(capsys.readouterr().out.split())
        assert (
            "Running: yes, ws://127.0.0.1:9700 and blob port 9800, local only (iroh off)"
        ) in out

    # Remote iroh worker reports its relay scope cleanly.
    def test_doctor_reports_a_network_worker(self, tmp_path, capsys):
        from sleap_connect.protocol_v1 import daemon

        daemon.acquire_pidfile(
            tmp_path,
            {
                "host": "127.0.0.1",
                "port": 9631,
                "iroh": True,
                "network_scope": "remote",
            },
        )
        try:
            print_doctor_section(data_dir=tmp_path)
        finally:
            daemon.release_pidfile(tmp_path)

        out = capsys.readouterr().out
        assert (
            "Running: yes, ws://127.0.0.1:9631, remote via iroh (relay: relay.sleap.ai)"
            in out
        )

    # With no worker, doctor says so instead of guessing an address.
    def test_doctor_reports_no_worker(self, tmp_path, capsys):
        print_doctor_section(data_dir=tmp_path)

        assert "Running: no" in capsys.readouterr().out
