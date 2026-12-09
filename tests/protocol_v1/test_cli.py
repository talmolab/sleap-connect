"""Tests for the protocol v1 CLI additions (pair, status, doctor section).

`serve`'s CLI wrapper itself (argument parsing, printing) isn't separately
covered here — it deliberately loops forever until Ctrl-C, and the
substantive behavior it wraps (start_worker_server) already has thorough
integration tests in test_runner.py. Testing the CLI wrapper would mean
either signal-based interruption or timeouts that add flakiness for little
additional coverage.
"""

import re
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
        code_lines = [line for line in lines if re.match(r"sleap-[a-z2-7]{20}", line)]
        assert len(code_lines) == 1, result.output
        decode_pair_code(code_lines[0])  # doesn't raise

    def test_json_flag_prints_a_ticket_as_json(self, tmp_path):
        runner = CliRunner()

        result = runner.invoke(pair, ["--data-dir", str(tmp_path), "--json"])

        assert result.exit_code == 0, result.output
        assert "Pairing ticket" not in result.output
        payload = json.loads(result.output)
        assert isinstance(payload["node_id"], str) and payload["node_id"]
        assert isinstance(payload["secret"], str) and payload["secret"]
        assert isinstance(payload["expires_at"], (int, float))
        assert payload["code"].startswith("sleap-")
        decoded = decode_pair_code(payload["code"])
        assert decoded.node_id == payload["node_id"]
        assert decoded.secret == payload["secret"]

    def test_json_flag_suppresses_running_banner(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon

        other_dir = tmp_path / "other"
        this_dir = tmp_path / "this"
        daemon.acquire_pidfile(other_dir, {"port": 9631, "background": True})
        try:
            result = CliRunner().invoke(pair, ["--data-dir", str(this_dir), "--json"])
        finally:
            daemon.release_pidfile(other_dir)

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["code"].startswith("sleap-")
        assert "Active worker" not in result.output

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
            line
            for line in result.output.splitlines()
            if re.match(r"sleap-[a-z2-7]{20}", line)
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

        assert result.exit_code == 0, result.output
        ticket = json.loads(result.output)
        assert ticket["addrs"] == ["ws://192.168.1.42:9631", "ws://100.64.0.1:9631"]
        assert decode_pair_code(ticket["code"]).addrs == ticket["addrs"]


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

    def test_json_when_not_running_exits_0_with_empty_workers(self, tmp_path):
        by_dir = self._run("--data-dir", str(tmp_path), "--json")
        assert by_dir.exit_code == 0, by_dir.output
        assert json.loads(by_dir.output) == {"managed_api": 1, "workers": []}

        global_res = self._run("--json")
        assert global_res.exit_code == 0, global_res.output
        assert json.loads(global_res.output) == {"managed_api": 1, "workers": []}

    def test_json_emits_full_contract_schema_and_suppresses_banner(self, tmp_path):
        import asyncio
        import socket

        from sleap_connect.jobs.spec import TrainJobSpec
        from sleap_connect.jobs.store import JobStore
        from sleap_connect.protocol_v1 import daemon
        from sleap_connect.protocol_v1.identity import WorkerIdentity
        from sleap_connect.protocol_v1.runner import (
            open_shared_folders,
            open_trust_store,
        )

        data_dir = tmp_path / "managed"
        other_dir = tmp_path / "other"
        persisted = tmp_path / "persisted_dir"
        session_dir = tmp_path / "session_dir"
        persisted.mkdir()
        session_dir.mkdir()

        ident = WorkerIdentity(identity_path(data_dir))
        open_shared_folders(data_dir).add(persisted.resolve())
        open_trust_store(data_dir).add_trusted(
            "peer-node-1",
            {"device_name": "MacBook", "platform": "tauri", "version": "0.2.0"},
        )

        async def _seed():
            async with JobStore(data_dir / "jobs.sqlite") as store:
                await store.create_job("job-1", TrainJobSpec(config_path="/x.yaml"))

        asyncio.run(_seed())

        daemon.acquire_pidfile(other_dir, {"port": 9700, "background": True})
        daemon.acquire_pidfile(
            data_dir,
            {
                "host": "127.0.0.1",
                "port": 9631,
                "blob_port": 9632,
                "network_scope": "remote",
                "relay_host": "us.relay.sleap.ai",
                "mode": "managed",
                "background": False,
                "shutdown_policy": "manual",
                "worker_name": "Studio Mac",
                "session_folders": [
                    str(session_dir.resolve()),
                    str(persisted.resolve()),
                ],
            },
        )
        try:
            res_json = self._run("--data-dir", str(data_dir), "--json")
            res_human = self._run("--data-dir", str(data_dir))
        finally:
            daemon.release_pidfile(data_dir)
            daemon.release_pidfile(other_dir)

        assert res_json.exit_code == 0, res_json.output
        assert "Active worker" not in res_json.output
        parsed = json.loads(res_json.output)
        assert len(parsed["workers"]) == 1
        w = parsed["workers"][0]
        assert set(w.keys()) == {
            "data_dir",
            "pid",
            "hostname",
            "different_host",
            "mode",
            "background",
            "started_at",
            "uptime_secs",
            "worker_name",
            "node_id",
            "network_scope",
            "relay_host",
            "port",
            "blob_port",
            "shutdown_policy",
            "shared_folders",
            "gpu_hold",
            "parent_pid",
            "paired_devices",
            "jobs",
        }
        assert w["gpu_hold"] is False
        assert w["parent_pid"] is None
        assert w["data_dir"] == str(data_dir.resolve())
        assert w["pid"] == os.getpid()
        assert w["hostname"] == socket.gethostname()
        assert w["different_host"] is False
        assert w["mode"] == "managed"
        assert w["background"] is False
        assert isinstance(w["started_at"], float)
        assert isinstance(w["uptime_secs"], (int, float)) and w["uptime_secs"] >= 0
        assert w["worker_name"] == "Studio Mac"
        assert w["node_id"] == ident.node_id
        assert w["network_scope"] == "remote"
        assert w["relay_host"] == "us.relay.sleap.ai"
        assert w["port"] == 9631
        assert w["blob_port"] == 9632
        assert w["shutdown_policy"] == "manual"
        # A managed worker shares only what it was started with (its session
        # folders), never shared_folders.json.
        assert w["shared_folders"] == [
            str(session_dir.resolve()),
            str(persisted.resolve()),
        ]
        assert len(w["paired_devices"]) == 1
        dev = w["paired_devices"][0]
        assert dev["node_id"] == "peer-node-1"
        assert dev["name"] == "MacBook"
        assert dev["platform"] == "tauri"
        assert dev["app_version"] == "0.2.0"
        assert isinstance(dev["paired_at"], float)
        assert isinstance(dev["last_seen_at"], float)
        assert w["jobs"] == {"running": 0, "queued": 1}

        assert res_human.exit_code == 0
        assert "managed by SLEAP" in res_human.output

    def test_json_mode_fallbacks_and_null_node_id(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon

        for name, extra, expected_mode in (
            ("fg", {"background": False}, "foreground"),
            ("bg", {"background": True}, "background"),
            ("ep", {"ephemeral": True, "background": False}, "ephemeral"),
        ):
            d = tmp_path / name
            daemon.acquire_pidfile(d, extra)
            try:
                res = self._run("--data-dir", str(d), "--json")
            finally:
                daemon.release_pidfile(d)
            assert res.exit_code == 0, res.output
            w = json.loads(res.output)["workers"][0]
            assert w["mode"] == expected_mode
            assert w["node_id"] is None


class TestStopCommandJson:
    def test_stop_json_when_nothing_running_exits_0(self, tmp_path):
        from sleap_connect.protocol_v1.cli import stop_cmd

        res_one = CliRunner().invoke(stop_cmd, ["--data-dir", str(tmp_path), "--json"])
        assert res_one.exit_code == 0, res_one.output
        assert json.loads(res_one.output) == {"stopped": []}

        res_all = CliRunner().invoke(stop_cmd, ["--all", "--json"])
        assert res_all.exit_code == 0, res_all.output
        assert json.loads(res_all.output) == {"stopped": []}

    def test_stop_json_suppresses_running_banner(self, tmp_path):
        from sleap_connect.protocol_v1 import daemon
        from sleap_connect.protocol_v1.cli import stop_cmd

        other = tmp_path / "other"
        target = tmp_path / "target"
        daemon.acquire_pidfile(other, {"port": 9631, "background": True})
        try:
            res = CliRunner().invoke(stop_cmd, ["--data-dir", str(target), "--json"])
        finally:
            daemon.release_pidfile(other)

        assert res.exit_code == 0, res.output
        assert json.loads(res.output) == {"stopped": []}
        assert "Active worker" not in res.output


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

    def test_json_empty_returns_empty_clients_list(self, tmp_path):
        from sleap_connect.protocol_v1.cli import clients
        from sleap_connect.protocol_v1.runner import devices_path

        result = CliRunner().invoke(clients, ["--data-dir", str(tmp_path), "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output) == {"clients": []}
        assert not devices_path(tmp_path).exists()

    def test_json_lists_paired_devices(self, tmp_path):
        from sleap_connect.protocol_v1.cli import clients
        from sleap_connect.protocol_v1.runner import open_trust_store

        store = open_trust_store(tmp_path)
        store.add_trusted(
            "node-aaaaaaaaaaaa1",
            {"device_name": "Lab iMac", "platform": "tauri", "version": "0.2.0"},
        )
        store.add_trusted(
            "node-bbbbbbbbbbbb2", {"device_name": "Chrome", "platform": "web"}
        )

        result = CliRunner().invoke(clients, ["--data-dir", str(tmp_path), "--json"])
        assert result.exit_code == 0, result.output
        parsed = json.loads(result.output)
        assert set(parsed.keys()) == {"clients"}
        by_id = {c["node_id"]: c for c in parsed["clients"]}
        assert set(by_id.keys()) == {"node-aaaaaaaaaaaa1", "node-bbbbbbbbbbbb2"}
        imac = by_id["node-aaaaaaaaaaaa1"]
        assert set(imac.keys()) == {
            "node_id",
            "name",
            "platform",
            "app_version",
            "paired_at",
            "last_seen_at",
        }
        assert imac["name"] == "Lab iMac"
        assert imac["platform"] == "tauri"
        assert imac["app_version"] == "0.2.0"
        assert isinstance(imac["paired_at"], float)
        assert isinstance(imac["last_seen_at"], float)
        assert by_id["node-bbbbbbbbbbbb2"]["app_version"] is None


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
            line
            for line in result.output.splitlines()
            if re.match(r"sleap-[a-z2-7]{20}", line)
        )
        assert decode_pair_code(code).addrs == ["ws://127.0.0.1:9700"]
        text = " ".join(result.output.split())
        assert "Local-only by default." in text
        assert "ssh -L 9700:127.0.0.1:9700 -L 9701:127.0.0.1:9701" in text
        assert "Add Worker" in text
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
            line
            for line in result.output.splitlines()
            if re.match(r"sleap-[a-z2-7]{20}", line)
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
