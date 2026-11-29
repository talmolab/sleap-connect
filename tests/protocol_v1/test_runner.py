"""Integration tests for start_worker_server — the full Protocol v2 assembly."""

import asyncio
import urllib.error
import urllib.request

import iroh
import pytest
import websockets

from sleap_connect.auth.keypair import (
    generate_keypair,
    pair_claim_payload,
    public_key_to_b64,
    sign_nonce,
)
from sleap_connect.jobs.builder import DEFAULT_ZMQ_PORTS
from sleap_connect.protocol_v1.envelope import Hello, Req, parse_envelope
from sleap_connect.protocol_v1.iroh_transport import ALPN, IrohStreamTransport
from sleap_connect.protocol_v1.runner import start_worker_server


async def _pair_and_call(ws_port, ticket_secret, priv, node_id, method, params=None):
    ws = await websockets.connect(f"ws://127.0.0.1:{ws_port}")
    await ws.send(
        Hello(
            proto={"min": 2, "max": 2},
            agent={"name": "test-client", "version": "0.0.0", "platform": "test"},
            node_id=node_id,
            nonce="client-nonce",
        ).to_json()
    )
    server_hello = parse_envelope(await ws.recv())
    assert isinstance(server_hello, Hello)

    sig = sign_nonce(priv, pair_claim_payload(server_hello.nonce, ticket_secret))
    await ws.send(
        Req(
            id=0,
            method="pair.claim",
            params={"secret": ticket_secret, "node_id": node_id, "sig": sig},
        ).to_json()
    )
    pair_reply = parse_envelope(await ws.recv())
    assert pair_reply.result == {}

    await ws.send(Req(id=1, method=method, params=params or {}).to_json())
    reply = parse_envelope(await ws.recv())
    await ws.close()
    return reply


class TestStartWorkerServer:
    """Tests that start_worker_server assembles a genuinely working server."""

    async def test_assembles_a_server_that_accepts_a_real_pairing_and_call(
        self, tmp_path
    ):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            port = worker.ws_server.sockets[0].getsockname()[1]
            priv, public_key = generate_keypair()
            client_node_id = public_key_to_b64(public_key)
            ticket = worker.pending_pairings.create(worker.identity.node_id, [])

            reply = await _pair_and_call(
                port, ticket.secret, priv, client_node_id, "jobs.list"
            )

            assert reply.result == {"jobs": []}
            assert worker.trust_store.is_trusted(client_node_id) is True
        finally:
            await worker.close()

    async def test_persists_state_under_data_dir(self, tmp_path):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            assert (tmp_path / "identity.json").exists()
            assert (tmp_path / "jobs.sqlite").exists()
            assert (tmp_path / "admin.token").exists()
        finally:
            await worker.close()
        assert not (tmp_path / "admin.token").exists()

    async def test_reattach_outcomes_reported_for_a_stuck_job_from_a_prior_run(
        self, tmp_path
    ):
        from sleap_connect.jobs.spec import TrainJobSpec
        from sleap_connect.jobs.store import JobStore

        async with JobStore(tmp_path / "jobs.sqlite") as store:
            await store.create_job("job-1", TrainJobSpec(config_path="/x.yaml"))
            await store.update_state("job-1", "running")

        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            assert worker.reattach_outcomes == {"job-1": "marked_failed"}
            record = await worker.store.get_job("job-1")
            assert record.state == "failed"
        finally:
            await worker.close()


class TestFileManagerWiring:
    async def test_fs_mounts_responds_instead_of_unknown_method(self, tmp_path):
        from sleap_connect.worker.file_manager import FileManager

        worker = await start_worker_server(
            host="127.0.0.1", port=0, data_dir=tmp_path, file_manager=FileManager()
        )
        try:
            port = worker.ws_server.sockets[0].getsockname()[1]
            priv, public_key = generate_keypair()
            client_node_id = public_key_to_b64(public_key)
            ticket = worker.pending_pairings.create(worker.identity.node_id, [])

            reply = await _pair_and_call(
                port, ticket.secret, priv, client_node_id, "fs.mounts"
            )

            assert reply.error is None
            assert reply.result == {"mounts": [], "serve_folder": None}
        finally:
            await worker.close()

    async def test_fs_mounts_reports_a_configured_mount(self, tmp_path):
        from sleap_connect.config import MountConfig
        from sleap_connect.worker.file_manager import FileManager

        mount_dir = tmp_path / "data"
        mount_dir.mkdir()
        file_manager = FileManager(
            mounts=[MountConfig(path=str(mount_dir), label="data")]
        )
        worker = await start_worker_server(
            host="127.0.0.1", port=0, data_dir=tmp_path, file_manager=file_manager
        )
        try:
            port = worker.ws_server.sockets[0].getsockname()[1]
            priv, public_key = generate_keypair()
            client_node_id = public_key_to_b64(public_key)
            ticket = worker.pending_pairings.create(worker.identity.node_id, [])

            reply = await _pair_and_call(
                port, ticket.secret, priv, client_node_id, "fs.mounts"
            )

            assert reply.result == {
                "mounts": [{"path": str(mount_dir), "label": "data"}],
                "serve_folder": None,
            }
        finally:
            await worker.close()


async def _wait_for_direct_addresses(endpoint, timeout=5.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if endpoint.addr().direct_addresses():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("endpoint never reported a direct address")


class TestIrohWiring:
    async def test_iroh_endpoint_id_matches_the_workers_node_id(self, tmp_path):
        worker = await start_worker_server(
            host="127.0.0.1",
            port=0,
            data_dir=tmp_path,
            enable_iroh=True,
            iroh_preset=iroh.preset_minimal(),
        )
        try:
            import base64

            decoded = base64.urlsafe_b64decode(worker.identity.node_id + "==")
            assert decoded.hex() == str(worker.iroh_endpoint.id())
        finally:
            await worker.close()

    async def test_a_real_client_can_pair_and_call_over_iroh(self, tmp_path):
        worker = await start_worker_server(
            host="127.0.0.1",
            port=0,
            data_dir=tmp_path,
            enable_iroh=True,
            iroh_preset=iroh.preset_minimal(),
        )
        try:
            await _wait_for_direct_addresses(worker.iroh_endpoint)

            client_ep = await iroh.Endpoint.bind(
                iroh.EndpointOptions(preset=iroh.preset_minimal())
            )
            try:
                priv, public_key = generate_keypair()
                client_node_id = public_key_to_b64(public_key)
                conn = await client_ep.connect(worker.iroh_endpoint.addr(), ALPN)
                bi = await conn.open_bi()
                transport = IrohStreamTransport(conn, bi)

                await transport.send(
                    Hello(
                        proto={"min": 2, "max": 2},
                        agent={
                            "name": "test-client",
                            "version": "0.0.0",
                            "platform": "test",
                        },
                        node_id=client_node_id,
                        nonce="client-nonce",
                    ).to_json()
                )
                hello_reply = parse_envelope(await transport.recv())
                assert isinstance(hello_reply, Hello)
                assert hello_reply.node_id == worker.identity.node_id

                ticket = worker.pending_pairings.create(worker.identity.node_id, [])
                sig = sign_nonce(
                    priv, pair_claim_payload(hello_reply.nonce, ticket.secret)
                )
                await transport.send(
                    Req(
                        id=0,
                        method="pair.claim",
                        params={
                            "secret": ticket.secret,
                            "node_id": client_node_id,
                            "sig": sig,
                        },
                    ).to_json()
                )
                pair_reply = parse_envelope(await transport.recv())
                assert pair_reply.result == {}

                await transport.send(Req(id=1, method="jobs.list", params={}).to_json())
                res = parse_envelope(await transport.recv())
                assert res.result == {"jobs": []}
            finally:
                await client_ep.close()
        finally:
            await worker.close()

    async def test_worker_still_accepts_plain_ws_when_iroh_is_also_enabled(
        self, tmp_path
    ):
        worker = await start_worker_server(
            host="127.0.0.1",
            port=0,
            data_dir=tmp_path,
            enable_iroh=True,
            iroh_preset=iroh.preset_minimal(),
        )
        try:
            ws_port = worker.ws_server.sockets[0].getsockname()[1]
            priv, public_key = generate_keypair()
            client_node_id = public_key_to_b64(public_key)
            ticket = worker.pending_pairings.create(worker.identity.node_id, [])

            reply = await _pair_and_call(
                ws_port, ticket.secret, priv, client_node_id, "jobs.list"
            )
            assert reply.result == {"jobs": []}
        finally:
            await worker.close()


class TestBlobServing:
    async def test_blob_port_is_a_real_bound_port_not_a_placeholder(self, tmp_path):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            assert worker.blob_port not in (0, 1)
            assert worker.blob_port == worker._blob_http_server.server_address[1]
        finally:
            await worker.close()

    async def test_hello_announces_the_real_blob_port(self, tmp_path):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            ws_port = worker.ws_server.sockets[0].getsockname()[1]
            ws = await websockets.connect(f"ws://127.0.0.1:{ws_port}")
            await ws.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id="client-node",
                    nonce="client-nonce",
                ).to_json()
            )
            reply = parse_envelope(await ws.recv())
            assert reply.blob_port == worker.blob_port
            await ws.close()
        finally:
            await worker.close()

    async def test_a_registered_blob_is_fetchable_over_authenticated_http(
        self, tmp_path
    ):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            content = b"real end-to-end predictions bytes"
            f = tmp_path / "predictions.slp"
            f.write_bytes(content)
            from sleap_connect.protocol_v1.blobs import hash_file

            sha256, size = await hash_file(f)
            await worker.blob_index.register(sha256, str(f), size)

            url = f"http://127.0.0.1:{worker.blob_port}/blobs/{sha256}"
            # Unauthenticated request MUST fail with 401.
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(url, timeout=5)
            assert exc.value.code == 401

            # Mint token over authenticated WS RPC `blobs.token` and fetch.
            ws_port = worker.ws_server.sockets[0].getsockname()[1]
            priv, pub = generate_keypair()
            client_node_id = public_key_to_b64(pub)
            ticket = worker.pending_pairings.create(worker.identity.node_id, [])
            tok_reply = await _pair_and_call(
                ws_port,
                ticket.secret,
                priv,
                client_node_id,
                "blobs.token",
                {"sha256": sha256},
            )
            assert tok_reply.error is None
            token = tok_reply.result["token"]

            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {token}"}
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                assert resp.read() == content
        finally:
            await worker.close()

    async def test_blob_server_stops_accepting_connections_after_close(self, tmp_path):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        blob_port = worker.blob_port
        await worker.close()

        with pytest.raises(urllib.error.URLError):
            urllib.request.urlopen(
                f"http://127.0.0.1:{blob_port}/blobs/" + "a" * 64, timeout=2
            )


class TestMetricsWiring:
    async def test_metrics_disabled_by_default(self, tmp_path):
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            assert worker.job_methods.metrics_ports is None
        finally:
            await worker.close()

    async def test_enable_metrics_passes_the_default_zmq_ports(self, tmp_path):
        worker = await start_worker_server(
            host="127.0.0.1", port=0, data_dir=tmp_path, enable_metrics=True
        )
        try:
            assert worker.job_methods.metrics_ports == DEFAULT_ZMQ_PORTS
        finally:
            await worker.close()


class TestPartialStartupCleanup:
    async def test_ws_port_in_use_closes_the_already_started_blob_server(
        self, tmp_path
    ):
        import socket
        import threading

        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            threads_before = set(threading.enumerate())

            with pytest.raises(OSError):
                await start_worker_server(
                    host="127.0.0.1", port=port, blob_port=0, data_dir=tmp_path
                )

        leftover = [
            t
            for t in set(threading.enumerate()) - threads_before
            if t.is_alive() and not t.daemon
        ]
        assert leftover == []


class TestIrohOnlineWait:
    async def test_startup_continues_when_no_relay_arrives_in_time(
        self, tmp_path, caplog
    ):
        # Unreachable custom relay URL in remote mode causes `online()` to time out.
        worker = await start_worker_server(
            host="127.0.0.1",
            port=0,
            data_dir=tmp_path,
            network_scope="remote",
            relay_urls=["https://127.0.0.1:1/"],
            iroh_online_timeout=0.3,
        )
        try:
            assert "found no home relay" in caplog.text
            assert (tmp_path / "iroh_live.json").exists()
        finally:
            await worker.close()


class TestAgentInfo:
    async def test_hello_reports_the_real_version_and_platform(self, tmp_path):
        import sys

        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            port = worker.ws_server.sockets[0].getsockname()[1]
            ws = await websockets.connect(f"ws://127.0.0.1:{port}")
            await ws.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={"name": "t", "version": "0", "platform": "t"},
                    node_id=public_key_to_b64(generate_keypair()[1]),
                    nonce="n",
                ).to_json()
            )
            hello = parse_envelope(await ws.recv())
            await ws.close()
        finally:
            await worker.close()

        assert hello.agent["version"] not in ("", "0.0.0")
        assert hello.agent["platform"] == sys.platform


class TestWorkerInfoWiring:
    async def test_worker_info_is_served(self, tmp_path, monkeypatch):
        from sleap_connect.protocol_v1 import worker_info

        monkeypatch.setattr(
            worker_info,
            "_detect_hardware",
            lambda: {
                "gpu_model": "CPU",
                "gpu_memory_mb": 0,
                "gpu_count": 0,
                "cuda_version": "N/A",
                "sleap_nn_version": "x",
            },
        )
        worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
        try:
            port = worker.ws_server.sockets[0].getsockname()[1]
            ticket = worker.pending_pairings.create(worker.identity.node_id, [])
            priv, pub = generate_keypair()
            node_id = public_key_to_b64(pub)
            reply = await _pair_and_call(
                port, ticket.secret, priv, node_id, "worker.info"
            )
        finally:
            await worker.close()
        assert reply.result["gpu_model"] == "CPU"
        assert reply.result["busy"] is False
        assert "lifecycle" in reply.result
        assert reply.result["lifecycle"]["network_scope"] == "local"
