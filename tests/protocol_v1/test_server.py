"""Integration tests for ProtocolV1Server — a real WS server, a real client."""

import pytest
import websockets

from sleap_connect.auth.keypair import (
    generate_keypair,
    pair_claim_payload,
    public_key_from_b64,
    public_key_to_b64,
    sign_nonce,
    verify_signature,
    worker_hello_payload,
)
from sleap_connect.protocol_v1.auth import AuthMethods
from sleap_connect.protocol_v1.envelope import Event, Hello, Req, parse_envelope
from sleap_connect.protocol_v1.errors import ProtocolError
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.trust_store import TrustStore


@pytest.fixture
async def running_server(tmp_path):
    """A ProtocolV1Server (with pairing/auth wired in) bound to a free port."""
    identity = WorkerIdentity(tmp_path / "identity.json")
    trust_store = TrustStore(tmp_path / "trusted.json")
    pending_pairings = PendingPairings()
    server_obj = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
    AuthMethods(server_obj, identity, trust_store, pending_pairings)

    ws_server = await server_obj.serve("127.0.0.1", 0)
    port = ws_server.sockets[0].getsockname()[1]
    try:
        yield server_obj, port, pending_pairings, identity
    finally:
        ws_server.close()
        await ws_server.wait_closed()


async def _connect_and_hello(port: int, pending_pairings: PendingPairings, identity):
    """Connect, complete Protocol v2 hello, and pair; return authenticated ws."""
    ws = await websockets.connect(f"ws://127.0.0.1:{port}")
    priv, public_key = generate_keypair()
    client_node_id = public_key_to_b64(public_key)

    await ws.send(
        Hello(
            proto={"min": 2, "max": 2},
            agent={"name": "test-client", "version": "0.0.0", "platform": "test"},
            node_id=client_node_id,
            nonce="client-nonce",
        ).to_json()
    )
    reply = parse_envelope(await ws.recv())
    assert isinstance(reply, Hello)

    ticket = pending_pairings.create(identity.node_id, [])
    sig = sign_nonce(priv, pair_claim_payload(reply.nonce, ticket.secret))
    await ws.send(
        Req(
            id=0,
            method="pair.claim",
            params={"secret": ticket.secret, "node_id": client_node_id, "sig": sig},
        ).to_json()
    )
    pair_reply = parse_envelope(await ws.recv())
    assert pair_reply.result == {}, f"pairing failed in test setup: {pair_reply}"

    return ws


class TestHelloHandshake:
    """Tests for the Protocol v2 hello handshake."""

    async def test_completes_with_matching_protocol_versions(self, running_server):
        _server, port, pending_pairings, identity = running_server

        ws = await _connect_and_hello(port, pending_pairings, identity)
        await ws.close()

    async def test_announces_blob_port_in_its_own_hello_when_configured(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        server_obj = ProtocolV1Server(node_id=identity.node_id, blob_port=9632)
        ws_server = await server_obj.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            ws = await websockets.connect(f"ws://127.0.0.1:{port}")
            await ws.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id="client-node",
                    nonce="client-nonce",
                ).to_json()
            )
            reply = parse_envelope(await ws.recv())
            assert reply.blob_port == 9632
            await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_omits_blob_port_when_not_configured(self, running_server):
        _server, port, _pending_pairings, _identity = running_server

        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        await ws.send(
            Hello(
                proto={"min": 2, "max": 2},
                agent={},
                node_id="client-node",
                nonce="client-nonce",
            ).to_json()
        )
        reply = parse_envelope(await ws.recv())
        assert reply.blob_port is None
        await ws.close()

    async def test_closes_connection_on_protocol_mismatch(self, running_server):
        _server, port, _pending_pairings, _identity = running_server

        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        await ws.send(
            Hello(
                proto={"min": 1, "max": 1},  # v1 rejected by v2-only worker
                agent={},
                node_id="client-node",
                nonce="x",
            ).to_json()
        )
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            await ws.recv()

    async def test_closes_connection_if_first_frame_is_not_hello(self, running_server):
        _server, port, _pending_pairings, _identity = running_server

        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        await ws.send(Req(id=1, method="jobs.list").to_json())
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            await ws.recv()

    async def test_hello_proof_verifies_against_the_workers_own_node_id(
        self, running_server
    ):
        """Domain-separated hello.proof signs 'sleap-connect:v2:worker-hello:' + client_nonce."""
        _server, port, _pending_pairings, identity = running_server

        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        client_nonce = "the-clients-own-nonce"
        await ws.send(
            Hello(
                proto={"min": 2, "max": 2},
                agent={},
                node_id="client-node",
                nonce=client_nonce,
            ).to_json()
        )
        reply = parse_envelope(await ws.recv())
        assert reply.node_id == identity.node_id
        assert reply.proof is not None
        public_key = public_key_from_b64(reply.node_id)
        assert verify_signature(
            public_key, worker_hello_payload(client_nonce), reply.proof
        )
        # Raw (un-prefixed) nonce must NOT verify.
        assert not verify_signature(public_key, client_nonce, reply.proof)
        await ws.close()

    async def test_hello_proof_is_none_when_sign_nonce_is_not_configured(
        self, tmp_path
    ):
        identity = WorkerIdentity(tmp_path / "identity.json")
        server_obj = ProtocolV1Server(node_id=identity.node_id)  # no sign_nonce
        ws_server = await server_obj.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            ws = await websockets.connect(f"ws://127.0.0.1:{port}")
            await ws.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id="client-node",
                    nonce="client-nonce",
                ).to_json()
            )
            reply = parse_envelope(await ws.recv())
            assert reply.proof is None
            await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_hello_proof_does_not_verify_against_a_different_workers_key(
        self, running_server
    ):
        _server, port, _pending_pairings, identity = running_server

        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        await ws.send(
            Hello(
                proto={"min": 2, "max": 2},
                agent={},
                node_id="client-node",
                nonce="the-real-nonce",
            ).to_json()
        )
        reply = parse_envelope(await ws.recv())
        public_key = public_key_from_b64(reply.node_id)
        assert not verify_signature(
            public_key, worker_hello_payload("a-different-nonce"), reply.proof
        )
        await ws.close()


class TestMethodDispatch:
    """Tests for req/res method dispatch."""

    async def test_calls_a_registered_method_and_returns_its_result(
        self, running_server
    ):
        server_obj, port, pending_pairings, identity = running_server

        async def echo(params, conn):
            return {"echoed": params}

        server_obj.register("test.echo", echo)
        ws = await _connect_and_hello(port, pending_pairings, identity)

        await ws.send(Req(id=1, method="test.echo", params={"x": 1}).to_json())
        reply = parse_envelope(await ws.recv())

        assert reply.id == 1
        assert reply.result == {"echoed": {"x": 1}}
        await ws.close()

    async def test_accepts_a_request_well_over_the_old_1_mib_default(
        self, running_server
    ):
        """Post-auth frame cap expands to 256 MiB for real labels_content embeds."""
        server_obj, port, pending_pairings, identity = running_server

        received_size = {}

        async def echo_size(params, conn):
            received_size["n"] = len(params["payload"])
            return {"ok": True}

        server_obj.register("test.echo", echo_size)
        ws = await _connect_and_hello(port, pending_pairings, identity)

        big_payload = "x" * (2 * 1024 * 1024)  # 2 MiB — over the old 1 MiB default
        await ws.send(
            Req(id=1, method="test.echo", params={"payload": big_payload}).to_json()
        )
        reply = parse_envelope(await ws.recv())

        assert reply.result == {"ok": True}
        assert received_size["n"] == 2 * 1024 * 1024
        await ws.close()

    async def test_max_size_still_rejects_a_request_over_the_configured_cap(
        self, tmp_path
    ):
        identity = WorkerIdentity(tmp_path / "identity.json")
        server_obj = ProtocolV1Server(node_id=identity.node_id)
        ws_server = await server_obj.serve("127.0.0.1", 0, max_size=1024)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            ws = await websockets.connect(f"ws://127.0.0.1:{port}")
            with pytest.raises(websockets.exceptions.ConnectionClosedError):
                await ws.send("x" * 2048)
                await ws.recv()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_unknown_method_returns_proto_unknown_method_error(
        self, running_server
    ):
        _server, port, pending_pairings, identity = running_server
        ws = await _connect_and_hello(port, pending_pairings, identity)

        await ws.send(Req(id=1, method="does.not.exist").to_json())
        reply = parse_envelope(await ws.recv())

        assert reply.error["code"] == "proto.unknown_method"
        await ws.close()

    async def test_protocol_error_is_reported_with_its_code(self, running_server):
        server_obj, port, pending_pairings, identity = running_server

        async def raises_not_found(params, conn):
            raise ProtocolError("job.not_found", "No such job", data={"job_id": "x"})

        server_obj.register("test.fail", raises_not_found)
        ws = await _connect_and_hello(port, pending_pairings, identity)

        await ws.send(Req(id=1, method="test.fail").to_json())
        reply = parse_envelope(await ws.recv())

        assert reply.error == {
            "code": "job.not_found",
            "msg": "No such job",
            "data": {"job_id": "x"},
        }
        await ws.close()

    async def test_unexpected_exception_is_reported_as_generic_internal(
        self, running_server
    ):
        server_obj, port, pending_pairings, identity = running_server

        async def raises_boom(params, conn):
            raise RuntimeError("secret-internal-boom")

        server_obj.register("test.boom", raises_boom)
        ws = await _connect_and_hello(port, pending_pairings, identity)

        await ws.send(Req(id=1, method="test.boom").to_json())
        reply = parse_envelope(await ws.recv())

        assert reply.error["code"] == "internal"
        assert "secret-internal-boom" not in reply.error["msg"]
        await ws.close()

    async def test_multiple_requests_are_correlated_by_id(self, running_server):
        server_obj, port, pending_pairings, identity = running_server

        async def echo(params, conn):
            return params

        server_obj.register("test.echo", echo)
        ws = await _connect_and_hello(port, pending_pairings, identity)

        await ws.send(Req(id=1, method="test.echo", params={"n": 1}).to_json())
        await ws.send(Req(id=2, method="test.echo", params={"n": 2}).to_json())

        reply1 = parse_envelope(await ws.recv())
        reply2 = parse_envelope(await ws.recv())

        assert (reply1.id, reply1.result) == (1, {"n": 1})
        assert (reply2.id, reply2.result) == (2, {"n": 2})
        await ws.close()


class TestEventBus:
    """Tests for event push via a registered subscription."""

    async def test_published_events_reach_a_subscribed_connection(self, running_server):
        server_obj, port, pending_pairings, identity = running_server

        async def subscribe(params, conn):
            server_obj.events.subscribe("job-1", conn)
            return {}

        server_obj.register("test.subscribe", subscribe)
        ws = await _connect_and_hello(port, pending_pairings, identity)
        await ws.send(Req(id=1, method="test.subscribe").to_json())
        await ws.recv()

        await server_obj.events.publish(
            "job-1", Event(topic="job.log", seq=1, data={"line": "hi"}, job_id="job-1")
        )
        frame = parse_envelope(await ws.recv())

        assert isinstance(frame, Event)
        assert frame.data == {"line": "hi"}
        await ws.close()

    async def test_events_for_a_different_job_are_not_delivered(self, running_server):
        server_obj, port, pending_pairings, identity = running_server

        async def subscribe(params, conn):
            server_obj.events.subscribe("job-1", conn)
            return {}

        server_obj.register("test.subscribe", subscribe)
        ws = await _connect_and_hello(port, pending_pairings, identity)
        await ws.send(Req(id=1, method="test.subscribe").to_json())
        await ws.recv()

        await server_obj.events.publish(
            "job-2",
            Event(topic="job.log", seq=1, data={"line": "other job"}, job_id="job-2"),
        )
        await ws.send(Req(id=2, method="test.subscribe").to_json())
        reply = parse_envelope(await ws.recv())
        assert reply.id == 2
        await ws.close()
