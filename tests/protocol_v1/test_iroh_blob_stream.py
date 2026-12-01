"""Integration tests for authenticated iroh blob-range-read streams."""

import asyncio
import json

import iroh
import pytest

from sleap_connect.auth.keypair import (
    generate_keypair,
    pair_claim_payload,
    public_key_to_b64,
    sign_nonce,
)
from sleap_connect.protocol_v1.auth import AuthMethods
from sleap_connect.protocol_v1.blobs import BlobIndex, compute_chunk_hashes, hash_file
from sleap_connect.protocol_v1.envelope import Hello, Req, parse_envelope
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.iroh_transport import (
    ALPN,
    IrohStreamTransport,
    read_frame,
    write_frame,
)
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.trust_store import TrustStore

_MINIMAL = iroh.preset_minimal


async def _wait_for_direct_addresses(endpoint, timeout=5.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if endpoint.addr().direct_addresses():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("endpoint never reported a direct address")


@pytest.fixture
async def running_iroh_server_with_blob(tmp_path):
    """A ProtocolV1Server wired to AuthMethods + BlobIndex on a local iroh endpoint."""
    identity = WorkerIdentity(tmp_path / "identity.json")
    trust_store = TrustStore(tmp_path / "devices.sqlite")
    pending = PendingPairings()
    blob_index = BlobIndex(tmp_path / "blobs.sqlite")
    server_obj = ProtocolV1Server(
        node_id=identity.node_id,
        sign_nonce=identity.sign,
        blob_index=blob_index,
    )
    AuthMethods(server_obj, identity, trust_store, pending)

    endpoint = await iroh.Endpoint.bind(
        iroh.EndpointOptions(preset=_MINIMAL(), alpns=[ALPN])
    )
    await _wait_for_direct_addresses(endpoint)
    serve_task = asyncio.create_task(server_obj.serve_iroh(endpoint))
    try:
        yield server_obj, endpoint, blob_index, pending, identity, trust_store, tmp_path
    finally:
        await endpoint.close()
        serve_task.cancel()


async def _connect_authed_and_open_blob(
    server_addr, sha256, pending: PendingPairings, identity: WorkerIdentity
):
    """Dial, authenticate on the control stream (Protocol v2), then open a blob stream."""
    client_ep = await iroh.Endpoint.bind(iroh.EndpointOptions(preset=_MINIMAL()))
    conn = await client_ep.connect(server_addr, ALPN)
    priv, pub = generate_keypair()
    client_node_id = public_key_to_b64(pub)

    control_bi = await conn.open_bi()
    control = IrohStreamTransport(conn, control_bi)
    await control.send(
        Hello(
            proto={"min": 2, "max": 2},
            agent={"name": "test", "version": "0", "platform": "test"},
            node_id=client_node_id,
            nonce="client-nonce",
        ).to_json()
    )
    server_hello = parse_envelope(await control.recv())
    assert isinstance(server_hello, Hello)

    ticket = pending.create(identity.node_id, [])
    sig = sign_nonce(priv, pair_claim_payload(server_hello.nonce, ticket.secret))
    await control.send(
        Req(
            id=1,
            method="pair.claim",
            params={"secret": ticket.secret, "node_id": client_node_id, "sig": sig},
        ).to_json()
    )
    pair_res = parse_envelope(await control.recv())
    assert pair_res.result == {}

    blob_bi = await conn.open_bi()
    blob_send, blob_recv = blob_bi.send(), blob_bi.recv()
    await write_frame(blob_send, json.dumps({"sha256": sha256}))
    open_reply = json.loads(await read_frame(blob_recv))

    return client_ep, control, blob_send, blob_recv, open_reply, client_node_id


class TestBlobStreamCoexistsWithControlStream:
    async def test_unauthenticated_blob_stream_is_rejected(
        self, running_iroh_server_with_blob
    ):
        _srv, endpoint, blob_index, _pending, _id, _trust, tmp_path = (
            running_iroh_server_with_blob
        )
        f = tmp_path / "secret.bin"
        f.write_bytes(b"top secret")
        sha256, size = await hash_file(f)
        await blob_index.register(sha256, str(f), size, await compute_chunk_hashes(f))

        client_ep = await iroh.Endpoint.bind(iroh.EndpointOptions(preset=_MINIMAL()))
        conn = await client_ep.connect(endpoint.addr(), ALPN)
        try:
            # Complete hello on the control stream and keep it open (without
            # authenticating) so QUIC delivers the control stream first and the
            # server's blob-stream acceptor handles `blob_bi` deterministically.
            _priv, pub = generate_keypair()
            control_bi = await conn.open_bi()
            control = IrohStreamTransport(conn, control_bi)
            await control.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={"name": "test", "version": "0", "platform": "test"},
                    node_id=public_key_to_b64(pub),
                    nonce="unauth-client-nonce",
                ).to_json()
            )
            server_hello = parse_envelope(await control.recv())
            assert isinstance(server_hello, Hello)

            blob_bi = await conn.open_bi()
            await write_frame(blob_bi.send(), json.dumps({"sha256": sha256}))
            reply = json.loads(await read_frame(blob_bi.recv()))
            assert reply == {"ok": False, "error": "auth_required"}
        finally:
            await client_ep.close()

    async def test_control_and_blob_streams_are_both_independently_usable(
        self, running_iroh_server_with_blob
    ):
        server_obj, endpoint, blob_index, pending, identity, _trust, tmp_path = (
            running_iroh_server_with_blob
        )

        async def ping(params, conn):
            return {"pong": True}

        server_obj.register("test.ping", ping)

        f = tmp_path / "out.bin"
        f.write_bytes(b"hello blob world")
        sha256, size = await hash_file(f)
        chunk_hashes = await compute_chunk_hashes(f)
        await blob_index.register(sha256, str(f), size, chunk_hashes)

        client_ep, control, _blob_send, _blob_recv, open_reply, _cid = (
            await _connect_authed_and_open_blob(
                endpoint.addr(), sha256, pending, identity
            )
        )
        try:
            assert open_reply["ok"] is True
            assert open_reply["size"] == size

            await control.send(Req(id=2, method="test.ping", params={}).to_json())
            res = parse_envelope(await control.recv())
            assert res.result == {"pong": True}
        finally:
            await client_ep.close()


class TestBlobStreamReads:
    async def test_sequential_reads_including_nonzero_offset_and_eof_clamp(
        self, running_iroh_server_with_blob
    ):
        _srv, endpoint, blob_index, pending, identity, _trust, tmp_path = (
            running_iroh_server_with_blob
        )
        payload = bytes(range(256)) * 4  # 1024 bytes
        f = tmp_path / "out.bin"
        f.write_bytes(payload)
        sha256, size = await hash_file(f)
        chunk_hashes = await compute_chunk_hashes(f)
        await blob_index.register(sha256, str(f), size, chunk_hashes)

        client_ep, _control, send, recv, open_reply, _cid = (
            await _connect_authed_and_open_blob(
                endpoint.addr(), sha256, pending, identity
            )
        )
        try:
            assert open_reply["chunkSize"] > 0
            assert open_reply["chunkHashes"] == chunk_hashes

            await write_frame(send, json.dumps({"offset": 0, "length": 100}))
            header = json.loads(await read_frame(recv))
            assert header["ok"] is True
            assert header["size"] == 100
            body = await recv.read_exact(100)
            assert body == payload[0:100]

            await write_frame(send, json.dumps({"offset": 500, "length": 50}))
            header = json.loads(await read_frame(recv))
            assert header["size"] == 50
            body = await recv.read_exact(50)
            assert body == payload[500:550]

            await write_frame(send, json.dumps({"offset": size - 10, "length": 1000}))
            header = json.loads(await read_frame(recv))
            assert header["size"] == 10
            body = await recv.read_exact(10)
            assert body == payload[size - 10 :]
        finally:
            await client_ep.close()

    async def test_not_found_at_open(self, running_iroh_server_with_blob):
        _srv, endpoint, _blob_index, pending, identity, _trust, _tmp_path = (
            running_iroh_server_with_blob
        )
        client_ep, _control, _send, _recv, open_reply, _cid = (
            await _connect_authed_and_open_blob(
                endpoint.addr(), "a" * 64, pending, identity
            )
        )
        try:
            assert open_reply == {"ok": False, "error": "not_found"}
        finally:
            await client_ep.close()

    async def test_a_worker_with_no_blob_index_reports_not_found(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        server_obj = ProtocolV1Server(
            node_id=identity.node_id, sign_nonce=identity.sign
        )
        AuthMethods(server_obj, identity, trust_store, pending)

        endpoint = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=_MINIMAL(), alpns=[ALPN])
        )
        await _wait_for_direct_addresses(endpoint)
        serve_task = asyncio.create_task(server_obj.serve_iroh(endpoint))
        try:
            client_ep, _control, _send, _recv, open_reply, _cid = (
                await _connect_authed_and_open_blob(
                    endpoint.addr(), "b" * 64, pending, identity
                )
            )
            try:
                assert open_reply == {"ok": False, "error": "not_found"}
            finally:
                await client_ep.close()
        finally:
            await endpoint.close()
            serve_task.cancel()
