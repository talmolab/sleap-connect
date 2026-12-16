"""Integration tests for Protocol v2 pair.claim / auth.prove / auth.local against a real WS server.

Uses real Ed25519 keypairs (via sleap_connect.auth.keypair) for the test
"client" side, and a real WorkerIdentity/TrustStore/PendingPairings backing
a real ProtocolV1Server — the whole point is verifying real domain-separated
signatures against real nonces exchanged over a real connection.
"""

import asyncio

import pytest
import websockets

from sleap_connect.auth.keypair import (
    client_auth_payload,
    generate_keypair,
    pair_check_digest,
    pair_claim_payload,
    public_key_to_b64,
    sign_nonce,
)
from sleap_connect.protocol_v1.auth import AuthMethods
from sleap_connect.protocol_v1.envelope import Hello, Req, parse_envelope
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.trust_store import TrustStore

ADMIN_TOKEN = "test-per-boot-admin-token-0123456789abcdef"


@pytest.fixture
def identity(tmp_path):
    return WorkerIdentity(tmp_path / "identity.json")


@pytest.fixture
def trust_store(tmp_path):
    return TrustStore(tmp_path / "trusted.json")


@pytest.fixture
def pending_pairings():
    return PendingPairings()


@pytest.fixture
async def running_server(identity, trust_store, pending_pairings):
    """A ProtocolV1Server with AuthMethods wired in, bound to a free port."""
    server_obj = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
    AuthMethods(
        server_obj,
        identity,
        trust_store,
        pending_pairings,
        admin_token=ADMIN_TOKEN,
    )

    # A protected method to prove the auth gate actually blocks/unblocks it.
    async def echo(params, conn):
        return {"echoed": params}

    server_obj.register("test.echo", echo)

    ws_server = await server_obj.serve("127.0.0.1", 0)
    port = ws_server.sockets[0].getsockname()[1]
    try:
        yield server_obj, port
    finally:
        ws_server.close()
        await ws_server.wait_closed()


def _client_identity():
    """Generate a fresh Ed25519 keypair for a test 'client'."""
    private_key, public_key = generate_keypair()
    node_id = public_key_to_b64(public_key)
    return private_key, node_id


async def _hello(port, node_id, nonce="client-nonce"):
    """Connect and exchange Protocol v2 hello; return (ws, server's hello frame)."""
    ws = await websockets.connect(f"ws://127.0.0.1:{port}")
    await ws.send(
        Hello(
            proto={"min": 2, "max": 2},
            agent={"name": "test-client", "version": "0.0.0", "platform": "test"},
            node_id=node_id,
            nonce=nonce,
        ).to_json()
    )
    server_hello = parse_envelope(await ws.recv())
    assert isinstance(server_hello, Hello)
    return ws, server_hello


async def _call(ws, req_id, method, params=None):
    await ws.send(Req(id=req_id, method=method, params=params or {}).to_json())
    return parse_envelope(await ws.recv())


def _pair_sig(priv, server_nonce: str, secret: str) -> str:
    return sign_nonce(priv, pair_claim_payload(server_nonce, secret))


def _auth_sig(priv, server_nonce: str) -> str:
    return sign_nonce(priv, client_auth_payload(server_nonce))


class TestUnauthenticatedGate:
    """Tests that non-auth methods are blocked before authentication."""

    async def test_protected_method_is_blocked_before_auth(self, running_server):
        _server, port = running_server
        _priv, node_id = _client_identity()
        ws, _server_hello = await _hello(port, node_id)

        reply = await _call(ws, 1, "test.echo", {"x": 1})

        assert reply.error["code"] == "auth.required"
        await ws.close()


class TestPairClaim:
    """Tests for the pair.claim flow."""

    async def test_valid_secret_authenticates_and_trusts_the_client(
        self, running_server, identity, trust_store, pending_pairings
    ):
        server_obj, port = running_server
        priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [f"ws://127.0.0.1:{port}"])
        ws, server_hello = await _hello(port, node_id)

        reply = await _call(
            ws,
            1,
            "pair.claim",
            {
                "secret": ticket.secret,
                "node_id": node_id,
                "sig": _pair_sig(priv, server_hello.nonce, ticket.secret),
            },
        )

        assert reply.result == {}
        assert trust_store.is_trusted(node_id) is True

        # Now authenticated on this same connection — protected methods work.
        echo_reply = await _call(ws, 2, "test.echo", {"x": 1})
        assert echo_reply.result == {"echoed": {"x": 1}}
        await ws.close()

    async def test_secret_is_single_use(
        self, running_server, identity, pending_pairings
    ):
        _server, port = running_server
        priv1, node_id1 = _client_identity()
        priv2, node_id2 = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [])

        ws1, h1 = await _hello(port, node_id1)
        first = await _call(
            ws1,
            1,
            "pair.claim",
            {
                "secret": ticket.secret,
                "node_id": node_id1,
                "sig": _pair_sig(priv1, h1.nonce, ticket.secret),
            },
        )
        assert first.result == {}

        ws2, h2 = await _hello(port, node_id2)
        second = await _call(
            ws2,
            1,
            "pair.claim",
            {
                "secret": ticket.secret,
                "node_id": node_id2,
                "sig": _pair_sig(priv2, h2.nonce, ticket.secret),
            },
        )
        assert second.error["code"] == "auth.pairing_expired"

        await ws1.close()
        await ws2.close()

    async def test_unknown_secret_is_rejected(self, running_server):
        _server, port = running_server
        priv, node_id = _client_identity()
        ws, server_hello = await _hello(port, node_id)

        reply = await _call(
            ws,
            1,
            "pair.claim",
            {
                "secret": "not-a-real-secret",
                "node_id": node_id,
                "sig": _pair_sig(priv, server_hello.nonce, "not-a-real-secret"),
            },
        )

        assert reply.error["code"] == "auth.pairing_expired"
        await ws.close()


class TestAuthProve:
    """Tests for the auth.prove flow (already-paired client reconnecting)."""

    async def test_correct_signature_from_a_trusted_node_authenticates(
        self, running_server, trust_store
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        trust_store.add_trusted(node_id)
        ws, server_hello = await _hello(port, node_id)

        sig = _auth_sig(priv, server_hello.nonce)
        reply = await _call(ws, 1, "auth.prove", {"sig": sig})

        assert reply.result == {}

        echo_reply = await _call(ws, 2, "test.echo", {"x": 1})
        assert echo_reply.result == {"echoed": {"x": 1}}
        await ws.close()

    async def test_wrong_signature_is_rejected(self, running_server, trust_store):
        _server, port = running_server
        _priv, node_id = _client_identity()
        trust_store.add_trusted(node_id)
        ws, _server_hello = await _hello(port, node_id)

        # Sign the wrong thing entirely — not this connection's nonce.
        wrong_priv, _ = _client_identity()
        bad_sig = _auth_sig(wrong_priv, "some-other-value")
        reply = await _call(ws, 1, "auth.prove", {"sig": bad_sig})

        assert reply.error["code"] == "auth.bad_signature"
        await ws.close()

    async def test_correct_signature_from_an_untrusted_node_is_rejected(
        self, running_server
    ):
        _server, port = running_server
        priv, node_id = _client_identity()  # never added to trust_store
        ws, server_hello = await _hello(port, node_id)

        sig = _auth_sig(priv, server_hello.nonce)
        reply = await _call(ws, 1, "auth.prove", {"sig": sig})

        assert reply.error["code"] == "auth.untrusted"
        await ws.close()

    async def test_workers_own_key_is_not_trusted_over_auth_prove(
        self, running_server, identity
    ):
        """Network `_is_self` trust was removed (C1); worker identity is not a trusted client."""
        _server, port = running_server
        ws, server_hello = await _hello(port, identity.node_id)

        sig = identity.sign(client_auth_payload(server_hello.nonce))
        reply = await _call(ws, 1, "auth.prove", {"sig": sig})

        assert reply.error["code"] == "auth.untrusted"
        await ws.close()

    async def test_local_admin_token_authenticates_on_loopback(
        self, running_server, identity, trust_store
    ):
        """Local CLI control authenticates via loopback-only `auth.local` + 0o600 admin token."""
        _server, port = running_server
        ws, _server_hello = await _hello(port, identity.node_id)

        bad = await _call(ws, 1, "auth.local", {"token": "wrong-token"})
        assert bad.error["code"] == "auth.bad_signature"

        ok = await _call(ws, 2, "auth.local", {"token": ADMIN_TOKEN})
        assert ok.result == {}
        echo = await _call(ws, 3, "test.echo", {"x": 1})
        assert echo.result == {"echoed": {"x": 1}}
        assert trust_store.list_devices() == []
        await ws.close()


class TestClientsList:
    """clients.list and what pairing/reconnecting records about a device."""

    async def _hello_named(self, port, node_id, name):
        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        await ws.send(
            Hello(
                proto={"min": 2, "max": 2},
                agent={
                    "name": "sleap-app",
                    "version": "0.1.2",
                    "platform": "tauri",
                    "device_name": name,
                },
                node_id=node_id,
                nonce="client-nonce",
            ).to_json()
        )
        server_hello = parse_envelope(await ws.recv())
        return ws, server_hello

    async def test_pairing_records_the_device_and_clients_list_marks_you(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [f"ws://127.0.0.1:{port}"])
        ws, server_hello = await self._hello_named(port, node_id, "Lab iMac")
        await _call(
            ws,
            1,
            "pair.claim",
            {
                "secret": ticket.secret,
                "node_id": node_id,
                "sig": _pair_sig(priv, server_hello.nonce, ticket.secret),
            },
        )
        trust_store.add_trusted("someone-else")

        reply = await _call(ws, 2, "clients.list")

        by_id = {c["node_id"]: c for c in reply.result["clients"]}
        assert by_id[node_id]["name"] == "Lab iMac"
        assert by_id[node_id]["platform"] == "tauri"
        assert by_id[node_id]["you"] is True
        assert by_id["someone-else"]["you"] is False
        await ws.close()

    async def test_reconnecting_updates_the_name_and_disconnecting_last_seen(
        self, running_server, trust_store
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        trust_store.add_trusted(node_id)
        ws, server_hello = await self._hello_named(port, node_id, "New name")
        sig = _auth_sig(priv, server_hello.nonce)
        await _call(ws, 1, "auth.prove", {"sig": sig})
        [device] = trust_store.list_devices()
        assert device.name == "New name"
        seen_while_connected = device.last_seen_at

        await ws.close()
        for _ in range(50):
            if trust_store.list_devices()[0].last_seen_at > seen_while_connected:
                break
            await asyncio.sleep(0.02)
        assert trust_store.list_devices()[0].last_seen_at > seen_while_connected

    async def test_clients_list_needs_authentication(self, running_server):
        _server, port = running_server
        _priv, node_id = _client_identity()
        ws, _ = await _hello(port, node_id)
        reply = await _call(ws, 1, "clients.list")
        assert reply.error["code"] == "auth.required"
        await ws.close()

    async def test_clients_rename_sets_only_your_own_name(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [f"ws://127.0.0.1:{port}"])
        ws, server_hello = await self._hello_named(port, node_id, "Old name")
        await _call(
            ws,
            1,
            "pair.claim",
            {
                "secret": ticket.secret,
                "node_id": node_id,
                "sig": _pair_sig(priv, server_hello.nonce, ticket.secret),
            },
        )
        trust_store.add_trusted("other", {"device_name": "Other"})

        reply = await _call(ws, 2, "clients.rename", {"name": "Lab iMac"})
        bad = await _call(ws, 3, "clients.rename", {"name": "  "})

        assert reply.result == {}
        assert bad.error["code"] == "clients.bad_name"
        names = {d.node_id: d.name for d in trust_store.list_devices()}
        assert names == {node_id: "Lab iMac", "other": "Other"}
        await ws.close()


async def _paired(port, identity, pending_pairings, priv, node_id):
    """Connect and pair `node_id` via a fresh one-time ticket."""
    ticket = pending_pairings.create(identity.node_id, [f"ws://127.0.0.1:{port}"])
    ws, server_hello = await _hello(port, node_id)
    reply = await _call(
        ws,
        1,
        "pair.claim",
        {
            "secret": ticket.secret,
            "node_id": node_id,
            "sig": _pair_sig(priv, server_hello.nonce, ticket.secret),
        },
    )
    assert reply.result == {}
    return ws


async def _closed(ws) -> bool:
    try:
        await asyncio.wait_for(ws.recv(), timeout=2)
    except websockets.ConnectionClosed:
        return True
    return False


class TestUnpairing:
    """Removing a device cuts it off at its next request or pushed event."""

    async def test_removed_device_is_refused_and_disconnected_on_next_request(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ws = await _paired(port, identity, pending_pairings, priv, node_id)
        assert (await _call(ws, 2, "test.echo", {"x": 1})).result == {
            "echoed": {"x": 1}
        }

        # As `sleap-connect clients remove` would, from another process.
        TrustStore(trust_store._path).remove([node_id])

        reply = await _call(ws, 3, "test.echo", {"x": 1})
        assert reply.error["code"] == "auth.untrusted"
        assert await _closed(ws)

    async def test_removed_device_gets_no_more_events_and_is_disconnected(
        self, running_server, identity, trust_store, pending_pairings
    ):
        server_obj, port = running_server

        async def subscribe(params, conn):
            server_obj.events.subscribe("job_1", conn)
            return {}

        server_obj.register("test.subscribe", subscribe)
        priv, node_id = _client_identity()
        ws = await _paired(port, identity, pending_pairings, priv, node_id)
        await _call(ws, 2, "test.subscribe")

        from sleap_connect.protocol_v1.envelope import Event

        await server_obj.events.publish(
            "job_1", Event(topic="job.log", seq=1, job_id="job_1", data={})
        )
        assert parse_envelope(await ws.recv()).seq == 1

        trust_store.remove([node_id])
        await server_obj.events.publish(
            "job_1", Event(topic="job.log", seq=2, job_id="job_1", data={})
        )
        assert await _closed(ws)

    async def test_other_devices_are_unaffected(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        p1, kept = _client_identity()
        p2, removed = _client_identity()
        ws_kept = await _paired(port, identity, pending_pairings, p1, kept)
        ws_removed = await _paired(port, identity, pending_pairings, p2, removed)

        trust_store.remove([removed])

        assert (await _call(ws_kept, 2, "test.echo", {})).result == {"echoed": {}}
        assert (await _call(ws_removed, 2, "test.echo", {})).error[
            "code"
        ] == "auth.untrusted"
        await ws_kept.close()

    async def test_clients_leave_unpairs_the_caller_and_its_other_connections(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ws_tab1 = await _paired(port, identity, pending_pairings, priv, node_id)
        # A second tab of the same app: same key, re-authenticated with auth.prove.
        ws_tab2, server_hello = await _hello(port, node_id)
        sig = _auth_sig(priv, server_hello.nonce)
        assert (await _call(ws_tab2, 1, "auth.prove", {"sig": sig})).result == {}

        reply = await _call(ws_tab1, 2, "clients.leave")
        assert reply.result == {"removed": True}
        assert await _closed(ws_tab1)
        assert trust_store.is_trusted(node_id) is False

        assert (await _call(ws_tab2, 2, "test.echo", {})).error[
            "code"
        ] == "auth.untrusted"
        assert await _closed(ws_tab2)

    async def test_a_removed_device_can_pair_again(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ws = await _paired(port, identity, pending_pairings, priv, node_id)
        trust_store.remove([node_id])
        await _call(ws, 2, "test.echo", {})
        await _closed(ws)

        ws2 = await _paired(port, identity, pending_pairings, priv, node_id)
        assert (await _call(ws2, 2, "test.echo", {})).result == {"echoed": {}}
        await ws2.close()


def _check(server_nonce: str, secret: str) -> str:
    return pair_check_digest(server_nonce, secret)


class TestPairCheck:
    """`pair.check`: does this worker hold the caller's secret? (consumes nothing)"""

    async def test_hello_announces_pair_check(self, running_server):
        _server, port = running_server
        _priv, node_id = _client_identity()
        ws, server_hello = await _hello(port, node_id)
        assert "pair_check" in (server_hello.features or [])
        await ws.close()

    async def test_yes_for_a_pending_secret_and_nothing_is_consumed(
        self, running_server, identity, trust_store, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [])
        ws, server_hello = await _hello(port, node_id)

        reply = await _call(
            ws,
            1,
            "pair.check",
            {"secret_hash": _check(server_hello.nonce, ticket.secret)},
        )

        assert reply.result == {"pending": True}
        assert pending_pairings.is_pending(ticket.secret) is True
        assert trust_store.is_trusted(node_id) is False
        # Still unauthenticated: a check is not a pairing.
        echo = await _call(ws, 2, "test.echo", {})
        assert echo.error["code"] == "auth.required"

        # ...and the secret still claims afterwards.
        claim = await _call(
            ws,
            3,
            "pair.claim",
            {
                "secret": ticket.secret,
                "node_id": node_id,
                "sig": _pair_sig(priv, server_hello.nonce, ticket.secret),
            },
        )
        assert claim.result == {}
        await ws.close()

    async def test_no_for_an_unknown_secret(
        self, running_server, identity, pending_pairings
    ):
        _server, port = running_server
        _priv, node_id = _client_identity()
        pending_pairings.create(identity.node_id, [])
        ws, server_hello = await _hello(port, node_id)

        reply = await _call(
            ws,
            1,
            "pair.check",
            {"secret_hash": _check(server_hello.nonce, "not-the-secret")},
        )

        assert reply.result == {"pending": False}
        await ws.close()

    async def test_digest_is_bound_to_the_connection_nonce(
        self, running_server, identity, pending_pairings
    ):
        _server, port = running_server
        _priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [])
        ws1, hello1 = await _hello(port, node_id)
        ws2, hello2 = await _hello(port, node_id)
        assert hello1.nonce != hello2.nonce

        # A digest made for connection 1 says nothing on connection 2.
        reply = await _call(
            ws2, 1, "pair.check", {"secret_hash": _check(hello1.nonce, ticket.secret)}
        )
        assert reply.result == {"pending": False}
        await ws1.close()
        await ws2.close()

    async def test_no_for_an_expired_or_claimed_secret(
        self, running_server, identity, pending_pairings
    ):
        _server, port = running_server
        priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [])
        assert pending_pairings.claim(ticket.secret) is True
        ws, server_hello = await _hello(port, node_id)

        reply = await _call(
            ws,
            1,
            "pair.check",
            {"secret_hash": _check(server_hello.nonce, ticket.secret)},
        )
        assert reply.result == {"pending": False}
        await ws.close()

    async def test_a_no_is_not_a_failed_attempt(
        self, identity, trust_store, pending_pairings
    ):
        # Far more "no" answers than failed claims are allowed: none lock out
        # the device's real pair.claim.
        server_obj = ProtocolV1Server(
            node_id=identity.node_id, sign_nonce=identity.sign
        )
        AuthMethods(
            server_obj,
            identity,
            trust_store,
            pending_pairings,
            max_auth_failures=3,
            max_pair_checks=50,
        )
        ws_server = await server_obj.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            priv, node_id = _client_identity()
            ticket = pending_pairings.create(identity.node_id, [])
            ws, server_hello = await _hello(port, node_id)
            for i in range(10):
                reply = await _call(
                    ws,
                    i + 1,
                    "pair.check",
                    {"secret_hash": _check(server_hello.nonce, "nope")},
                )
                assert reply.result == {"pending": False}
            claim = await _call(
                ws,
                99,
                "pair.claim",
                {
                    "secret": ticket.secret,
                    "node_id": node_id,
                    "sig": _pair_sig(priv, server_hello.nonce, ticket.secret),
                },
            )
            assert claim.result == {}
            await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_calls_are_rate_limited(
        self, identity, trust_store, pending_pairings
    ):
        server_obj = ProtocolV1Server(
            node_id=identity.node_id, sign_nonce=identity.sign
        )
        AuthMethods(
            server_obj, identity, trust_store, pending_pairings, max_pair_checks=3
        )
        ws_server = await server_obj.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            _priv, node_id = _client_identity()
            ws, server_hello = await _hello(port, node_id)
            digest = _check(server_hello.nonce, "nope")
            for i in range(3):
                reply = await _call(ws, i + 1, "pair.check", {"secret_hash": digest})
                assert reply.result == {"pending": False}
            limited = await _call(ws, 9, "pair.check", {"secret_hash": digest})
            assert limited.error["code"] == "auth.rate_limited"
            await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    @pytest.mark.parametrize(
        "params",
        [{}, {"secret_hash": "abc"}, {"secret_hash": "A" * 64}, {"secret_hash": 7}],
    )
    async def test_malformed_hash_is_refused(self, running_server, params):
        _server, port = running_server
        _priv, node_id = _client_identity()
        ws, _server_hello = await _hello(port, node_id)
        reply = await _call(ws, 1, "pair.check", params)
        assert reply.error["code"] == "auth.bad_signature"
        await ws.close()

    async def test_never_matches_the_plain_secret(
        self, running_server, identity, pending_pairings
    ):
        # Sending the secret itself (or its bare hash) must not work: only the
        # nonce-bound, domain-separated digest does.
        import hashlib

        _server, port = running_server
        _priv, node_id = _client_identity()
        ticket = pending_pairings.create(identity.node_id, [])
        ws, _server_hello = await _hello(port, node_id)
        bare = hashlib.sha256(ticket.secret.encode()).hexdigest()
        reply = await _call(ws, 1, "pair.check", {"secret_hash": bare})
        assert reply.result == {"pending": False}
        await ws.close()
