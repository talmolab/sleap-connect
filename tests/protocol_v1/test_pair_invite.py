"""Tests for Protocol v2 `sleap2` reverse-bootstrap pairing over iroh and loopback."""

import asyncio
import json
import time

import iroh
import pytest

from sleap_connect.auth.keypair import (
    generate_keypair,
    invite_accept_payload,
    invite_offer_payload,
    public_key_from_b64,
    public_key_to_b64,
    sign_nonce,
    verify_signature,
)
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.iroh_transport import read_frame, write_frame
from sleap_connect.protocol_v1.pair_code import PairInvite, _b64url_encode
from sleap_connect.protocol_v1.pair_invite import (
    PAIR_INVITE_ALPN,
    PairInviteError,
    claim_invite_over_iroh,
)
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.trust_store import TrustStore

_MINIMAL = iroh.preset_minimal


async def _wait_for_direct_addresses(endpoint, timeout=5.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if endpoint.addr().direct_addresses():
            return endpoint.addr().direct_addresses()
        await asyncio.sleep(0.02)
    raise AssertionError("endpoint never reported a direct address")


async def _spawn_fake_app_listener(
    expected_secret: str,
    *,
    reject_reason: str | None = None,
    bad_client_sig: bool = False,
):
    """Run a fake Protocol v2 sleap-app iroh invite listener on `PAIR_INVITE_ALPN`."""
    client_priv, client_pub = generate_keypair()
    client_node_id = public_key_to_b64(client_pub)

    endpoint = await iroh.Endpoint.bind(
        iroh.EndpointOptions(preset=_MINIMAL(), alpns=[PAIR_INVITE_ALPN])
    )
    direct_addrs = await _wait_for_direct_addresses(endpoint)
    app_iroh_id = _b64url_encode(endpoint.id().to_bytes())
    captured: dict = {}

    async def _serve():
        incoming = await endpoint.accept_next()
        if incoming is None:
            return
        accepting = await incoming.accept()
        conn = await accepting.connect()
        captured["remote_node_id"] = _b64url_encode(conn.remote_id().to_bytes())
        bi = await conn.accept_bi()
        send, recv = bi.send(), bi.recv()
        raw = await read_frame(recv)
        offer = json.loads(raw)
        captured["offer"] = offer

        # Verify Protocol v2 canonical invite.offer signature covering ALL fields.
        assert offer.get("v") == 2
        worker_pub = public_key_from_b64(offer["worker_node_id"])
        iroh_info = offer.get("iroh") or {}
        offer_payload = invite_offer_payload(
            secret=expected_secret,
            app_iroh_id=app_iroh_id,
            worker_node_id=offer["worker_node_id"],
            worker_nonce=offer["worker_nonce"],
            worker_name=offer.get("worker_name"),
            ephemeral=bool(offer.get("ephemeral", False)),
            iroh_node_id=iroh_info.get("node_id"),
            iroh_relay_url=iroh_info.get("relay_url"),
            iroh_direct_addrs=iroh_info.get("direct_addrs") or [],
            addrs=offer.get("addrs") or [],
        )
        captured["worker_sig_valid"] = verify_signature(
            worker_pub, offer_payload, offer["worker_sig"]
        )

        if reject_reason is not None:
            await write_frame(
                send,
                json.dumps({"v": 2, "type": "invite.reject", "reason": reject_reason}),
            )
            await send.finish()
            try:
                await asyncio.wait_for(read_frame(recv), timeout=2.0)
            except (asyncio.TimeoutError, Exception):
                pass
            return

        sig_payload = invite_accept_payload(
            secret=expected_secret,
            worker_nonce=offer["worker_nonce"],
            worker_node_id=offer["worker_node_id"],
            client_node_id=client_node_id,
        )
        client_sig = (
            sign_nonce(client_priv, "wrong-payload")
            if bad_client_sig
            else sign_nonce(client_priv, sig_payload)
        )
        await write_frame(
            send,
            json.dumps(
                {
                    "v": 2,
                    "type": "invite.accept",
                    "client_node_id": client_node_id,
                    "client_sig": client_sig,
                    "agent": {
                        "name": "sleap-app",
                        "version": "0.2.0-0",
                        "platform": "tauri",
                        "device_name": "Talmo MacBook",
                    },
                }
            ),
        )
        ack_raw = await read_frame(recv)
        captured["ack"] = json.loads(ack_raw) if ack_raw else None
        await send.finish()

    task = asyncio.create_task(_serve())
    return endpoint, app_iroh_id, direct_addrs, client_node_id, captured, task


class TestPendingPairingsRegister:
    def test_register_persists_and_is_pending_across_instances(self, tmp_path):
        path = tmp_path / "pairing_tickets.json"
        writer = PendingPairings(path=path)
        reader = PendingPairings(path=path)

        writer.register("ext-secret-1234", time.time() + 3600)
        assert reader.is_pending("ext-secret-1234") is True
        assert reader.claim("ext-secret-1234") is True
        assert writer.is_pending("ext-secret-1234") is False
        assert reader.claim("ext-secret-1234") is False


class TestIrohPairInviteHandshake:
    async def test_completes_reverse_bootstrap_and_trusts_client(self, tmp_path):
        secret = _b64url_encode(b"0123456789abcdef")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings(path=tmp_path / "pairing_tickets.json")
        pending.register(secret, time.time() + 600)

        app_ep, app_id, direct_addrs, client_node_id, captured, task = (
            await _spawn_fake_app_listener(secret)
        )
        try:
            invite = PairInvite(
                secret=secret,
                expires_at=time.time() + 600,
                app_iroh_id=app_id,
                relay_url=None,
                ws_port=9631,
            )
            paired = await claim_invite_over_iroh(
                invite,
                identity,
                trust_store,
                pending_pairings=pending,
                worker_name="gpu-node-1 (SLURM 42)",
                ephemeral=True,
                iroh_section={
                    "node_id": identity.node_id,
                    "relay_url": "https://us.relay.sleap.ai/",
                    "direct_addrs": [],
                },
                iroh_preset=_MINIMAL(),
                app_direct_addrs=direct_addrs,
                timeout=10.0,
            )
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            await app_ep.close()

        assert paired.node_id == client_node_id
        assert paired.device_name == "Talmo MacBook"
        assert paired.platform == "tauri"
        assert trust_store.is_trusted(client_node_id) is True
        assert pending.is_pending(secret) is False
        assert captured["worker_sig_valid"] is True
        assert captured["remote_node_id"] == identity.node_id
        assert captured["offer"]["v"] == 2
        assert captured["offer"]["worker_name"] == "gpu-node-1 (SLURM 42)"
        assert captured["offer"]["ephemeral"] is True
        assert captured["ack"] == {"v": 2, "type": "invite.ok"}

    async def test_rejects_bad_client_signature_without_trusting(self, tmp_path):
        secret = _b64url_encode(b"fedcba9876543210")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")

        app_ep, app_id, direct_addrs, client_node_id, captured, task = (
            await _spawn_fake_app_listener(secret, bad_client_sig=True)
        )
        try:
            invite = PairInvite(
                secret=secret,
                expires_at=time.time() + 600,
                app_iroh_id=app_id,
            )
            with pytest.raises(PairInviteError, match="signature"):
                await claim_invite_over_iroh(
                    invite,
                    identity,
                    trust_store,
                    iroh_preset=_MINIMAL(),
                    app_direct_addrs=direct_addrs,
                    timeout=10.0,
                )
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            await app_ep.close()

        assert trust_store.is_trusted(client_node_id) is False
        assert captured["ack"]["type"] == "invite.error"

    async def test_surfaces_app_rejection_and_expired_invite(self, tmp_path):
        secret = _b64url_encode(b"1111222233334444")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")

        expired = PairInvite(
            secret=secret,
            expires_at=time.time() - 10,
            app_iroh_id=_b64url_encode(b"\x01" * 32),
        )
        with pytest.raises(PairInviteError, match="expired"):
            await claim_invite_over_iroh(expired, identity, trust_store)

        app_ep, app_id, direct_addrs, _, _, task = await _spawn_fake_app_listener(
            secret, reject_reason="setup window closed"
        )
        try:
            invite = PairInvite(
                secret=secret, expires_at=time.time() + 600, app_iroh_id=app_id
            )
            with pytest.raises(PairInviteError, match="setup window closed"):
                await claim_invite_over_iroh(
                    invite,
                    identity,
                    trust_store,
                    iroh_preset=_MINIMAL(),
                    app_direct_addrs=direct_addrs,
                    timeout=10.0,
                )
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            await app_ep.close()
