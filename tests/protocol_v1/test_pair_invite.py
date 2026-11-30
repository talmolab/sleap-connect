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
    reply_delay: float = 0.0,
    never_reply: bool = False,
    close_without_reply: bool = False,
):
    """Run a fake Protocol v2 sleap-app iroh invite listener on `PAIR_INVITE_ALPN`.

    `reply_delay` simulates the human taking time to click Approve/Decline;
    `never_reply` holds the card forever; `close_without_reply` drops the
    stream after reading the offer (as sleap-app does when its own reply timer
    fires or the invite is cancelled).
    """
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

        if never_reply:
            await asyncio.Event().wait()
        if close_without_reply:
            await send.finish()
            conn.close(0, b"invite closed")
            return
        if reply_delay:
            await asyncio.sleep(reply_delay)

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


class _StallingEndpoint:
    """Fake iroh endpoint whose network phase hangs at `stall_at`."""

    def __init__(self, stall_at: str):
        self.stall_at = stall_at

    async def connect(self, addr, alpn):
        if self.stall_at == "connect":
            await asyncio.Event().wait()
        return self

    async def open_bi(self):
        if self.stall_at == "open_bi":
            await asyncio.Event().wait()
        return self

    def send(self):
        return self

    def recv(self):
        return self

    async def write_all(self, data):
        if self.stall_at == "write":
            await asyncio.Event().wait()

    async def read_exact(self, n):  # pragma: no cover - never reached
        await asyncio.Event().wait()


def _invite(secret: str, app_id: str, *, expires_in: float = 600.0) -> PairInvite:
    return PairInvite(
        secret=secret, expires_at=time.time() + expires_in, app_iroh_id=app_id
    )


async def _finish(app_ep, task):
    await app_ep.close()
    task.cancel()
    try:
        await task
    except BaseException:
        pass


class TestInviteApprovalDeadline:
    """The human's Approve click gets its own budget, separate from the network phase.

    Real numbers: network 20s, approval 150s (sleap-app holds its card 120s).
    These tests scale both down so they stay fast.
    """

    async def test_defaults_cover_sleap_app_approval_hold(self):
        from sleap_connect.protocol_v1 import pair_invite as pi

        # sleap-app `INVITE_REPLY_TIMEOUT` = 120s; worker must outlast it.
        assert pi.DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS >= 120.0 + 15.0
        assert pi.DEFAULT_INVITE_TIMEOUT_SECS <= 30.0

    async def test_approval_after_old_total_budget_still_pairs(self, tmp_path, capsys):
        """The app replies after the whole network budget has elapsed: still pairs.

        Before the fix one deadline (`timeout`) covered the reply too, so a
        reply later than `timeout` was abandoned.
        """
        secret = _b64url_encode(b"slow-approve-123")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings(path=tmp_path / "pairing_tickets.json")
        pending.register(secret, time.time() + 600)

        app_ep, app_id, direct_addrs, client_node_id, captured, task = (
            await _spawn_fake_app_listener(secret, reply_delay=2.0)
        )
        try:
            paired = await claim_invite_over_iroh(
                _invite(secret, app_id),
                identity,
                trust_store,
                pending_pairings=pending,
                iroh_preset=_MINIMAL(),
                app_direct_addrs=direct_addrs,
                timeout=1.0,
            )
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            await _finish(app_ep, task)

        assert paired.node_id == client_node_id
        assert trust_store.is_trusted(client_node_id) is True
        assert pending.is_pending(secret) is False
        assert captured["ack"] == {"v": 2, "type": "invite.ok"}
        # Default progress sink prints so the terminal doesn't look hung, on
        # stderr so it can't corrupt machine-readable stdout.
        streams = capsys.readouterr()
        assert "approve this worker in SLEAP" in streams.err
        assert "approve this worker in SLEAP" not in streams.out

    async def test_progress_reminders_while_waiting(self, tmp_path):
        secret = _b64url_encode(b"progress-1234567")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")
        lines: list = []

        app_ep, app_id, direct_addrs, client_node_id, _, task = (
            await _spawn_fake_app_listener(secret, reply_delay=0.9)
        )
        try:
            paired = await claim_invite_over_iroh(
                _invite(secret, app_id),
                identity,
                trust_store,
                iroh_preset=_MINIMAL(),
                app_direct_addrs=direct_addrs,
                timeout=5.0,
                approval_timeout=30.0,
                on_progress=lines.append,
                progress_interval=0.25,
            )
        finally:
            await _finish(app_ep, task)

        assert paired.node_id == client_node_id
        assert "click Approve" in lines[0]
        assert "30s" in lines[0]
        assert sum("Still waiting" in line for line in lines[1:]) >= 2

    @pytest.mark.parametrize("stall_at", ["connect", "open_bi", "write"])
    async def test_slow_network_phase_fails_fast(self, tmp_path, stall_at):
        """A stalled network phase fails on the short budget, not the approval one."""
        secret = _b64url_encode(b"slow-network-123")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")
        lines: list = []

        app_ep, app_id, _, _, _, task = await _spawn_fake_app_listener(secret)
        try:
            start = time.monotonic()
            with pytest.raises(PairInviteError, match="Could not reach SLEAP"):
                await claim_invite_over_iroh(
                    _invite(secret, app_id),
                    identity,
                    trust_store,
                    iroh_endpoint=_StallingEndpoint(stall_at),
                    timeout=0.3,
                    approval_timeout=60.0,
                    on_progress=lines.append,
                )
            elapsed = time.monotonic() - start
        finally:
            await _finish(app_ep, task)

        assert elapsed < 3.0
        assert lines == []  # never got as far as waiting for a human

    async def test_nobody_approves_within_approval_budget(self, tmp_path):
        secret = _b64url_encode(b"never-approve-12")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")

        app_ep, app_id, direct_addrs, client_node_id, _, task = (
            await _spawn_fake_app_listener(secret, never_reply=True)
        )
        try:
            start = time.monotonic()
            with pytest.raises(PairInviteError) as excinfo:
                await claim_invite_over_iroh(
                    _invite(secret, app_id),
                    identity,
                    trust_store,
                    iroh_preset=_MINIMAL(),
                    app_direct_addrs=direct_addrs,
                    timeout=5.0,
                    approval_timeout=0.6,
                    on_progress=lambda _m: None,
                )
            elapsed = time.monotonic() - start
        finally:
            await _finish(app_ep, task)

        msg = str(excinfo.value)
        assert msg.startswith("Nobody approved this worker in SLEAP")
        assert "click Approve" in msg and "Run the command again" in msg
        assert "Could not reach" not in msg
        assert elapsed < 4.0
        assert trust_store.is_trusted(client_node_id) is False

    async def test_reply_wait_is_capped_at_invite_expiry(self, tmp_path):
        secret = _b64url_encode(b"expiring-invite1")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")
        lines: list = []

        app_ep, app_id, direct_addrs, _, _, task = await _spawn_fake_app_listener(
            secret, never_reply=True
        )
        try:
            start = time.monotonic()
            with pytest.raises(PairInviteError, match="invite code expired"):
                await claim_invite_over_iroh(
                    _invite(secret, app_id, expires_in=1.5),
                    identity,
                    trust_store,
                    iroh_preset=_MINIMAL(),
                    app_direct_addrs=direct_addrs,
                    timeout=5.0,
                    approval_timeout=60.0,
                    on_progress=lines.append,
                )
            elapsed = time.monotonic() - start
        finally:
            await _finish(app_ep, task)

        assert elapsed < 4.0
        # The advertised wait is the time left on the invite, not 60s.
        assert "1 min" not in lines[0] and "60s" not in lines[0]

    async def test_reject_returns_promptly_despite_long_approval_budget(self, tmp_path):
        secret = _b64url_encode(b"decline-quickly1")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")

        app_ep, app_id, direct_addrs, _, _, task = await _spawn_fake_app_listener(
            secret, reject_reason="declined by user", reply_delay=0.3
        )
        try:
            start = time.monotonic()
            with pytest.raises(PairInviteError, match="declined by user"):
                await claim_invite_over_iroh(
                    _invite(secret, app_id),
                    identity,
                    trust_store,
                    iroh_preset=_MINIMAL(),
                    app_direct_addrs=direct_addrs,
                    timeout=5.0,
                    approval_timeout=120.0,
                    on_progress=lambda _m: None,
                )
            elapsed = time.monotonic() - start
        finally:
            await _finish(app_ep, task)
        assert elapsed < 5.0

    async def test_closed_stream_returns_promptly(self, tmp_path):
        secret = _b64url_encode(b"app-closes-12345")
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust_store = TrustStore(tmp_path / "devices.sqlite")

        app_ep, app_id, direct_addrs, _, _, task = await _spawn_fake_app_listener(
            secret, close_without_reply=True
        )
        try:
            start = time.monotonic()
            with pytest.raises(PairInviteError, match="closed the pairing connection"):
                await claim_invite_over_iroh(
                    _invite(secret, app_id),
                    identity,
                    trust_store,
                    iroh_preset=_MINIMAL(),
                    app_direct_addrs=direct_addrs,
                    timeout=5.0,
                    approval_timeout=120.0,
                    on_progress=lambda _m: None,
                )
            elapsed = time.monotonic() - start
        finally:
            await _finish(app_ep, task)
        assert elapsed < 5.0


class TestInviteFailureCleansUpSecret:
    """Every failure surfaces as `PairInviteError`, so the CLI drops the pending secret."""

    @pytest.mark.parametrize(
        "mode", ["network_stall", "no_approval", "expired", "reject", "closed"]
    )
    async def test_cli_removes_pending_secret_on_failure(
        self, tmp_path, monkeypatch, capsys, mode
    ):
        from sleap_connect.protocol_v1 import cli as v1_cli
        from sleap_connect.protocol_v1 import pair_invite as pair_invite_mod

        secret = _b64url_encode(f"cleanup-{mode}".ljust(16, "x").encode()[:16])
        app_kwargs = {
            "network_stall": {},
            "no_approval": {"never_reply": True},
            "expired": {"never_reply": True},
            "reject": {"reject_reason": "declined by user"},
            "closed": {"close_without_reply": True},
        }[mode]
        app_ep, app_id, direct_addrs, client_node_id, _, task = (
            await _spawn_fake_app_listener(secret, **app_kwargs)
        )

        # The CLI calls `claim_invite_over_iroh` with production defaults; scale
        # the approval budget down and point it at the in-process fake app.
        monkeypatch.setattr(
            pair_invite_mod, "DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS", 0.6
        )
        orig_claim = pair_invite_mod.claim_invite_over_iroh

        async def _claim(*args, **kwargs):
            kwargs["app_direct_addrs"] = direct_addrs
            kwargs["iroh_preset"] = _MINIMAL()
            if mode == "network_stall":
                kwargs["iroh_endpoint"] = _StallingEndpoint("connect")
                kwargs["timeout"] = 0.3
            return await orig_claim(*args, **kwargs)

        monkeypatch.setattr(pair_invite_mod, "claim_invite_over_iroh", _claim)

        invite = PairInvite(
            secret=secret,
            expires_at=time.time() + (1.0 if mode == "expired" else 600),
            app_iroh_id=app_id,
            relay_url=None,
            ws_port=None,
        )
        pending = PendingPairings(path=v1_cli.pairing_path(tmp_path))
        pending.register(secret, time.time() + 600)
        if mode == "expired":
            monkeypatch.setattr(
                pair_invite_mod, "DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS", 60.0
            )
        try:
            ok = await v1_cli._complete_pair_invite_async(
                invite,
                tmp_path,
                trust_store_dir=tmp_path,
                worker_name="gpu-node",
                ephemeral=False,
                local_only=False,
            )
        finally:
            await _finish(app_ep, task)

        out = capsys.readouterr().out
        assert ok is False
        assert "Automatic pairing did not complete" in out
        assert (
            PendingPairings(path=v1_cli.pairing_path(tmp_path)).is_pending(secret)
            is False
        )
        assert v1_cli.open_trust_store(tmp_path).is_trusted(client_node_id) is False
        expected = {
            "network_stall": "Could not reach SLEAP",
            "no_approval": "Nobody approved this worker",
            "expired": "invite code expired",
            "reject": "declined by user",
            "closed": "closed the pairing connection",
        }[mode]
        assert expected in out
