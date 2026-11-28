"""Reverse-bootstrap pairing (`sleap2` invite codes) over iroh.

In the `sleap1` flow the worker prints a code and the user copies it back to
sleap-app. In the `sleap2` flow, sleap-app generates a one-time invite code and
embeds it in the copyable `uvx ... sleap-connect serve --pair sleap2...`
command:

1. On Desktop, sleap-app binds an ephemeral iroh listener on `PAIR_INVITE_ALPN`
   and embeds its `app_iroh_id` + relay URL + 128-bit secret in `sleap2...`.
2. When the worker starts (or reuses an already-running worker), it dials
   `app_iroh_id` on `PAIR_INVITE_ALPN` and sends an authenticated `invite.offer`
   carrying its `worker_node_id`, `iroh` dial info, display name, and
   `ephemeral` flag.
3. sleap-app verifies `secret` and `worker_sig`, auto-accepts the offer, and
   replies `invite.accept` signed with its persistent client Ed25519 identity.
4. The worker verifies `client_sig`, adds `client_node_id` to its `TrustStore`,
   and sends `invite.ok`. sleap-app then connects back normally using `auth.prove`.

Zero central servers are involved; every byte is authenticated by Ed25519 keys.
"""

import asyncio
import base64
import json
import secrets
import socket
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from sleap_connect.auth.keypair import public_key_from_b64, verify_signature
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.iroh_transport import read_frame, write_frame
from sleap_connect.protocol_v1.pair_code import PairInvite
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.trust_store import TrustStore

PAIR_INVITE_ALPN = b"sleap-connect/pair-invite-v1"
DEFAULT_INVITE_TIMEOUT_SECS = 20.0


@dataclass(frozen=True)
class PairedClientInfo:
    """Summary of the client that accepted our `sleap2` pairing offer."""

    node_id: str
    device_name: Optional[str] = None
    platform: Optional[str] = None
    app_version: Optional[str] = None


class PairInviteError(RuntimeError):
    """Reverse-bootstrap pairing via a `sleap2` invite code failed."""


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


async def claim_invite_over_iroh(
    invite: PairInvite,
    identity: WorkerIdentity,
    trust_store: TrustStore,
    *,
    pending_pairings: Optional[PendingPairings] = None,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    iroh_section: Optional[dict] = None,
    addrs: Sequence[str] = (),
    worker_info: Optional[dict] = None,
    iroh_endpoint: Optional[Any] = None,
    iroh_preset: Optional[Any] = None,
    app_direct_addrs: Sequence[str] = (),
    timeout: float = DEFAULT_INVITE_TIMEOUT_SECS,
) -> PairedClientInfo:
    """Dial sleap-app's ephemeral invite listener and complete reverse pairing.

    Args:
        invite: Decoded `sleap2` invite code.
        identity: This worker's Ed25519 identity.
        trust_store: Trust store to record the accepted client in.
        pending_pairings: If given, consumes `invite.secret` once accepted so
            a concurrent loopback WS poller cannot claim it twice.
        worker_name: Display name to report to sleap-app (default: hostname).
        ephemeral: Whether this worker is ephemeral (`--ephemeral`).
        iroh_section: This worker's live iroh dial section (`node_id`,
            `relay_url`, `direct_addrs`) so sleap-app can connect right back.
        addrs: Optional direct WS addresses for this worker.
        worker_info: Optional initial `worker.info`-shaped dict.
        iroh_endpoint: Existing bound `iroh.Endpoint` to dial from; if `None`,
            binds a short-lived endpoint for the handshake and closes it after.
        iroh_preset: Optional iroh `Preset` (tests pass `iroh.preset_minimal()`).
        app_direct_addrs: Optional direct addresses for the app's endpoint
            (used in offline `preset_minimal()` tests).
        timeout: Overall timeout in seconds for the handshake.

    Returns:
        `PairedClientInfo` describing the newly trusted client device.

    Raises:
        PairInviteError: On expiry, network/timeout failure, rejection, or
            invalid client signature.
    """
    if invite.expires_at < time.time():
        raise PairInviteError("Invite code has expired")
    if not invite.app_iroh_id:
        raise PairInviteError("Invite code does not include an iroh address")

    try:
        import iroh
    except ImportError as e:
        raise PairInviteError("iroh is not installed in this environment") from e

    try:
        app_id_bytes = _b64url_decode(invite.app_iroh_id)
        app_ep_id = iroh.EndpointId.from_bytes(app_id_bytes)
    except Exception as e:
        raise PairInviteError(f"Invalid app iroh ID in invite code: {e}") from e

    target_addr = iroh.EndpointAddr(app_ep_id, invite.relay_url, list(app_direct_addrs))

    own_endpoint = iroh_endpoint is None
    ep = iroh_endpoint
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise PairInviteError(
                f"Timed out waiting for SLEAP to accept pairing ({timeout:.0f}s)"
            )
        return left

    try:
        if own_endpoint:
            opts_kwargs: dict = {}
            if iroh_preset is not None:
                opts_kwargs["preset"] = iroh_preset
            ep = await iroh.Endpoint.bind(iroh.EndpointOptions(**opts_kwargs))
            if iroh_preset is None and invite.relay_url:
                try:
                    await asyncio.wait_for(ep.online(), timeout=min(remaining(), 8.0))
                except asyncio.TimeoutError:
                    pass

        try:
            conn = await asyncio.wait_for(
                ep.connect(target_addr, PAIR_INVITE_ALPN),
                timeout=remaining(),
            )
            bi = await asyncio.wait_for(conn.open_bi(), timeout=remaining())
        except asyncio.TimeoutError as e:
            raise PairInviteError(
                f"Timed out connecting to SLEAP ({timeout:.0f}s)"
            ) from e
        except Exception as e:
            raise PairInviteError(f"Could not connect to SLEAP: {e}") from e

        send, recv = bi.send(), bi.recv()
        worker_nonce = secrets.token_urlsafe(16)
        worker_sig = identity.sign(f"{invite.secret}:{invite.app_iroh_id}")

        offer: dict = {
            "v": 1,
            "type": "invite.offer",
            "secret": invite.secret,
            "worker_node_id": identity.node_id,
            "worker_nonce": worker_nonce,
            "worker_sig": worker_sig,
            "worker_name": worker_name or socket.gethostname(),
            "ephemeral": bool(ephemeral),
            "iroh": iroh_section,
            "addrs": list(addrs),
        }
        if worker_info is not None:
            offer["worker_info"] = worker_info

        try:
            await asyncio.wait_for(
                write_frame(send, json.dumps(offer)), timeout=remaining()
            )
            raw_reply = await asyncio.wait_for(read_frame(recv), timeout=remaining())
        except asyncio.TimeoutError as e:
            raise PairInviteError(
                f"Timed out waiting for SLEAP reply ({timeout:.0f}s)"
            ) from e
        except Exception as e:
            raise PairInviteError(f"Invite handshake I/O failed: {e}") from e

        if raw_reply is None:
            raise PairInviteError("SLEAP closed the pairing connection unexpectedly")

        try:
            reply = json.loads(raw_reply)
        except ValueError as e:
            raise PairInviteError("SLEAP sent a malformed pairing reply") from e

        reply_type = reply.get("type")
        if reply_type == "invite.reject":
            reason = reply.get("reason") or "invite was rejected or expired"
            raise PairInviteError(f"SLEAP declined pairing: {reason}")
        if reply_type != "invite.accept":
            raise PairInviteError(f"Unexpected pairing reply type: {reply_type!r}")

        client_node_id = reply.get("client_node_id")
        client_sig = reply.get("client_sig")
        agent = reply.get("agent") if isinstance(reply.get("agent"), dict) else {}

        if not isinstance(client_node_id, str) or not isinstance(client_sig, str):
            await _send_error_and_finish(send, "missing client credentials")
            raise PairInviteError("SLEAP reply missing client credentials")

        try:
            client_pub = public_key_from_b64(client_node_id)
            sig_ok = verify_signature(
                client_pub, f"{worker_nonce}:{invite.secret}", client_sig
            )
        except Exception:
            sig_ok = False

        if not sig_ok:
            await _send_error_and_finish(send, "invalid client signature")
            raise PairInviteError("SLEAP client signature verification failed")

        if pending_pairings is not None:
            pending_pairings.claim(invite.secret)

        trust_store.add_trusted(client_node_id, agent)

        try:
            await write_frame(send, json.dumps({"v": 1, "type": "invite.ok"}))
            await send.finish()
            # Give the peer a moment to receive `invite.ok` and close its side
            # before tearing down the QUIC connection/endpoint.
            try:
                await asyncio.wait_for(read_frame(recv), timeout=2.0)
            except (asyncio.TimeoutError, Exception):
                pass
        except Exception:
            # Trust was already persisted on our side; a late close error does
            # not invalidate pairing.
            pass

        return PairedClientInfo(
            node_id=client_node_id,
            device_name=_str_or_none(agent.get("device_name")),
            platform=_str_or_none(agent.get("platform")),
            app_version=_str_or_none(agent.get("version")),
        )
    finally:
        if own_endpoint and ep is not None:
            await ep.close()


async def _send_error_and_finish(send: Any, reason: str) -> None:
    try:
        await write_frame(
            send, json.dumps({"v": 1, "type": "invite.error", "reason": reason})
        )
        await send.finish()
    except Exception:
        pass


def _str_or_none(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None
