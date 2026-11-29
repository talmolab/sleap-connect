"""Reverse-bootstrap pairing (`sleap2` invite codes) over iroh — Protocol v2.

Protocol v2 wire contract:
- `PAIR_INVITE_ALPN` remains `b"sleap-connect/pair-invite-v1"` so mismatched
  peers negotiate cleanly and report an upgrade error when `v != 2`.
- `invite.offer` carries `"v": 2` and `worker_sig` signing the canonical
  domain-separated payload `"sleap-connect:v2:invite-offer:" + canonical_array_json`.
- `invite.accept` carries `"v": 2` and `client_sig` signing the canonical
  domain-separated payload `"sleap-connect:v2:invite-accept:" + canonical_array_json`.
- Ephemeral endpoints ALWAYS bind with `iroh.preset_minimal()` (never `preset_n0()`
  or `dns.iroh.link`) and custom `RelayMode` (when `invite.relay_url` is set and
  not disabled by policy).
"""

import asyncio
import base64
import json
import secrets
import socket
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from sleap_connect.auth.keypair import (
    invite_accept_payload,
    invite_offer_payload,
    public_key_from_b64,
    verify_signature,
)
from sleap_connect.config import load_policy
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.iroh_transport import read_frame, write_frame
from sleap_connect.protocol_v1.pair_code import PairInvite
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.security import (
    DEFAULT_RELAY_TOKEN,
    build_iroh_relay_mode,
    is_sleap_relay_url,
    validate_https_relay_url,
)
from sleap_connect.protocol_v1.server import PRE_AUTH_MAX_FRAME_BYTES
from sleap_connect.protocol_v1.trust_store import TrustStore

PAIR_INVITE_ALPN = b"sleap-connect/pair-invite-v1"
PAIR_INVITE_WIRE_VERSION = 2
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
    app_direct_addrs: Optional[Sequence[str]] = (),
    relay_token: Optional[str] = None,
    timeout: float = DEFAULT_INVITE_TIMEOUT_SECS,
) -> PairedClientInfo:
    """Dial sleap-app's ephemeral invite listener and complete Protocol v2 pairing."""
    if invite.expires_at < time.time():
        raise PairInviteError("Invite code has expired")
    if not invite.app_iroh_id:
        raise PairInviteError("Invite code does not include an iroh address")

    validated_relay_url: Optional[str] = None
    if invite.relay_url:
        try:
            validated_relay_url = validate_https_relay_url(invite.relay_url)
        except ValueError as e:
            raise PairInviteError(str(e)) from e

    try:
        import iroh
    except ImportError as e:
        raise PairInviteError("iroh is not installed in this environment") from e

    try:
        app_id_bytes = _b64url_decode(invite.app_iroh_id)
        app_ep_id = iroh.EndpointId.from_bytes(app_id_bytes)
    except Exception as e:
        raise PairInviteError(f"Invalid app iroh ID in invite code: {e}") from e

    target_addr = iroh.EndpointAddr(
        app_ep_id, validated_relay_url, list(app_direct_addrs or ())
    )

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
            preset = iroh_preset if iroh_preset is not None else iroh.preset_minimal()
            if validated_relay_url:
                policy = load_policy()
                if policy.disable_relay and not app_direct_addrs:
                    raise PairInviteError(
                        "Relay connections are disabled by host policy "
                        "(SLEAP_CONNECT_DISABLE_RELAY or /etc/sleap-connect/policy.toml)"
                    )
                if policy.disable_relay:
                    relay_mode = iroh.RelayMode.disabled()
                else:
                    effective_token = relay_token
                    if effective_token is None:
                        import os

                        if "SLEAP_CONNECT_RELAY_TOKEN" in os.environ:
                            effective_token = (
                                os.environ.get("SLEAP_CONNECT_RELAY_TOKEN", "").strip()
                                or None
                            )
                        elif is_sleap_relay_url(validated_relay_url):
                            effective_token = DEFAULT_RELAY_TOKEN
                    relay_mode = build_iroh_relay_mode(
                        [validated_relay_url], auth_token=effective_token
                    )
            else:
                relay_mode = iroh.RelayMode.disabled()

            ep = await iroh.Endpoint.bind(
                iroh.EndpointOptions(
                    preset=preset,
                    secret_key=identity.iroh_secret_key_bytes,
                    relay_mode=relay_mode,
                )
            )
            if validated_relay_url and not app_direct_addrs:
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
        effective_worker_name = worker_name or socket.gethostname()
        iroh_node_id = (
            iroh_section.get("node_id") if isinstance(iroh_section, dict) else None
        )
        iroh_relay_url = (
            iroh_section.get("relay_url") if isinstance(iroh_section, dict) else None
        )
        iroh_direct_addrs = (
            list(iroh_section.get("direct_addrs") or [])
            if isinstance(iroh_section, dict)
            else []
        )
        addrs_list = list(addrs)

        worker_sig = identity.sign(
            invite_offer_payload(
                secret=invite.secret,
                app_iroh_id=invite.app_iroh_id,
                worker_node_id=identity.node_id,
                worker_nonce=worker_nonce,
                worker_name=effective_worker_name,
                ephemeral=bool(ephemeral),
                iroh_node_id=iroh_node_id,
                iroh_relay_url=iroh_relay_url,
                iroh_direct_addrs=iroh_direct_addrs,
                addrs=addrs_list,
            )
        )

        offer: dict = {
            "v": PAIR_INVITE_WIRE_VERSION,
            "type": "invite.offer",
            "secret": invite.secret,
            "worker_node_id": identity.node_id,
            "worker_nonce": worker_nonce,
            "worker_sig": worker_sig,
            "worker_name": effective_worker_name,
            "ephemeral": bool(ephemeral),
            "iroh": iroh_section,
            "addrs": addrs_list,
        }
        if worker_info is not None:
            offer["worker_info"] = worker_info

        try:
            await asyncio.wait_for(
                write_frame(send, json.dumps(offer)), timeout=remaining()
            )
            raw_reply = await asyncio.wait_for(
                read_frame(recv, max_size=PRE_AUTH_MAX_FRAME_BYTES),
                timeout=remaining(),
            )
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

        if not isinstance(reply, dict):
            raise PairInviteError("SLEAP sent a malformed pairing reply")

        reply_version = reply.get("v")
        if reply_version != PAIR_INVITE_WIRE_VERSION:
            await _send_error_and_finish(
                send,
                f"protocol version mismatch (expected v{PAIR_INVITE_WIRE_VERSION}, got {reply_version!r}); please upgrade sleap-app",
            )
            raise PairInviteError(
                f"Pairing protocol mismatch: worker requires v{PAIR_INVITE_WIRE_VERSION}, "
                f"SLEAP sent v{reply_version!r}. Please upgrade sleap-app."
            )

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
            expected_accept = invite_accept_payload(
                secret=invite.secret,
                worker_nonce=worker_nonce,
                worker_node_id=identity.node_id,
                client_node_id=client_node_id,
            )
            sig_ok = verify_signature(client_pub, expected_accept, client_sig)
        except Exception:
            sig_ok = False

        if not sig_ok:
            await _send_error_and_finish(send, "invalid client signature")
            raise PairInviteError("SLEAP client signature verification failed")

        if pending_pairings is not None:
            pending_pairings.claim(invite.secret)

        trust_store.add_trusted(client_node_id, agent)

        try:
            await write_frame(
                send,
                json.dumps({"v": PAIR_INVITE_WIRE_VERSION, "type": "invite.ok"}),
            )
            await send.finish()
            try:
                await asyncio.wait_for(
                    read_frame(recv, max_size=PRE_AUTH_MAX_FRAME_BYTES), timeout=2.0
                )
            except (asyncio.TimeoutError, Exception):
                pass
        except Exception:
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
            send,
            json.dumps(
                {
                    "v": PAIR_INVITE_WIRE_VERSION,
                    "type": "invite.error",
                    "reason": reason,
                }
            ),
        )
        await send.finish()
    except Exception:
        pass


def _str_or_none(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None
