"""Reverse-bootstrap pairing (SLEAP-made `sleap-` codes) over iroh — Protocol v2.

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
from typing import Any, Callable, Optional, Sequence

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
# Network phase: endpoint online + connect + open stream + write `invite.offer`.
# Machines only; no human in the loop, so this stays short and fails fast.
DEFAULT_INVITE_TIMEOUT_SECS = 20.0
# Approval phase: waiting for the `invite.accept`/`invite.reject` reply, which
# sleap-app only sends after a human clicks Approve/Decline on its pairing card.
# sleap-app holds that card for `INVITE_REPLY_TIMEOUT` = 120s
# (`sleap-app/src-tauri/src/iroh_client.rs`), so the worker must outlast it with
# margin. The wait is additionally capped at the invite's own `expires_at`.
DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS = 150.0
# How often to remind the user (via `on_progress`) that we're still waiting.
INVITE_APPROVAL_PROGRESS_INTERVAL_SECS = 30.0

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class PairedClientInfo:
    """Summary of the client that accepted our pairing offer (a SLEAP-made code)."""

    node_id: str
    device_name: Optional[str] = None
    platform: Optional[str] = None
    app_version: Optional[str] = None


class PairInviteError(RuntimeError):
    """Reverse-bootstrap pairing with a SLEAP-made code failed."""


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
    approval_timeout: Optional[float] = None,
    on_progress: Optional[ProgressCallback] = None,
    progress_interval: Optional[float] = None,
) -> PairedClientInfo:
    """Dial sleap-app's ephemeral invite listener and complete Protocol v2 pairing.

    The handshake has two separately-budgeted phases:

    - `timeout` (default `DEFAULT_INVITE_TIMEOUT_SECS`) covers the network
      phase: endpoint online, connect, open stream and send `invite.offer`.
    - `approval_timeout` (default `DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS`)
      covers waiting for SLEAP's reply, which needs a human to click Approve.
      It never runs past `invite.expires_at`.

    While waiting for approval, `on_progress` (default: print to stderr) is
    called with a human-readable line, then again every `progress_interval`
    seconds so the terminal does not look hung.
    """
    if approval_timeout is None:
        approval_timeout = DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS
    if progress_interval is None:
        progress_interval = INVITE_APPROVAL_PROGRESS_INTERVAL_SECS
    progress = on_progress if on_progress is not None else _echo_progress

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
    network_deadline = time.monotonic() + timeout

    def remaining() -> float:
        left = network_deadline - time.monotonic()
        if left <= 0:
            raise PairInviteError(_could_not_reach_message(timeout))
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
            raise PairInviteError(_could_not_reach_message(timeout)) from e
        except PairInviteError:
            raise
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
        except asyncio.TimeoutError as e:
            raise PairInviteError(_could_not_reach_message(timeout)) from e
        except PairInviteError:
            raise
        except Exception as e:
            raise PairInviteError(f"Invite handshake I/O failed: {e}") from e

        # Network phase done. From here on we wait for a human to click
        # Approve in SLEAP, on a separate (longer) budget capped at expiry.
        raw_reply = await _await_approval_reply(
            recv,
            invite=invite,
            approval_timeout=approval_timeout,
            progress=progress,
            progress_interval=progress_interval,
        )

        if raw_reply is None:
            # sleap-app drops the stream when its own approval card times out
            # (`INVITE_REPLY_TIMEOUT`) or the invite is cancelled.
            raise PairInviteError(
                "SLEAP closed the pairing connection without approving this worker "
                "(the pairing card may have timed out or been closed). Run the "
                "command again and click Approve on the pairing card in SLEAP."
            )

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
                recv,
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
            await _send_error_and_finish(send, recv, "missing client credentials")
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
            await _send_error_and_finish(send, recv, "invalid client signature")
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


def _could_not_reach_message(timeout: float) -> str:
    return (
        f"Could not reach SLEAP within {timeout:.0f}s. Check that SLEAP is still "
        "open on its pairing screen and that this machine has network access, "
        "then run the command again."
    )


def _format_secs(secs: float) -> str:
    secs = max(0, int(round(secs)))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    return f"{mins} min {rem}s" if rem else f"{mins} min"


def _echo_progress(message: str) -> None:
    """Default `on_progress`: one line on stderr; never breaks pairing.

    Never stdout, which may carry machine-readable output.
    """
    try:
        import click

        click.echo(message, err=True)
    except Exception:
        pass


def _emit_progress(progress: ProgressCallback, message: str) -> None:
    try:
        progress(message)
    except Exception:
        pass


async def _await_approval_reply(
    recv: Any,
    *,
    invite: PairInvite,
    approval_timeout: float,
    progress: ProgressCallback,
    progress_interval: float,
) -> Optional[str]:
    """Wait for SLEAP's reply to `invite.offer` while a human decides.

    Bounded by `approval_timeout` and by `invite.expires_at`, whichever comes
    first; reports progress so the terminal does not look hung.
    """
    until_expiry = invite.expires_at - time.time()
    capped_by_expiry = until_expiry < approval_timeout
    budget = min(approval_timeout, until_expiry)
    if budget <= 0:
        raise PairInviteError(_approval_expired_message())
    deadline = time.monotonic() + budget

    _emit_progress(
        progress,
        "Waiting for you to approve this worker in SLEAP "
        f"(click Approve on the pairing card; up to {_format_secs(budget)})...",
    )

    read_task = asyncio.ensure_future(
        read_frame(recv, max_size=PRE_AUTH_MAX_FRAME_BYTES)
    )
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                if capped_by_expiry:
                    raise PairInviteError(_approval_expired_message())
                raise PairInviteError(_approval_timeout_message(budget))
            step = min(left, progress_interval) if progress_interval > 0 else left
            done, _ = await asyncio.wait({read_task}, timeout=step)
            if read_task in done:
                try:
                    return read_task.result()
                except Exception as e:
                    raise PairInviteError(f"Invite handshake I/O failed: {e}") from e
            left = deadline - time.monotonic()
            if left > 0:
                _emit_progress(
                    progress,
                    "Still waiting for approval in SLEAP "
                    f"({_format_secs(left)} left)...",
                )
    finally:
        if not read_task.done():
            # Don't await here: that would swallow an outer cancellation.
            read_task.add_done_callback(_retrieve_result)
            read_task.cancel()


def _retrieve_result(task: "asyncio.Future[Any]") -> None:
    if not task.cancelled():
        task.exception()


def _approval_timeout_message(budget: float) -> str:
    return (
        f"Nobody approved this worker in SLEAP within {_format_secs(budget)}. "
        "Run the command again and click Approve on the pairing card in SLEAP "
        "when it appears."
    )


def _approval_expired_message() -> str:
    return (
        "The invite code expired before this worker was approved in SLEAP. "
        "Copy a fresh command from SLEAP and run it again, then click Approve "
        "on the pairing card."
    )


async def _send_error_and_finish(send: Any, recv: Any, reason: str) -> None:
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
        # Like the success path: give SLEAP a moment to read the error and close,
        # so tearing down our endpoint can't drop the frame in flight.
        try:
            await asyncio.wait_for(
                read_frame(recv, max_size=PRE_AUTH_MAX_FRAME_BYTES), timeout=2.0
            )
        except (asyncio.TimeoutError, Exception):
            pass
    except Exception:
        pass


def _str_or_none(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None
