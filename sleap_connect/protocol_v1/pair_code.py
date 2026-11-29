"""One-line pairing codes (protocol spec §3.2, decided 2026-10-05).

`sleap-connect pair` used to print a multi-line, indented JSON ticket that a
user had to carefully select (awkward across a wrapped terminal line) and
paste into the app. This module packs the same information into one short,
double-click-selectable line instead: ``sleap1`` + lowercase, unpadded
RFC 4648 base32 of a small binary layout —

| bytes | field |
|---|---|
| 1 | format version = 1 |
| 32 | worker node id (raw Ed25519 public key) |
| 16 | one-time secret (raw bytes) |
| 4 | expiry, uint32 big-endian Unix seconds |
| 1 + … | LAN addresses: count, then each: tag ``4`` + IPv4(4) + port(2) / tag ``6`` + IPv6(16) + port(2) / tag ``0`` + len(1) + UTF-8 URL |
| 1 + … | iroh relay: ``0`` none / ``1..n`` index into `RELAY_TABLE` / ``255`` + len(1) + UTF-8 URL |
| 2 | checksum: first 2 bytes of SHA-256 over everything before it |

iroh *direct* addresses are deliberately left out — a client dials the
worker's relay and iroh upgrades to a direct path itself once connected, so
carrying them in the code would only add bytes for no benefit. ``--json``
output (``sleap-connect pair --json``) is unaffected and still includes them,
for scripts/back-compat and for a client that wants to skip the relay hop.

This module is deliberately standalone (no dependency on `cli.py` or
`server.py`), so it has a small, easy-to-test, pure encode/decode surface;
`cli.py` just calls `encode_pair_code`. The TypeScript app keeps an
identical mirror of this exact format (`src/lib/protocolV1/pairCode.ts`) —
the two must be kept in lock-step. `tests/protocol_v1/pair_code_vectors.json`
holds fixed, deterministic encode/decode vectors both test suites assert
against, so a format change in one language that isn't mirrored in the
other gets caught immediately.
"""

import base64
import binascii
from dataclasses import dataclass
import hashlib
import re
import struct
from ipaddress import IPv4Address, IPv6Address, ip_address
from typing import List, Optional, Tuple
from urllib.parse import urlsplit

from sleap_connect.protocol_v1.iroh_live import build_iroh_section
from sleap_connect.protocol_v1.pairing import PairingTicket

CODE_PREFIX = "sleap1"
FORMAT_VERSION = 1

INVITE_PREFIX = "sleap2"
INVITE_FORMAT_VERSION = 2
INVITE_FLAG_IROH = 0x01
INVITE_FLAG_LOCAL_WS = 0x02

# iroh's current default (n0) relay URLs, verified against the installed
# `iroh` (1.1.0) Python package:
#
#   >>> import iroh
#   >>> iroh.RelayMode.default_mode().relay_map().urls()
#   ['https://aps1-1.relay.n0.iroh.link./', 'https://euc1-1.relay.n0.iroh.link./',
#    'https://use1-1.relay.n0.iroh.link./', 'https://usw1-1.relay.n0.iroh.link./']
#
# — n0's production relay fleet (one region each for Asia-Pacific,
# EU-Central, US-East, US-West; see https://iroh.computer and the
# `iroh-relay` crate's bundled default `RelayMap`). A worker's live
# `endpoint.addr().relay_url()` matches one of these strings exactly
# (confirmed by binding a real endpoint and watching it pick a home relay),
# so a pairing code's relay byte can be a bare index into this table
# instead of spelling the URL out.
#
# APPEND-ONLY. A pairing code's relay byte for a known region is this
# tuple's position + 1 (index 0 is reserved for "no relay" — see
# `_encode_relay`); reordering or removing an entry would silently
# reinterpret already-minted, still-unexpired codes as the wrong relay.
# If iroh ever adds a region, only append it — and update the identical
# copy in `src/lib/protocolV1/pairCode.ts` at the same time.
RELAY_TABLE: Tuple[str, ...] = (
    "https://aps1-1.relay.n0.iroh.link./",
    "https://euc1-1.relay.n0.iroh.link./",
    "https://use1-1.relay.n0.iroh.link./",
    "https://usw1-1.relay.n0.iroh.link./",
    "https://us.relay.sleap.ai/",
    "https://eu.relay.sleap.ai/",
)

_ADDR_TAG_IPV4 = 4
_ADDR_TAG_IPV6 = 6
_ADDR_TAG_URL = 0

_RELAY_TAG_NONE = 0
_RELAY_TAG_URL = 255

_CHECKSUM_LEN = 2
# version(1) + node_id(32) + secret(16) + expires_at(4) + addr count(1) +
# relay tag(1) + checksum(2) — the smallest a well-formed code's decoded
# body can be (no addrs, no relay).
_MIN_BODY_LEN = 1 + 32 + 16 + 4 + 1 + 1 + _CHECKSUM_LEN
# version(1) + flags(1) + secret(16) + expires_at(4) + checksum(2)
_MIN_INVITE_BODY_LEN = 1 + 1 + 16 + 4 + _CHECKSUM_LEN
_BASE32_RE = re.compile(r"^[a-z2-7]+$")


@dataclass(frozen=True)
class PairInvite:
    """An app-generated `sleap2` pairing invite passed to `serve --pair`.

    Attributes:
        secret: One-time 16-byte secret (unpadded URL-safe base64).
        expires_at: Unix timestamp (seconds) after which the invite expires.
        app_iroh_id: Optional 32-byte Ed25519 public key (unpadded URL-safe
            base64) of the app's temporary iroh invite listener.
        relay_url: Optional iroh relay URL for reaching `app_iroh_id`.
        ws_port: Optional local WebSocket port (e.g. 9631) the app will poll
            on `127.0.0.1` for same-machine or SSH-tunneled workers.
    """

    secret: str
    expires_at: float
    app_iroh_id: Optional[str] = None
    relay_url: Optional[str] = None
    ws_port: Optional[int] = None

    @property
    def has_iroh(self) -> bool:
        """Whether this invite includes an iroh reverse-bootstrap endpoint."""
        return bool(self.app_iroh_id)

    @property
    def has_local_ws(self) -> bool:
        """Whether the app is also polling localhost WebSocket for this invite."""
        return self.ws_port is not None


class PairCodeError(ValueError):
    """A pairing code is malformed: bad prefix/version, truncated, or a bad checksum."""


def _has_valid_checksum(token: str, prefix: str) -> bool:
    if not token.startswith(prefix):
        return False
    body_b32 = token[len(prefix) :]
    if not body_b32 or not _BASE32_RE.match(body_b32):
        return False
    try:
        payload = _b32_decode(body_b32)
    except PairCodeError:
        return False
    if len(payload) <= _CHECKSUM_LEN:
        return False
    body, checksum = payload[:-_CHECKSUM_LEN], payload[-_CHECKSUM_LEN:]
    return hashlib.sha256(body).digest()[:_CHECKSUM_LEN] == checksum


def _extract_code(raw: str, prefix: str) -> Optional[str]:
    """Extract a `prefix`-prefixed code, tolerating wraps and surrounding text.

    Returns the normalized lowercase token (no whitespace), or `None` if no
    `prefix`-prefixed token is present.
    """
    compact = re.sub(r"\s+", "", raw).lower()
    if compact.startswith(prefix) and _has_valid_checksum(compact, prefix):
        return compact

    # Search line-by-line so surrounding prose (e.g. "Pairing code\nsleap1...\nExpires...")
    # does not get glued onto a wrapped code's tail.
    lines = raw.splitlines()
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(prefix)}[a-z2-7]+", re.IGNORECASE)
    first_match: Optional[str] = None
    for idx, line in enumerate(lines):
        for match in pattern.finditer(line):
            candidate = match.group(0).lower()
            if first_match is None:
                first_match = candidate
            if _has_valid_checksum(candidate, prefix):
                return candidate
            # If the token runs to the end of this line (trailing spaces ok),
            # try joining consecutive pure-base32 continuation lines (terminal wrap).
            if line[match.end() :].strip() == "":
                joined = candidate
                for cont in lines[idx + 1 :]:
                    piece = re.sub(r"\s+", "", cont).lower()
                    if not piece or not _BASE32_RE.match(piece):
                        break
                    joined += piece
                    if _has_valid_checksum(joined, prefix):
                        return joined

    if compact.startswith(prefix):
        return compact
    return first_match


def is_pair_code(raw: str) -> bool:
    """Whether `raw` looks like a `sleap1...` worker pairing code."""
    return _extract_code(raw, CODE_PREFIX) is not None


def is_pair_invite(raw: str) -> bool:
    """Whether `raw` looks like a `sleap2...` app-generated invite code."""
    return _extract_code(raw, INVITE_PREFIX) is not None


def encode_pair_code(ticket: PairingTicket) -> str:
    """Pack `ticket` into a one-line, double-click-selectable pairing code.

    See the module docstring for the exact byte layout. Only
    ``ticket.iroh["relay_url"]`` is encoded — direct addresses are left out
    (the `--json` ticket still has them).

    Args:
        ticket: The ticket to encode. `ticket.node_id` must decode (as
            URL-safe base64) to exactly 32 bytes and `ticket.secret` to
            exactly 16 bytes — true of every ticket `PendingPairings.create`
            mints.

    Returns:
        The pairing code, e.g. ``"sleap1abc...xyz"``.

    Raises:
        ValueError: If `ticket.node_id`/`ticket.secret` aren't 32/16 raw
            bytes, there are more than 255 addrs, or an addr or custom
            relay URL is too long to fit the format's 1-byte length prefix
            (255 UTF-8 bytes).
    """
    node_id = _b64url_decode(ticket.node_id)
    if len(node_id) != 32:
        raise ValueError(f"node_id must decode to 32 bytes, got {len(node_id)}")

    secret = _b64url_decode(ticket.secret)
    if len(secret) != 16:
        raise ValueError(f"secret must decode to 16 bytes, got {len(secret)}")

    if len(ticket.addrs) > 255:
        raise ValueError(f"too many addrs ({len(ticket.addrs)}); max 255")

    body = bytearray()
    body.append(FORMAT_VERSION)
    body += node_id
    body += secret
    body += struct.pack(">I", int(ticket.expires_at))
    body.append(len(ticket.addrs))
    for addr in ticket.addrs:
        body += _encode_addr(addr)
    body += _encode_relay(ticket.iroh)

    checksum = hashlib.sha256(bytes(body)).digest()[:_CHECKSUM_LEN]
    body += checksum

    return CODE_PREFIX + _b32_encode(bytes(body))


def decode_pair_code(code: str) -> PairingTicket:
    """Reverse `encode_pair_code`.

    Whitespace around `code` is stripped and the whole thing is matched
    case-insensitively (the base32 alphabet this format emits is lowercase
    a-z/2-7, but a terminal, editor, or autocapitalizing phone keyboard
    might upper-case a pasted code).

    Args:
        code: A pairing code, as printed by `sleap-connect pair`.

    Returns:
        The decoded `PairingTicket`. Its `iroh` field is `None` if the code
        carries no relay, else a `build_iroh_section`-shaped dict with an
        empty `direct_addrs` (the code never carries any — see the module
        docstring) and `node_id` equal to the ticket's own `node_id` (true
        of every ticket this worker has ever minted).

    Raises:
        PairCodeError: `code` doesn't start with the expected prefix, has
            an unsupported format version, fails its checksum (a strong
            signal of a truncated or mistyped paste), or is otherwise too
            short/malformed to parse.
    """
    lowered = _extract_code(code, CODE_PREFIX)
    if lowered is None or not lowered.startswith(CODE_PREFIX):
        raise PairCodeError(
            f"Not a sleap-connect pairing code (expected it to start with "
            f"{CODE_PREFIX!r})"
        )

    payload = _b32_decode(lowered[len(CODE_PREFIX) :])
    if len(payload) < _MIN_BODY_LEN:
        raise PairCodeError(
            "This pairing code is too short — it's probably truncated or mistyped"
        )

    body, checksum = payload[:-_CHECKSUM_LEN], payload[-_CHECKSUM_LEN:]
    if hashlib.sha256(body).digest()[:_CHECKSUM_LEN] != checksum:
        raise PairCodeError(
            "This pairing code is incomplete or mistyped (checksum mismatch)"
        )

    pos = 0
    version = body[pos]
    pos += 1
    if version != FORMAT_VERSION:
        raise PairCodeError(f"Unsupported pairing code version: {version}")

    try:
        node_id = _b64url_encode(body[pos : pos + 32])
        pos += 32
        secret = _b64url_encode(body[pos : pos + 16])
        pos += 16
        (expires_at,) = struct.unpack(">I", body[pos : pos + 4])
        pos += 4

        addr_count = body[pos]
        pos += 1
        addrs: List[str] = []
        for _ in range(addr_count):
            addr, pos = _decode_addr(body, pos)
            addrs.append(addr)

        relay_tag = body[pos]
        pos += 1
        if relay_tag == _RELAY_TAG_NONE:
            relay_url: Optional[str] = None
        elif relay_tag == _RELAY_TAG_URL:
            url_len = body[pos]
            pos += 1
            if pos + url_len > len(body):
                raise IndexError("truncated relay_url")
            relay_url = body[pos : pos + url_len].decode("utf-8")
            pos += url_len
            _validate_custom_relay_url(relay_url)
        elif 1 <= relay_tag <= len(RELAY_TABLE):
            relay_url = RELAY_TABLE[relay_tag - 1]
        else:
            raise PairCodeError(f"Unknown relay table index: {relay_tag}")
    except (IndexError, struct.error, UnicodeDecodeError) as e:
        raise PairCodeError(
            "This pairing code is too short — it's probably truncated or mistyped"
        ) from e

    if pos != len(body):
        raise PairCodeError(
            "This pairing code has unexpected trailing data — it's probably mistyped"
        )

    iroh = build_iroh_section(node_id, relay_url, []) if relay_url else None
    return PairingTicket(
        node_id=node_id,
        addrs=addrs,
        secret=secret,
        expires_at=float(expires_at),
        iroh=iroh,
    )


def encode_pair_invite(invite: PairInvite) -> str:
    """Pack an app-generated `PairInvite` into a one-line `sleap2...` code.

    Binary layout (before 2-byte SHA-256 checksum):
      - 1 byte: format version = 2
      - 1 byte: flags (0x01 = has_iroh, 0x02 = has_local_ws)
      - 16 bytes: one-time secret
      - 4 bytes: expires_at (uint32 big-endian Unix seconds)
      - If has_iroh: 32 bytes app_iroh_id + relay tag (+ optional UTF-8 URL)
      - If has_local_ws: 2 bytes ws_port (uint16 big-endian)
      - 2 bytes: SHA-256(body)[:2]
    """
    secret = _b64url_decode(invite.secret)
    if len(secret) != 16:
        raise ValueError(f"secret must decode to 16 bytes, got {len(secret)}")

    flags = 0
    app_iroh_bytes: Optional[bytes] = None
    if invite.app_iroh_id is not None:
        app_iroh_bytes = _b64url_decode(invite.app_iroh_id)
        if len(app_iroh_bytes) != 32:
            raise ValueError(
                f"app_iroh_id must decode to 32 bytes, got {len(app_iroh_bytes)}"
            )
        flags |= INVITE_FLAG_IROH

    if invite.ws_port is not None:
        if not (1 <= int(invite.ws_port) <= 65535):
            raise ValueError(f"ws_port must be 1..65535, got {invite.ws_port}")
        flags |= INVITE_FLAG_LOCAL_WS

    if flags == 0:
        raise ValueError("PairInvite must include app_iroh_id, ws_port, or both")

    body = bytearray()
    body.append(INVITE_FORMAT_VERSION)
    body.append(flags)
    body += secret
    body += struct.pack(">I", int(invite.expires_at))
    if app_iroh_bytes is not None:
        body += app_iroh_bytes
        body += _encode_relay(
            {"relay_url": invite.relay_url} if invite.relay_url else None
        )
    if invite.ws_port is not None:
        body += struct.pack(">H", int(invite.ws_port))

    checksum = hashlib.sha256(bytes(body)).digest()[:_CHECKSUM_LEN]
    body += checksum
    return INVITE_PREFIX + _b32_encode(bytes(body))


def decode_pair_invite(code: str) -> PairInvite:
    """Reverse `encode_pair_invite`. Tolerates whitespace, wraps, and case."""
    lowered = _extract_code(code, INVITE_PREFIX)
    if lowered is None or not lowered.startswith(INVITE_PREFIX):
        raise PairCodeError(
            f"Not a sleap-connect invite code (expected it to start with "
            f"{INVITE_PREFIX!r})"
        )

    payload = _b32_decode(lowered[len(INVITE_PREFIX) :])
    if len(payload) < _MIN_INVITE_BODY_LEN:
        raise PairCodeError(
            "This invite code is too short — it's probably truncated or mistyped"
        )

    body, checksum = payload[:-_CHECKSUM_LEN], payload[-_CHECKSUM_LEN:]
    if hashlib.sha256(body).digest()[:_CHECKSUM_LEN] != checksum:
        raise PairCodeError(
            "This invite code is incomplete or mistyped (checksum mismatch)"
        )

    pos = 0
    version = body[pos]
    pos += 1
    if version != INVITE_FORMAT_VERSION:
        raise PairCodeError(f"Unsupported invite code version: {version}")

    flags = body[pos]
    pos += 1
    known_flags = INVITE_FLAG_IROH | INVITE_FLAG_LOCAL_WS
    if flags == 0 or (flags & ~known_flags):
        raise PairCodeError(f"Unsupported invite flags: 0x{flags:02x}")

    try:
        secret = _b64url_encode(body[pos : pos + 16])
        pos += 16
        (expires_at,) = struct.unpack(">I", body[pos : pos + 4])
        pos += 4

        app_iroh_id: Optional[str] = None
        relay_url: Optional[str] = None
        if flags & INVITE_FLAG_IROH:
            if pos + 32 > len(body):
                raise IndexError("truncated app_iroh_id")
            app_iroh_id = _b64url_encode(body[pos : pos + 32])
            pos += 32
            relay_tag = body[pos]
            pos += 1
            if relay_tag == _RELAY_TAG_NONE:
                relay_url = None
            elif relay_tag == _RELAY_TAG_URL:
                url_len = body[pos]
                pos += 1
                if pos + url_len > len(body):
                    raise IndexError("truncated relay_url")
                relay_url = body[pos : pos + url_len].decode("utf-8")
                pos += url_len
                _validate_custom_relay_url(relay_url)
            elif 1 <= relay_tag <= len(RELAY_TABLE):
                relay_url = RELAY_TABLE[relay_tag - 1]
            else:
                raise PairCodeError(f"Unknown relay table index: {relay_tag}")

        ws_port: Optional[int] = None
        if flags & INVITE_FLAG_LOCAL_WS:
            (ws_port,) = struct.unpack(">H", body[pos : pos + 2])
            pos += 2
            if ws_port == 0:
                raise PairCodeError("Invalid ws_port 0 in invite code")
    except (IndexError, struct.error, UnicodeDecodeError) as e:
        raise PairCodeError(
            "This invite code is too short — it's probably truncated or mistyped"
        ) from e

    if pos != len(body):
        raise PairCodeError(
            "This invite code has unexpected trailing data — it's probably mistyped"
        )

    return PairInvite(
        secret=secret,
        expires_at=float(expires_at),
        app_iroh_id=app_iroh_id,
        relay_url=relay_url,
        ws_port=ws_port,
    )


def _encode_addr(addr: str) -> bytes:
    """Encode one ``ws://...`` dial address as a tagged addr entry."""
    parsed = _parse_ws_host_port(addr)
    if parsed is not None:
        ip, port = parsed
        tag = _ADDR_TAG_IPV4 if isinstance(ip, IPv4Address) else _ADDR_TAG_IPV6
        return bytes([tag]) + ip.packed + struct.pack(">H", port)

    raw = addr.encode("utf-8")
    if len(raw) > 255:
        raise ValueError(f"addr is too long to encode ({len(raw)} bytes): {addr!r}")
    return bytes([_ADDR_TAG_URL, len(raw)]) + raw


def _decode_addr(body: bytes, pos: int) -> Tuple[str, int]:
    """Decode one tagged addr entry starting at `pos`.

    Returns:
        `(addr, next_pos)`.
    """
    tag = body[pos]
    pos += 1
    if tag == _ADDR_TAG_IPV4:
        ip = IPv4Address(bytes(body[pos : pos + 4]))
        pos += 4
        (port,) = struct.unpack(">H", body[pos : pos + 2])
        pos += 2
        return f"ws://{ip}:{port}", pos
    if tag == _ADDR_TAG_IPV6:
        ip = IPv6Address(bytes(body[pos : pos + 16]))
        pos += 16
        (port,) = struct.unpack(">H", body[pos : pos + 2])
        pos += 2
        return f"ws://[{ip}]:{port}", pos
    if tag == _ADDR_TAG_URL:
        length = body[pos]
        pos += 1
        url = body[pos : pos + length].decode("utf-8")
        pos += length
        return url, pos
    raise PairCodeError(f"Unknown address tag: {tag}")


def _parse_ws_host_port(addr: str):
    """`(ip, port)` if `addr` is exactly ``ws://<ipv4>:<port>`` or
    ``ws://[<ipv6>]:<port>`` — the only shapes the addr format's IPv4/IPv6
    tags cover. Anything else (a hostname, a path, a different scheme, ...)
    returns `None` so the caller falls back to the generic URL tag.
    """
    parsed = urlsplit(addr)
    if (
        parsed.scheme != "ws"
        or parsed.hostname is None
        or parsed.port is None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        return None
    try:
        return ip_address(parsed.hostname), parsed.port
    except ValueError:
        return None


def _validate_custom_relay_url(relay_url: str) -> None:
    """Restrict custom relay URLs to `https://` with a valid hostname."""
    parsed = urlsplit(relay_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise PairCodeError(
            f"Custom relay_url must use https:// with a valid hostname: {relay_url!r}"
        )


def _encode_relay(iroh: Optional[dict]) -> bytes:
    """Encode the relay tag (+ optional URL) from a ticket's `iroh` section.

    Only `relay_url` is ever encoded — direct addresses are left out (see
    the module docstring).
    """
    relay_url = (iroh or {}).get("relay_url")
    if not relay_url:
        return bytes([_RELAY_TAG_NONE])
    if relay_url in RELAY_TABLE:
        return bytes([RELAY_TABLE.index(relay_url) + 1])
    _validate_custom_relay_url(relay_url)
    raw = relay_url.encode("utf-8")
    if len(raw) > 255:
        raise ValueError(f"relay_url is too long to encode ({len(raw)} bytes)")
    return bytes([_RELAY_TAG_URL, len(raw)]) + raw


def _b32_encode(data: bytes) -> str:
    return base64.b32encode(data).decode("ascii").rstrip("=").lower()


def _b32_decode(payload: str) -> bytes:
    upper = payload.upper()
    padded = upper + "=" * (-len(upper) % 8)
    try:
        return base64.b32decode(padded)
    except binascii.Error as e:
        raise PairCodeError(f"Malformed pairing code: {e}") from e


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
