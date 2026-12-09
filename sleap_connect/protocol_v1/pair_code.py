"""One-line pairing codes (protocol spec §3.2).

Either side can make a code, in one format: ``sleap-`` + lowercase, unpadded
RFC 4648 base32 of a small binary layout. A code means "the side that made
me is waiting at this address with this secret; dial it". Whoever reads it
dials the maker and runs that direction's handshake:

- made by a worker (``sleap-connect pair``, plain ``serve``): SLEAP dials
  the worker and sends ``pair.claim``;
- made by SLEAP (the ``serve --pair <code>`` command, or pasted at the
  worker's prompt): the worker dials SLEAP and sends ``invite.offer``, and
  the user clicks Approve.

Layout (format version 3):

| bytes | field |
|---|---|
| 1 | format version = 3 |
| 1 | flags: ``0x01`` iroh (reachable remotely), ``0x02`` ws (reachable locally), ``0x04`` made by SLEAP (else by a worker) |
| 16 | one-time secret (raw bytes) |
| 4 | expiry, uint32 big-endian Unix seconds |
| 32 | worker-made: the worker's node id, always (SLEAP checks that the worker it reaches has it). SLEAP-made with iroh: SLEAP's temporary listener id |
| 1 + … | iroh only: relay, ``0`` none / ``1..n`` index into `RELAY_TABLE` / ``255`` + len(1) + UTF-8 URL |
| … | ws only. Worker-made: addr count(1), then each: tag ``4`` + IPv4(4) + port(2) / tag ``6`` + IPv6(16) + port(2) / tag ``0`` + len(1) + UTF-8 URL. SLEAP-made: WS port, uint16 big-endian |
| 2 | checksum: first 2 bytes of SHA-256 over everything before it |

A worker-made code sets ``iroh`` when it carries a relay and ``ws`` when it
carries addresses. iroh *direct* addresses are left out: a client dials the
relay and iroh upgrades to a direct path itself. ``pair --json`` still lists
them.

The old ``sleap1`` (worker-made, version 1) and ``sleap2`` (SLEAP-made,
version 2) codes are still decoded for one release, but never made.

The TypeScript app keeps an identical mirror of this format
(`src/lib/protocolV1/pairCode.ts`). `tests/protocol_v1/shared_pair_codes.json`
holds fixed codes both test suites decode (and re-encode), so a change on
one side that isn't mirrored on the other fails a test.
"""

import base64
import binascii
from dataclasses import dataclass
import hashlib
import re
import struct
import time
from ipaddress import IPv4Address, IPv6Address, ip_address
from typing import List, Optional, Tuple
from urllib.parse import urlsplit

from sleap_connect.protocol_v1.iroh_live import build_iroh_section
from sleap_connect.protocol_v1.pairing import PairingTicket

CODE_PREFIX = "sleap-"
FORMAT_VERSION = 3

FLAG_IROH = 0x01
FLAG_WS = 0x02
FLAG_MADE_BY_SLEAP = 0x04
_KNOWN_FLAGS = FLAG_IROH | FLAG_WS | FLAG_MADE_BY_SLEAP

MADE_BY_WORKER = "worker"
MADE_BY_SLEAP = "sleap"

# Old formats: decoded for one release, never made.
LEGACY_WORKER_PREFIX = "sleap1"
LEGACY_WORKER_VERSION = 1
LEGACY_SLEAP_PREFIX = "sleap2"
LEGACY_SLEAP_VERSION = 2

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
# version(1) + flags(1) + secret(16) + expires_at(4) + checksum(2): the
# smallest a well-formed v3 (or sleap2) code's decoded body can be.
_MIN_BODY_LEN = 1 + 1 + 16 + 4 + _CHECKSUM_LEN
# version(1) + node_id(32) + secret(16) + expires_at(4) + addr count(1) +
# relay tag(1) + checksum(2)
_MIN_LEGACY_WORKER_BODY_LEN = 1 + 32 + 16 + 4 + 1 + 1 + _CHECKSUM_LEN
_BASE32_RE = re.compile(r"^[a-z2-7]+$")
# A shorter run after a prefix is prose ("sleap-connect", "sleap-nn"), not a
# code: even a truncated real code is longer than this.
_MIN_CANDIDATE_BODY_CHARS = 16
_PREFIXES = (CODE_PREFIX, LEGACY_WORKER_PREFIX, LEGACY_SLEAP_PREFIX)

# What each side says, worded once here (the app mirrors them).
MSG_NOT_A_CODE = (
    "That doesn't look like a pairing code. Copy the whole line starting with sleap-."
)
MSG_INCOMPLETE = "This code looks incomplete. Copy it again."
MSG_WORKER_CODE_ON_WORKER = "That's a worker's code. Paste it into SLEAP instead."
MSG_SLEAP_CODE_IN_SLEAP = (
    "That code is for the worker. Run the command above, or paste it at the "
    "worker's prompt."
)
MSG_EXPIRED_WORKER_CODE = "This code expired. Get a fresh one from the worker."
MSG_EXPIRED_SLEAP_CODE = "This code expired. Make a new one in SLEAP."


class PairCodeError(ValueError):
    """A pairing code can't be used.

    Attributes:
        kind: Why, as a stable word the app mirrors: ``not_a_code``,
            ``incomplete`` (bad checksum or truncated), ``unsupported``
            (unknown version or flags), ``malformed``, ``wrong_side`` (a
            code pasted on the side that made it) or ``expired``.
    """

    def __init__(self, message: str, kind: str = "malformed"):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class PairInvite:
    """A SLEAP-made code, as the worker reads it (`serve --pair`, the prompt).

    Attributes:
        secret: One-time 16-byte secret (unpadded URL-safe base64).
        expires_at: Unix timestamp (seconds) after which the code expires.
        app_iroh_id: Optional 32-byte Ed25519 public key (unpadded URL-safe
            base64) of SLEAP's temporary iroh listener.
        relay_url: Optional iroh relay URL for reaching `app_iroh_id`.
        ws_port: Optional local WebSocket port (e.g. 9631) SLEAP polls on
            `127.0.0.1` for same-machine or SSH-tunneled workers.
    """

    secret: str
    expires_at: float
    app_iroh_id: Optional[str] = None
    relay_url: Optional[str] = None
    ws_port: Optional[int] = None

    @property
    def has_iroh(self) -> bool:
        """Whether SLEAP is listening over iroh for this code."""
        return bool(self.app_iroh_id)

    @property
    def has_local_ws(self) -> bool:
        """Whether SLEAP is also polling localhost WebSocket for this code."""
        return self.ws_port is not None


@dataclass(frozen=True)
class PairCode:
    """Any decoded pairing code, whoever made it.

    Attributes:
        made_by: `MADE_BY_WORKER` or `MADE_BY_SLEAP`.
        version: 3, or 1/2 for an old `sleap1`/`sleap2` code.
        secret: One-time secret (unpadded URL-safe base64).
        expires_at: Unix seconds.
        node_id: The worker's node id (worker-made), SLEAP's listener id
            (SLEAP-made with iroh), else `None`.
        relay_url: The iroh relay, if any.
        addrs: Worker-made: the worker's local addresses.
        ws_port: SLEAP-made: the localhost WS port SLEAP polls.
        iroh: The `iroh` flag (an old code: whether it has a relay / listener).
        ws: The `ws` flag (an old code: whether it has addrs / a port).
    """

    made_by: str
    version: int
    secret: str
    expires_at: float
    node_id: Optional[str] = None
    relay_url: Optional[str] = None
    addrs: Tuple[str, ...] = ()
    ws_port: Optional[int] = None
    iroh: bool = False
    ws: bool = False

    def is_expired(self, now: Optional[float] = None) -> bool:
        """Whether the code's expiry has passed."""
        return self.expires_at < (time.time() if now is None else now)

    def to_ticket(self) -> PairingTicket:
        """A worker-made code as the `PairingTicket` SLEAP claims with."""
        if self.made_by != MADE_BY_WORKER or self.node_id is None:
            raise PairCodeError(MSG_SLEAP_CODE_IN_SLEAP, "wrong_side")
        iroh = (
            build_iroh_section(self.node_id, self.relay_url, [])
            if self.relay_url
            else None
        )
        return PairingTicket(
            node_id=self.node_id,
            addrs=list(self.addrs),
            secret=self.secret,
            expires_at=self.expires_at,
            iroh=iroh,
        )

    def to_invite(self) -> PairInvite:
        """A SLEAP-made code as the `PairInvite` the worker dials back with."""
        if self.made_by != MADE_BY_SLEAP:
            raise PairCodeError(MSG_WORKER_CODE_ON_WORKER, "wrong_side")
        return PairInvite(
            secret=self.secret,
            expires_at=self.expires_at,
            app_iroh_id=self.node_id if self.iroh else None,
            relay_url=self.relay_url,
            ws_port=self.ws_port,
        )


# --- finding a code in pasted text -------------------------------------------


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

    Returns the normalized lowercase token (no whitespace): the first one with
    a valid checksum, else the first candidate (so the caller can say it looks
    incomplete), else `None`.
    """
    compact = re.sub(r"\s+", "", raw).lower()
    if compact.startswith(prefix) and _has_valid_checksum(compact, prefix):
        return compact

    # Search line-by-line so surrounding prose (e.g. "Pairing code\nsleap-...\nExpires...")
    # does not get glued onto a wrapped code's tail.
    lines = raw.splitlines()
    pattern = re.compile(
        rf"(?<![a-z0-9]){re.escape(prefix)}[a-z2-7]+(?![a-z0-9_\-\[./])",
        re.IGNORECASE,
    )
    first_match: Optional[str] = None
    for idx, line in enumerate(lines):
        for match in pattern.finditer(line):
            candidate = match.group(0).lower()
            if _has_valid_checksum(candidate, prefix):
                return candidate
            # If the token runs to the end of this line (trailing spaces ok),
            # try joining consecutive pure-base32 continuation lines (terminal wrap).
            joined = candidate
            if line[match.end() :].strip() == "":
                for cont in lines[idx + 1 :]:
                    piece = re.sub(r"\s+", "", cont).lower()
                    if not piece or not _BASE32_RE.match(piece):
                        break
                    joined += piece
                    if _has_valid_checksum(joined, prefix):
                        return joined
            if (
                first_match is None
                and len(joined) - len(prefix) >= _MIN_CANDIDATE_BODY_CHARS
            ):
                first_match = joined

    if first_match is None and compact.startswith(prefix):
        rest = compact[len(prefix) :]
        if _BASE32_RE.match(rest) and len(rest) >= _MIN_CANDIDATE_BODY_CHARS:
            return compact
    return first_match


def _find_code(raw: str) -> Optional[Tuple[str, str]]:
    """`(prefix, token)` for the code in `raw`.

    Prefers one whose checksum holds; `None` if there's no code at all.
    """
    if not isinstance(raw, str):
        return None
    fallback: Optional[Tuple[str, str]] = None
    for prefix in _PREFIXES:
        token = _extract_code(raw, prefix)
        if token is None:
            continue
        if _has_valid_checksum(token, prefix):
            return prefix, token
        if fallback is None:
            fallback = (prefix, token)
    return fallback


def _checked_body(token: str, prefix: str, min_len: int) -> bytes:
    """The checksum-verified body of `token` (checksum removed)."""
    try:
        payload = _b32_decode(token[len(prefix) :])
    except PairCodeError as e:
        raise PairCodeError(MSG_INCOMPLETE, "incomplete") from e
    if len(payload) < min_len:
        raise PairCodeError(MSG_INCOMPLETE, "incomplete")
    body, checksum = payload[:-_CHECKSUM_LEN], payload[-_CHECKSUM_LEN:]
    if hashlib.sha256(body).digest()[:_CHECKSUM_LEN] != checksum:
        raise PairCodeError(MSG_INCOMPLETE, "incomplete")
    return body


# --- reading -----------------------------------------------------------------


def decode_any_code(raw: str) -> PairCode:
    """Decode the pairing code in `raw`, whoever made it.

    Tolerates surrounding text, line wraps, whitespace and case. Accepts
    ``sleap-`` codes and, for one release, old ``sleap1``/``sleap2`` codes.

    Raises:
        PairCodeError: No code (`not_a_code`), a bad checksum or truncated
            paste (`incomplete`), an unknown version or flags
            (`unsupported`), or an otherwise unreadable layout.
    """
    found = _find_code(raw)
    if found is None:
        raise PairCodeError(MSG_NOT_A_CODE, "not_a_code")
    prefix, token = found
    if prefix == LEGACY_WORKER_PREFIX:
        return _decode_legacy_worker(token)
    if prefix == LEGACY_SLEAP_PREFIX:
        return _decode_legacy_sleap(token)
    return _decode_v3(token)


def is_pair_code(raw: str) -> bool:
    """Whether `raw` holds a readable worker-made code (``sleap-`` or ``sleap1``)."""
    try:
        return decode_any_code(raw).made_by == MADE_BY_WORKER
    except PairCodeError:
        return False


def is_pair_invite(raw: str) -> bool:
    """Whether `raw` holds a readable SLEAP-made code (``sleap-`` or ``sleap2``)."""
    try:
        return decode_any_code(raw).made_by == MADE_BY_SLEAP
    except PairCodeError:
        return False


def decode_pair_code(raw: str) -> PairingTicket:
    """Read a worker-made code, as SLEAP does.

    Raises:
        PairCodeError: as `decode_any_code`, or `wrong_side` for a SLEAP-made
            code.
    """
    return decode_any_code(raw).to_ticket()


def decode_pair_invite(raw: str) -> PairInvite:
    """Read a SLEAP-made code, as the worker does (`serve --pair`, the prompt).

    Raises:
        PairCodeError: as `decode_any_code`, or `wrong_side` for a
            worker-made code.
    """
    return decode_any_code(raw).to_invite()


def check_not_expired(code: PairCode, now: Optional[float] = None) -> None:
    """Raise `PairCodeError` (`expired`) if `code` has expired.

    The message tells the reader where to get a fresh one: from the worker
    for a worker-made code, from SLEAP for a SLEAP-made one.
    """
    if code.is_expired(now):
        msg = (
            MSG_EXPIRED_WORKER_CODE
            if code.made_by == MADE_BY_WORKER
            else MSG_EXPIRED_SLEAP_CODE
        )
        raise PairCodeError(msg, "expired")


def _decode_v3(token: str) -> PairCode:
    body = _checked_body(token, CODE_PREFIX, _MIN_BODY_LEN)
    version, flags = body[0], body[1]
    if version != FORMAT_VERSION:
        raise PairCodeError(
            f"This pairing code has an unsupported version ({version}). Update "
            "SLEAP and sleap-connect so they match.",
            "unsupported",
        )
    if flags & ~_KNOWN_FLAGS:
        raise PairCodeError(
            f"This pairing code has unsupported flags (0x{flags:02x}). Update "
            "SLEAP and sleap-connect so they match.",
            "unsupported",
        )
    made_by = MADE_BY_SLEAP if flags & FLAG_MADE_BY_SLEAP else MADE_BY_WORKER
    has_iroh = bool(flags & FLAG_IROH)
    has_ws = bool(flags & FLAG_WS)
    if made_by == MADE_BY_SLEAP and not (has_iroh or has_ws):
        raise PairCodeError(
            "This pairing code doesn't say how to reach SLEAP.", "malformed"
        )

    pos = 2
    try:
        secret = _b64url_encode(_take(body, pos, 16))
        pos += 16
        (expires_at,) = struct.unpack(">I", _take(body, pos, 4))
        pos += 4
        node_id: Optional[str] = None
        if made_by == MADE_BY_WORKER or has_iroh:
            node_id = _b64url_encode(_take(body, pos, 32))
            pos += 32
        relay_url: Optional[str] = None
        if has_iroh:
            relay_url, pos = _decode_relay(body, pos)
        addrs: List[str] = []
        ws_port: Optional[int] = None
        if has_ws:
            if made_by == MADE_BY_WORKER:
                count = _take(body, pos, 1)[0]
                pos += 1
                for _ in range(count):
                    addr, pos = _decode_addr(body, pos)
                    addrs.append(addr)
            else:
                (ws_port,) = struct.unpack(">H", _take(body, pos, 2))
                pos += 2
                if ws_port == 0:
                    raise PairCodeError(
                        "This pairing code has an invalid port (0).", "malformed"
                    )
    except PairCodeError:
        raise
    except (IndexError, struct.error, ValueError) as e:
        raise PairCodeError(MSG_INCOMPLETE, "incomplete") from e

    if pos != len(body):
        raise PairCodeError(
            "This pairing code has unexpected trailing data. Copy it again.",
            "malformed",
        )

    return PairCode(
        made_by=made_by,
        version=FORMAT_VERSION,
        secret=secret,
        expires_at=float(expires_at),
        node_id=node_id,
        relay_url=relay_url,
        addrs=tuple(addrs),
        ws_port=ws_port,
        iroh=has_iroh,
        ws=has_ws,
    )


def _decode_legacy_worker(token: str) -> PairCode:
    """An old ``sleap1`` code (format version 1)."""
    body = _checked_body(token, LEGACY_WORKER_PREFIX, _MIN_LEGACY_WORKER_BODY_LEN)
    version = body[0]
    if version != LEGACY_WORKER_VERSION:
        raise PairCodeError(
            f"This pairing code has an unsupported version ({version}).",
            "unsupported",
        )
    pos = 1
    try:
        node_id = _b64url_encode(_take(body, pos, 32))
        pos += 32
        secret = _b64url_encode(_take(body, pos, 16))
        pos += 16
        (expires_at,) = struct.unpack(">I", _take(body, pos, 4))
        pos += 4
        count = _take(body, pos, 1)[0]
        pos += 1
        addrs: List[str] = []
        for _ in range(count):
            addr, pos = _decode_addr(body, pos)
            addrs.append(addr)
        relay_url, pos = _decode_relay(body, pos)
    except PairCodeError:
        raise
    except (IndexError, struct.error, ValueError) as e:
        raise PairCodeError(MSG_INCOMPLETE, "incomplete") from e
    if pos != len(body):
        raise PairCodeError(
            "This pairing code has unexpected trailing data. Copy it again.",
            "malformed",
        )
    return PairCode(
        made_by=MADE_BY_WORKER,
        version=LEGACY_WORKER_VERSION,
        secret=secret,
        expires_at=float(expires_at),
        node_id=node_id,
        relay_url=relay_url,
        addrs=tuple(addrs),
        iroh=relay_url is not None,
        ws=bool(addrs),
    )


def _decode_legacy_sleap(token: str) -> PairCode:
    """An old ``sleap2`` code (format version 2)."""
    body = _checked_body(token, LEGACY_SLEAP_PREFIX, _MIN_BODY_LEN)
    version, flags = body[0], body[1]
    if version != LEGACY_SLEAP_VERSION:
        raise PairCodeError(
            f"This pairing code has an unsupported version ({version}).",
            "unsupported",
        )
    if flags == 0 or (flags & ~(FLAG_IROH | FLAG_WS)):
        raise PairCodeError(
            f"This pairing code has unsupported flags (0x{flags:02x}).",
            "unsupported",
        )
    has_iroh, has_ws = bool(flags & FLAG_IROH), bool(flags & FLAG_WS)
    pos = 2
    try:
        secret = _b64url_encode(_take(body, pos, 16))
        pos += 16
        (expires_at,) = struct.unpack(">I", _take(body, pos, 4))
        pos += 4
        node_id: Optional[str] = None
        relay_url: Optional[str] = None
        if has_iroh:
            node_id = _b64url_encode(_take(body, pos, 32))
            pos += 32
            relay_url, pos = _decode_relay(body, pos)
        ws_port: Optional[int] = None
        if has_ws:
            (ws_port,) = struct.unpack(">H", _take(body, pos, 2))
            pos += 2
            if ws_port == 0:
                raise PairCodeError(
                    "This pairing code has an invalid port (0).", "malformed"
                )
    except PairCodeError:
        raise
    except (IndexError, struct.error, ValueError) as e:
        raise PairCodeError(MSG_INCOMPLETE, "incomplete") from e
    if pos != len(body):
        raise PairCodeError(
            "This pairing code has unexpected trailing data. Copy it again.",
            "malformed",
        )
    return PairCode(
        made_by=MADE_BY_SLEAP,
        version=LEGACY_SLEAP_VERSION,
        secret=secret,
        expires_at=float(expires_at),
        node_id=node_id,
        relay_url=relay_url,
        ws_port=ws_port,
        iroh=has_iroh,
        ws=has_ws,
    )


def _take(body: bytes, pos: int, n: int) -> bytes:
    if pos + n > len(body):
        raise IndexError("truncated")
    return bytes(body[pos : pos + n])


def _decode_relay(body: bytes, pos: int) -> Tuple[Optional[str], int]:
    relay_tag = _take(body, pos, 1)[0]
    pos += 1
    if relay_tag == _RELAY_TAG_NONE:
        return None, pos
    if relay_tag == _RELAY_TAG_URL:
        url_len = _take(body, pos, 1)[0]
        pos += 1
        relay_url = _take(body, pos, url_len).decode("utf-8")
        pos += url_len
        _validate_custom_relay_url(relay_url)
        return relay_url, pos
    if 1 <= relay_tag <= len(RELAY_TABLE):
        return RELAY_TABLE[relay_tag - 1], pos
    raise PairCodeError(
        f"This pairing code names an unknown relay ({relay_tag}). Update "
        "SLEAP and sleap-connect so they match.",
        "unsupported",
    )


# --- making ------------------------------------------------------------------


def encode_pair_code(ticket: PairingTicket) -> str:
    """Make a worker's code for `ticket` (what `pair` and `serve` print).

    Sets ``iroh`` when the ticket has a relay and ``ws`` when it has addrs.
    Only ``ticket.iroh["relay_url"]`` is encoded: direct addresses are left
    out (the ``--json`` ticket still has them).

    Raises:
        ValueError: `ticket.node_id`/`ticket.secret` aren't 32/16 raw bytes,
            there are more than 255 addrs, or an addr or custom relay URL is
            longer than 255 UTF-8 bytes.
    """
    node_id = _b64url_decode(ticket.node_id)
    if len(node_id) != 32:
        raise ValueError(f"node_id must decode to 32 bytes, got {len(node_id)}")
    secret = _b64url_decode(ticket.secret)
    if len(secret) != 16:
        raise ValueError(f"secret must decode to 16 bytes, got {len(secret)}")
    if len(ticket.addrs) > 255:
        raise ValueError(f"too many addrs ({len(ticket.addrs)}); max 255")

    relay_url = (ticket.iroh or {}).get("relay_url") or None
    flags = (FLAG_IROH if relay_url else 0) | (FLAG_WS if ticket.addrs else 0)

    body = bytearray([FORMAT_VERSION, flags])
    body += secret
    body += struct.pack(">I", int(ticket.expires_at))
    body += node_id
    if relay_url:
        body += _encode_relay({"relay_url": relay_url})
    if ticket.addrs:
        body.append(len(ticket.addrs))
        for addr in ticket.addrs:
            body += _encode_addr(addr)
    return _finish(body)


def encode_pair_invite(invite: PairInvite) -> str:
    """Make a SLEAP-made code (the app does this; Python mirrors it for tests).

    Raises:
        ValueError: The secret isn't 16 bytes, `app_iroh_id` isn't 32 bytes,
            the port is out of range, or there's neither an iroh id nor a
            port.
    """
    secret = _b64url_decode(invite.secret)
    if len(secret) != 16:
        raise ValueError(f"secret must decode to 16 bytes, got {len(secret)}")

    flags = FLAG_MADE_BY_SLEAP
    app_iroh_bytes: Optional[bytes] = None
    if invite.app_iroh_id is not None:
        app_iroh_bytes = _b64url_decode(invite.app_iroh_id)
        if len(app_iroh_bytes) != 32:
            raise ValueError(
                f"app_iroh_id must decode to 32 bytes, got {len(app_iroh_bytes)}"
            )
        flags |= FLAG_IROH
    if invite.ws_port is not None:
        if not (1 <= int(invite.ws_port) <= 65535):
            raise ValueError(f"ws_port must be 1..65535, got {invite.ws_port}")
        flags |= FLAG_WS
    if not flags & (FLAG_IROH | FLAG_WS):
        raise ValueError("PairInvite must include app_iroh_id, ws_port, or both")

    body = bytearray([FORMAT_VERSION, flags])
    body += secret
    body += struct.pack(">I", int(invite.expires_at))
    if app_iroh_bytes is not None:
        body += app_iroh_bytes
        body += _encode_relay(
            {"relay_url": invite.relay_url} if invite.relay_url else None
        )
    if invite.ws_port is not None:
        body += struct.pack(">H", int(invite.ws_port))
    return _finish(body)


def _finish(body: bytearray) -> str:
    body += hashlib.sha256(bytes(body)).digest()[:_CHECKSUM_LEN]
    return CODE_PREFIX + _b32_encode(bytes(body))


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
