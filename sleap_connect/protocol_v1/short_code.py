"""Short pairing codes (``7-guitarist-revenge``), magic-wormhole style.

A short code stands in for a long ``sleap-…`` code (`pair_code.py`). The side
that holds a long code (the *maker*) asks the sleap-codes mailbox for a
nameplate, picks two words and shows ``<nameplate>-<odd word>-<even word>``.
The other side (the *claimer*) types it in. Both run SPAKE2 with the code as
the password, and the maker sends its long code encrypted with the shared
key. From there the claimer does exactly what it does when a long code is
pasted. So short codes add no new pairing path, only a shorter way to hand
over the long code.

The mailbox (talmolab/sleap-connect-server, ``codes/``) never sees the words
or a key. A wrong guess burns the code (each nameplate takes one claim), and
codes expire. The service is ``https://codes.sleap.ai`` unless
``SLEAP_CODES_URL`` names another (or ``off`` turns short codes off); the long
code always works, and is what's left when the service can't be reached.

Wire format (the app mirrors it in `src/lib/protocolV1/shortCode.ts`):

- SPAKE2 on Ed25519 exactly as python-spake2 0.9: maker = side A
  (``idA = b"sleap-codes/maker"``), claimer = side B
  (``idB = b"sleap-codes/claimer"``), password = the normalized code.
- maker → ``{"v":1,"pake":b64(msgA)}``; claimer →
  ``{"v":1,"pake":b64(msgB),"confirm":b64(HKDF(K,"sleap-codes v1 confirm claimer"))}``;
  maker → ``{"v":1,"payload":b64(nonce ‖ AES-256-GCM(...))}`` holding
  ``{"v":1,"long_code":"sleap-…"}``, or a close with ``bad_code``.

`tests/protocol_v1/short_code_vectors.json` holds fixed SPAKE2 runs both
test suites reproduce byte for byte.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from sleap_connect.protocol_v1.short_code_words import EVEN_WORDS, ODD_WORDS

ENV_CODES_URL = "SLEAP_CODES_URL"
#: The short-code service used unless ``SLEAP_CODES_URL`` says otherwise.
DEFAULT_CODES_URL = "https://codes.sleap.ai"
#: ``SLEAP_CODES_URL`` values (case ignored) that turn short codes off.
OFF_VALUES = frozenset({"", "off", "0", "false", "no", "none"})

ID_MAKER = b"sleap-codes/maker"
ID_CLAIMER = b"sleap-codes/claimer"
INFO_CONFIRM = b"sleap-codes v1 confirm claimer"
INFO_PAYLOAD = b"sleap-codes v1 payload"
PAYLOAD_AAD = INFO_PAYLOAD
PROTOCOL_VERSION = 1
NONCE_LEN = 12

#: Longest a short code may stay on offer (the service caps it at 600 s too).
MAX_TTL_SECS = 600
#: How long the claimer waits for the maker's answer after claiming.
CLAIM_TIMEOUT_SECS = 60.0
POLL_WAIT_SECS = 20.0
HTTP_TIMEOUT_SECS = 10.0
#: Connecting (DNS + TCP + TLS) gives up after this, so a service that's down
#: or not deployed costs seconds, not a full request timeout.
CONNECT_TIMEOUT_SECS = 3.0

_ODD = {w: i for i, w in enumerate(ODD_WORDS)}
_EVEN = {w: i for i, w in enumerate(EVEN_WORDS)}
_SHAPE_RE = re.compile(r"^([1-9][0-9]{0,5})-([a-z]+)-([a-z]+)$")
_SEPARATORS_RE = re.compile(r"[\s_\-]+")

MSG_BAD_CODE_CLAIMER = (
    "That code didn't match. Check it, or get a new one (it only works once)."
)
MSG_BAD_CODE_MAKER = (
    "Someone entered this short code with the wrong words, so it's been "
    "cancelled. The long code still works."
)
MSG_NO_SUCH_CODE = "That code has expired or was already used. Get a new one."
MSG_EXPIRED = "The short code expired."
MSG_RATE_LIMITED = "Too many tries. Wait a minute, then try again."
MSG_OFF = (
    "That's a short code, but short codes are off on this worker "
    "(SLEAP_CODES_URL=off). Use SLEAP's long sleap-… code instead."
)
MSG_UNAVAILABLE = "(Short codes aren't available right now; use the long code.)"


class ShortCodeError(Exception):
    """A short code can't be used.

    Attributes:
        kind: A stable word the app mirrors: ``not_a_code``, ``bad_word``,
            ``no_such_code`` (unknown, expired or used), ``bad_code`` (wrong
            words: the code is burnt), ``expired``, ``rate_limited``,
            ``unreachable`` (the service), ``off`` (no service configured) or
            ``protocol`` (an unexpected message).
    """

    def __init__(self, message: str, kind: str = "protocol"):
        super().__init__(message)
        self.kind = kind


# -- the code itself ----------------------------------------------------------


def codes_url(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The mailbox base URL, or `None` when short codes are turned off.

    Unset ``SLEAP_CODES_URL`` means `DEFAULT_CODES_URL`; a URL overrides it;
    an empty value or ``off`` (also ``0``, ``false``, ``no``, ``none``) turns
    short codes off.
    """
    raw = (env if env is not None else os.environ).get(ENV_CODES_URL)
    if raw is None:
        return DEFAULT_CODES_URL
    raw = raw.strip()
    if raw.lower() in OFF_VALUES:
        return None
    return raw.rstrip("/")


def codes_url_is_default(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether `codes_url` is the built-in default (``SLEAP_CODES_URL`` unset)."""
    return (env if env is not None else os.environ).get(ENV_CODES_URL) is None


def make_code(nameplate: int, rng: Optional[Any] = None) -> str:
    """``<nameplate>-<odd word>-<even word>`` with words picked at random."""
    choose = (rng or secrets).choice
    return f"{int(nameplate)}-{choose(ODD_WORDS)}-{choose(EVEN_WORDS)}"


def normalize_code(raw: str) -> str:
    """Trim, lowercase and join on single ``-`` (``7 Guitarist_revenge`` works)."""
    return _SEPARATORS_RE.sub("-", raw.strip().lower()).strip("-")


def is_short_code(raw: str) -> bool:
    """Whether `raw` has a short code's shape (the words aren't checked)."""
    return _SHAPE_RE.match(normalize_code(raw)) is not None


def parse_code(raw: str) -> Tuple[int, str]:
    """Check a typed short code before touching the service.

    Returns:
        ``(nameplate, normalized code)``.

    Raises:
        ShortCodeError: ``not_a_code``, or ``bad_word`` naming the word, so a
            typo never burns the code.
    """
    code = normalize_code(raw)
    m = _SHAPE_RE.match(code)
    if m is None:
        raise ShortCodeError(
            "A short code looks like 7-guitarist-revenge: a number and two words.",
            "not_a_code",
        )
    odd, even = m.group(2), m.group(3)
    for word, words, other in ((odd, _ODD, _EVEN), (even, _EVEN, _ODD)):
        if word not in words:
            hint = " (the two words may be swapped)" if word in other else ""
            raise ShortCodeError(
                f"'{word}' isn't one of the code's words{hint}. Check the spelling.",
                "bad_word",
            )
    return int(m.group(1)), code


# -- crypto -------------------------------------------------------------------


def _hkdf(key: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"", info=info).derive(key)


def confirm_tag(key: bytes) -> bytes:
    """What the claimer sends to prove it has the same key."""
    return _hkdf(key, INFO_CONFIRM)


def seal(key: bytes, long_code: str, nonce: Optional[bytes] = None) -> bytes:
    """``nonce ‖ AES-256-GCM`` of ``{"v":1,"long_code":…}``."""
    nonce = nonce if nonce is not None else os.urandom(NONCE_LEN)
    plaintext = json.dumps(
        {"v": PROTOCOL_VERSION, "long_code": long_code}, separators=(",", ":")
    ).encode()
    return nonce + AESGCM(_hkdf(key, INFO_PAYLOAD)).encrypt(
        nonce, plaintext, PAYLOAD_AAD
    )


def unseal(key: bytes, blob: bytes) -> str:
    """The long code in a sealed payload.

    Raises:
        ShortCodeError: ``protocol`` when it doesn't decrypt or parse.
    """
    try:
        plaintext = AESGCM(_hkdf(key, INFO_PAYLOAD)).decrypt(
            blob[:NONCE_LEN], blob[NONCE_LEN:], PAYLOAD_AAD
        )
        long_code = json.loads(plaintext)["long_code"]
    except Exception:
        raise ShortCodeError("The pairing reply couldn't be read.", "protocol")
    if not isinstance(long_code, str) or not long_code:
        raise ShortCodeError("The pairing reply was empty.", "protocol")
    return long_code


def _spake(side: str, code: str, entropy_f: Optional[Callable] = None):
    from spake2 import SPAKE2_A, SPAKE2_B

    cls = SPAKE2_A if side == "A" else SPAKE2_B
    kwargs: Dict[str, Any] = {"idA": ID_MAKER, "idB": ID_CLAIMER}
    if entropy_f is not None:
        kwargs["entropy_f"] = entropy_f
    return cls(code.encode("utf-8"), **kwargs)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: Any) -> bytes:
    if not isinstance(text, str):
        raise ShortCodeError("Unexpected pairing message.", "protocol")
    try:
        return base64.b64decode(text, validate=True)
    except (ValueError, TypeError):
        raise ShortCodeError("Unexpected pairing message.", "protocol")


def _message(body: str) -> dict:
    try:
        msg = json.loads(body)
    except ValueError:
        raise ShortCodeError("Unexpected pairing message.", "protocol")
    if not isinstance(msg, dict) or msg.get("v") != PROTOCOL_VERSION:
        raise ShortCodeError(
            "The other side uses a different short-code version. Use the long "
            "sleap-… code instead.",
            "protocol",
        )
    return msg


# -- the mailbox client -------------------------------------------------------


@dataclass
class _Session:
    id: str
    token: str
    seen: int = 0


class CodesClient:
    """Talks to the sleap-codes mailbox at `base_url` (see `codes_url`).

    `default_service` marks the built-in service (nobody asked for it), so
    callers keep quiet when it can't be reached: one plain line, then the
    long code.
    """

    def __init__(
        self,
        base_url: str,
        *,
        poll_wait: float = POLL_WAIT_SECS,
        http_timeout: float = HTTP_TIMEOUT_SECS,
        connect_timeout: float = CONNECT_TIMEOUT_SECS,
        default_service: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.poll_wait = poll_wait
        self.http_timeout = http_timeout
        self.connect_timeout = min(connect_timeout, http_timeout)
        self.default_service = default_service
        #: Set once the "not available" line was shown (it isn't repeated).
        self.said_unavailable = False

    async def _request(
        self,
        method: str,
        path: str,
        *,
        token: Optional[str] = None,
        body: Optional[dict] = None,
        extra_wait: float = 0.0,
    ) -> Tuple[int, Any]:
        import aiohttp

        headers = {"Authorization": f"Bearer {token}"} if token else {}
        timeout = aiohttp.ClientTimeout(
            total=self.http_timeout + extra_wait, connect=self.connect_timeout
        )
        try:
            async with aiohttp.ClientSession(timeout=timeout) as http:
                async with http.request(
                    method, self.base_url + path, json=body, headers=headers
                ) as resp:
                    text = await resp.text()
                    data = json.loads(text) if text else None
                    status = resp.status
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            raise ShortCodeError(
                f"Can't reach the pairing service ({self.base_url}): "
                f"{_unreachable_reason(e)}. Use the long sleap-… code instead.",
                "unreachable",
            )
        if status == 429:
            raise ShortCodeError(MSG_RATE_LIMITED, "rate_limited")
        if status >= 500:
            raise ShortCodeError(
                "The pairing service is busy. Use the long sleap-… code instead.",
                "unreachable",
            )
        return status, data

    async def _post_message(self, s: _Session, msg: dict) -> None:
        status, data = await self._request(
            "POST",
            f"/v1/sessions/{s.id}/messages",
            token=s.token,
            body={"body": json.dumps(msg, separators=(",", ":"))},
        )
        if status == 409:
            raise ShortCodeError(MSG_NO_SUCH_CODE, "no_such_code")
        if status != 201:
            raise ShortCodeError(_error_text(data), "protocol")

    async def _next_message(
        self, s: _Session, deadline: float
    ) -> Tuple[Optional[dict], Optional[str]]:
        """The peer's next message, or ``(None, reason)`` once the session closed."""
        loop = asyncio.get_running_loop()
        while True:
            left = deadline - loop.time()
            if left <= 0:
                return None, "expired"
            wait = max(0.0, min(self.poll_wait, left))
            status, data = await self._request(
                "GET",
                f"/v1/sessions/{s.id}/messages?after={s.seen}&wait={wait:.1f}",
                token=s.token,
                extra_wait=wait,
            )
            if status == 404:
                return None, "expired"
            if status != 200 or not isinstance(data, dict):
                raise ShortCodeError(_error_text(data), "protocol")
            messages = data.get("messages") or []
            if messages:
                first = messages[0]
                s.seen = int(first["seq"])
                return _message(first["body"]), None
            if data.get("closed"):
                return None, data.get("reason") or "expired"

    async def _close(self, s: _Session, reason: str) -> None:
        try:
            await self._request(
                "DELETE", f"/v1/sessions/{s.id}", token=s.token, body={"reason": reason}
            )
        except ShortCodeError:
            pass  # Best effort: the service expires it anyway.

    # -- maker ------------------------------------------------------------------

    async def offer(
        self,
        long_code: str,
        ttl: float = 300,
        *,
        rng: Optional[Any] = None,
        entropy_f: Optional[Callable] = None,
    ) -> "ShortCodeOffer":
        """Put `long_code` on offer under a fresh short code.

        Returns once the code exists; `ShortCodeOffer.wait` then hands the long
        code to whoever claims it with the right words.
        """
        ttl = max(1, min(int(ttl), MAX_TTL_SECS))
        status, data = await self._request("POST", "/v1/codes", body={"ttl": ttl})
        if status != 201 or not isinstance(data, dict):
            raise ShortCodeError(_error_text(data), "unreachable")
        session = _Session(id=data["session"], token=data["token"])
        code = make_code(int(data["nameplate"]), rng)
        spake = _spake("A", code, entropy_f)
        offer = ShortCodeOffer(
            client=self,
            code=code,
            long_code=long_code,
            expires_in=float(data.get("expires_in", ttl)),
            _session=session,
            _spake=spake,
        )
        try:
            await self._post_message(
                session, {"v": PROTOCOL_VERSION, "pake": _b64(spake.start())}
            )
        except BaseException:
            await self._close(session, "cancelled")
            raise
        return offer

    # -- claimer ----------------------------------------------------------------

    async def redeem(
        self,
        raw_code: str,
        *,
        timeout: float = CLAIM_TIMEOUT_SECS,
        entropy_f: Optional[Callable] = None,
    ) -> str:
        """Claim a short code and return the long ``sleap-…`` code it stands for.

        Raises:
            ShortCodeError: see `ShortCodeError.kind`. ``bad_code`` means the
                words were wrong and the code is now burnt.
        """
        nameplate, code = parse_code(raw_code)
        status, data = await self._request("POST", f"/v1/codes/{nameplate}/claim")
        if status == 404:
            raise ShortCodeError(MSG_NO_SUCH_CODE, "no_such_code")
        if status != 200 or not isinstance(data, dict):
            raise ShortCodeError(_error_text(data), "protocol")
        session = _Session(id=data["session"], token=data["token"])
        deadline = asyncio.get_running_loop().time() + timeout
        done = False
        try:
            msg, reason = await self._next_message(session, deadline)
            if msg is None:
                raise _closed_error(reason, maker=False)
            spake = _spake("B", code, entropy_f)
            outbound = spake.start()
            try:
                key = spake.finish(_unb64(msg.get("pake")))
            except ShortCodeError:
                raise
            except Exception:
                raise ShortCodeError("Unexpected pairing message.", "protocol")
            await self._post_message(
                session,
                {
                    "v": PROTOCOL_VERSION,
                    "pake": _b64(outbound),
                    "confirm": _b64(confirm_tag(key)),
                },
            )
            msg, reason = await self._next_message(session, deadline)
            if msg is None:
                raise _closed_error(reason, maker=False)
            long_code = unseal(key, _unb64(msg.get("payload")))
            done = True
            return long_code
        finally:
            await self._close(session, "done" if done else "cancelled")


@dataclass
class ShortCodeOffer:
    """A short code on offer (maker side). Await `wait`, or `cancel` it."""

    client: CodesClient
    code: str
    long_code: str
    expires_in: float
    _session: _Session = field(repr=False)
    _spake: Any = field(repr=False)

    async def wait(self) -> None:
        """Hand over the long code to a claimer with the right words.

        Returns once it's sent. Cancelling this withdraws the code.

        Raises:
            ShortCodeError: ``bad_code`` (someone used the wrong words; the code
                is burnt), ``expired``, ``unreachable``…
        """
        s = self._session
        loop = asyncio.get_running_loop()
        # Claimed or not, the service closes it by `expires_in` + the claim
        # window; leave a little slack for clocks.
        deadline = loop.time() + self.expires_in + 150
        reason = "cancelled"
        try:
            msg, closed = await self.client._next_message(s, deadline)
            if msg is None:
                reason = closed or "expired"
                raise _closed_error(reason, maker=True)
            try:
                key = self._spake.finish(_unb64(msg.get("pake")))
                theirs = _unb64(msg.get("confirm"))
            except Exception:
                key, theirs = None, b""
            if key is None or not hmac.compare_digest(theirs, confirm_tag(key)):
                reason = "bad_code"
                raise ShortCodeError(MSG_BAD_CODE_MAKER, "bad_code")
            await self.client._post_message(
                s, {"v": PROTOCOL_VERSION, "payload": _b64(seal(key, self.long_code))}
            )
            reason = "done"
        finally:
            if reason in ("cancelled", "bad_code", "done"):
                # "done": the claimer closes too; closing here just frees it sooner.
                await asyncio.shield(self.client._close(s, reason))

    async def cancel(self) -> None:
        """Withdraw the code (it stops working at once)."""
        await self.client._close(self._session, "cancelled")


def _unreachable_reason(err: BaseException) -> str:
    """Why the service couldn't be reached, in words (no exception names)."""
    import aiohttp

    if isinstance(err, asyncio.TimeoutError):
        return "it didn't answer in time"
    dns_error = getattr(aiohttp, "ClientConnectorDNSError", None)  # aiohttp >= 3.10
    if dns_error is not None and isinstance(err, dns_error):
        return "its address couldn't be found"
    if isinstance(err, aiohttp.ClientConnectorError):
        return "nothing is listening there"
    if isinstance(err, ValueError):
        return "its reply couldn't be read"
    return "the connection failed"


def _closed_error(reason: Optional[str], *, maker: bool) -> ShortCodeError:
    if reason == "bad_code":
        return ShortCodeError(
            MSG_BAD_CODE_MAKER if maker else MSG_BAD_CODE_CLAIMER, "bad_code"
        )
    if reason == "expired":
        return ShortCodeError(MSG_EXPIRED if maker else MSG_NO_SUCH_CODE, "expired")
    return ShortCodeError(
        (
            "The other side cancelled. Get a new code."
            if not maker
            else "The other side cancelled."
        ),
        "cancelled",
    )


def _error_text(data: Any) -> str:
    if isinstance(data, dict) and isinstance(data.get("message"), str):
        return data["message"]
    return "The pairing service gave an unexpected answer."


def words_digest() -> str:
    """SHA-256 of both word lists (the shared vectors pin it)."""
    joined = "\n".join(ODD_WORDS) + "\n\n" + "\n".join(EVEN_WORDS)
    return hashlib.sha256(joined.encode()).hexdigest()
