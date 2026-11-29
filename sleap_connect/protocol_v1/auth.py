"""Protocol v2 authentication, pairing, client management, and blob token RPCs.

Security invariants (Protocol v2):
- Domain-separated Ed25519 signatures for `auth.prove` (`sleap-connect:v2:client-auth:<nonce>`)
  and `pair.claim` (`sleap-connect:v2:pair-claim:<nonce>:<secret>`).
- `pair.claim` validates the client's `node_id` Ed25519 public key and proof-of-possession
  signature *before* consuming the pairing secret.
- NO network `_is_self` trust: the worker never trusts its own public key over any network
  transport. Local CLI admin commands authenticate exclusively over loopback WS via
  `auth.local` presenting the per-boot `0o600` `admin.token`.
- Sliding-window rate limiting on failed authentication and pairing attempts.
- `blobs.token` mints 15-minute HMAC-SHA256 capability tokens bound to `(sha256, exp, peer_node_id)`
  for loopback Blob HTTP fetches.
"""

import hmac
import re
import time
from collections import deque
from typing import Deque, Optional

from sleap_connect.auth.keypair import (
    client_auth_payload,
    pair_claim_payload,
    public_key_from_b64,
    verify_signature,
)
from sleap_connect.protocol_v1.errors import (
    AUTH_BAD_SIGNATURE,
    AUTH_PAIRING_EXPIRED,
    AUTH_RATE_LIMITED,
    AUTH_REQUIRED,
    AUTH_UNTRUSTED,
    BLOB_UNKNOWN,
    CLIENTS_BAD_NAME,
    ProtocolError,
)
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.security import BlobTokenManager
from sleap_connect.protocol_v1.server import Connection, ProtocolV1Server
from sleap_connect.protocol_v1.trust_store import TrustStore

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_AUTH_RATE_LIMIT = 20
DEFAULT_AUTH_RATE_WINDOW_SECS = 60.0


class _FailureRateLimiter:
    """Sliding-window limiter for failed auth/claim attempts."""

    def __init__(
        self,
        max_failures: int = DEFAULT_AUTH_RATE_LIMIT,
        window_secs: float = DEFAULT_AUTH_RATE_WINDOW_SECS,
    ):
        self._max = max_failures
        self._window = window_secs
        self._timestamps: Deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self._window
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()

    def check(self) -> None:
        now = time.monotonic()
        self._prune(now)
        if len(self._timestamps) >= self._max:
            raise ProtocolError(
                AUTH_RATE_LIMITED,
                "Too many failed authentication attempts; retry later",
            )

    def record_failure(self) -> None:
        now = time.monotonic()
        self._prune(now)
        self._timestamps.append(now)


class AuthMethods:
    """Registers `pair.claim`, `auth.prove`, `auth.local`, `blobs.token`, and `clients.*`."""

    def __init__(
        self,
        server: ProtocolV1Server,
        identity: WorkerIdentity,
        trust_store: TrustStore,
        pending_pairings: PendingPairings,
        *,
        admin_token: Optional[str] = None,
        blob_token_manager: Optional[BlobTokenManager] = None,
        max_auth_failures: int = DEFAULT_AUTH_RATE_LIMIT,
        auth_rate_window_secs: float = DEFAULT_AUTH_RATE_WINDOW_SECS,
    ):
        """Wire up and register the auth method handlers."""
        self.server = server
        self.identity = identity
        self.trust_store = trust_store
        self.pending_pairings = pending_pairings
        self._admin_token = admin_token
        self._blob_token_manager = blob_token_manager
        self._rate_limiter = _FailureRateLimiter(
            max_failures=max_auth_failures, window_secs=auth_rate_window_secs
        )

        server.register("pair.claim", self.pair_claim)
        server.register("auth.prove", self.auth_prove)
        server.register("auth.local", self.auth_local)
        server.register("blobs.token", self.blobs_token)
        server.register("clients.list", self.clients_list)
        server.register("clients.rename", self.clients_rename)
        server.register("clients.leave", self.clients_leave)
        server.on_disconnect(self._record_disconnect)
        # Unpairing takes effect on a device's next request or pushed event.
        # Local admin connections authenticated via `auth.local` (0o600 per-boot
        # admin.token on loopback WS) stay allowed without being in TrustStore.
        server.set_access_check(
            lambda conn: conn.is_local_admin
            or self.trust_store.is_trusted_cached(conn.peer_node_id)
        )

    async def auth_local(self, params: dict, conn: Connection) -> dict:
        """Authenticate a local CLI process via the per-boot `0o600` admin token.

        Accepted ONLY over loopback WebSocket — never over iroh or non-loopback.
        """
        self._rate_limiter.check()
        if (
            conn.transport_kind != "ws"
            or not conn.is_loopback
            or not self._admin_token
        ):
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_UNTRUSTED,
                "Local admin authentication is only permitted over loopback",
            )
        token = params.get("token")
        if not isinstance(token, str) or not hmac.compare_digest(
            token, self._admin_token
        ):
            self._rate_limiter.record_failure()
            raise ProtocolError(AUTH_BAD_SIGNATURE, "Invalid local admin token")

        conn.peer_node_id = "local-admin"
        conn.is_local_admin = True
        conn.authenticated = True
        self.server.notify_authenticated(conn)
        return {}

    async def pair_claim(self, params: dict, conn: Connection) -> dict:
        """Handle `pair.claim` — first-contact trust via one-time secret + client PoP."""
        self._rate_limiter.check()
        if conn.own_nonce is None:
            raise ProtocolError(
                AUTH_REQUIRED, "pair.claim requires a completed hello handshake first"
            )

        secret = params.get("secret")
        node_id = params.get("node_id")
        sig = params.get("sig")

        if not isinstance(secret, str) or not secret:
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_PAIRING_EXPIRED, "Pairing secret must be a non-empty string"
            )
        if not isinstance(node_id, str) or not node_id:
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_BAD_SIGNATURE, "node_id must be a valid Ed25519 public key"
            )
        if not isinstance(sig, str) or not sig:
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_BAD_SIGNATURE,
                "pair.claim requires a valid client proof-of-possession signature",
            )

        # Validate public key and verify PoP BEFORE consuming the secret so a
        # bad or spoofed request cannot burn a legitimate user's pairing code.
        try:
            public_key = public_key_from_b64(node_id)
            payload = pair_claim_payload(conn.own_nonce, secret)
        except ValueError as e:
            self._rate_limiter.record_failure()
            raise ProtocolError(AUTH_BAD_SIGNATURE, str(e)) from None

        if not verify_signature(public_key, payload, sig):
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_BAD_SIGNATURE,
                "pair.claim signature does not match node_id, nonce, and secret",
            )

        if not self.pending_pairings.claim(secret):
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_PAIRING_EXPIRED, "Pairing secret is invalid or already used"
            )

        self.trust_store.add_trusted(node_id, conn.peer_agent)
        conn.peer_node_id = node_id
        conn.authenticated = True
        self.server.notify_authenticated(conn)
        return {}

    async def auth_prove(self, params: dict, conn: Connection) -> dict:
        """Handle `auth.prove` — already-paired client re-proving its Ed25519 identity."""
        self._rate_limiter.check()
        if conn.peer_node_id is None or conn.own_nonce is None:
            raise ProtocolError(
                AUTH_REQUIRED, "auth.prove requires a completed hello handshake first"
            )

        sig = params.get("sig")
        if not isinstance(sig, str) or not sig:
            self._rate_limiter.record_failure()
            raise ProtocolError(AUTH_BAD_SIGNATURE, "sig must be a non-empty string")

        try:
            public_key = public_key_from_b64(conn.peer_node_id)
            payload = client_auth_payload(conn.own_nonce)
        except ValueError as e:
            self._rate_limiter.record_failure()
            raise ProtocolError(AUTH_BAD_SIGNATURE, str(e)) from None

        if not verify_signature(public_key, payload, sig):
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_BAD_SIGNATURE, "Signature does not match this connection's nonce"
            )

        if not self.trust_store.is_trusted(conn.peer_node_id):
            self._rate_limiter.record_failure()
            raise ProtocolError(
                AUTH_UNTRUSTED,
                f"Node {conn.peer_node_id!r} is not paired with this worker",
            )

        conn.authenticated = True
        self.trust_store.record_seen(conn.peer_node_id, conn.peer_agent)
        self.server.notify_authenticated(conn)
        return {}

    async def blobs_token(self, params: dict, conn: Connection) -> dict:
        """Mint a 15m HMAC-SHA256 capability token for loopback `GET /blobs/<sha256>`."""
        if self._blob_token_manager is None:
            raise ProtocolError(BLOB_UNKNOWN, "Blob HTTP endpoint is not enabled")
        sha256 = params.get("sha256")
        if not isinstance(sha256, str) or not _SHA256_RE.match(sha256):
            raise ProtocolError(
                BLOB_UNKNOWN, "sha256 must be a 64-character lowercase hex digest"
            )
        peer_id = conn.peer_node_id or "local-admin"
        token, expires_at = self._blob_token_manager.mint(sha256, peer_id)
        return {"token": token, "expires_at": expires_at}

    async def clients_list(self, params: dict, conn: Connection) -> dict:
        """Handle `clients.list` — every device paired with this worker."""
        return {
            "clients": [
                {**d.to_dict(), "you": d.node_id == conn.peer_node_id}
                for d in self.trust_store.list_devices()
            ]
        }

    async def clients_rename(self, params: dict, conn: Connection) -> dict:
        """Handle `clients.rename` — set the caller's own device name now."""
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ProtocolError(CLIENTS_BAD_NAME, "name must be a non-empty string")
        if not conn.is_local_admin and conn.peer_node_id is not None:
            self.trust_store.record_seen(conn.peer_node_id, {"device_name": name})
        return {}

    async def clients_leave(self, params: dict, conn: Connection) -> dict:
        """Handle `clients.leave` — the caller unpairs itself ("Forget" in the app)."""
        if conn.is_local_admin or conn.peer_node_id is None:
            return {"removed": False}
        removed = self.trust_store.remove([conn.peer_node_id]) > 0
        conn.authenticated = False
        conn.close_after_reply = True
        return {"removed": removed}

    def _record_disconnect(self, conn: Connection) -> None:
        """Last seen = when a paired device last connected or disconnected."""
        if (
            conn.authenticated
            and not conn.is_local_admin
            and conn.peer_node_id is not None
        ):
            self.trust_store.record_seen(conn.peer_node_id)
