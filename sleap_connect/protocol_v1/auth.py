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
- `pair.check` answers whether a pending secret matches a nonce-bound SHA-256 digest
  (`sleap-connect:v2:pair-check:<nonce>:<secret>`): the secret never travels, nothing is
  consumed, and a plain "no" is not a failure (it is call-rate limited instead).
- `blobs.token` mints 15-minute HMAC-SHA256 capability tokens bound to `(sha256, exp, peer_node_id)`
  for loopback Blob HTTP fetches.
"""

import hmac
import re
from typing import Optional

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
from sleap_connect.protocol_v1.security import (
    DEFAULT_MAX_RATE_LIMIT_BUCKETS,
    BlobTokenManager,
    PeerFailureRateLimiter,
)
from sleap_connect.protocol_v1.server import Connection, ProtocolV1Server
from sleap_connect.protocol_v1.trust_store import TrustStore

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_AUTH_RATE_LIMIT = 20
DEFAULT_AUTH_RATE_WINDOW_SECS = 60.0
# `pair.check` calls (answered yes or no) per peer per window. SLEAP asks once
# per local poll (every 2 s), so this leaves room for a few windows at once.
DEFAULT_PAIR_CHECK_RATE_LIMIT = 120


class _FailureRateLimiter:
    """Bounded per-peer sliding-window limiter for failed auth/claim attempts."""

    def __init__(
        self,
        max_failures: int = DEFAULT_AUTH_RATE_LIMIT,
        window_secs: float = DEFAULT_AUTH_RATE_WINDOW_SECS,
        max_buckets: int = DEFAULT_MAX_RATE_LIMIT_BUCKETS,
    ):
        self._limiter = PeerFailureRateLimiter(
            max_failures=max_failures,
            window_secs=window_secs,
            max_buckets=max_buckets,
        )

    @property
    def bucket_count(self) -> int:
        """Number of currently tracked peer buckets."""
        return self._limiter.bucket_count

    def check(self, peer_key: str) -> None:
        if not self._limiter.is_allowed(peer_key):
            raise ProtocolError(
                AUTH_RATE_LIMITED,
                "Too many failed authentication attempts; retry later",
            )

    def record_failure(self, peer_key: str) -> None:
        self._limiter.record_failure(peer_key)


class AuthMethods:
    """Registers `pair.claim`, `pair.check`, `auth.prove`, `auth.local`, `blobs.token`, `clients.*`."""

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
        max_rate_limit_buckets: int = DEFAULT_MAX_RATE_LIMIT_BUCKETS,
        max_pair_checks: int = DEFAULT_PAIR_CHECK_RATE_LIMIT,
    ):
        """Wire up and register the auth method handlers."""
        self.server = server
        self.identity = identity
        self.trust_store = trust_store
        self.pending_pairings = pending_pairings
        self._admin_token = admin_token
        self._blob_token_manager = blob_token_manager
        self._rate_limiter = _FailureRateLimiter(
            max_failures=max_auth_failures,
            window_secs=auth_rate_window_secs,
            max_buckets=max_rate_limit_buckets,
        )
        # Counts every `pair.check` call, not only failed ones.
        self._pair_check_limiter = PeerFailureRateLimiter(
            max_failures=max_pair_checks,
            window_secs=auth_rate_window_secs,
            max_buckets=max_rate_limit_buckets,
        )

        server.register("pair.claim", self.pair_claim)
        server.register("pair.check", self.pair_check)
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

    @staticmethod
    def _peer_rate_limit_key(conn: Connection) -> str:
        """Derive a per-peer bucket key for auth failure rate limiting.

        Prefers the transport-authenticated peer identity (`conn.remote_peer_id`,
        such as iroh QUIC `remote_id`) so a remote attacker cannot spoof another
        peer's claimed `hello.node_id` to lock them out.
        """
        if conn.remote_peer_id:
            return conn.remote_peer_id
        if conn.peer_node_id:
            host = conn.remote_host or ""
            return f"{conn.transport_kind}:{host}:{conn.peer_node_id}"
        if conn.remote_host:
            return f"{conn.transport_kind}:{conn.remote_host}:conn:{id(conn)}"
        return f"{conn.transport_kind}:conn:{id(conn)}"

    async def auth_local(self, params: dict, conn: Connection) -> dict:
        """Authenticate a local CLI process via the per-boot `0o600` admin token.

        Accepted ONLY over loopback WebSocket — never over iroh or non-loopback.
        Loopback `auth.local` is exempt from the remote auth failure rate limiter
        so remote authentication floods can never lock out local CLI control.
        """
        if conn.transport_kind != "ws" or not conn.is_loopback:
            self._rate_limiter.record_failure(self._peer_rate_limit_key(conn))
            raise ProtocolError(
                AUTH_UNTRUSTED,
                "Local admin authentication is only permitted over loopback",
            )
        if not self._admin_token:
            raise ProtocolError(
                AUTH_UNTRUSTED,
                "Local admin authentication is only permitted over loopback",
            )
        token = params.get("token")
        if not isinstance(token, str) or not hmac.compare_digest(
            token, self._admin_token
        ):
            raise ProtocolError(AUTH_BAD_SIGNATURE, "Invalid local admin token")

        conn.peer_node_id = "local-admin"
        conn.is_local_admin = True
        conn.authenticated = True
        self.server.notify_authenticated(conn)
        return {}

    async def pair_claim(self, params: dict, conn: Connection) -> dict:
        """Handle `pair.claim` — first-contact trust via one-time secret + client PoP."""
        peer_key = self._peer_rate_limit_key(conn)
        self._rate_limiter.check(peer_key)
        if conn.own_nonce is None:
            raise ProtocolError(
                AUTH_REQUIRED, "pair.claim requires a completed hello handshake first"
            )

        secret = params.get("secret")
        node_id = params.get("node_id")
        sig = params.get("sig")

        if not isinstance(secret, str) or not secret:
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(
                AUTH_PAIRING_EXPIRED, "Pairing secret must be a non-empty string"
            )
        if not isinstance(node_id, str) or not node_id:
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(
                AUTH_BAD_SIGNATURE, "node_id must be a valid Ed25519 public key"
            )
        if not isinstance(sig, str) or not sig:
            self._rate_limiter.record_failure(peer_key)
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
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(AUTH_BAD_SIGNATURE, str(e)) from None

        if not verify_signature(public_key, payload, sig):
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(
                AUTH_BAD_SIGNATURE,
                "pair.claim signature does not match node_id, nonce, and secret",
            )

        if not self.pending_pairings.claim(secret, peer_key=peer_key):
            self._rate_limiter.record_failure(peer_key)
            if self.pending_pairings.was_retired(secret):
                raise ProtocolError(
                    AUTH_PAIRING_EXPIRED,
                    "This worker already paired another way, so this code no longer "
                    "works. Get a fresh code from the worker if you need one.",
                )
            raise ProtocolError(
                AUTH_PAIRING_EXPIRED, "Pairing secret is invalid or already used"
            )

        self.trust_store.add_trusted(node_id, conn.peer_agent)
        conn.peer_node_id = node_id
        conn.authenticated = True
        self.server.notify_authenticated(conn)
        return {}

    async def pair_check(self, params: dict, conn: Connection) -> dict:
        """Handle `pair.check` — does this worker hold the caller's pairing secret?

        The caller sends `secret_hash` = SHA-256 hex of
        `"sleap-connect:v2:pair-check:<worker nonce>:<secret>"` and gets
        `{"pending": bool}`. Nothing is consumed and a "no" records no failure:
        SLEAP asks this before offering a worker for approval, and a worker
        that hasn't been given SLEAP's code yet is the normal case.
        """
        peer_key = self._peer_rate_limit_key(conn)
        self._rate_limiter.check(peer_key)
        if not self._pair_check_limiter.is_allowed(peer_key):
            raise ProtocolError(
                AUTH_RATE_LIMITED, "Too many pairing checks; retry later"
            )
        self._pair_check_limiter.record_failure(peer_key)
        if conn.own_nonce is None:
            raise ProtocolError(
                AUTH_REQUIRED, "pair.check requires a completed hello handshake first"
            )
        digest = params.get("secret_hash")
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(
                AUTH_BAD_SIGNATURE,
                "secret_hash must be a 64-character lowercase hex SHA-256 digest",
            )
        return {
            "pending": self.pending_pairings.has_pending_digest(conn.own_nonce, digest)
        }

    async def auth_prove(self, params: dict, conn: Connection) -> dict:
        """Handle `auth.prove` — already-paired client re-proving its Ed25519 identity."""
        peer_key = self._peer_rate_limit_key(conn)
        self._rate_limiter.check(peer_key)
        if conn.peer_node_id is None or conn.own_nonce is None:
            raise ProtocolError(
                AUTH_REQUIRED, "auth.prove requires a completed hello handshake first"
            )

        sig = params.get("sig")
        if not isinstance(sig, str) or not sig:
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(AUTH_BAD_SIGNATURE, "sig must be a non-empty string")

        try:
            public_key = public_key_from_b64(conn.peer_node_id)
            payload = client_auth_payload(conn.own_nonce)
        except ValueError as e:
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(AUTH_BAD_SIGNATURE, str(e)) from None

        if not verify_signature(public_key, payload, sig):
            self._rate_limiter.record_failure(peer_key)
            raise ProtocolError(
                AUTH_BAD_SIGNATURE, "Signature does not match this connection's nonce"
            )

        if not self.trust_store.is_trusted(conn.peer_node_id):
            self._rate_limiter.record_failure(peer_key)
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
