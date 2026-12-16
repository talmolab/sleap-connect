"""Pairing-ticket generation and validation (hardened with file locking,
constant-time comparison, atomic `0o600` writes, and rate limiting).
"""

import hmac
import json
import os
import secrets
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

from sleap_connect.auth.keypair import pair_check_digest
from sleap_connect.protocol_v1.security import (
    DEFAULT_MAX_RATE_LIMIT_BUCKETS,
    PeerFailureRateLimiter,
    atomic_write_secret,
    ensure_dir_0700,
    restrict_file_0600,
)

# 5 minutes, per protocol spec §3.2.
DEFAULT_TICKET_TTL_SECS = 300
# Hard ceiling on caller-supplied `expires_at` (matches sleap-app's 3600s invite TTL).
MAX_TICKET_TTL_SECS = 3600
# Rate limit on failed claims per sliding window.
DEFAULT_MAX_FAILED_CLAIMS = 20
DEFAULT_CLAIM_WINDOW_SECS = 60.0


@contextmanager
def _file_lock(path: Optional[Path]) -> Iterator[None]:
    """Acquire an advisory inter-process exclusive lock adjacent to `path`."""
    if path is None:
        yield
        return
    ensure_dir_0700(path.parent)
    lock_path = path.with_name(path.name + ".lock")
    flags = os.O_CREAT | os.O_RDWR
    fd = os.open(str(lock_path), flags, 0o600)
    restrict_file_0600(lock_path)
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        os.close(fd)


@dataclass
class PairingTicket:
    """A one-time pairing ticket, as printed/QR-coded for a new client."""

    node_id: str
    addrs: List[str]
    secret: str
    expires_at: float
    iroh: Optional[dict] = None

    def to_dict(self) -> dict:
        """Serialize to the ticket's wire/QR-code shape."""
        data = {
            "node_id": self.node_id,
            "addrs": self.addrs,
            "secret": self.secret,
            "expires_at": self.expires_at,
        }
        if self.iroh is not None:
            data["iroh"] = self.iroh
        return data


class PendingPairings:
    """Tracks outstanding, not-yet-claimed pairing secrets."""

    def __init__(
        self,
        ttl_secs: float = DEFAULT_TICKET_TTL_SECS,
        path: Optional[Union[str, Path]] = None,
        *,
        max_failed_claims: int = DEFAULT_MAX_FAILED_CLAIMS,
        claim_window_secs: float = DEFAULT_CLAIM_WINDOW_SECS,
        max_rate_limit_buckets: int = DEFAULT_MAX_RATE_LIMIT_BUCKETS,
    ):
        self._ttl_secs = ttl_secs
        self._path = Path(path) if path is not None else None
        # Codes withdrawn because the worker paired another way: a claim with
        # one gets "already paired" instead of "invalid", until it expires.
        self._retired: Dict[str, float] = {}
        self._secrets: Dict[str, float] = self._load() if self._path else {}
        self._max_failed_claims = max_failed_claims
        self._claim_window_secs = claim_window_secs
        self._rate_limiter = PeerFailureRateLimiter(
            max_failures=max_failed_claims,
            window_secs=claim_window_secs,
            max_buckets=max_rate_limit_buckets,
        )

    def create(
        self, node_id: str, addrs: List[str], iroh: Optional[dict] = None
    ) -> PairingTicket:
        """Generate a new one-time pairing ticket."""
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()

            secret = secrets.token_urlsafe(16)
            expires_at = time.time() + self._ttl_secs
            self._secrets[secret] = expires_at
            self._prune_expired()

            if self._path is not None:
                self._save()

        return PairingTicket(
            node_id=node_id,
            addrs=addrs,
            secret=secret,
            expires_at=expires_at,
            iroh=iroh,
        )

    def register(
        self,
        secret: str,
        expires_at: float,
        *,
        max_ttl_secs: float = MAX_TICKET_TTL_SECS,
    ) -> float:
        """Register an externally generated one-time secret (e.g. from a SLEAP-made code).

        Caps `expires_at` to `now + max_ttl_secs` so an untrusted invite cannot
        plant a multi-year persistent backdoor secret. Returns the effective
        `expires_at` timestamp.
        """
        now = time.time()
        capped_exp = min(float(expires_at), now + float(max_ttl_secs))
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            self._secrets[secret] = capped_exp
            self._prune_expired()
            if self._path is not None:
                self._save()
        return capped_exp

    def remove(self, secret: str) -> bool:
        """Explicitly remove a pending secret (e.g. when an iroh invite fails)."""
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            match_key = self._find_constant_time(secret)
            if match_key is None:
                return False
            self._secrets.pop(match_key, None)
            if self._path is not None:
                self._save()
            return True

    def retire(self, secret: str) -> bool:
        """Withdraw a pending secret because the worker already paired another way.

        A later claim with it still fails, but `was_retired` can say why.
        Returns whether `secret` was pending.
        """
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            match_key = self._find_constant_time(secret)
            if match_key is None:
                return False
            self._retired[match_key] = self._secrets.pop(match_key)
            self._prune_expired()
            if self._path is not None:
                self._save()
            return True

    def was_retired(self, secret: str) -> bool:
        """Whether `secret` was withdrawn by `retire` (and hasn't expired)."""
        if not isinstance(secret, str) or not secret:
            return False
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            self._prune_expired()
            found = False
            for key in self._retired:
                if hmac.compare_digest(key, secret):
                    found = True
            return found

    def is_pending(self, secret: str) -> bool:
        """Whether `secret` is currently registered and unexpired."""
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            self._prune_expired()
            return self._find_constant_time(secret) is not None

    def has_pending_digest(self, worker_nonce: str, digest: str) -> bool:
        """Whether a pending secret matches a `pair.check` digest (consumes nothing).

        `digest` is `pair_check_digest(worker_nonce, secret)`. Retired and
        expired secrets never match.
        """
        if not isinstance(digest, str) or not digest:
            return False
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            self._prune_expired()
            found = False
            for key in self._secrets:
                if hmac.compare_digest(pair_check_digest(worker_nonce, key), digest):
                    found = True
            return found

    def _check_rate_limit(self, peer_key: str) -> bool:
        return self._rate_limiter.is_allowed(peer_key)

    def _record_failed_claim(self, peer_key: str) -> None:
        self._rate_limiter.record_failure(peer_key)

    def _find_constant_time(self, candidate: str) -> Optional[str]:
        """Look up `candidate` across `self._secrets` using `hmac.compare_digest`."""
        if not isinstance(candidate, str) or not candidate:
            return None
        matched: Optional[str] = None
        for key in self._secrets:
            if hmac.compare_digest(key, candidate):
                matched = key
        return matched

    def claim(self, secret: str, *, peer_key: Optional[str] = None) -> bool:
        """Consume a pairing secret if valid and unexpired (file-locked, constant-time).

        Only rewrites the backing file when an entry is actually mutated (never
        rewrites on unknown secret guesses). Failed claim attempts are tracked
        per `peer_key` (falling back to a default bucket when omitted) so one
        misbehaving remote peer cannot lock out other peers.
        """
        bucket = peer_key if peer_key is not None else "__default__"
        if not self._check_rate_limit(bucket):
            return False

        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()

            match_key = self._find_constant_time(secret)
            if match_key is None:
                self._record_failed_claim(bucket)
                return False

            expires_at = self._secrets.pop(match_key, None)
            if self._path is not None:
                self._save()

        if expires_at is None or time.time() > expires_at:
            self._record_failed_claim(bucket)
            return False
        return True

    def pending_count(self) -> int:
        """How many pairing secrets are outstanding (unexpired, unclaimed)."""
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            self._prune_expired()
            return len(self._secrets)

    def clear(self) -> int:
        """Invalidate every outstanding pairing secret. Returns how many were valid."""
        with _file_lock(self._path):
            if self._path is not None:
                self._secrets = self._load()
            self._prune_expired()
            n = len(self._secrets)
            if n > 0 or self._secrets or self._retired:
                self._secrets = {}
                self._retired = {}
                if self._path is not None:
                    self._save()
            return n

    def _prune_expired(self) -> None:
        now = time.time()
        self._secrets = {s: e for s, e in self._secrets.items() if e >= now}
        self._retired = {s: e for s, e in self._retired.items() if e >= now}

    def _load(self) -> Dict[str, float]:
        if self._path is None or not self._path.exists():
            self._retired = {}
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._retired = {}
            return {}
        now = time.time()

        def valid(section: str) -> Dict[str, float]:
            entries = data.get(section, {})
            if not isinstance(entries, dict):
                return {}
            return {
                s: float(e)
                for s, e in entries.items()
                if isinstance(s, str) and isinstance(e, (int, float)) and e >= now
            }

        self._retired = valid("retired")
        return valid("pending")

    def _save(self) -> None:
        if self._path is None:
            return
        atomic_write_secret(
            self._path,
            json.dumps({"pending": self._secrets, "retired": self._retired}),
            mode=0o600,
        )
