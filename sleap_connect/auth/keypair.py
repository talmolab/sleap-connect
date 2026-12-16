"""Ed25519 keypair utilities and Protocol v2 domain-separated signatures."""

import base64
import binascii
import hashlib
import json
from typing import Optional, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

# Domain-separation prefixes (Wave 1 Shared Protocol v2 Wire Contract).
DOMAIN_WORKER_HELLO = "sleap-connect:v2:worker-hello:"
DOMAIN_CLIENT_AUTH = "sleap-connect:v2:client-auth:"
DOMAIN_PAIR_CLAIM = "sleap-connect:v2:pair-claim:"
# Hashed, never signed: a client proves it holds a pairing secret (`pair.check`).
DOMAIN_PAIR_CHECK = "sleap-connect:v2:pair-check:"
DOMAIN_INVITE_OFFER = "sleap-connect:v2:invite-offer:"
DOMAIN_INVITE_ACCEPT = "sleap-connect:v2:invite-accept:"

MAX_NONCE_LEN = 128


def is_valid_nonce(nonce: object) -> bool:
    """Return True if `nonce` is a non-empty ASCII string of at most 128 chars."""
    return (
        isinstance(nonce, str) and 1 <= len(nonce) <= MAX_NONCE_LEN and nonce.isascii()
    )


def worker_hello_payload(client_nonce: str) -> str:
    """Build the domain-separated payload for worker `hello.proof`."""
    if not is_valid_nonce(client_nonce):
        raise ValueError("client_nonce must be a non-empty ASCII string (<= 128 chars)")
    return f"{DOMAIN_WORKER_HELLO}{client_nonce}"


def client_auth_payload(worker_nonce: str) -> str:
    """Build the domain-separated payload for client `auth.prove`."""
    if not is_valid_nonce(worker_nonce):
        raise ValueError("worker_nonce must be a non-empty ASCII string (<= 128 chars)")
    return f"{DOMAIN_CLIENT_AUTH}{worker_nonce}"


def pair_check_digest(worker_nonce: str, secret: str) -> str:
    """The `pair.check` proof that a client holds `secret`, without revealing it.

    SHA-256 (lowercase hex) of `"sleap-connect:v2:pair-check:<nonce>:<secret>"`,
    bound to this connection's worker nonce so a digest seen on one connection
    is useless on any other.
    """
    if not is_valid_nonce(worker_nonce):
        raise ValueError("worker_nonce must be a non-empty ASCII string (<= 128 chars)")
    if not isinstance(secret, str) or not secret:
        raise ValueError("secret must be a non-empty string")
    payload = f"{DOMAIN_PAIR_CHECK}{worker_nonce}:{secret}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pair_claim_payload(worker_nonce: str, secret: str) -> str:
    """Build the domain-separated proof-of-possession payload for `pair.claim`."""
    if not is_valid_nonce(worker_nonce):
        raise ValueError("worker_nonce must be a non-empty ASCII string (<= 128 chars)")
    if not isinstance(secret, str) or not secret:
        raise ValueError("secret must be a non-empty string")
    return f"{DOMAIN_PAIR_CLAIM}{worker_nonce}:{secret}"


def invite_offer_payload(
    *,
    secret: str,
    app_iroh_id: str,
    worker_node_id: str,
    worker_nonce: str,
    worker_name: str,
    ephemeral: bool,
    iroh_node_id: Optional[str],
    iroh_relay_url: Optional[str],
    iroh_direct_addrs: Sequence[str],
    addrs: Sequence[str],
) -> str:
    """Build the canonical domain-separated payload for `invite.offer` (a SLEAP-made code)."""
    if not is_valid_nonce(worker_nonce):
        raise ValueError("worker_nonce must be a non-empty ASCII string (<= 128 chars)")
    canonical = json.dumps(
        [
            secret,
            app_iroh_id,
            worker_node_id,
            worker_nonce,
            worker_name,
            bool(ephemeral),
            iroh_node_id,
            iroh_relay_url,
            sorted(iroh_direct_addrs),
            sorted(addrs),
        ],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return f"{DOMAIN_INVITE_OFFER}{canonical}"


def invite_accept_payload(
    *,
    secret: str,
    worker_nonce: str,
    worker_node_id: str,
    client_node_id: str,
) -> str:
    """Build the canonical domain-separated payload for `invite.accept` (a SLEAP-made code)."""
    if not is_valid_nonce(worker_nonce):
        raise ValueError("worker_nonce must be a non-empty ASCII string (<= 128 chars)")
    canonical = json.dumps(
        [secret, worker_nonce, worker_node_id, client_node_id],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return f"{DOMAIN_INVITE_ACCEPT}{canonical}"


def generate_keypair() -> tuple[Ed25519PrivateKey, Ed25519PublicKey]:
    """Generate a new Ed25519 keypair."""
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    return private_key, public_key


def sign_nonce(private_key: Ed25519PrivateKey, nonce: str) -> str:
    """Sign a UTF-8 message string with the private key (unpadded base64url)."""
    signature = private_key.sign(nonce.encode("utf-8"))
    return base64.urlsafe_b64encode(signature).rstrip(b"=").decode("ascii")


def verify_signature(
    public_key: Ed25519PublicKey, nonce: str, signature_b64: str
) -> bool:
    """Verify a base64url signature against a public key and UTF-8 message."""
    if not isinstance(nonce, str) or not isinstance(signature_b64, str):
        return False
    try:
        padding = 4 - (len(signature_b64) % 4)
        if padding != 4:
            signature_b64 = signature_b64 + ("=" * padding)
        sig_bytes = base64.urlsafe_b64decode(signature_b64)
        if len(sig_bytes) != 64:
            return False
        public_key.verify(sig_bytes, nonce.encode("utf-8"))
        return True
    except (InvalidSignature, ValueError, TypeError, binascii.Error):
        return False


def private_key_to_b64(private_key: Ed25519PrivateKey) -> str:
    """Serialize a private key to URL-safe base64 (raw bytes, no padding)."""
    raw = private_key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def public_key_to_b64(public_key: Ed25519PublicKey) -> str:
    """Serialize a public key to URL-safe base64 (raw bytes, no padding)."""
    raw = public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def private_key_from_b64(b64: str) -> Ed25519PrivateKey:
    """Restore a private key from URL-safe base64."""
    if not isinstance(b64, str) or not b64:
        raise ValueError("private key must be a non-empty base64url string")
    padding = 4 - (len(b64) % 4)
    if padding != 4:
        b64 = b64 + ("=" * padding)
    raw = base64.urlsafe_b64decode(b64)
    if len(raw) != 32:
        raise ValueError(f"Ed25519 private key must be 32 bytes, got {len(raw)}")
    return Ed25519PrivateKey.from_private_bytes(raw)


def public_key_from_b64(b64: str) -> Ed25519PublicKey:
    """Restore a public key from URL-safe base64."""
    if not isinstance(b64, str) or not b64:
        raise ValueError("public key must be a non-empty base64url string")
    padding = 4 - (len(b64) % 4)
    if padding != 4:
        b64 = b64 + ("=" * padding)
    try:
        raw = base64.urlsafe_b64decode(b64)
    except (ValueError, binascii.Error) as e:
        raise ValueError(f"Invalid base64url public key: {e}") from e
    if len(raw) != 32:
        raise ValueError(f"Ed25519 public key must be 32 bytes, got {len(raw)}")
    return Ed25519PublicKey.from_public_bytes(raw)
