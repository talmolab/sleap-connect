"""Persistent worker identity (Ed25519 keypair) for protocol v2 pairing/auth."""

import json
from pathlib import Path
from typing import Union

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
)

from sleap_connect.auth.keypair import (
    Ed25519PrivateKey,
    generate_keypair,
    private_key_from_b64,
    private_key_to_b64,
    public_key_to_b64,
    sign_nonce,
)
from sleap_connect.protocol_v1.security import atomic_write_secret

DEFAULT_IDENTITY_PATH = Path.home() / ".sleap-connect" / "protocol_v1_identity.json"


class WorkerIdentity:
    """A worker's persistent Ed25519 identity."""

    def __init__(self, path: Union[str, Path] = DEFAULT_IDENTITY_PATH):
        self._path = Path(path)
        self._private_key = self._load_or_generate()

    @property
    def node_id(self) -> str:
        """This worker's public identity — base64-encoded Ed25519 public key."""
        return public_key_to_b64(self._private_key.public_key())

    def sign(self, nonce: str) -> str:
        """Sign a UTF-8 message string with this identity."""
        return sign_nonce(self._private_key, nonce)

    @property
    def iroh_secret_key_bytes(self) -> bytes:
        """This identity's raw 32-byte Ed25519 seed for `iroh.EndpointOptions`."""
        return self._private_key.private_bytes(
            Encoding.Raw, PrivateFormat.Raw, NoEncryption()
        )

    def _load_or_generate(self) -> Ed25519PrivateKey:
        if self._path.exists():
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return private_key_from_b64(data["private_key"])

        private_key, _ = generate_keypair()
        atomic_write_secret(
            self._path,
            json.dumps({"private_key": private_key_to_b64(private_key)}),
            mode=0o600,
        )
        return private_key
