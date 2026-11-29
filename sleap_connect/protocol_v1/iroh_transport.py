"""iroh QUIC transport binding for the sleap-connect protocol v2.

Wire framing: each envelope JSON frame is length-prefixed with a 4-byte
big-endian unsigned integer followed by that many UTF-8 bytes.
ALPN remains `b"sleap-connect/protocol-v1"` so mismatched v1/v2 peers still
negotiate `hello` and surface a clear upgrade message.
"""

import struct
from typing import TYPE_CHECKING, Optional

from sleap_connect.protocol_v1.server import (
    DEFAULT_WS_MAX_SIZE,
    PRE_AUTH_MAX_FRAME_BYTES,
    TransportClosed,
)

if TYPE_CHECKING:
    import iroh

_LENGTH_PREFIX = struct.Struct(">I")  # 4-byte big-endian length prefix


class FrameTooLarge(Exception):
    """A peer's length prefix claimed more than `max_size` bytes."""


ALPN = b"sleap-connect/protocol-v1"


async def write_frame(send: "iroh.SendStream", data: str) -> None:
    """Write one length-prefixed UTF-8 frame."""
    payload = data.encode("utf-8")
    await send.write_all(_LENGTH_PREFIX.pack(len(payload)) + payload)


async def read_frame(
    recv: "iroh.RecvStream", max_size: int = DEFAULT_WS_MAX_SIZE
) -> Optional[str]:
    """Read one length-prefixed UTF-8 frame, enforcing `max_size` before allocating."""
    import iroh

    try:
        header = await recv.read_exact(_LENGTH_PREFIX.size)
        (length,) = _LENGTH_PREFIX.unpack(header)
        if length > max_size:
            raise FrameTooLarge(f"frame length {length} exceeds max_size {max_size}")
        payload = await recv.read_exact(length)
    except iroh.IrohError as e:
        if e.kind() in (iroh.IrohErrorKind.STREAM, iroh.IrohErrorKind.CONNECTION):
            return None
        raise
    return payload.decode("utf-8")


class IrohStreamTransport:
    """Adapts one iroh `BiStream` to the `server.Transport` shape."""

    def __init__(
        self,
        connection: "iroh.Connection",
        bi: "iroh.BiStream",
        max_size: int = PRE_AUTH_MAX_FRAME_BYTES,
    ):
        self._connection = connection
        self._send = bi.send()
        self._recv = bi.recv()
        self._max_size = max_size

    def set_max_size(self, max_size: int) -> None:
        """Raise the frame cap once authentication completes."""
        self._max_size = max_size

    async def send(self, data: str) -> None:
        await write_frame(self._send, data)

    async def recv(self) -> str:
        try:
            text = await read_frame(self._recv, max_size=self._max_size)
        except FrameTooLarge:
            raise TransportClosed()
        if text is None:
            raise TransportClosed()
        return text

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self._connection.close(code, reason.encode("utf-8"))
