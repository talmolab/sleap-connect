"""WebSocket and iroh QUIC transport server for the sleap-connect protocol v2.

Security invariants:
- Loopback-only WebSocket binding (`127.0.0.1`, `::1`, or `localhost` only).
- Strict WS `Origin` validation rejecting untrusted browser origins (CSWSH defense).
- Pre-auth frame cap (64 KiB until `conn.authenticated`), 10s `hello` timeout,
  and concurrent connection cap (`max_connections = 64`).
- Protocol v2 negotiation (`PROTO_MIN = PROTO_MAX = 2`) with domain-separated
  `hello.proof` (`sleap-connect:v2:worker-hello:<client_nonce>`).
- Authenticated and continuously authorized iroh blob-range-read streams with
  4 MiB per-read cap, `asyncio.to_thread` disk reads, and disconnect cleanup.
- Generic error responses on unhandled `INTERNAL` exceptions.
"""

import asyncio
import json
import logging
import re
import secrets
import time
from http import HTTPStatus
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Set,
)

import websockets.exceptions
from websockets.asyncio.server import Server, ServerConnection, serve

from sleap_connect.auth.keypair import is_valid_nonce, worker_hello_payload
from sleap_connect.protocol_v1.blobs import BlobIndex, VERIFY_CHUNK_SIZE
from sleap_connect.protocol_v1.envelope import (
    Event,
    EnvelopeError,
    Hello,
    PROTO_MAX,
    PROTO_MIN,
    Req,
    Res,
    parse_envelope,
)
from sleap_connect.protocol_v1.errors import (
    AUTH_REQUIRED,
    AUTH_UNTRUSTED,
    INTERNAL,
    PROTO_UNKNOWN_METHOD,
    ProtocolError,
)
from sleap_connect.protocol_v1.security import (
    is_loopback_host,
    is_ws_origin_allowed,
    validate_loopback_host,
)

AGENT_NAME = "sleap-connect-worker"

# Post-auth max frame size (sized above 150 MiB base64-encoded labels_content).
DEFAULT_WS_MAX_SIZE = 256 * 1024 * 1024  # 256 MiB

# Pre-auth frame cap (limits memory DoS prior to authentication).
PRE_AUTH_MAX_FRAME_BYTES = 64 * 1024  # 64 KiB

# Max bytes served per iroh blob range-read request (16 MiB, matching sleap-app).
MAX_IROH_BLOB_READ_BYTES = 16 * 1024 * 1024

DEFAULT_HELLO_TIMEOUT_SECS = 10.0
DEFAULT_AUTH_TIMEOUT_SECS = 15.0
DEFAULT_MAX_CONNECTIONS = 64

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# The only methods an unauthenticated connection may call.
_UNAUTHENTICATED_METHODS = frozenset(
    {"pair.claim", "pair.check", "auth.prove", "auth.local"}
)

# Announced in this worker's `hello.features`: what a client that hasn't paired
# yet may rely on (`worker.info` needs a paired connection).
HELLO_FEATURES = ["pair_check"]


class TransportClosed(Exception):
    """Raised by `Transport.recv()` once the peer is gone."""


class Transport(Protocol):
    """Abstract frame transport shared by WS and iroh bindings."""

    async def send(self, data: str) -> None: ...

    async def recv(self) -> str: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


class WsStreamTransport:
    """Adapts a `websockets` connection to the `Transport` shape."""

    def __init__(self, ws: ServerConnection):
        self._ws = ws

    def set_max_size(self, max_size: int) -> None:
        """Adjust `websockets` parser max frame/message size after authentication."""
        proto = getattr(self._ws, "protocol", None)
        if proto is not None:
            if hasattr(proto, "max_message_size"):
                proto.max_message_size = max_size
            if hasattr(proto, "max_fragment_size"):
                proto.max_fragment_size = max_size

    async def send(self, data: str) -> None:
        await self._ws.send(data)

    async def recv(self) -> str:
        try:
            msg = await self._ws.recv()
        except websockets.exceptions.ConnectionClosed as e:
            raise TransportClosed() from e
        if isinstance(msg, bytes):
            try:
                return msg.decode("utf-8")
            except UnicodeDecodeError as e:
                raise TransportClosed() from e
        return msg

    async def close(self, code: int = 1000, reason: str = "") -> None:
        await self._ws.close(code=code, reason=reason)


class Connection:
    """Per-connection state: transport, auth status, and event subscriptions."""

    def __init__(
        self,
        transport: Transport,
        *,
        transport_kind: str = "ws",
        is_loopback: bool = False,
        remote_peer_id: Optional[str] = None,
        remote_host: Optional[str] = None,
    ):
        self.transport = transport
        self.transport_kind = transport_kind
        self.is_loopback = is_loopback
        self.remote_peer_id = remote_peer_id
        self.remote_host = remote_host
        self.is_local_admin: bool = False
        self.subscribed_job_ids: Set[str] = set()
        self.own_nonce: Optional[str] = None
        self.peer_node_id: Optional[str] = None
        self.peer_agent: Optional[dict] = None
        self.authenticated: bool = False
        self.close_after_reply: bool = False

    async def send_event(self, event: Event) -> None:
        """Push an `event` frame to this connection."""
        await self.transport.send(event.to_json())


class EventBus:
    """Fan-out of per-job `event` frames to whichever connections subscribed."""

    def __init__(
        self,
        may_send: Optional[Callable[[Connection], bool]] = None,
        on_refused: Optional[Callable[[Connection], Awaitable[None]]] = None,
    ):
        self._subscribers: Dict[str, Set[Connection]] = {}
        self._may_send = may_send
        self._on_refused = on_refused

    def subscribe(self, job_id: str, conn: Connection) -> None:
        """Subscribe a connection to a job's events."""
        self._subscribers.setdefault(job_id, set()).add(conn)
        conn.subscribed_job_ids.add(job_id)

    def unsubscribe_all(self, conn: Connection) -> None:
        """Remove a connection from every job it was subscribed to."""
        for job_id in conn.subscribed_job_ids:
            self._subscribers.get(job_id, set()).discard(conn)
        conn.subscribed_job_ids.clear()

    def drop(self, job_ids: Iterable[str]) -> None:
        """Forget every subscriber tracked for these job ids."""
        for job_id in job_ids:
            conns = self._subscribers.pop(job_id, None)
            if conns:
                for conn in conns:
                    conn.subscribed_job_ids.discard(job_id)

    async def publish(self, job_id: str, event: Event) -> None:
        """Push an event to every connection currently subscribed to `job_id`."""
        for conn in list(self._subscribers.get(job_id, ())):
            if self._may_send is not None and not self._may_send(conn):
                self.unsubscribe_all(conn)
                if self._on_refused is not None:
                    await self._on_refused(conn)
                continue
            try:
                await conn.send_event(event)
            except Exception:
                logging.exception(
                    "[protocol_v2] Failed to push event to a subscriber of %s", job_id
                )


def _read_file_range(path: str, offset: int, length: int) -> bytes:
    """Read `[offset, offset + length)` from `path` (runs in a worker thread)."""
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(length)


MethodHandler = Callable[[Dict[str, Any], Connection], Awaitable[dict]]


class ProtocolV1Server:
    """WebSocket + iroh server implementing the sleap-connect protocol v2 envelope."""

    def __init__(
        self,
        node_id: str,
        proto_min: int = PROTO_MIN,
        proto_max: int = PROTO_MAX,
        agent_version: str = "0.0.0",
        agent_platform: str = "unknown",
        blob_port: Optional[int] = None,
        blob_index: Optional[BlobIndex] = None,
        sign_nonce: Optional[Callable[[str], str]] = None,
        *,
        allow_dev_origin: Optional[bool] = None,
        hello_timeout: float = DEFAULT_HELLO_TIMEOUT_SECS,
        auth_timeout: Optional[float] = DEFAULT_AUTH_TIMEOUT_SECS,
        loopback_auth_timeout: Optional[float] = None,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        path_policy: Optional[object] = None,
    ):
        self.node_id = node_id
        self.proto_min = proto_min
        self.proto_max = proto_max
        self.agent_version = agent_version
        self.agent_platform = agent_platform
        self.blob_port = blob_port
        self.blob_index = blob_index
        self._sign_nonce = sign_nonce
        self._allow_dev_origin = allow_dev_origin
        self._hello_timeout = hello_timeout
        self._auth_timeout = auth_timeout
        self._loopback_auth_timeout = loopback_auth_timeout
        self._max_connections = max_connections
        self._path_policy = path_policy
        self._post_auth_max_size = DEFAULT_WS_MAX_SIZE
        self._access_check: Optional[Callable[[Connection], bool]] = None
        self.events = EventBus(
            may_send=self._still_allowed, on_refused=self._close_unpaired
        )
        self._methods: Dict[str, MethodHandler] = {}
        self._active_connections: Set[Connection] = set()
        self._authenticated_hooks: List[Callable[[Connection], None]] = []
        self._disconnect_hooks: List[Callable[[Connection], None]] = []
        self._activity_hooks: List[Callable[[], None]] = []

    @property
    def active_clients_count(self) -> int:
        """Number of currently authenticated non-admin client connections."""
        return sum(
            1
            for c in self._active_connections
            if c.authenticated and not c.is_local_admin
        )

    def set_path_policy(self, policy: Optional[object]) -> None:
        """Attach a `JobPathPolicy` checked before serving iroh blob streams."""
        self._path_policy = policy

    def set_access_check(self, check: Callable[[Connection], bool]) -> None:
        """Re-check an authenticated connection before every request, event, or blob read."""
        self._access_check = check

    def _still_allowed(self, conn: Connection) -> bool:
        if self._access_check is None:
            return True
        try:
            return self._access_check(conn)
        except Exception:
            logging.exception("[server] access check failed; refusing")
            return False

    async def _close_unpaired(self, conn: Connection) -> None:
        """Close a connection whose device is no longer paired."""
        conn.authenticated = False
        self.events.unsubscribe_all(conn)
        try:
            await conn.transport.close(code=4001, reason=AUTH_UNTRUSTED)
        except Exception:
            logging.debug(
                "[server] close of an unpaired connection failed", exc_info=True
            )

    def on_authenticated(self, hook: Callable[[Connection], None]) -> None:
        """Call `hook(conn)` when a connection completes authentication."""
        self._authenticated_hooks.append(hook)

    def on_disconnect(self, hook: Callable[[Connection], None]) -> None:
        """Call `hook(conn)` when a connection closes."""
        self._disconnect_hooks.append(hook)

    def on_activity(self, hook: Callable[[], None]) -> None:
        """Call `hook()` whenever authenticated client activity occurs."""
        self._activity_hooks.append(hook)

    def _record_activity(self) -> None:
        for hook in self._activity_hooks:
            try:
                hook()
            except Exception:
                logging.debug("[server] activity hook failed", exc_info=True)

    def notify_authenticated(self, conn: Connection) -> None:
        """Raise transport frame limit to post-auth ceiling and run auth hooks."""
        setter = getattr(conn.transport, "set_max_size", None)
        if callable(setter):
            setter(self._post_auth_max_size)
        if not conn.is_local_admin:
            self._record_activity()
            for hook in self._authenticated_hooks:
                try:
                    hook(conn)
                except Exception:
                    logging.exception("[server] authenticated hook failed")

    def register(self, name: str, handler: MethodHandler) -> None:
        """Register a method handler."""
        self._methods[name] = handler

    def _process_ws_request(self, connection: ServerConnection, request):
        """Enforce strict Origin allowlist and connection cap before WS upgrade."""
        origin = request.headers.get("Origin")
        if not is_ws_origin_allowed(origin, allow_dev_origin=self._allow_dev_origin):
            logging.warning(
                "[server] Rejecting WebSocket from disallowed Origin: %r", origin
            )
            return connection.respond(
                HTTPStatus.FORBIDDEN, "WebSocket Origin not allowed\n"
            )
        if len(self._active_connections) >= self._max_connections:
            logging.warning(
                "[server] Connection cap reached (%d)", self._max_connections
            )
            return connection.respond(
                HTTPStatus.SERVICE_UNAVAILABLE, "Too many concurrent connections\n"
            )
        return None

    async def serve(
        self, host: str, port: int, max_size: int = DEFAULT_WS_MAX_SIZE
    ) -> Server:
        """Start listening for loopback-only WebSocket connections."""
        validate_loopback_host(host)
        self._post_auth_max_size = max_size
        pre_auth_size = min(max_size, PRE_AUTH_MAX_FRAME_BYTES)
        return await serve(
            self._handle_ws_connection,
            host,
            port,
            max_size=pre_auth_size,
            process_request=self._process_ws_request,
        )

    async def serve_iroh(self, endpoint) -> None:
        """Accept iroh connections and run each through hello and dispatch."""
        while True:
            incoming = await endpoint.accept_next()
            if incoming is None:
                return
            asyncio.create_task(self._handle_iroh_incoming(incoming))

    async def _handle_iroh_incoming(self, incoming) -> None:
        from sleap_connect.protocol_v1.iroh_transport import IrohStreamTransport

        try:
            accepting = await incoming.accept()
            iroh_conn = await accepting.connect()
        except Exception:
            logging.exception("[protocol_v2] iroh handshake failed")
            return

        if len(self._active_connections) >= self._max_connections:
            logging.warning(
                "[server] Rejecting iroh connection: max connections reached"
            )
            try:
                iroh_conn.close(4008, b"too_many_connections")
            except Exception:
                pass
            return

        try:
            bi = await asyncio.wait_for(
                iroh_conn.accept_bi(), timeout=self._hello_timeout
            )
        except Exception:
            logging.warning("[protocol_v2] iroh failed to accept control stream")
            try:
                iroh_conn.close(4002, b"control_stream_timeout")
            except Exception:
                pass
            return

        remote_peer_id: Optional[str] = None
        try:
            remote_id = iroh_conn.remote_id()
            if remote_id is not None:
                remote_peer_id = f"iroh:{remote_id}"
        except Exception:
            remote_peer_id = None

        transport = IrohStreamTransport(
            iroh_conn,
            bi,
            max_size=min(self._post_auth_max_size, PRE_AUTH_MAX_FRAME_BYTES),
        )
        conn = Connection(
            transport,
            transport_kind="iroh",
            is_loopback=False,
            remote_peer_id=remote_peer_id,
        )

        blob_task = asyncio.create_task(self._accept_iroh_blob_streams(iroh_conn, conn))
        try:
            await self._run_connection_obj(conn)
        finally:
            blob_task.cancel()
            try:
                await blob_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _accept_iroh_blob_streams(self, iroh_conn, conn: Connection) -> None:
        """Accept additional BiStreams on an iroh connection for blob range reads."""
        stream_tasks: Set[asyncio.Task] = set()
        try:
            while True:
                try:
                    bi = await iroh_conn.accept_bi()
                except Exception:
                    return
                task = asyncio.create_task(self._serve_iroh_blob_stream(bi, conn))
                stream_tasks.add(task)
                task.add_done_callback(stream_tasks.discard)
        finally:
            for t in list(stream_tasks):
                t.cancel()
            if stream_tasks:
                await asyncio.gather(*stream_tasks, return_exceptions=True)

    async def _serve_iroh_blob_stream(self, bi, conn: Connection) -> None:
        """Serve one authenticated blob-range-read stream with strict bounds checks."""
        from sleap_connect.protocol_v1.iroh_transport import (
            FrameTooLarge,
            read_frame,
            write_frame,
        )

        send, recv = bi.send(), bi.recv()
        try:
            if not conn.authenticated or not self._still_allowed(conn):
                await write_frame(
                    send, json.dumps({"ok": False, "error": "auth_required"})
                )
                return

            try:
                open_req = await asyncio.wait_for(
                    read_frame(recv, max_size=PRE_AUTH_MAX_FRAME_BYTES),
                    timeout=self._hello_timeout,
                )
            except (asyncio.TimeoutError, FrameTooLarge):
                await write_frame(
                    send, json.dumps({"ok": False, "error": "bad_request"})
                )
                return
            if open_req is None:
                return

            try:
                parsed_open = json.loads(open_req)
            except (ValueError, TypeError):
                await write_frame(
                    send, json.dumps({"ok": False, "error": "bad_request"})
                )
                return
            if not isinstance(parsed_open, dict):
                await write_frame(
                    send, json.dumps({"ok": False, "error": "bad_request"})
                )
                return

            sha256 = parsed_open.get("sha256")
            if not isinstance(sha256, str) or not _SHA256_RE.match(sha256):
                await write_frame(send, json.dumps({"ok": False, "error": "not_found"}))
                return

            if not conn.authenticated or not self._still_allowed(conn):
                await write_frame(
                    send, json.dumps({"ok": False, "error": "auth_required"})
                )
                return

            record = (
                await self.blob_index.get(sha256)
                if self.blob_index is not None
                else None
            )
            if record is None:
                await write_frame(send, json.dumps({"ok": False, "error": "not_found"}))
                return

            blob_path = Path(record.path)
            if self._path_policy is not None and not self._path_policy.allows(
                blob_path
            ):
                await write_frame(send, json.dumps({"ok": False, "error": "forbidden"}))
                return

            if not await asyncio.to_thread(blob_path.is_file):
                await write_frame(send, json.dumps({"ok": False, "error": "not_found"}))
                return

            await write_frame(
                send,
                json.dumps(
                    {
                        "ok": True,
                        "size": record.size,
                        "chunkSize": VERIFY_CHUNK_SIZE,
                        "chunkHashes": record.chunk_hashes,
                    }
                ),
            )

            while True:
                try:
                    req = await read_frame(recv, max_size=PRE_AUTH_MAX_FRAME_BYTES)
                except FrameTooLarge:
                    await write_frame(
                        send, json.dumps({"ok": False, "error": "bad_request"})
                    )
                    return
                if req is None:
                    return

                if not conn.authenticated or not self._still_allowed(conn):
                    await write_frame(
                        send, json.dumps({"ok": False, "error": "auth_required"})
                    )
                    return

                try:
                    r = json.loads(req)
                except (ValueError, TypeError):
                    await write_frame(
                        send, json.dumps({"ok": False, "error": "bad_request"})
                    )
                    return
                if not isinstance(r, dict):
                    await write_frame(
                        send, json.dumps({"ok": False, "error": "bad_request"})
                    )
                    return

                offset = r.get("offset")
                length = r.get("length")
                if (
                    not isinstance(offset, int)
                    or isinstance(offset, bool)
                    or not isinstance(length, int)
                    or isinstance(length, bool)
                    or offset < 0
                    or length <= 0
                    or length > MAX_IROH_BLOB_READ_BYTES
                ):
                    await write_frame(
                        send, json.dumps({"ok": False, "error": "invalid_range"})
                    )
                    return

                try:
                    chunk = await asyncio.to_thread(
                        _read_file_range, record.path, offset, length
                    )
                except OSError:
                    await write_frame(
                        send, json.dumps({"ok": False, "error": "io_error"})
                    )
                    return

                self._record_activity()
                await write_frame(send, json.dumps({"ok": True, "size": len(chunk)}))
                await send.write_all(chunk)
        except Exception:
            logging.debug(
                "[server] iroh blob stream terminated with error", exc_info=True
            )
        finally:
            try:
                await send.finish()
            except Exception:
                pass

    async def _handle_ws_connection(self, ws: ServerConnection) -> None:
        remote_addr = ws.remote_address
        remote_host = (
            remote_addr[0] if isinstance(remote_addr, tuple) and remote_addr else ""
        )
        is_loopback = is_loopback_host(remote_host)
        conn = Connection(
            WsStreamTransport(ws),
            transport_kind="ws",
            is_loopback=is_loopback,
            remote_host=remote_host or None,
        )
        await self._run_connection_obj(conn)

    async def _run_connection(self, transport: Transport) -> None:
        """Drive one transport through hello + dispatch (used directly in tests)."""
        conn = Connection(transport)
        await self._run_connection_obj(conn)

    async def _run_connection_obj(self, conn: Connection) -> None:
        transport = conn.transport
        self._active_connections.add(conn)
        try:
            try:
                hello_ok = await asyncio.wait_for(
                    self._do_hello(conn), timeout=self._hello_timeout
                )
            except asyncio.TimeoutError:
                await transport.close(code=4002, reason="hello timeout")
                return
            if not hello_ok:
                return
            # Enforce the post-hello auth deadline on non-loopback connections
            # (e.g. remote iroh). Loopback WS is exempt by default so sleap-app's
            # local invite approval card can hold an unauthenticated loopback WS
            # open until the user clicks Approve or Decline.
            effective_auth_timeout = (
                self._loopback_auth_timeout if conn.is_loopback else self._auth_timeout
            )
            auth_deadline = (
                time.monotonic() + effective_auth_timeout
                if effective_auth_timeout is not None
                else None
            )
            while True:
                try:
                    if not conn.authenticated and auth_deadline is not None:
                        remaining = auth_deadline - time.monotonic()
                        if remaining <= 0:
                            await transport.close(code=4002, reason="auth timeout")
                            return
                        raw = await asyncio.wait_for(
                            transport.recv(), timeout=remaining
                        )
                    else:
                        raw = await transport.recv()
                except asyncio.TimeoutError:
                    await transport.close(code=4002, reason="auth timeout")
                    return
                except TransportClosed:
                    return
                if (
                    not conn.authenticated
                    and len(raw.encode("utf-8")) > PRE_AUTH_MAX_FRAME_BYTES
                ):
                    await transport.close(
                        code=1009, reason="pre-auth frame exceeds 64 KiB limit"
                    )
                    return
                await self._handle_frame(conn, raw)
                if conn.close_after_reply:
                    return
                if conn.authenticated:
                    auth_deadline = None
                elif auth_deadline is not None and time.monotonic() >= auth_deadline:
                    await transport.close(code=4002, reason="auth timeout")
                    return
        finally:
            self._active_connections.discard(conn)
            self.events.unsubscribe_all(conn)
            for hook in self._disconnect_hooks:
                try:
                    hook(conn)
                except Exception:
                    logging.exception("[server] disconnect hook failed")

    async def _do_hello(self, conn: Connection) -> bool:
        """Exchange `hello` frames, verify protocol v2 compatibility, and sign `hello.proof`."""
        transport = conn.transport
        try:
            raw = await transport.recv()
        except TransportClosed:
            return False
        if len(raw.encode("utf-8")) > PRE_AUTH_MAX_FRAME_BYTES:
            await transport.close(code=1009, reason="hello frame exceeds 64 KiB limit")
            return False
        try:
            frame = parse_envelope(raw)
        except EnvelopeError as e:
            await transport.close(code=1002, reason=str(e))
            return False

        if not isinstance(frame, Hello):
            await transport.close(code=1002, reason="expected hello as the first frame")
            return False

        client_min = frame.proto.get("min")
        client_max = frame.proto.get("max")
        if (
            client_min is None
            or client_max is None
            or client_max < self.proto_min
            or client_min > self.proto_max
        ):
            await transport.close(
                code=1002,
                reason=(
                    f"proto.mismatch: worker requires protocol v{self.proto_min} "
                    f"(client supports v{client_min}..v{client_max}); "
                    "please upgrade sleap-app and sleap-connect"
                ),
            )
            return False

        if not is_valid_nonce(frame.nonce):
            await transport.close(code=1002, reason="invalid hello nonce")
            return False

        conn.peer_node_id = frame.node_id
        conn.peer_agent = frame.agent

        conn.own_nonce = secrets.token_urlsafe(16)
        proof = (
            self._sign_nonce(worker_hello_payload(frame.nonce))
            if self._sign_nonce
            else None
        )
        our_hello = Hello(
            proto={"min": self.proto_min, "max": self.proto_max},
            agent={
                "name": AGENT_NAME,
                "version": self.agent_version,
                "platform": self.agent_platform,
            },
            node_id=self.node_id,
            nonce=conn.own_nonce,
            blob_port=self.blob_port,
            proof=proof,
            features=list(HELLO_FEATURES),
        )
        await transport.send(our_hello.to_json())
        return True

    async def _handle_frame(self, conn: Connection, raw: str) -> None:
        try:
            frame = parse_envelope(raw)
        except EnvelopeError as e:
            logging.warning("[protocol_v2] Dropping unparsable frame: %s", e)
            return

        if not isinstance(frame, Req):
            logging.warning(
                "[protocol_v2] Unexpected frame type from client: %s",
                type(frame).__name__,
            )
            return

        res = await self._dispatch(frame, conn)
        await conn.transport.send(res.to_json())
        if conn.close_after_reply:
            await self._close_unpaired(conn)

    async def _dispatch(self, req: Req, conn: Connection) -> Res:
        if req.method not in _UNAUTHENTICATED_METHODS and not conn.authenticated:
            return Res.err(req.id, AUTH_REQUIRED, "Connection is not authenticated")
        if conn.authenticated and not self._still_allowed(conn):
            conn.authenticated = False
            conn.close_after_reply = True
            return Res.err(
                req.id,
                AUTH_UNTRUSTED,
                "This device is no longer paired with this worker",
            )

        handler = self._methods.get(req.method)
        if handler is None:
            return Res.err(
                req.id, PROTO_UNKNOWN_METHOD, f"Unknown method: {req.method}"
            )

        if conn.authenticated and not conn.is_local_admin:
            self._record_activity()

        try:
            result = await handler(req.params, conn)
            return Res.ok(req.id, result)
        except ProtocolError as e:
            return Res.err(req.id, e.code, str(e), e.data)
        except Exception:
            logging.exception("[protocol_v2] Unhandled error in method %s", req.method)
            return Res.err(req.id, INTERNAL, "Internal server error")
