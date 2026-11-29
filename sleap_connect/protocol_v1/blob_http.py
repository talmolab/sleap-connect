"""Loopback-only authenticated blob-serving HTTP endpoint for protocol v2.

Serves `GET /blobs/<sha256>` strictly on loopback (`127.0.0.1` / `::1`) with:
- Short-lived per-boot HMAC-SHA256 `Authorization: Bearer <token>` capability
  tokens minted via authenticated `blobs.token` RPC
- Live trust-store check (`trust_store.is_trusted(peer_node_id)`) so unpairing
  revokes blob downloads immediately
- Strict browser `Origin` allowlist + `OPTIONS` CORS preflight
- Bounded `ThreadPoolExecutor` + per-socket timeouts
- RFC 7233 byte-range clamping
- Optional `path_policy` re-check on every fetch
"""

import concurrent.futures
import ipaddress
import re
import socket
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional

from sleap_connect.protocol_v1.blobs import BlobIndex
from sleap_connect.protocol_v1.security import (
    BlobTokenManager,
    is_allowed_browser_origin,
    validate_loopback_host,
)

_PATH_RE = re.compile(r"^/blobs/([0-9a-f]{64})$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_CHUNK_SIZE = 64 * 1024
DEFAULT_MAX_WORKERS = 16
DEFAULT_SOCKET_TIMEOUT = 30.0


def _make_handler(
    blob_index: BlobIndex,
    *,
    token_manager: Optional[BlobTokenManager],
    trust_store: Optional[object] = None,
    path_policy: Optional[object] = None,
    allow_dev_origin: Optional[bool] = None,
    socket_timeout: float = DEFAULT_SOCKET_TIMEOUT,
) -> type:
    """Build a BaseHTTPRequestHandler subclass bound to `blob_index` and auth state."""

    class BlobRequestHandler(BaseHTTPRequestHandler):
        timeout = socket_timeout

        def log_message(self, format: str, *args) -> None:
            pass

        def _send_cors_headers(self, origin: Optional[str]) -> None:
            if origin is not None:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header(
                    "Access-Control-Expose-Headers",
                    "Content-Range, Content-Length, Accept-Ranges",
                )
                self.send_header("Vary", "Origin")

        def _check_origin(self) -> tuple[bool, Optional[str]]:
            origin = self.headers.get("Origin")
            if origin is None:
                return True, None
            if not is_allowed_browser_origin(origin, allow_dev_origin=allow_dev_origin):
                self.send_error(HTTPStatus.FORBIDDEN, "Origin not allowed")
                return False, None
            return True, origin

        def do_OPTIONS(self) -> None:
            ok, origin = self._check_origin()
            if not ok:
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            if origin is not None:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers", "Authorization, Range"
                )
                self.send_header("Access-Control-Max-Age", "600")
                self.send_header("Vary", "Origin")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            ok, origin = self._check_origin()
            if not ok:
                return

            match = _PATH_RE.match(self.path)
            if not match:
                self.send_error(HTTPStatus.NOT_FOUND, "no such route")
                return
            sha256 = match.group(1)

            # Enforce capability token authentication (fail-closed).
            if token_manager is None:
                self.send_error(HTTPStatus.UNAUTHORIZED, "blob authentication required")
                return
            auth_header = self.headers.get("Authorization") or ""
            if not auth_header.startswith("Bearer "):
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.send_header("WWW-Authenticate", "Bearer")
                self._send_cors_headers(origin)
                self.end_headers()
                return
            token = auth_header[len("Bearer ") :].strip()
            peer_node_id = token_manager.verify(token, sha256)
            if peer_node_id is None:
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.send_header("WWW-Authenticate", "Bearer")
                self._send_cors_headers(origin)
                self.end_headers()
                return
            if (
                trust_store is not None
                and peer_node_id != "local-admin"
                and not trust_store.is_trusted(peer_node_id)
            ):
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.send_header("WWW-Authenticate", "Bearer")
                self._send_cors_headers(origin)
                self.end_headers()
                return

            record = blob_index.get_sync(sha256)
            if record is None:
                self.send_error(HTTPStatus.NOT_FOUND, "unknown blob")
                return

            path = Path(record.path)
            if path_policy is not None and not path_policy.allows(path):
                self.send_error(HTTPStatus.FORBIDDEN, "blob path is no longer allowed")
                return

            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "blob file missing on disk")
                return

            file_size = path.stat().st_size
            start, end = 0, file_size - 1
            status = HTTPStatus.OK

            range_header = self.headers.get("Range")
            if range_header is not None:
                range_match = _RANGE_RE.match(range_header.strip())
                if range_match is None:
                    self.send_error(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        "malformed Range header",
                    )
                    return
                start_str, end_str = range_match.groups()
                if start_str:
                    start = int(start_str)
                    end = int(end_str) if end_str else file_size - 1
                elif end_str:
                    suffix = int(end_str)
                    if suffix <= 0:
                        self.send_error(
                            HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                            "empty suffix range",
                        )
                        return
                    start = max(0, file_size - suffix)
                    end = file_size - 1
                else:
                    self.send_error(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        "malformed Range header",
                    )
                    return
                status = HTTPStatus.PARTIAL_CONTENT

            if file_size == 0:
                if range_header is not None:
                    self.send_error(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        "empty resource",
                    )
                    return
                start, end, status = 0, -1, HTTPStatus.OK
            else:
                if start >= file_size:
                    self.send_error(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        f"valid range is bytes 0-{file_size - 1}",
                    )
                    return
                # RFC 7233 §2.1: clamp last-byte-pos >= file_size to file_size - 1.
                if end >= file_size:
                    end = file_size - 1
                if start > end:
                    self.send_error(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        f"valid range is bytes 0-{file_size - 1}",
                    )
                    return

            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self._send_cors_headers(origin)
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            if length == 0:
                return
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(_CHUNK_SIZE, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                return

    return BlobRequestHandler


class BoundedThreadingHTTPServer(HTTPServer):
    """HTTPServer dispatching requests onto a bounded ThreadPoolExecutor."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        *,
        max_workers: int = DEFAULT_MAX_WORKERS,
        socket_timeout: float = DEFAULT_SOCKET_TIMEOUT,
    ):
        self._socket_timeout = socket_timeout
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="blob-http"
        )
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request, client_address) -> None:
        try:
            request.settimeout(self._socket_timeout)
        except OSError:
            pass
        try:
            self._executor.submit(self._process_request_thread, request, client_address)
        except RuntimeError:
            self.shutdown_request(request)

    def _process_request_thread(self, request, client_address) -> None:
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)

    def server_close(self) -> None:
        super().server_close()
        self._executor.shutdown(wait=False, cancel_futures=True)


class _IPv6BoundedThreadingHTTPServer(BoundedThreadingHTTPServer):
    """`BoundedThreadingHTTPServer` on an IPv6 socket."""

    address_family = socket.AF_INET6


def _is_ipv6_literal(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).version == 6
    except ValueError:
        return False


def make_blob_http_server(
    blob_index: BlobIndex,
    host: str,
    port: int,
    *,
    token_manager: Optional[BlobTokenManager] = None,
    trust_store: Optional[object] = None,
    path_policy: Optional[object] = None,
    allow_dev_origin: Optional[bool] = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    socket_timeout: float = DEFAULT_SOCKET_TIMEOUT,
) -> BoundedThreadingHTTPServer:
    """Build (but don't start) the loopback-only authenticated blob HTTP server."""
    validate_loopback_host(host)
    server_class = (
        _IPv6BoundedThreadingHTTPServer
        if _is_ipv6_literal(host)
        else BoundedThreadingHTTPServer
    )
    handler = _make_handler(
        blob_index,
        token_manager=token_manager,
        trust_store=trust_store,
        path_policy=path_policy,
        allow_dev_origin=allow_dev_origin,
        socket_timeout=socket_timeout,
    )
    return server_class(
        (host, port),
        handler,
        max_workers=max_workers,
        socket_timeout=socket_timeout,
    )


def run_blob_http_server_in_thread(
    server: BoundedThreadingHTTPServer,
) -> threading.Thread:
    """Start `server.serve_forever()` on a daemon background thread."""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread
