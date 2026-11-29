"""Tests for the authenticated blob-serving HTTP endpoint (real server, real HTTP requests)."""

import urllib.error
import urllib.request

import pytest

from sleap_connect.protocol_v1.blob_http import (
    make_blob_http_server,
    run_blob_http_server_in_thread,
)
from sleap_connect.protocol_v1.blobs import BlobIndex, hash_file
from sleap_connect.protocol_v1.security import BlobTokenManager
from sleap_connect.protocol_v1.trust_store import TrustStore

KNOWN_HASH = "a" * 64  # a well-formed-looking but unregistered hash
PEER_ID = "trusted-peer-1"


@pytest.fixture
async def running_server(tmp_path):
    """A real authenticated blob HTTP server in a background thread."""
    index = BlobIndex(tmp_path / "blobs.sqlite")
    trust = TrustStore(tmp_path / "devices.sqlite")
    trust.add_trusted(PEER_ID)
    tokens = BlobTokenManager()
    server = make_blob_http_server(
        index,
        "127.0.0.1",
        0,
        token_manager=tokens,
        trust_store=trust,
    )
    run_blob_http_server_in_thread(server)
    try:
        yield server, index, tokens, trust
    finally:
        server.shutdown()
        server.server_close()


def _url(server, path: str) -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}{path}"


def _auth(tokens: BlobTokenManager, sha256: str, extra: dict | None = None) -> dict:
    tok, _exp = tokens.mint(sha256, PEER_ID)
    headers = {"Authorization": f"Bearer {tok}"}
    if extra:
        headers.update(extra)
    return headers


def _get(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(req, timeout=5)


class TestBlobHttpServer:
    """Tests for the blob HTTP endpoint."""

    async def test_404_for_a_malformed_path(self, running_server):
        server, _, _, _ = running_server
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get(_url(server, "/not-a-blob-path"))
        assert exc_info.value.code == 404

    async def test_401_without_bearer_token(self, running_server, tmp_path):
        server, index, _, _ = running_server
        f = tmp_path / "secret.slp"
        f.write_bytes(b"secret")
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get(_url(server, f"/blobs/{sha256}"))
        assert exc_info.value.code == 401

    async def test_404_for_a_well_formed_but_unregistered_hash(self, running_server):
        server, _, tokens, _ = running_server
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get(_url(server, f"/blobs/{KNOWN_HASH}"), _auth(tokens, KNOWN_HASH))
        assert exc_info.value.code == 404

    async def test_full_download_of_a_registered_blob(self, running_server, tmp_path):
        server, index, tokens, _ = running_server
        content = b"predicted labels go here" * 100
        f = tmp_path / "predictions.slp"
        f.write_bytes(content)
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with _get(_url(server, f"/blobs/{sha256}"), _auth(tokens, sha256)) as resp:
            assert resp.status == 200
            assert resp.headers["Content-Length"] == str(size)
            assert resp.headers["Accept-Ranges"] == "bytes"
            assert resp.read() == content

    async def test_404_if_the_registered_file_no_longer_exists_on_disk(
        self, running_server, tmp_path
    ):
        server, index, tokens, _ = running_server
        f = tmp_path / "gone.slp"
        f.write_bytes(b"will be deleted")
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)
        f.unlink()

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get(_url(server, f"/blobs/{sha256}"), _auth(tokens, sha256))
        assert exc_info.value.code == 404

    async def test_range_request_returns_206_with_the_requested_slice(
        self, running_server, tmp_path
    ):
        server, index, tokens, _ = running_server
        content = bytes(range(256)) * 4  # 1024 distinct-ish bytes
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with _get(
            _url(server, f"/blobs/{sha256}"),
            _auth(tokens, sha256, {"Range": "bytes=10-19"}),
        ) as resp:
            assert resp.status == 206
            assert resp.headers["Content-Range"] == f"bytes 10-19/{size}"
            assert resp.headers["Content-Length"] == "10"
            assert resp.read() == content[10:20]

    async def test_suffix_range_returns_the_last_n_bytes(
        self, running_server, tmp_path
    ):
        server, index, tokens, _ = running_server
        content = bytes(range(256))
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with _get(
            _url(server, f"/blobs/{sha256}"),
            _auth(tokens, sha256, {"Range": "bytes=-16"}),
        ) as resp:
            assert resp.status == 206
            assert resp.read() == content[-16:]

    async def test_open_ended_range_returns_from_offset_to_eof(
        self, running_server, tmp_path
    ):
        server, index, tokens, _ = running_server
        content = bytes(range(256))
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with _get(
            _url(server, f"/blobs/{sha256}"),
            _auth(tokens, sha256, {"Range": "bytes=200-"}),
        ) as resp:
            assert resp.status == 206
            assert resp.read() == content[200:]

    async def test_out_of_range_request_is_416(self, running_server, tmp_path):
        server, index, tokens, _ = running_server
        f = tmp_path / "small.bin"
        f.write_bytes(b"only 10 b.")
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get(
                _url(server, f"/blobs/{sha256}"),
                _auth(tokens, sha256, {"Range": "bytes=100-200"}),
            )
        assert exc_info.value.code == 416

    async def test_range_with_neither_side_given_is_416(self, running_server, tmp_path):
        server, index, tokens, _ = running_server
        content = bytes(range(256))
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get(
                _url(server, f"/blobs/{sha256}"),
                _auth(tokens, sha256, {"Range": "bytes=-"}),
            )
        assert exc_info.value.code == 416

    async def test_empty_file_returns_200_with_zero_length(
        self, running_server, tmp_path
    ):
        server, index, tokens, _ = running_server
        f = tmp_path / "empty.bin"
        f.write_bytes(b"")
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        with _get(_url(server, f"/blobs/{sha256}"), _auth(tokens, sha256)) as resp:
            assert resp.status == 200
            assert resp.headers["Content-Length"] == "0"
            assert resp.read() == b""


def _ipv6_loopback_available() -> bool:
    import socket

    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _ipv6_loopback_available(), reason="no IPv6 loopback")
async def test_serves_on_an_ipv6_address(tmp_path):
    index = BlobIndex(tmp_path / "blobs.sqlite")
    trust = TrustStore(tmp_path / "devices.sqlite")
    trust.add_trusted(PEER_ID)
    tokens = BlobTokenManager()
    f = tmp_path / "predictions.slp"
    f.write_bytes(b"hello")
    sha256, size = await hash_file(f)
    await index.register(sha256, str(f), size)
    server = make_blob_http_server(
        index, "::1", 0, token_manager=tokens, trust_store=trust
    )
    run_blob_http_server_in_thread(server)
    try:
        port = server.server_address[1]
        with _get(f"http://[::1]:{port}/blobs/{sha256}", _auth(tokens, sha256)) as resp:
            assert resp.read() == b"hello"
    finally:
        server.shutdown()
        server.server_close()
