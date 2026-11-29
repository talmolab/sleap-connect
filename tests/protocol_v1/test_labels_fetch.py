"""Tests for direct URL download (`TrainJobSpec.labels_url`) and caching."""

from __future__ import annotations

import asyncio
from functools import partial
import json
from pathlib import Path
from typing import Dict, List

import pytest
from aiohttp import web

from sleap_connect.jobs.queue import JobQueue
from sleap_connect.jobs.spec import TrainJobSpec
from sleap_connect.jobs.store import JobStore
from sleap_connect.protocol_v1.errors import JOB_SPEC_INVALID, ProtocolError
from sleap_connect.protocol_v1 import job_methods as job_methods_module
from sleap_connect.protocol_v1.job_methods import JobMethods, _spec_summary
from sleap_connect.protocol_v1.job_paths import JobPathPolicy
from sleap_connect.protocol_v1.labels_fetch import (
    LabelsDownloadCanceled,
    URL_CACHE_DIR_NAME,
    fetch_labels_url,
    redact_labels_url,
    sanitize_url_for_log,
    validate_labels_url,
)
from sleap_connect.protocol_v1.outputs import train_output_root
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.worker_info import FEATURES


class _FakeConn:
    peer_node_id = "peer-1"


async def _start_http_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_validate_labels_url_and_sanitization():
    validate_labels_url("https://slp.sh/zxQpuC/labels.slp")
    validate_labels_url(
        "http://127.0.0.1:8787/abc/labels.slp",
        {"Authorization": "Bearer slp_ds_123"},
        _allow_unsafe_localhost=True,
    )
    assert (
        sanitize_url_for_log("https://slp.sh/zxQpuC/labels.slp?token=secret#v=1")
        == "slp.sh/zxQpuC/labels.slp"
    )
    assert (
        redact_labels_url("https://user:pass@slp.sh/zxQpuC/labels.slp?token=secret#v=1")
        == "https://slp.sh/zxQpuC/labels.slp"
    )

    for bad in (
        "",
        "file:///etc/passwd",
        "ftp://example.com/a.slp",
        "/local/a.slp",
        "http://slp.sh/zxQpuC/labels.slp",
        "http://127.0.0.1:8787/abc/labels.slp",
        "https://169.254.169.254/latest/meta-data/",
        "https://evil.example.com/labels.slp",
    ):
        with pytest.raises(ProtocolError) as exc:
            validate_labels_url(bad)
        assert exc.value.code == JOB_SPEC_INVALID

    with pytest.raises(ProtocolError) as exc:
        validate_labels_url(
            "https://slp.sh/abc/labels.slp", {"Authorization": "Bearer ok\r\nEvil: 1"}
        )
    assert exc.value.code == JOB_SPEC_INVALID


def test_worker_features_and_output_root_include_labels_url(tmp_path: Path):
    assert "labels_url" in FEATURES
    out_dir = tmp_path / "sleap-runs" / "proj"
    spec = TrainJobSpec(
        config_content="data_config: {}\n",
        labels_url="https://slp.sh/zxQpuC/labels.slp",
        labels_url_headers={"Authorization": "Bearer secret"},
        output_dir=str(out_dir),
    )
    root = train_output_root(spec)
    assert root == out_dir.resolve()
    assert out_dir.is_dir()

    summary = _spec_summary(spec)
    assert "labels_url_headers" not in summary["spec"]
    assert summary["spec"]["labels_url"] == "https://slp.sh/zxQpuC/labels.slp"

    shared = tmp_path / "shared"
    shared.mkdir()
    policy = JobPathPolicy(lambda: [str(shared)], tmp_path / "runs")
    spec_ok = TrainJobSpec(
        config_content="data_config:\n  train_labels_path: /ignored.slp\n",
        labels_url="https://slp.sh/zxQpuC/labels.slp",
        output_dir=str(shared / "sleap-runs" / "proj"),
    )
    policy.check(spec_ok)


@pytest.mark.asyncio
async def test_fetch_labels_url_streams_caches_and_revalidates(tmp_path: Path):
    payload = b"HDF5-mock-pkg-bytes" * 1024
    calls: List[Dict[str, str]] = []

    async def handle_file(request: web.Request) -> web.StreamResponse:
        calls.append(dict(request.headers))
        if request.headers.get("If-None-Match") == '"v1"':
            return web.Response(status=304)
        return web.Response(
            body=payload,
            headers={"ETag": '"v1"', "Content-Length": str(len(payload))},
        )

    app = web.Application()
    app.router.add_get("/zxQpuC/labels.slp", handle_file)
    runner, base = await _start_http_app(app)
    try:
        logs: List[str] = []

        async def log_cb(msg: str) -> None:
            logs.append(msg)

        url = f"{base}/zxQpuC/labels.slp"
        # Public (unauthenticated) downloads populate and revalidate the shared cache.
        p1 = await fetch_labels_url(
            url,
            tmp_path / URL_CACHE_DIR_NAME,
            job_id="job-1",
            on_progress=log_cb,
            _allow_unsafe_localhost=True,
        )
        assert p1.read_bytes() == payload
        assert any("Downloading labels" in m for m in logs)

        logs.clear()
        p2 = await fetch_labels_url(
            url,
            tmp_path / URL_CACHE_DIR_NAME,
            job_id="job-2",
            on_progress=log_cb,
            _allow_unsafe_localhost=True,
        )
        assert p2 == p1
        assert calls[1].get("If-None-Match") == '"v1"'
        assert any("Using cached labels" in m for m in logs)

        # Authenticated downloads MUST NOT reuse or populate the shared cache.
        priv_dest = tmp_path / "runs" / "job-auth" / "labels.slp"
        p3 = await fetch_labels_url(
            url,
            tmp_path / URL_CACHE_DIR_NAME,
            job_id="job-auth",
            headers={"Authorization": "Bearer tok-123"},
            private_dest=priv_dest,
            _allow_unsafe_localhost=True,
        )
        assert p3 == priv_dest
        assert p3.read_bytes() == payload
        assert calls[2]["Authorization"] == "Bearer tok-123"
        assert "If-None-Match" not in calls[2]
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_fetch_labels_url_strips_auth_on_cross_origin_redirect(tmp_path: Path):
    target_headers: List[Dict[str, str]] = []
    payload = b"redirected-pkg"

    target_app = web.Application()

    async def handle_target(request: web.Request) -> web.Response:
        target_headers.append(dict(request.headers))
        return web.Response(body=payload)

    target_app.router.add_get("/r2/object.slp", handle_target)
    t_runner, t_base = await _start_http_app(target_app)

    src_app = web.Application()

    async def handle_redirect(request: web.Request) -> web.Response:
        assert request.headers.get("Authorization") == "Bearer secret-token"
        raise web.HTTPFound(location=f"{t_base}/r2/object.slp")

    src_app.router.add_get("/priv/labels.slp", handle_redirect)
    s_runner, s_base = await _start_http_app(src_app)
    try:
        dest = await fetch_labels_url(
            f"{s_base}/priv/labels.slp",
            tmp_path / URL_CACHE_DIR_NAME,
            job_id="job-redir",
            headers={
                "Authorization": "Bearer secret-token",
                "X-Custom-Secret": "do-not-leak",
                "Accept": "*/*",
            },
            _allow_unsafe_localhost=True,
        )
        assert dest.read_bytes() == payload
        assert "Authorization" not in target_headers[0]
        assert "X-Custom-Secret" not in target_headers[0]
    finally:
        await s_runner.cleanup()
        await t_runner.cleanup()


@pytest.mark.asyncio
async def test_fetch_labels_url_honors_cancel_and_cleans_part(tmp_path: Path):
    app = web.Application()

    async def handle_slow(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200)
        await resp.prepare(request)
        await resp.write(b"x" * 16384)
        await asyncio.sleep(0.05)
        await resp.write(b"y" * 16384)
        await resp.write_eof()
        return resp

    app.router.add_get("/slow.slp", handle_slow)
    runner, base = await _start_http_app(app)
    try:
        canceled = False

        def is_canceled() -> bool:
            nonlocal canceled
            if not canceled:
                canceled = True
                return False
            return True

        with pytest.raises(LabelsDownloadCanceled):
            await fetch_labels_url(
                f"{base}/slow.slp",
                tmp_path / URL_CACHE_DIR_NAME,
                job_id="job-cancel",
                is_canceled=is_canceled,
                _allow_unsafe_localhost=True,
            )
        assert list((tmp_path / URL_CACHE_DIR_NAME).glob("*.part")) == []
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_job_methods_strips_headers_from_sqlite_and_materializes_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    payload = b"real-slp-bytes"
    seen_auth: List[str] = []

    app = web.Application()

    async def handle_file(request: web.Request) -> web.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        return web.Response(body=payload, headers={"ETag": '"e1"'})

    app.router.add_get("/abc/labels.slp", handle_file)
    runner, base = await _start_http_app(app)

    monkeypatch.setattr(
        job_methods_module,
        "validate_labels_url",
        partial(validate_labels_url, _allow_unsafe_localhost=True),
    )
    monkeypatch.setattr(
        job_methods_module,
        "fetch_labels_url",
        partial(fetch_labels_url, _allow_unsafe_localhost=True),
    )

    store = JobStore(tmp_path / "jobs.db")
    await store.connect()
    try:
        server = ProtocolV1Server(node_id="worker-test")
        queue = JobQueue(max_concurrent=1)
        log_dir = tmp_path / "data" / "logs"
        shared_dir = tmp_path / "shared"
        shared_dir.mkdir()

        class _FakeFM:
            mounts = [type("M", (), {"path": str(shared_dir)})()]

        class _FakeBuilder:
            seen_specs: List[TrainJobSpec] = []

            def build_command(self, spec, zmq_ports=None):
                self.seen_specs.append(spec)
                return ["python3", "-c", "print('ok')"]

        builder = _FakeBuilder()
        jm = JobMethods(
            server,
            store,
            queue,
            log_dir=log_dir,
            file_manager=_FakeFM(),
            command_builder=builder,
            check_paths=True,
        )

        class _FakeProc:
            pid = 99999
            returncode = 0

            async def wait(self):
                return 0

        async def _fake_spawn(cmd, job_id, store, log_path):
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("done\n")
            return _FakeProc()

        monkeypatch.setattr(
            "sleap_connect.protocol_v1.job_methods.spawn_detached", _fake_spawn
        )

        resp = await jm.submit(
            {
                "spec": {
                    "type": "train",
                    "config_contents": ["data_config: {}\n"],
                    "model_types": ["single_instance"],
                    "labels_url": f"{base}/abc/labels.slp?sig=redact-me",
                    "labels_url_headers": {"Authorization": "Bearer top-secret"},
                    "output_dir": str(shared_dir / "sleap-runs" / "proj"),
                }
            },
            _FakeConn(),
        )
        job_id = resp["job_id"]
        await jm.wait_for_job(job_id, timeout=10)

        # Auth header was sent over HTTP, never persisted to SQLite; query redacted.
        assert seen_auth == ["Bearer top-secret"]
        rec = await store.get_job(job_id)
        assert rec is not None
        assert rec.state == "completed"
        assert rec.spec.labels_url_headers is None
        assert "top-secret" not in json.dumps(rec.spec.to_dict())
        assert "redact-me" not in json.dumps(rec.spec.to_dict())
        assert builder.seen_specs[0].labels_path is not None
        cached = Path(builder.seen_specs[0].labels_path)
        assert cached.is_file()
        assert cached.read_bytes() == payload
        assert rec.result is not None
        assert rec.result["labels_path"] == str(cached)
        # Materialized file is inside runs_dir (allowed for follow-up track jobs),
        # while url_cache itself lives outside runs_dir and is excluded!
        assert jm.path_policy is not None
        assert jm.path_policy.allows(str(cached))
        assert not jm.path_policy.allows(str(jm.url_cache_dir / "other.slp"))
    finally:
        await store.close()
        await runner.cleanup()
