"""Comprehensive Wave 1 security & lifecycle regression tests (C1-C3, H1-H6, M1-M5, A3)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import iroh
import pytest
import websockets

from sleap_connect.auth.keypair import (
    client_auth_payload,
    generate_keypair,
    pair_claim_payload,
    public_key_to_b64,
    sign_nonce,
    worker_hello_payload,
)
from sleap_connect.config import load_policy
from sleap_connect.jobs.process import scrub_job_env
from sleap_connect.jobs.queue import JobQueue
from sleap_connect.jobs.spec import TrackJobSpec, TrainJobSpec
from sleap_connect.jobs.store import JobStore
from sleap_connect.protocol_v1 import daemon
from sleap_connect.protocol_v1.auth import AuthMethods
from sleap_connect.protocol_v1.blob_http import (
    make_blob_http_server,
    run_blob_http_server_in_thread,
)
from sleap_connect.protocol_v1.blobs import (
    BlobIndex,
    chunk_hashes_commitment,
    compute_chunk_hashes,
    hash_file,
)
from sleap_connect.protocol_v1.envelope import Hello, Req, parse_envelope
from sleap_connect.protocol_v1.errors import (
    AUTH_FORBIDDEN,
    JOB_SPEC_INVALID,
    ProtocolError,
)
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.iroh_transport import (
    ALPN,
    IrohStreamTransport,
    read_frame,
    write_frame,
)
from sleap_connect.protocol_v1.job_methods import JobMethods
from sleap_connect.protocol_v1.job_paths import (
    JobPathPolicy,
    config_read_paths,
    run_name_escapes,
    validate_training_yaml,
)
from sleap_connect.protocol_v1.labels_fetch import (
    _GlobalOnlyResolver,
    fetch_labels_url,
    redact_labels_url,
    validate_labels_url,
)
from sleap_connect.protocol_v1.media import MediaMethods
from sleap_connect.protocol_v1.metrics import make_ipc_addresses, validate_wandb_url
from sleap_connect.protocol_v1.outputs import make_blob_ref, predictions_path
from sleap_connect.protocol_v1.pair_code import (
    RELAY_TABLE,
    PairCodeError,
    PairInvite,
    decode_pair_code,
    decode_pair_invite,
    encode_pair_code,
    encode_pair_invite,
)
from sleap_connect.protocol_v1.pairing import (
    MAX_TICKET_TTL_SECS,
    PairingTicket,
    PendingPairings,
)
from sleap_connect.protocol_v1.runner import start_worker_server
from sleap_connect.protocol_v1.security import (
    DEFAULT_RELAY_TOKEN,
    DEFAULT_RELAYS,
    BlobTokenManager,
    resolve_relay_config,
)
from sleap_connect.protocol_v1.server import (
    MAX_IROH_BLOB_READ_BYTES,
    ProtocolV1Server,
)
from sleap_connect.protocol_v1.shared_folders import (
    SharedFolderFileManager,
    SharedFolders,
)
from sleap_connect.protocol_v1.trust_store import TrustStore
from sleap_connect.protocol_v1.worker_info import WorkerInfoMethods, WorkerLifecycle


def _gen_client():
    priv, pub = generate_keypair()
    return priv, public_key_to_b64(pub)


async def _ws_hello(port, node_id, nonce="client-nonce", extra_headers=None):
    kwargs = {"additional_headers": extra_headers} if extra_headers else {}
    ws = await websockets.connect(f"ws://127.0.0.1:{port}", **kwargs)
    await ws.send(
        Hello(
            proto={"min": 2, "max": 2},
            agent={"name": "test", "version": "0", "platform": "test"},
            node_id=node_id,
            nonce=nonce,
        ).to_json()
    )
    return ws, parse_envelope(await ws.recv())


async def _ws_call(ws, req_id, method, params=None):
    await ws.send(Req(id=req_id, method=method, params=params or {}).to_json())
    return parse_envelope(await ws.recv())


# ---------------------------------------------------------------------------
# C1: Reflection / Signing-Oracle, CSWSH Origin, Local Admin Token, Frame Caps
# ---------------------------------------------------------------------------


class TestC1AuthAndTransportHardening:
    async def test_two_connection_reflection_signing_oracle_attack_fails(self, tmp_path):
        """Attacker opens two WS connections claiming the worker's own node_id
        and tries to feed conn B's `hello.proof` into conn A's `auth.prove`.
        """
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        srv = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
        AuthMethods(srv, identity, trust, pending, admin_token="secret-local-tok")
        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            ws_a, hello_a = await _ws_hello(port, identity.node_id, nonce="nonce-a")
            # Feed conn A's worker_nonce as conn B's client_nonce to obtain oracle sig.
            ws_b, hello_b = await _ws_hello(
                port, identity.node_id, nonce=hello_a.nonce
            )
            assert hello_b.proof is not None

            # Attempt to replay hello_b.proof as auth.prove on conn A -> MUST FAIL!
            res = await _ws_call(ws_a, 1, "auth.prove", {"sig": hello_b.proof})
            assert res.error is not None
            assert res.error["code"] in ("auth.untrusted", "auth.bad_signature")

            # Even if worker node_id were somehow trusted, cross-domain proof MUST FAIL!
            trust.add_trusted(identity.node_id)
            res2 = await _ws_call(ws_a, 2, "auth.prove", {"sig": hello_b.proof})
            assert res2.error is not None
            assert res2.error["code"] == "auth.bad_signature"

            await ws_a.close()
            await ws_b.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_cross_domain_signature_replay_fails(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        srv = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
        AuthMethods(srv, identity, trust, pending)
        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            priv, node_id = _gen_client()
            trust.add_trusted(node_id)
            ws, server_hello = await _ws_hello(port, node_id)

            # Raw un-prefixed nonce rejected
            raw_sig = sign_nonce(priv, server_hello.nonce)
            r1 = await _ws_call(ws, 1, "auth.prove", {"sig": raw_sig})
            assert r1.error["code"] == "auth.bad_signature"

            # worker-hello domain sig rejected for client-auth
            wrong_dom = sign_nonce(priv, worker_hello_payload(server_hello.nonce))
            r2 = await _ws_call(ws, 2, "auth.prove", {"sig": wrong_dom})
            assert r2.error["code"] == "auth.bad_signature"

            # Correct client-auth domain sig accepted
            good = sign_nonce(priv, client_auth_payload(server_hello.nonce))
            r3 = await _ws_call(ws, 3, "auth.prove", {"sig": good})
            assert r3.result == {}
            await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_ws_origin_cswsh_protection(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        srv = ProtocolV1Server(
            node_id=identity.node_id, sign_nonce=identity.sign, allow_dev_origin=False
        )
        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            # Evil origin rejected with HTTP 403
            with pytest.raises(websockets.exceptions.InvalidStatus) as exc:
                await websockets.connect(
                    f"ws://127.0.0.1:{port}",
                    additional_headers={"Origin": "https://evil.example"},
                )
            assert exc.value.response.status_code == 403

            # Dev localhost origin rejected unless allow_dev_origin=True
            with pytest.raises(websockets.exceptions.InvalidStatus) as exc2:
                await websockets.connect(
                    f"ws://127.0.0.1:{port}",
                    additional_headers={"Origin": "http://localhost:5173"},
                )
            assert exc2.value.response.status_code == 403

            # Allowlisted origins accepted
            for ok_origin in (
                "https://app.sleap.ai",
                "tauri://localhost",
                "http://tauri.localhost",
            ):
                ws = await websockets.connect(
                    f"ws://127.0.0.1:{port}",
                    additional_headers={"Origin": ok_origin},
                )
                await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

        # With allow_dev_origin=True, localhost dev origin is accepted
        srv_dev = ProtocolV1Server(
            node_id=identity.node_id, sign_nonce=identity.sign, allow_dev_origin=True
        )
        ws_dev = await srv_dev.serve("127.0.0.1", 0)
        dev_port = ws_dev.sockets[0].getsockname()[1]
        try:
            ws = await websockets.connect(
                f"ws://127.0.0.1:{dev_port}",
                additional_headers={"Origin": "http://localhost:5173"},
            )
            await ws.close()
        finally:
            ws_dev.close()
            await ws_dev.wait_closed()

    async def test_auth_local_rejected_over_iroh(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        srv = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
        AuthMethods(srv, identity, trust, pending, admin_token="local-admin-secret")

        ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal(), alpns=[ALPN])
        )
        for _ in range(100):
            if ep.addr().direct_addresses():
                break
            await asyncio.sleep(0.02)
        serve_task = asyncio.create_task(srv.serve_iroh(ep))
        client_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        try:
            conn = await client_ep.connect(ep.addr(), ALPN)
            transport = IrohStreamTransport(conn, await conn.open_bi())
            await transport.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=identity.node_id,
                    nonce="n",
                ).to_json()
            )
            _ = parse_envelope(await transport.recv())
            await transport.send(
                Req(
                    id=1,
                    method="auth.local",
                    params={"token": "local-admin-secret"},
                ).to_json()
            )
            res = parse_envelope(await transport.recv())
            assert res.error is not None
            assert res.error["code"] in (AUTH_FORBIDDEN, "auth.untrusted")
        finally:
            await client_ep.close()
            await ep.close()
            serve_task.cancel()

    async def test_pair_claim_validates_key_and_sig_before_consuming_secret(
        self, tmp_path
    ):
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        srv = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
        AuthMethods(srv, identity, trust, pending)
        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            ticket = pending.create(identity.node_id, [])
            priv, node_id = _gen_client()
            ws, server_hello = await _ws_hello(port, node_id)

            # 1. Malformed node_id MUST NOT consume secret!
            bad_key = await _ws_call(
                ws,
                1,
                "pair.claim",
                {"secret": ticket.secret, "node_id": "not-a-valid-ed25519-key", "sig": "x"},
            )
            assert bad_key.error is not None
            assert pending.is_pending(ticket.secret) is True

            # 2. Missing or bad sig MUST NOT consume secret!
            bad_sig = await _ws_call(
                ws,
                2,
                "pair.claim",
                {"secret": ticket.secret, "node_id": node_id, "sig": "AAAA"},
            )
            assert bad_sig.error["code"] == "auth.bad_signature"
            assert pending.is_pending(ticket.secret) is True

            # 3. Legitimate client with valid PoP sig still claims the untouched ticket!
            good_sig = sign_nonce(
                priv, pair_claim_payload(server_hello.nonce, ticket.secret)
            )
            ok = await _ws_call(
                ws,
                3,
                "pair.claim",
                {"secret": ticket.secret, "node_id": node_id, "sig": good_sig},
            )
            assert ok.result == {}
            assert pending.is_pending(ticket.secret) is False
            await ws.close()
        finally:
            ws_server.close()
            await ws_server.wait_closed()

    async def test_pre_auth_ws_frame_cap_and_hello_timeout(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        srv = ProtocolV1Server(node_id=identity.node_id, hello_timeout=0.3)
        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]
        try:
            # Frame > 64 KiB before auth closes connection
            ws1 = await websockets.connect(f"ws://127.0.0.1:{port}")
            with pytest.raises(websockets.exceptions.ConnectionClosed):
                await ws1.send("x" * (128 * 1024))
                await ws1.recv()

            # Idle socket that never sends Hello is closed after hello_timeout
            ws2 = await websockets.connect(f"ws://127.0.0.1:{port}")
            with pytest.raises(websockets.exceptions.ConnectionClosed):
                await asyncio.wait_for(ws2.recv(), timeout=2.0)
        finally:
            ws_server.close()
            await ws_server.wait_closed()


# ---------------------------------------------------------------------------
# C2: Hydra/YAML RCE, OmegaConf Interpolation, Spec Type Checks, Env Scrub
# ---------------------------------------------------------------------------


class TestC2HydraYamlAndEnvHardening:
    @pytest.mark.parametrize(
        "evil_yaml",
        [
            "hydra:\n  run:\n    dir: /tmp\n",
            "defaults:\n  - /etc/passwd\n",
            "model_config:\n  _target_: os.system\n  cmd: id\n",
            "data_config:\n  train_labels_path: ${oc.env:AWS_SECRET_ACCESS_KEY}\n",
            "trainer_config:\n  nested:\n    - item: ${eval:1+1}\n",
            "{invalid: [yaml",
        ],
    )
    def test_validate_training_yaml_rejects_dangerous_or_invalid_yaml(self, evil_yaml):
        with pytest.raises(ProtocolError) as exc:
            validate_training_yaml(evil_yaml)
        assert exc.value.code == JOB_SPEC_INVALID

    def test_run_name_escapes_rejects_interpolation_and_traversal(self):
        assert run_name_escapes("${oc.env:HOME}") is True
        assert run_name_escapes("../escape") is True
        assert run_name_escapes("/etc/cron") is True
        assert run_name_escapes("safe_run-01.v2") is False

    def test_config_read_paths_catches_resume_ckpt_path(self):
        yaml_text = (
            "trainer_config:\n"
            "  resume_ckpt_path: /etc/shadow\n"
            "data_config:\n"
            "  train_labels_path: /data/a.slp\n"
        )
        paths = [
            p
            for _field, p in config_read_paths(
                yaml_text, overrides_train=False, overrides_val=False
            )
        ]
        assert "/etc/shadow" in paths
        assert "/data/a.slp" in paths

    def test_spec_runtime_type_checking(self):
        with pytest.raises(ValueError):
            TrainJobSpec(config_path="/a.yaml", max_epochs="10")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TrainJobSpec(config_path="/a.yaml", max_epochs=True)  # bool is int subclass!
        with pytest.raises(ValueError):
            TrainJobSpec(config_path="/a.yaml", learning_rate=float("nan"))
        with pytest.raises(ValueError):
            TrainJobSpec(config_path="/a.yaml", learning_rate=float("inf"))
        with pytest.raises(ValueError):
            TrackJobSpec(data_path="/a.slp\x00evil")

    def test_scrub_job_env_strips_secrets_and_preserves_cuda_slurm(self):
        dirty = {
            "PATH": "/usr/bin",
            "HOME": "/home/user",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "SLURM_JOB_ID": "42",
            "VIRTUAL_ENV": "/opt/venv",
            "UV_CACHE_DIR": "/tmp/uv-cache",
            "UV_PYTHON": "3.11",
            # Newly allowlisted proxy / TLS / HF / W&B / OpenMP / ROCm / Windows vars
            "HTTP_PROXY": "http://proxy.corp:8080",
            "HTTPS_PROXY": "http://proxy.corp:8443",
            "NO_PROXY": "localhost,127.0.0.1",
            "http_proxy": "http://proxy.corp:8080",
            "https_proxy": "http://proxy.corp:8443",
            "no_proxy": "localhost,127.0.0.1",
            "SSL_CERT_FILE": "/etc/ssl/corp.pem",
            "REQUESTS_CA_BUNDLE": "/etc/ssl/corp.pem",
            "CURL_CA_BUNDLE": "/etc/ssl/corp.pem",
            "HF_HUB_OFFLINE": "1",
            "HF_ENDPOINT": "https://hf-mirror.internal",
            "HF_HUB_CACHE": "/cache/hf/hub",
            "HF_HOME": "/cache/hf",
            "WANDB_BASE_URL": "https://wandb.internal",
            "KMP_DUPLICATE_LIB_OK": "TRUE",
            "HIP_VISIBLE_DEVICES": "0",
            "ROCR_VISIBLE_DEVICES": "0,1",
            "USERNAME": "researcher",
            "ProgramFiles": r"C:\Program Files",
            "ProgramFiles(x86)": r"C:\Program Files (x86)",
            "ProgramW6432": r"C:\Program Files",
            "COMPUTERNAME": "GPU-WORKSTATION",
            # Secrets that MUST stay stripped (including sensitive UV_* vars)
            "AWS_SECRET_ACCESS_KEY": "super-secret",
            "HF_TOKEN": "hf_secret",
            "WANDB_API_KEY": "wandb_secret",
            "SLEAP_CONNECT_PAIR": "sleap2secret",
            "GITHUB_TOKEN": "ghp_secret",
            "UV_PUBLISH_TOKEN": "pypi-secret-token",
            "UV_PUBLISH_PASSWORD": "pypi-password",
            "UV_PUBLISH_USERNAME": "__token__",
            "UV_INDEX_PRIVATE_PASSWORD": "corp-index-password",
            "UV_INDEX_CORP_TOKEN": "corp-index-token",
            "UV_AUTH_TOKEN": "uv-auth-secret",
            "UV_AUTH_HELPER": "/usr/local/bin/secret-helper",
            "UV_GITHUB_TOKEN": "ghp_uv_secret",
            "CONDA_TOKEN": "conda-secret",
        }
        clean = scrub_job_env(dirty)
        for allowed_key in (
            "PATH",
            "HOME",
            "CUDA_VISIBLE_DEVICES",
            "SLURM_JOB_ID",
            "VIRTUAL_ENV",
            "UV_CACHE_DIR",
            "UV_PYTHON",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "no_proxy",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "HF_HUB_OFFLINE",
            "HF_ENDPOINT",
            "HF_HUB_CACHE",
            "HF_HOME",
            "WANDB_BASE_URL",
            "KMP_DUPLICATE_LIB_OK",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "USERNAME",
            "ProgramFiles",
            "ProgramFiles(x86)",
            "ProgramW6432",
            "COMPUTERNAME",
        ):
            assert clean[allowed_key] == dirty[allowed_key], allowed_key

        for secret_key in (
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "WANDB_API_KEY",
            "SLEAP_CONNECT_PAIR",
            "GITHUB_TOKEN",
            "UV_PUBLISH_TOKEN",
            "UV_PUBLISH_PASSWORD",
            "UV_PUBLISH_USERNAME",
            "UV_INDEX_PRIVATE_PASSWORD",
            "UV_INDEX_CORP_TOKEN",
            "UV_AUTH_TOKEN",
            "UV_AUTH_HELPER",
            "UV_GITHUB_TOKEN",
            "CONDA_TOKEN",
        ):
            assert secret_key not in clean, secret_key


# ---------------------------------------------------------------------------
# C3: Iroh Blob Stream Revocation, Range Bounds & Chunk Commitment
# ---------------------------------------------------------------------------


class TestC3IrohBlobStreamHardening:
    async def test_revocation_mid_stream_and_invalid_ranges(self, tmp_path):
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        blob_index = BlobIndex(tmp_path / "blobs.sqlite")
        srv = ProtocolV1Server(
            node_id=identity.node_id, sign_nonce=identity.sign, blob_index=blob_index
        )
        AuthMethods(srv, identity, trust, pending)

        f = tmp_path / "data.bin"
        f.write_bytes(b"0123456789abcdef" * 10)
        sha256, size = await hash_file(f)
        chunks = await compute_chunk_hashes(f)
        await blob_index.register(sha256, str(f), size, chunks)

        ref = make_blob_ref(sha256, size, "data.bin", chunks)
        assert ref["chunk_hashes_sha256"] == chunk_hashes_commitment(chunks)
        assert ref["chunk_hashes_sha256"] == hashlib.sha256(
            ",".join(chunks).encode("utf-8")
        ).hexdigest()

        ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal(), alpns=[ALPN])
        )
        for _ in range(100):
            if ep.addr().direct_addresses():
                break
            await asyncio.sleep(0.02)
        serve_task = asyncio.create_task(srv.serve_iroh(ep))
        client_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        try:
            conn = await client_ep.connect(ep.addr(), ALPN)
            priv, client_node_id = _gen_client()
            control = IrohStreamTransport(conn, await conn.open_bi())
            await control.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=client_node_id,
                    nonce="n",
                ).to_json()
            )
            server_hello = parse_envelope(await control.recv())
            ticket = pending.create(identity.node_id, [])
            sig = sign_nonce(
                priv, pair_claim_payload(server_hello.nonce, ticket.secret)
            )
            await control.send(
                Req(
                    id=1,
                    method="pair.claim",
                    params={
                        "secret": ticket.secret,
                        "node_id": client_node_id,
                        "sig": sig,
                    },
                ).to_json()
            )
            assert parse_envelope(await control.recv()).result == {}

            async def _open_blob():
                bi = await conn.open_bi()
                s, r = bi.send(), bi.recv()
                await write_frame(s, json.dumps({"sha256": sha256}))
                opened = json.loads(await read_frame(r))
                assert opened["ok"] is True
                return s, r

            # Negative offset, length <= 0, and length > 4 MiB each return invalid_range
            for bad_req in (
                {"offset": -1, "length": 10},
                {"offset": 0, "length": 0},
                {"offset": 0, "length": MAX_IROH_BLOB_READ_BYTES + 1},
            ):
                bs, br = await _open_blob()
                await write_frame(bs, json.dumps(bad_req))
                assert json.loads(await read_frame(br))["error"] == "invalid_range"

            # Valid read succeeds before revocation, then revoking trust mid-stream
            # immediately denies the next read!
            send, recv = await _open_blob()
            await write_frame(send, json.dumps({"offset": 0, "length": 4}))
            hdr = json.loads(await read_frame(recv))
            assert hdr == {"ok": True, "size": 4}
            assert await recv.read_exact(4) == b"0123"

            trust.remove([client_node_id])
            await write_frame(send, json.dumps({"offset": 4, "length": 4}))
            revoked = json.loads(await read_frame(recv))
            assert revoked == {"ok": False, "error": "auth_required"}
        finally:
            await client_ep.close()
            await ep.close()
            serve_task.cancel()


# ---------------------------------------------------------------------------
# H1: labels_fetch SSRF, DNS pinning, Domain Allowlist, Max Bytes
# ---------------------------------------------------------------------------


class TestH1LabelsFetchSSRF:
    @pytest.mark.parametrize(
        "url",
        [
            "http://slp.sh/a/labels.slp",
            "https://127.0.0.1/labels.slp",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/labels.slp",
            "https://192.168.1.1/labels.slp",
            "https://[::1]/labels.slp",
            "https://[::ffff:127.0.0.1]/labels.slp",
            "https://evil.example.org/labels.slp",
        ],
    )
    def test_rejects_ssrf_and_non_allowlisted_urls(self, url):
        with pytest.raises(ProtocolError) as exc:
            validate_labels_url(url)
        assert exc.value.code == JOB_SPEC_INVALID

    def test_accepts_default_and_extended_allowlist(self, monkeypatch):
        for ok in (
            "https://slp.sh/abc/labels.slp",
            "https://data.slp.sh/abc/labels.slp",
            "https://staging.slp.sh/abc/labels.slp",
            "https://staging-data.slp.sh/abc/labels.slp",
            "https://bucket.r2.cloudflarestorage.com/obj.slp",
        ):
            validate_labels_url(ok)

        validate_labels_url(
            "https://data.mylab.edu/exp/labels.slp",
            allowed_domains=["*.mylab.edu"],
        )
        monkeypatch.setenv("SLEAP_CONNECT_ALLOW_LABELS_DOMAINS", "files.mylab.edu")
        validate_labels_url("https://files.mylab.edu/exp/labels.slp")

    async def test_dns_pinning_resolver_blocks_private_dns_rebinding(self, monkeypatch):
        import socket

        resolver = _GlobalOnlyResolver()
        loop = asyncio.get_running_loop()

        async def _fake_getaddrinfo(host, port, **kwargs):
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("169.254.169.254", port),
                )
            ]

        monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo)
        with pytest.raises(ProtocolError) as exc:
            await resolver.resolve("slp.sh", 443)
        assert exc.value.code == JOB_SPEC_INVALID

    async def test_enforces_max_bytes_and_cleans_part(self, tmp_path):
        from aiohttp import web

        async def _handle_big(req):
            return web.Response(body=b"A" * 2048)

        app = web.Application()
        app.router.add_get("/big.slp", _handle_big)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            with pytest.raises(RuntimeError, match="exceeds maximum"):
                await fetch_labels_url(
                    f"http://127.0.0.1:{port}/big.slp",
                    tmp_path / "url_cache",
                    job_id="j1",
                    max_bytes=512,
                    _allow_unsafe_localhost=True,
                )
            assert list((tmp_path / "url_cache").glob("*.part")) == []
        finally:
            await runner.cleanup()

    def test_redact_labels_url_strips_query_and_userinfo(self):
        assert (
            redact_labels_url(
                "https://u:p@data.slp.sh/x/labels.slp?X-Amz-Signature=deadbeef#frag"
            )
            == "https://data.slp.sh/x/labels.slp"
        )


# ---------------------------------------------------------------------------
# H2, H3, H4, H5: Paths, Symlinks, Dotdirs, Media, Pair Codes
# ---------------------------------------------------------------------------


class TestH2H3H4H5PathsMediaAndPairing:
    def test_predictions_path_sanitizes_project_name_traversal(self, tmp_path):
        out_dir = tmp_path / "out"
        p = predictions_path(
            str(tmp_path / "labels.slp"),
            output_dir=str(out_dir),
            name="../../etc/cron.d/pwn",
        )
        assert p.resolve().is_relative_to(out_dir.resolve())
        assert ".." not in p.name

    def test_post_inference_escaping_output_path_rejected_by_policy(self, tmp_path):
        shared = tmp_path / "shared"
        outside = tmp_path / "outside"
        shared.mkdir()
        outside.mkdir()
        policy = JobPathPolicy(lambda: [str(shared)], tmp_path / "runs")
        spec = TrainJobSpec(
            config_content="data_config: {}\n",
            labels_path=str(shared / "a.slp"),
            post_inference=[{"output_path": str(outside / "evil.slp")}],
        )
        with pytest.raises(ProtocolError) as exc:
            policy.check(spec)
        assert exc.value.code == "job.path_not_shared"

    def test_sensitive_dotdirs_and_trust_store_dir_hard_excluded(self, tmp_path):
        home = Path.home().resolve()
        trust_dir = tmp_path / "shared" / "custom_trust"
        shared = tmp_path / "shared"
        trust_dir.mkdir(parents=True)

        store = SharedFolders(tmp_path / "shared.json")
        store.add(home)
        store.add(shared)
        fm = SharedFolderFileManager(
            store, tmp_path / "data", extra_excluded_dirs=[trust_dir]
        )
        policy = JobPathPolicy(
            lambda: [str(home), str(shared)],
            tmp_path / "runs",
            data_dir=tmp_path / "data",
            extra_excluded_dirs=[trust_dir],
        )

        for secret_path in (
            home / ".ssh" / "id_rsa",
            home / ".aws" / "credentials",
            home / ".gnupg" / "secring.gpg",
            home / ".kube" / "config",
            home / ".netrc",
            home / ".git-credentials",
            home / ".config" / "gcloud" / "credentials.db",
            home / ".sleap-connect" / "identity.json",
            home / ".sleap-rtc" / "identity.json",
            home / ".sleap" / "connect" / "protocol_v1" / "identity.json",
            home / ".sleap" / "app" / "connect_identity.key",
            home / ".sleap-app" / "connect_identity.key",
            trust_dir / "devices.sqlite",
        ):
            assert not fm._is_path_allowed(secret_path), f"FM allowed {secret_path}"
            assert not policy.allows(str(secret_path)), f"Policy allowed {secret_path}"

        # The rest of ~/.sleap holds nothing secret: jobs read and fill the
        # model cache, and legacy SLEAP's preferences are harmless.
        for public_path in (
            home / ".sleap" / "models" / "abc123" / "best.ckpt",
            home / ".sleap" / "1.6.3" / "preferences.yaml",
        ):
            assert fm._is_path_allowed(public_path), f"FM refused {public_path}"
            assert policy.allows(str(public_path)), f"Policy refused {public_path}"

    async def test_media_frame_jailing_and_extension_allowlist(self, tmp_path):
        shared = tmp_path / "shared"
        outside = tmp_path / "outside"
        url_cache = tmp_path / "data" / "url_cache"
        shared.mkdir()
        outside.mkdir()
        url_cache.mkdir(parents=True)

        (outside / "v.mp4").write_bytes(b"fake")
        (url_cache / "c.slp").write_bytes(b"fake")
        (shared / "playlist.m3u8").write_text("#EXTM3U\n")

        policy = JobPathPolicy(
            lambda: [str(shared)],
            tmp_path / "data" / "job-runs",
            data_dir=tmp_path / "data",
            extra_excluded_dirs=[url_cache],
        )
        srv = ProtocolV1Server(node_id="w")
        media = MediaMethods(srv, path_policy=policy)

        with pytest.raises(ProtocolError) as exc1:
            await media.frame({"path": str(outside / "v.mp4")}, conn=None)
        assert exc1.value.code == "fs.forbidden"

        with pytest.raises(ProtocolError) as exc2:
            await media.frame({"path": str(url_cache / "c.slp")}, conn=None)
        assert exc2.value.code == "fs.forbidden"

        with pytest.raises(ProtocolError) as exc3:
            await media.frame({"path": str(shared / "playlist.m3u8")}, conn=None)
        assert exc3.value.code == "fs.forbidden"

    def test_fs_read_rejects_nonpositive_length_and_list_filters_escaping_symlinks(
        self, tmp_path
    ):
        shared = tmp_path / "shared"
        outside = tmp_path / "outside"
        shared.mkdir()
        outside.mkdir()
        secret = outside / "secret.txt"
        secret.write_text("top-secret")
        safe = shared / "ok.txt"
        safe.write_text("hello")
        if sys.platform != "win32":
            (shared / "escape_link").symlink_to(secret)

        store = SharedFolders(tmp_path / "shared.json")
        store.add(shared)
        fm = SharedFolderFileManager(store, tmp_path / "data")

        assert fm.read_file(str(safe), offset=0, length=0)["error_code"] == "INVALID_RANGE"
        assert fm.read_file(str(safe), offset=0, length=-1)["error_code"] == "INVALID_RANGE"

        if sys.platform != "win32":
            entries = fm.list_directory(str(shared))["entries"]
            names = {e["name"] for e in entries}
            assert "ok.txt" in names
            assert "escape_link" not in names
            st = fm.stat_path(str(shared / "escape_link"))
            assert st["error_code"] == "PATH_NOT_ALLOWED"
            assert "secret.txt" not in json.dumps(st)

    def test_pair_code_lightsail_relays_and_https_only_custom_relay(self):
        assert RELAY_TABLE[4] == "https://us.relay.sleap.ai/"
        assert RELAY_TABLE[5] == "https://eu.relay.sleap.ai/"
        _, pub = generate_keypair()
        nid = public_key_to_b64(pub)

        for idx in (4, 5):
            t = PairingTicket(
                node_id=nid,
                secret="ZGVmZ2hpamtsbW5vcHFycw",
                expires_at=int(time.time()) + 300,
                addrs=[],
                iroh={"node_id": nid, "relay_url": RELAY_TABLE[idx], "direct_addrs": []},
            )
            decoded = decode_pair_code(encode_pair_code(t))
            assert decoded.iroh["relay_url"] == RELAY_TABLE[idx]

            inv = PairInvite(
                secret="ZGVmZ2hpamtsbW5vcHFycw",
                expires_at=int(time.time()) + 600,
                app_iroh_id=nid,
                relay_url=RELAY_TABLE[idx],
                ws_port=None,
            )
            dec_inv = decode_pair_invite(encode_pair_invite(inv))
            assert dec_inv.relay_url == RELAY_TABLE[idx]

        # Non-HTTPS custom relay URL MUST be rejected
        with pytest.raises(PairCodeError):
            encode_pair_invite(
                PairInvite(
                    secret="ZGVmZ2hpamtsbW5vcHFycw",
                    expires_at=int(time.time()) + 600,
                    app_iroh_id=nid,
                    relay_url="http://evil.example/",
                )
            )

    def test_pending_pairings_ttl_cap_no_rewrite_on_miss_and_rate_limit(self, tmp_path):
        pfile = tmp_path / "pairing_tickets.json"
        p = PendingPairings(path=pfile, max_failed_claims=5, claim_window_secs=60.0)
        now = time.time()
        p.register("s1", now + 999_999)
        data = json.loads(pfile.read_text())
        assert data["pending"]["s1"] <= now + MAX_TICKET_TTL_SECS + 2

        mtime_before = pfile.stat().st_mtime_ns
        assert p.claim("unknown-secret-1") is False
        assert pfile.stat().st_mtime_ns == mtime_before

        for i in range(4):
            assert p.claim(f"unknown-{i}") is False
        # 6th attempt hits rate limit even for valid secret!
        assert p.claim("s1") is False
        assert p.is_pending("s1") is True
        assert p.remove("s1") is True
        assert p.is_pending("s1") is False


# ---------------------------------------------------------------------------
# H6 & M1-M5: Loopback-only, Blob HTTP Auth/CORS/Range, Perms, Policy, ZMQ
# ---------------------------------------------------------------------------


class TestH6AndMediumHardening:
    async def test_non_loopback_hosts_always_rejected(self, tmp_path):
        srv = ProtocolV1Server(node_id="w")
        with pytest.raises(ValueError, match="loopback"):
            await srv.serve("0.0.0.0", 0)
        with pytest.raises(ValueError, match="loopback"):
            make_blob_http_server(BlobIndex(tmp_path / "b.sqlite"), "0.0.0.0", 0)
        with pytest.raises(ValueError, match="loopback"):
            await start_worker_server(host="0.0.0.0", port=0, data_dir=tmp_path)

    async def test_blob_http_revocation_cors_preflight_and_rfc7233_clamp(
        self, tmp_path
    ):
        index = BlobIndex(tmp_path / "blobs.sqlite")
        trust = TrustStore(tmp_path / "devices.sqlite")
        trust.add_trusted("peer-a")
        tokens = BlobTokenManager()

        f = tmp_path / "x.bin"
        f.write_bytes(b"0123456789")
        sha256, size = await hash_file(f)
        await index.register(sha256, str(f), size)

        server = make_blob_http_server(
            index, "127.0.0.1", 0, token_manager=tokens, trust_store=trust
        )
        run_blob_http_server_in_thread(server)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}/blobs/{sha256}"
        try:
            tok, _ = tokens.mint(sha256, "peer-a")

            # OPTIONS preflight for allowed Origin
            opt_req = urllib.request.Request(
                base, method="OPTIONS", headers={"Origin": "https://app.sleap.ai"}
            )
            with urllib.request.urlopen(opt_req, timeout=5) as resp:
                assert resp.status == 204
                assert resp.headers["Access-Control-Allow-Origin"] == "https://app.sleap.ai"
                assert "Authorization" in resp.headers["Access-Control-Allow-Headers"]

            # Disallowed Origin is rejected outright with HTTP 403
            bad_cors = urllib.request.Request(
                base,
                headers={
                    "Authorization": f"Bearer {tok}",
                    "Origin": "https://evil.example",
                },
            )
            with pytest.raises(urllib.error.HTTPError) as cors_exc:
                urllib.request.urlopen(bad_cors, timeout=5)
            assert cors_exc.value.code == 403

            # RFC 7233 range end > size-1 clamps to size-1 (206)
            clamp_req = urllib.request.Request(
                base,
                headers={"Authorization": f"Bearer {tok}", "Range": "bytes=5-99999"},
            )
            with urllib.request.urlopen(clamp_req, timeout=5) as resp:
                assert resp.status == 206
                assert resp.headers["Content-Range"] == "bytes 5-9/10"
                assert resp.read() == b"56789"

            # Revoking peer immediately rejects token with 401
            trust.remove(["peer-a"])
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(
                    urllib.request.Request(
                        base, headers={"Authorization": f"Bearer {tok}"}
                    ),
                    timeout=5,
                )
            assert exc.value.code == 401
        finally:
            server.shutdown()
            server.server_close()

    def test_blob_index_thread_safety(self, tmp_path):
        idx = BlobIndex(tmp_path / "blobs.sqlite")
        errors = []

        def worker(i: int):
            try:
                sha = f"{i:064x}"
                idx._register_sync(sha, str(tmp_path / f"f{i}"), 10, [])
                assert idx.get_sync(sha) is not None
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
    async def test_secret_files_and_dirs_have_0700_0600_permissions(self, tmp_path):
        data_dir = tmp_path / "state"
        worker = await start_worker_server(
            host="127.0.0.1", port=0, data_dir=data_dir
        )
        try:
            assert stat.S_IMODE(data_dir.stat().st_mode) == 0o700
            for name in ("identity.json", "admin.token", "jobs.sqlite", "blobs.sqlite"):
                p = data_dir / name
                assert p.exists(), name
                assert stat.S_IMODE(p.stat().st_mode) == 0o600, name
        finally:
            await worker.close()

    def test_wandb_url_validation_and_ipc_addresses(self, tmp_path):
        assert validate_wandb_url("https://wandb.ai/team/proj/runs/abc") == (
            "https://wandb.ai/team/proj/runs/abc"
        )
        assert validate_wandb_url("https://lab.wandb.ai/team/proj/runs/1") == (
            "https://lab.wandb.ai/team/proj/runs/1"
        )
        for bad in (
            "javascript:alert(1)",
            "http://wandb.ai/team/proj",
            "https://evil-wandb.ai/team/proj",
            "https://wandb.ai.evil.com/team/proj",
            "file:///etc/passwd",
        ):
            assert validate_wandb_url(bad) is None

        if sys.platform != "win32":
            pub, ctl = make_ipc_addresses(tmp_path, "job_1")
            assert pub.startswith("ipc://") and ctl.startswith("ipc://")
            assert stat.S_IMODE((tmp_path / "zmq").stat().st_mode) == 0o700

    def test_relay_policy_and_env_overrides(self, tmp_path, monkeypatch):
        # Default Lightsail relays + auth token
        urls, tok, disabled = resolve_relay_config()
        assert urls == list(DEFAULT_RELAYS)
        assert tok == DEFAULT_RELAY_TOKEN
        assert disabled is False

        # Env kill-switch
        monkeypatch.setenv("SLEAP_CONNECT_DISABLE_RELAY", "1")
        urls2, tok2, disabled2 = resolve_relay_config()
        assert disabled2 is True and urls2 == [] and tok2 is None
        monkeypatch.delenv("SLEAP_CONNECT_DISABLE_RELAY")

        # policy.toml file
        pfile = tmp_path / "policy.toml"
        pfile.write_text(
            'disable_relay = true\nallow_labels_domains = ["internal.edu"]\n'
        )
        pol = load_policy(pfile)
        assert pol.disable_relay is True
        assert pol.allow_labels_domains == ["internal.edu"]

    async def test_labels_content_stripped_from_jobs_sqlite(self, tmp_path):
        import base64

        store = JobStore(tmp_path / "jobs.sqlite")
        await store.connect()
        try:
            srv = ProtocolV1Server(node_id="w")
            jm = JobMethods(
                srv,
                store,
                JobQueue(max_concurrent=1),
                tmp_path / "logs",
                command_builder=SimpleNamespace(
                    build_command=lambda spec, zmq_ports=None: [
                        sys.executable,
                        "-c",
                        "pass",
                    ]
                ),
            )
            payload_b64 = base64.b64encode(b"BIG-SLP-PAYLOAD-BYTES").decode("ascii")
            res = await jm.submit(
                {
                    "spec": {
                        "type": "train",
                        "config_contents": ["data_config: {}\n"],
                        "labels_content": payload_b64,
                    }
                },
                conn=SimpleNamespace(peer_node_id="peer-1"),
            )
            await jm.wait_for_job(res["job_id"], timeout=10)
            rec = await store.get_job(res["job_id"])
            assert rec is not None
            assert rec.spec.labels_content is None
            assert "BIG-SLP-PAYLOAD-BYTES" not in json.dumps(rec.spec.to_dict())
        finally:
            await store.close()


# ---------------------------------------------------------------------------
# A3: Lifecycle Schema, Gated worker.shutdown RPC, NFS Heartbeat & Orphan Kill
# ---------------------------------------------------------------------------


class TestA3LifecycleAndShutdown:
    async def test_worker_info_lifecycle_schema_and_gated_shutdown(self, tmp_path):
        trust = TrustStore(tmp_path / "devices.sqlite")
        trust.add_trusted("client-1")

        srv = ProtocolV1Server(node_id="w")
        shutdown_calls = []

        async def _on_shutdown(cancel_jobs: bool) -> int:
            shutdown_calls.append(cancel_jobs)
            return 0 if cancel_jobs else 1

        active_jobs = [SimpleNamespace(job_id="j1", submitted_by="client-2")]

        lc = WorkerLifecycle(
            mode="background",
            shutdown_policy="until_jobs_done",
            idle_timeout_secs=1800.0,
            network_scope="remote",
            relay_host="us.relay.sleap.ai",
        )
        wi = WorkerInfoMethods(
            srv,
            JobQueue(max_concurrent=1),
            worker_name="gpu-box",
            lifecycle=lc,
            trust_store=trust,
            on_shutdown_requested=_on_shutdown,
            get_active_jobs=lambda: asyncio.sleep(0, result=active_jobs),
        )
        wi._hardware = {
            "gpu_model": "CPU",
            "gpu_memory_mb": 0,
            "gpu_count": 0,
            "cuda_version": "N/A",
            "sleap_nn_version": "0.1",
        }

        c1 = SimpleNamespace(peer_node_id="client-1", is_local_admin=False)
        info = await wi.info({}, c1)
        lifecycle = info["lifecycle"]
        assert set(lifecycle.keys()) == {
            "mode",
            "started_at",
            "shutdown_policy",
            "idle_timeout_secs",
            "idle_shutdown_at",
            "max_lifetime_at",
            "network_scope",
            "relay_host",
            "active_clients_count",
            "remote_stop_allowed",
        }
        assert lifecycle["remote_stop_allowed"] is True

        # Cannot cancel another peer's active job!
        with pytest.raises(ProtocolError) as exc:
            await wi.shutdown({"cancel_jobs": True}, c1)
        assert exc.value.code == AUTH_FORBIDDEN

        # Non-canceling shutdown succeeds for single-client finite-TTL worker
        res = await wi.shutdown({"cancel_jobs": False}, c1)
        assert res == {"stopping": True, "surviving_jobs": 1}

        # Multi-client worker (2 paired devices) denies remote shutdown!
        trust.add_trusted("client-2")
        assert (await wi.info({}, c1))["lifecycle"]["remote_stop_allowed"] is False
        with pytest.raises(ProtocolError) as exc2:
            await wi.shutdown({"cancel_jobs": False}, c1)
        assert exc2.value.code == AUTH_FORBIDDEN

        # Persistent worker denies remote shutdown even with 1 client
        trust.remove(["client-2"])
        lc.shutdown_policy = "persistent"
        assert (await wi.info({}, c1))["lifecycle"]["remote_stop_allowed"] is False
        with pytest.raises(ProtocolError) as exc3:
            await wi.shutdown({"cancel_jobs": False}, c1)
        assert exc3.value.code == AUTH_FORBIDDEN

        # Local admin (auth.local) is ALWAYS allowed, including cancel_jobs=True
        local_admin = SimpleNamespace(peer_node_id="__local_admin__", is_local_admin=True)
        res_admin = await wi.shutdown({"cancel_jobs": True}, local_admin)
        assert res_admin == {"stopping": True, "surviving_jobs": 0}

    def test_nfs_stale_heartbeat_and_force_stale(self, tmp_path):
        old_ts = time.time() - daemon.STALE_HEARTBEAT_SECS - 60
        daemon.pid_path(tmp_path).write_text(
            json.dumps(
                {
                    "pid": 999999,
                    "started_at": old_ts,
                    "hostname": "dead-slurm-node",
                    "last_heartbeat": old_ts,
                }
            )
        )
        # Stale heartbeat auto-prunes even for a different hostname!
        assert daemon.read_running(tmp_path) is None
        assert not daemon.pid_path(tmp_path).exists()

        # Fresh remote heartbeat is protected UNLESS force_stale=True
        daemon.pid_path(tmp_path).write_text(
            json.dumps(
                {
                    "pid": 999999,
                    "started_at": time.time(),
                    "hostname": "live-slurm-node",
                    "last_heartbeat": time.time(),
                }
            )
        )
        assert daemon.read_running(tmp_path) is not None
        assert daemon.read_running(tmp_path, force_stale=True) is None

    def test_spawn_daemon_kills_orphan_on_ready_timeout_and_strips_pair_env(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SLEAP_CONNECT_PAIR", "sleap2secretshouldbestripped")
        captured_env = {}
        killed = []

        class _HangingProc:
            pid = 42424

            def poll(self):
                return None

            def terminate(self):
                killed.append("terminate")

            def wait(self, timeout=None):
                return 0

            def kill(self):
                killed.append("kill")

        def _fake_popen(cmd, **kwargs):
            captured_env.update(kwargs.get("env") or {})
            return _HangingProc()

        monkeypatch.setattr(daemon.subprocess, "Popen", _fake_popen)
        with pytest.raises(daemon.DaemonStartError, match="was stopped"):
            daemon.spawn_daemon(["serve"], tmp_path, ready_timeout=0.1)
        assert "SLEAP_CONNECT_PAIR" not in captured_env
        assert "terminate" in killed

    async def test_admin_claim_invite_uses_live_endpoint_and_blocks_non_admin(
        self, tmp_path
    ):
        """`admin.claim_invite` requires loopback `auth.local` and dials over the daemon's own live iroh endpoint."""
        from sleap_connect.protocol_v1.pair_code import _b64url_encode
        from sleap_connect.protocol_v1.runner import admin_token_path
        from .test_pair_invite import _spawn_fake_app_listener

        assert MAX_IROH_BLOB_READ_BYTES == 16 * 1024 * 1024

        worker = await start_worker_server(
            host="127.0.0.1",
            port=0,
            data_dir=tmp_path,
            network_scope="lan",
            iroh_preset=iroh.preset_minimal(),
        )
        secret = _b64url_encode(b"fedcba9876543210")
        app_ep, app_id, direct_addrs, client_node_id, captured, task = (
            await _spawn_fake_app_listener(secret)
        )
        try:
            ws_port = worker.ws_server.sockets[0].getsockname()[1]
            invite_code = encode_pair_invite(
                PairInvite(
                    secret=secret,
                    expires_at=time.time() + 600,
                    app_iroh_id=app_id,
                    relay_url=None,
                    ws_port=None,
                )
            )

            # 1. Normal paired client MUST be refused (`AUTH_FORBIDDEN`).
            priv, peer_id = _gen_client()
            worker.trust_store.add_trusted(peer_id)
            ws_user, hello_u = await _ws_hello(ws_port, peer_id)
            sig = sign_nonce(priv, client_auth_payload(hello_u.nonce))
            assert (await _ws_call(ws_user, 1, "auth.prove", {"sig": sig})).result == {}
            denied = await _ws_call(
                ws_user,
                2,
                "admin.claim_invite",
                {"code": invite_code, "app_direct_addrs": direct_addrs},
            )
            assert denied.error is not None
            assert denied.error["code"] == AUTH_FORBIDDEN
            await ws_user.close()

            # 2. Loopback local admin (`auth.local`) succeeds using daemon's live iroh endpoint.
            token = admin_token_path(tmp_path).read_text(encoding="utf-8").strip()
            ws_adm, _hello_a = await _ws_hello(ws_port, worker.identity.node_id)
            assert (await _ws_call(ws_adm, 1, "auth.local", {"token": token})).result == {}
            ok = await _ws_call(
                ws_adm,
                2,
                "admin.claim_invite",
                {
                    "code": invite_code,
                    "app_direct_addrs": direct_addrs,
                    "worker_name": "gpu-daemon",
                    "timeout": 10.0,
                },
            )
            await asyncio.wait_for(task, timeout=5.0)
            await ws_adm.close()

            assert ok.error is None
            assert ok.result["node_id"] == client_node_id
            assert worker.trust_store.is_trusted(client_node_id) is True
            # Peer QUIC identity matches worker_node_id byte-for-byte!
            assert captured["remote_node_id"] == worker.identity.node_id
            assert captured["worker_sig_valid"] is True

            # 3. Omitting `app_direct_addrs` must NOT raise TypeError (passes () cleanly),
            # and `cli._complete_pair_invite_async` daemon RPC path imports PairedClientInfo cleanly.
            from sleap_connect.protocol_v1 import cli as v1_cli
            from sleap_connect.protocol_v1 import pair_invite as pair_invite_mod

            orig_claim = pair_invite_mod.claim_invite_over_iroh
            seen_direct = []

            async def _spy_claim(*args, **kwargs):
                seen_direct.append(kwargs.get("app_direct_addrs"))
                return pair_invite_mod.PairedClientInfo(
                    node_id=client_node_id, device_name="Spy Mac", platform="tauri"
                )

            pair_invite_mod.claim_invite_over_iroh = _spy_claim
            try:
                daemon.acquire_pidfile(
                    tmp_path, {"host": "127.0.0.1", "port": ws_port, "iroh": True}
                )
                try:
                    ok_cli = await v1_cli._complete_pair_invite_async(
                        PairInvite(
                            secret=secret,
                            expires_at=time.time() + 600,
                            app_iroh_id=app_id,
                            relay_url=None,
                            ws_port=None,
                        ),
                        tmp_path,
                        trust_store_dir=tmp_path,
                        worker_name="gpu-daemon",
                        ephemeral=False,
                        local_only=False,
                        iroh_endpoint=None,
                    )
                    assert ok_cli is True
                    assert seen_direct == [()]
                finally:
                    daemon.release_pidfile(tmp_path)
            finally:
                pair_invite_mod.claim_invite_over_iroh = orig_claim
        finally:
            await app_ep.close()
            await worker.close()


# ---------------------------------------------------------------------------
# Alpha Hardening: Per-Peer Auth Rate Limiter, auth.local Exemption, Auth Deadline
# ---------------------------------------------------------------------------


class TestAlphaAuthAndDeadlineHardening:
    async def test_per_peer_auth_rate_limiter_isolates_peers_and_exempts_auth_local(
        self, tmp_path
    ):
        """20+ failed remote attempts from peer A rate-limit A only, never auth.local or peer B."""
        from sleap_connect.protocol_v1.errors import AUTH_RATE_LIMITED
        from sleap_connect.protocol_v1.security import PeerFailureRateLimiter

        # Bounded bucket map prevents memory DoS under ephemeral-peer floods.
        limiter = PeerFailureRateLimiter(
            max_failures=2, window_secs=60.0, max_buckets=8
        )
        for i in range(50):
            limiter.record_failure(f"ephemeral-peer-{i}")
        assert limiter.bucket_count <= 8

        # PendingPairings buckets failed claims per peer_key.
        p_unit = PendingPairings(max_failed_claims=3, claim_window_secs=60.0)
        t_unit = p_unit.create("worker", [])
        for i in range(4):
            assert p_unit.claim(f"wrong-{i}", peer_key="peer-a") is False
        assert p_unit.claim(t_unit.secret, peer_key="peer-a") is False
        assert p_unit.claim(t_unit.secret, peer_key="peer-b") is True

        # End-to-end over real iroh (remote) + loopback WS (auth.local + WS peers).
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings(max_failed_claims=20, claim_window_secs=60.0)
        srv = ProtocolV1Server(node_id=identity.node_id, sign_nonce=identity.sign)
        AuthMethods(
            srv,
            identity,
            trust,
            pending,
            admin_token="local-admin-secret-token",
            max_auth_failures=20,
            auth_rate_window_secs=60.0,
        )

        priv_b, node_b = _gen_client()
        trust.add_trusted(node_b)
        priv_c, node_c = _gen_client()
        ticket_c = pending.create(identity.node_id, [])

        ws_server = await srv.serve("127.0.0.1", 0)
        ws_port = ws_server.sockets[0].getsockname()[1]

        server_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal(), alpns=[ALPN])
        )
        for _ in range(100):
            if server_ep.addr().direct_addresses():
                break
            await asyncio.sleep(0.02)
        serve_task = asyncio.create_task(srv.serve_iroh(server_ep))

        attacker_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        peer_b_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        peer_c_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        try:
            # Attacker A over iroh sends 20 failed auth attempts while spoofing
            # peer B's hello.node_id — must only bucket under attacker's QUIC ID.
            att_conn = await attacker_ep.connect(server_ep.addr(), ALPN)
            att_tr = IrohStreamTransport(att_conn, await att_conn.open_bi())
            await att_tr.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=node_b,
                    nonce="att-nonce",
                ).to_json()
            )
            _att_hello = parse_envelope(await att_tr.recv())

            for i in range(10):
                await att_tr.send(
                    Req(id=i + 1, method="auth.prove", params={"sig": "bad"}).to_json()
                )
                r = parse_envelope(await att_tr.recv())
                assert r.error["code"] == "auth.bad_signature"
            for i in range(10):
                await att_tr.send(
                    Req(
                        id=100 + i,
                        method="pair.claim",
                        params={"secret": f"bad-{i}", "node_id": node_b, "sig": "bad"},
                    ).to_json()
                )
                r = parse_envelope(await att_tr.recv())
                assert r.error["code"] == "auth.bad_signature"

            # 21st attempt from attacker A is rate-limited.
            await att_tr.send(
                Req(id=200, method="auth.prove", params={"sig": "bad"}).to_json()
            )
            r_limited = parse_envelope(await att_tr.recv())
            assert r_limited.error["code"] == AUTH_RATE_LIMITED
            await att_tr.close()

            # 1) Loopback `auth.local` is EXEMPT and still succeeds immediately.
            ws_admin, _ = await _ws_hello(ws_port, identity.node_id)
            res_admin = await _ws_call(
                ws_admin, 1, "auth.local", {"token": "local-admin-secret-token"}
            )
            assert res_admin.result == {}
            await ws_admin.close()

            # 2) Legitimate paired peer B over iroh STILL succeeds via auth.prove
            #    (even though attacker A spoofed node_b in hello!).
            b_conn = await peer_b_ep.connect(server_ep.addr(), ALPN)
            b_tr = IrohStreamTransport(b_conn, await b_conn.open_bi())
            await b_tr.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=node_b,
                    nonce="peer-b-nonce",
                ).to_json()
            )
            b_hello = parse_envelope(await b_tr.recv())
            sig_b = sign_nonce(priv_b, client_auth_payload(b_hello.nonce))
            await b_tr.send(
                Req(id=1, method="auth.prove", params={"sig": sig_b}).to_json()
            )
            b_res = parse_envelope(await b_tr.recv())
            assert b_res.result == {}
            await b_tr.close()

            # 3) Legitimate peer C over iroh STILL succeeds via pair.claim.
            c_conn = await peer_c_ep.connect(server_ep.addr(), ALPN)
            c_tr = IrohStreamTransport(c_conn, await c_conn.open_bi())
            await c_tr.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=node_c,
                    nonce="peer-c-nonce",
                ).to_json()
            )
            c_hello = parse_envelope(await c_tr.recv())
            sig_c = sign_nonce(
                priv_c, pair_claim_payload(c_hello.nonce, ticket_c.secret)
            )
            await c_tr.send(
                Req(
                    id=1,
                    method="pair.claim",
                    params={
                        "secret": ticket_c.secret,
                        "node_id": node_c,
                        "sig": sig_c,
                    },
                ).to_json()
            )
            c_res = parse_envelope(await c_tr.recv())
            assert c_res.result == {}
            await c_tr.close()

            # 4) WS peer A failing 20 times is rate-limited without blocking WS peer B.
            _priv_wsa, node_wsa = _gen_client()
            ws_a, _ = await _ws_hello(ws_port, node_wsa)
            for i in range(20):
                r = await _ws_call(ws_a, i + 1, "auth.prove", {"sig": "bad"})
                assert r.error["code"] == "auth.bad_signature"
            r_ws_limited = await _ws_call(ws_a, 21, "auth.prove", {"sig": "bad"})
            assert r_ws_limited.error["code"] == AUTH_RATE_LIMITED
            await ws_a.close()

            ws_b, ws_b_hello = await _ws_hello(ws_port, node_b)
            sig_b2 = sign_nonce(priv_b, client_auth_payload(ws_b_hello.nonce))
            res_ws_b = await _ws_call(ws_b, 1, "auth.prove", {"sig": sig_b2})
            assert res_ws_b.result == {}
            await ws_b.close()
        finally:
            await attacker_ep.close()
            await peer_b_ep.close()
            await peer_c_ep.close()
            await server_ep.close()
            serve_task.cancel()
            ws_server.close()
            await ws_server.wait_closed()

    async def test_post_hello_auth_deadline_closes_connection_and_frees_slot(
        self, tmp_path
    ):
        """An unauthenticated post-hello connection is closed after auth_timeout and frees its slot."""
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        priv, node_id = _gen_client()
        trust.add_trusted(node_id)

        srv = ProtocolV1Server(
            node_id=identity.node_id,
            sign_nonce=identity.sign,
            hello_timeout=2.0,
            auth_timeout=0.4,
            loopback_auth_timeout=0.4,
            max_connections=1,
        )
        AuthMethods(srv, identity, trust, pending)

        async def _echo(params, conn):
            return {"ok": True}

        srv.register("test.echo", _echo)

        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]

        server_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal(), alpns=[ALPN])
        )
        for _ in range(100):
            if server_ep.addr().direct_addresses():
                break
            await asyncio.sleep(0.02)
        serve_task = asyncio.create_task(srv.serve_iroh(server_ep))
        client_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        try:
            # 1) WS client completes hello then stalls without authenticating ->
            #    occupies the only slot briefly, then gets closed after ~0.2s.
            ws_idle, _ = await _ws_hello(port, node_id)
            assert len(srv._active_connections) == 1
            with pytest.raises(websockets.exceptions.ConnectionClosed):
                await asyncio.wait_for(ws_idle.recv(), timeout=2.0)

            for _ in range(50):
                if len(srv._active_connections) == 0:
                    break
                await asyncio.sleep(0.02)
            assert len(srv._active_connections) == 0

            # 2) Slow-loris unauthenticated frames cannot reset the auth deadline.
            ws_loris, _ = await _ws_hello(port, node_id)
            closed_by_deadline = False
            for i in range(30):
                try:
                    r = await asyncio.wait_for(
                        _ws_call(ws_loris, i + 1, "test.echo"), timeout=1.0
                    )
                    assert r.error["code"] == "auth.required"
                except websockets.exceptions.ConnectionClosed:
                    closed_by_deadline = True
                    break
                await asyncio.sleep(0.05)
            assert closed_by_deadline is True
            for _ in range(50):
                if len(srv._active_connections) == 0:
                    break
                await asyncio.sleep(0.02)
            assert len(srv._active_connections) == 0

            # 3) Freed slot immediately accepts a legitimate client that authenticates,
            #    and once authenticated it stays alive well past auth_timeout.
            ws_ok, h_ok = await _ws_hello(port, node_id)
            sig = sign_nonce(priv, client_auth_payload(h_ok.nonce))
            assert (await _ws_call(ws_ok, 1, "auth.prove", {"sig": sig})).result == {}
            await asyncio.sleep(0.55)
            assert (await _ws_call(ws_ok, 2, "test.echo")).result == {"ok": True}
            await ws_ok.close()
            for _ in range(50):
                if len(srv._active_connections) == 0:
                    break
                await asyncio.sleep(0.02)
            assert len(srv._active_connections) == 0

            # 4) Remote iroh post-hello idle connection is also closed & frees its slot.
            iroh_conn = await client_ep.connect(server_ep.addr(), ALPN)
            iroh_tr = IrohStreamTransport(iroh_conn, await iroh_conn.open_bi())
            await iroh_tr.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=node_id,
                    nonce="iroh-idle-nonce",
                ).to_json()
            )
            _ = parse_envelope(await iroh_tr.recv())
            assert len(srv._active_connections) == 1
            from sleap_connect.protocol_v1.server import TransportClosed

            with pytest.raises(TransportClosed):
                await asyncio.wait_for(iroh_tr.recv(), timeout=2.0)
            for _ in range(50):
                if len(srv._active_connections) == 0:
                    break
                await asyncio.sleep(0.02)
            assert len(srv._active_connections) == 0
        finally:
            await client_ep.close()
            await server_ep.close()
            serve_task.cancel()
            ws_server.close()
            await ws_server.wait_closed()

    async def test_loopback_ws_is_exempt_from_default_auth_timeout_for_local_pairing_approval(
        self, tmp_path
    ):
        """Loopback WS stays open past `auth_timeout` by default (for local `sleap2` approval),
        while remote iroh still enforces `auth_timeout` and frees its slot.
        """
        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        priv, node_id = _gen_client()
        ticket = pending.create(identity.node_id, [])

        # Default loopback_auth_timeout=None exempts loopback WS; remote iroh enforces 0.25s.
        srv = ProtocolV1Server(
            node_id=identity.node_id,
            sign_nonce=identity.sign,
            hello_timeout=2.0,
            auth_timeout=0.25,
            max_connections=4,
        )
        AuthMethods(srv, identity, trust, pending)

        async def _echo(params, conn):
            return {"ok": True}

        srv.register("test.echo", _echo)

        ws_server = await srv.serve("127.0.0.1", 0)
        port = ws_server.sockets[0].getsockname()[1]

        server_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal(), alpns=[ALPN])
        )
        for _ in range(100):
            if server_ep.addr().direct_addresses():
                break
            await asyncio.sleep(0.02)
        serve_task = asyncio.create_task(srv.serve_iroh(server_ep))
        client_ep = await iroh.Endpoint.bind(
            iroh.EndpointOptions(preset=iroh.preset_minimal())
        )
        try:
            # 1) Loopback WS completes hello and waits past auth_timeout=0.25s
            #    (simulating human approval of the local sleap2 card), then pairs cleanly.
            ws_local, h_local = await _ws_hello(port, node_id)
            await asyncio.sleep(0.45)
            sig = sign_nonce(priv, pair_claim_payload(h_local.nonce, ticket.secret))
            pair_res = await _ws_call(
                ws_local,
                1,
                "pair.claim",
                {"secret": ticket.secret, "node_id": node_id, "sig": sig},
            )
            assert pair_res.result == {}
            assert (await _ws_call(ws_local, 2, "test.echo")).result == {"ok": True}
            await ws_local.close()

            # 2) On the exact same server, remote iroh enforces auth_timeout=0.25s.
            iroh_conn = await client_ep.connect(server_ep.addr(), ALPN)
            iroh_tr = IrohStreamTransport(iroh_conn, await iroh_conn.open_bi())
            await iroh_tr.send(
                Hello(
                    proto={"min": 2, "max": 2},
                    agent={},
                    node_id=node_id,
                    nonce="iroh-still-enforced",
                ).to_json()
            )
            _ = parse_envelope(await iroh_tr.recv())
            from sleap_connect.protocol_v1.server import TransportClosed

            with pytest.raises(TransportClosed):
                await asyncio.wait_for(iroh_tr.recv(), timeout=2.0)
            for _ in range(50):
                if len(srv._active_connections) == 0:
                    break
                await asyncio.sleep(0.02)
            assert len(srv._active_connections) == 0
        finally:
            await client_ep.close()
            await server_ep.close()
            serve_task.cancel()
            ws_server.close()
            await ws_server.wait_closed()

    async def test_clients_leave_and_revocation_after_auth_timeout_close_once_with_4001_only(
        self, tmp_path
    ):
        """After authentication disarms `auth_deadline`, `clients.leave` or unpair revocation
        past the original timeout closes once with `(4001, 'auth.untrusted')`, never `4002`.
        """
        from sleap_connect.protocol_v1.server import Connection, TransportClosed

        class _SpyTransport:
            def __init__(self):
                self.inbound: asyncio.Queue[str | None] = asyncio.Queue()
                self.outbound: asyncio.Queue[str] = asyncio.Queue()
                self.close_calls: list[tuple[int, str]] = []

            async def send(self, data: str) -> None:
                await self.outbound.put(data)

            async def recv(self) -> str:
                item = await self.inbound.get()
                if item is None:
                    raise TransportClosed()
                return item

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.close_calls.append((code, reason))
                await self.inbound.put(None)

        identity = WorkerIdentity(tmp_path / "identity.json")
        trust = TrustStore(tmp_path / "devices.sqlite")
        pending = PendingPairings()
        srv = ProtocolV1Server(
            node_id=identity.node_id,
            sign_nonce=identity.sign,
            hello_timeout=2.0,
            auth_timeout=0.15,
        )
        AuthMethods(srv, identity, trust, pending)

        async def _echo(params, conn):
            return {"ok": True}

        srv.register("test.echo", _echo)

        async def _run_scenario(mode: str) -> None:
            priv, node_id = _gen_client()
            trust.add_trusted(node_id)
            spy = _SpyTransport()
            conn = Connection(spy, transport_kind="iroh", is_loopback=False)
            runner_task = asyncio.create_task(srv._run_connection_obj(conn))
            try:
                await spy.inbound.put(
                    Hello(
                        proto={"min": 2, "max": 2},
                        agent={},
                        node_id=node_id,
                        nonce=f"nonce-{mode}",
                    ).to_json()
                )
                server_hello = parse_envelope(
                    await asyncio.wait_for(spy.outbound.get(), timeout=2.0)
                )
                sig = sign_nonce(priv, client_auth_payload(server_hello.nonce))
                await spy.inbound.put(
                    Req(id=1, method="auth.prove", params={"sig": sig}).to_json()
                )
                auth_reply = parse_envelope(
                    await asyncio.wait_for(spy.outbound.get(), timeout=2.0)
                )
                assert auth_reply.result == {}

                # Sleep well past auth_timeout=0.15s before leaving / revoking.
                await asyncio.sleep(0.25)

                if mode == "leave":
                    await spy.inbound.put(Req(id=2, method="clients.leave").to_json())
                    leave_reply = parse_envelope(
                        await asyncio.wait_for(spy.outbound.get(), timeout=2.0)
                    )
                    assert leave_reply.result == {"removed": True}
                else:
                    trust.remove([node_id])
                    await spy.inbound.put(Req(id=2, method="test.echo").to_json())
                    rev_reply = parse_envelope(
                        await asyncio.wait_for(spy.outbound.get(), timeout=2.0)
                    )
                    assert rev_reply.error["code"] == "auth.untrusted"

                await asyncio.wait_for(runner_task, timeout=2.0)
                assert spy.close_calls == [(4001, "auth.untrusted")]
            finally:
                if not runner_task.done():
                    runner_task.cancel()

        await _run_scenario("leave")
        await _run_scenario("revoke")
