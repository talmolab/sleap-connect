"""Tests for the `worker.info` method."""

from sleap_connect.jobs.queue import JobQueue
from sleap_connect.protocol_v1 import worker_info
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.worker_info import WorkerInfoMethods

_FAKE_HARDWARE = {
    "gpu_model": "NVIDIA A40",
    "gpu_memory_mb": 46068,
    "gpu_count": 2,
    "cuda_version": "13.2",
    "sleap_nn_version": "0.3.3",
}


async def test_reports_hardware_and_live_busy_state(monkeypatch):
    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(_FAKE_HARDWARE))
    queue = JobQueue(max_concurrent=1)
    methods = WorkerInfoMethods(ProtocolV1Server(node_id="n"), queue)

    info = await methods.info({}, conn=None)
    assert {k: info[k] for k in _FAKE_HARDWARE} == _FAKE_HARDWARE
    assert info["busy"] is False
    assert {
        "shared_folders",
        "path_checks",
        "media_frame",
        "track_options_v2",
        "bbox_inference",
        "predict_options_v3",
    } <= set(info["features"])
    assert "predict_options_v3" in worker_info.FEATURES
    assert isinstance(info["worker_name"], str) and info["worker_name"]
    assert info["ephemeral"] is False

    async with queue.slot():
        assert (await methods.info({}, conn=None))["busy"] is True


async def test_reports_custom_worker_name_and_ephemeral_flag(monkeypatch):
    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(_FAKE_HARDWARE))
    methods = WorkerInfoMethods(
        ProtocolV1Server(node_id="n"),
        JobQueue(max_concurrent=1),
        worker_name="gpu-node-4 (SLURM 99)",
        ephemeral=True,
    )
    info = await methods.info({}, conn=None)
    assert info["worker_name"] == "gpu-node-4 (SLURM 99)"
    assert info["ephemeral"] is True


async def test_is_registered_on_the_server(monkeypatch):
    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(_FAKE_HARDWARE))
    server = ProtocolV1Server(node_id="n")
    WorkerInfoMethods(server, JobQueue())
    assert "worker.info" in server._methods


async def test_hardware_is_detected_once(monkeypatch):
    calls = []
    monkeypatch.setattr(
        worker_info, "_detect_hardware", lambda: calls.append(1) or dict(_FAKE_HARDWARE)
    )
    methods = WorkerInfoMethods(ProtocolV1Server(node_id="n"), JobQueue())
    await methods.info({}, conn=None)
    await methods.info({}, conn=None)
    assert calls == [1]


def test_detect_hardware_never_raises_without_a_gpu():
    hw = worker_info._detect_hardware()
    assert set(_FAKE_HARDWARE) <= set(hw)
    assert isinstance(hw["gpu_count"], int)


async def test_managed_lifecycle_serializes_and_blocks_remote_stop(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from sleap_connect.protocol_v1.errors import AUTH_FORBIDDEN, ProtocolError
    from sleap_connect.protocol_v1.worker_info import WorkerLifecycle

    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(_FAKE_HARDWARE))
    shutdown_calls = []

    async def _on_shutdown(cancel_jobs: bool) -> int:
        shutdown_calls.append(cancel_jobs)
        return 0

    lc = WorkerLifecycle(
        mode="managed",
        shutdown_policy="manual",
        network_scope="local",
    )
    methods = WorkerInfoMethods(
        ProtocolV1Server(node_id="n"),
        JobQueue(max_concurrent=1),
        worker_name="Desktop Mac",
        lifecycle=lc,
        on_shutdown_requested=_on_shutdown,
    )

    remote_conn = SimpleNamespace(peer_node_id="client-1", is_local_admin=False)
    info = await methods.info({}, conn=remote_conn)
    assert info["lifecycle"]["mode"] == "managed"
    assert info["lifecycle"]["shutdown_policy"] == "manual"
    assert info["lifecycle"]["remote_stop_allowed"] is False

    # Remote paired clients must NOT be allowed to stop a Desktop-managed worker.
    with pytest.raises(ProtocolError) as exc:
        await methods.shutdown({"cancel_jobs": False}, conn=remote_conn)
    assert exc.value.code == AUTH_FORBIDDEN
    assert shutdown_calls == []

    # Local admin (e.g. `sleap-connect stop --cancel-jobs`) is still allowed.
    local_admin = SimpleNamespace(peer_node_id="__local_admin__", is_local_admin=True)
    res = await methods.shutdown({"cancel_jobs": True}, conn=local_admin)
    assert res == {"stopping": True, "surviving_jobs": 0}
    assert shutdown_calls == [True]


async def test_advertises_track_options_v3_when_sleap_nn_has_mot_trackers(monkeypatch):
    hardware = {**_FAKE_HARDWARE, "sleap_nn_version": "0.4.0a2"}
    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(hardware))
    methods = WorkerInfoMethods(ProtocolV1Server(node_id="n"), JobQueue())
    assert "track_options_v3" in (await methods.info({}, conn=None))["features"]


async def test_no_track_options_v3_with_an_older_sleap_nn(monkeypatch):
    # _FAKE_HARDWARE has sleap-nn 0.3.3: no `--tracker`.
    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(_FAKE_HARDWARE))
    methods = WorkerInfoMethods(ProtocolV1Server(node_id="n"), JobQueue())
    features = (await methods.info({}, conn=None))["features"]
    assert "track_options_v3" not in features
    assert "track_options_v2" in features


def test_track_options_v3_version_gate():
    def has_v3(version):
        return "track_options_v3" in worker_info.worker_features(version)

    assert not has_v3("0.3.4")
    assert has_v3("0.3.5")
    assert has_v3("0.4.0a0")
    # An unreadable version isn't held back (sleap-nn then refuses what it
    # lacks with a usage error, never silently).
    assert has_v3("unknown")
    assert has_v3(None)
    assert "track_options_v3" not in worker_info.FEATURES
