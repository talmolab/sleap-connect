"""Tests for the `worker.info` method."""

import pytest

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


async def test_advertises_predict_options_v4(monkeypatch):
    monkeypatch.setattr(worker_info, "_detect_hardware", lambda: dict(_FAKE_HARDWARE))
    methods = WorkerInfoMethods(ProtocolV1Server(node_id="n"), JobQueue())
    assert "predict_options_v4" in (await methods.info({}, conn=None))["features"]


def _fake_nvidia_smi(compute_cap_out):
    """A `_run` that answers the nvidia-smi queries `_detect_gpus` makes."""

    def run(cmd):
        if cmd[0] != "nvidia-smi":
            return None
        if cmd[1:] == ["--query-gpu=compute_cap", "--format=csv,noheader"]:
            return compute_cap_out
        if len(cmd) > 1 and cmd[1].startswith("--query-gpu=name"):
            return "NVIDIA RTX PRO 6000, 97887\nNVIDIA RTX PRO 6000, 97887\n"
        return "| NVIDIA-SMI 580.0   Driver Version: 580.0   CUDA Version: 13.0 |"

    return run


def test_reports_compute_capability_from_nvidia_smi(monkeypatch):
    monkeypatch.setattr(worker_info, "_run", _fake_nvidia_smi("12.0\n12.0\n"))
    gpus = worker_info._detect_gpus()
    assert gpus["gpu_compute_capability"] == "12.0"
    assert gpus["gpu_count"] == 2
    assert gpus["cuda_version"] == "13.0"


def test_old_driver_without_compute_cap_keeps_the_gpu(monkeypatch):
    # Drivers before R510 reject the field: the query fails (None).
    monkeypatch.setattr(worker_info, "_run", _fake_nvidia_smi(None))
    monkeypatch.setattr(worker_info, "_torch_compute_capability", lambda: None)
    gpus = worker_info._detect_gpus()
    assert gpus["gpu_model"] == "NVIDIA RTX PRO 6000"
    assert "gpu_compute_capability" not in gpus


def test_garbage_compute_cap_falls_back_to_torch(monkeypatch):
    monkeypatch.setattr(worker_info, "_run", _fake_nvidia_smi("[N/A]\n"))
    monkeypatch.setattr(worker_info, "_torch_compute_capability", lambda: "8.6")
    assert worker_info._detect_gpus()["gpu_compute_capability"] == "8.6"


def test_detect_hardware_passes_hf_login_through(monkeypatch):
    monkeypatch.setattr(
        worker_info,
        "probe_sleap_nn_metadata",
        lambda: {"sleap_nn_version": "0.4.0a5", "hf_logged_in": False},
    )
    monkeypatch.setattr(worker_info, "_detect_gpus", lambda: {"gpu_count": 0})
    assert worker_info._detect_hardware()["hf_logged_in"] is False


@pytest.mark.parametrize("meta", [{}, {"hf_logged_in": None}, {"hf_logged_in": "yes"}])
def test_detect_hardware_leaves_unknown_hf_login_out(monkeypatch, meta):
    monkeypatch.setattr(
        worker_info,
        "probe_sleap_nn_metadata",
        lambda: {"sleap_nn_version": "0.4.0a5", **meta},
    )
    monkeypatch.setattr(worker_info, "_detect_gpus", lambda: {"gpu_count": 0})
    assert "hf_logged_in" not in worker_info._detect_hardware()
