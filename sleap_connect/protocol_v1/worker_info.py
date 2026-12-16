"""The `worker.info` and `worker.shutdown` RPC handlers.

Reports hardware, busy state, features, and the Protocol v2 `lifecycle` object
(mode, started_at, shutdown_policy, idle/max-lifetime timestamps, network_scope,
relay_host, active_clients_count, remote_stop_allowed), and handles gated
remote/local shutdown requests (`worker.shutdown`).
"""

import asyncio
import importlib.metadata
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlsplit

from sleap_connect.jobs.queue import JobQueue
from sleap_connect.jobs.sleap_nn import (
    probe_sleap_nn_metadata,
    sleap_nn_command,
    sleap_nn_supports_mot_trackers,
)
from sleap_connect.protocol_v1.errors import (
    AUTH_FORBIDDEN,
    JOB_SPEC_INVALID,
    ProtocolError,
)
from sleap_connect.protocol_v1.server import Connection, ProtocolV1Server

_TIMEOUT_SECS = 10
_SUBPROCESS_KWARGS: dict = (
    {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
)


def _run(cmd: List[str]) -> Optional[str]:
    """`cmd`'s stdout, or None if it is missing, fails or times out."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECS,
            check=True,
            **_SUBPROCESS_KWARGS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


_COMPUTE_CAP_RE = re.compile(r"^\d+\.\d+$")


def _nvidia_smi_compute_capability() -> Optional[str]:
    """The first GPU's compute capability ("8.6") from nvidia-smi, or None.

    Its own query: drivers older than R510 don't know `compute_cap` and
    reject the whole query, which must not hide the GPU itself.
    """
    out = _run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
    if not out:
        return None
    first = out.strip().splitlines()[0].strip() if out.strip() else ""
    return first if _COMPUTE_CAP_RE.match(first) else None


def _torch_compute_capability() -> Optional[str]:
    """The first GPU's compute capability from this Python's torch, or None."""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"{major}.{minor}"
    except Exception:
        pass
    return None


def _detect_gpus() -> Dict[str, Any]:
    """GPU model, per-GPU memory, count, CUDA version and compute capability.

    `gpu_compute_capability` (e.g. "8.6", "10.0") is left out when unknown:
    bf16 is fast from 8.0 (Ampere), MXFP8/NVFP4 TensorRT engines need 10.0
    (Blackwell).
    """
    rows = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if rows:
        gpus = [r.split(",") for r in rows.strip().splitlines() if r.strip()]
        header = _run(["nvidia-smi"]) or ""
        cuda = re.search(r"CUDA Version:\s*([\d.]+)", header)
        result = {
            "gpu_model": gpus[0][0].strip(),
            "gpu_memory_mb": int(float(gpus[0][1])) if len(gpus[0]) > 1 else 0,
            "gpu_count": len(gpus),
            "cuda_version": cuda.group(1) if cuda else "unknown",
        }
        capability = _nvidia_smi_compute_capability() or _torch_compute_capability()
        if capability:
            result["gpu_compute_capability"] = capability
        return result
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "gpu_model": props.name,
                "gpu_memory_mb": props.total_memory // (1024 * 1024),
                "gpu_count": torch.cuda.device_count(),
                "cuda_version": torch.version.cuda or "unknown",
                "gpu_compute_capability": f"{props.major}.{props.minor}",
            }
    except Exception:
        pass
    return {
        "gpu_model": "CPU",
        "gpu_memory_mb": 0,
        "gpu_count": 0,
        "cuda_version": "N/A",
    }


def _detect_sleap_nn_version() -> str:
    out = _run([sleap_nn_command(), "--version"])
    if out:
        match = re.search(r"(\d+\.\d+[\w.+-]*)", out)
        if match:
            return match.group(1)
    try:
        return importlib.metadata.version("sleap-nn")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _detect_hardware() -> Dict[str, Any]:
    """Everything `worker.info` reports that doesn't change while serving."""
    meta = probe_sleap_nn_metadata()
    nn_ver = meta.get("sleap_nn_version") or _detect_sleap_nn_version()
    result: Dict[str, Any] = {**_detect_gpus(), "sleap_nn_version": nn_ver}
    if meta.get("sleap_io_version"):
        result["sleap_io_version"] = meta["sleap_io_version"]
    if isinstance(meta.get("extras"), dict):
        result["sleap_nn_extras"] = meta["extras"]
    # Whether sleap-nn's environment has a Hugging Face token (gated models);
    # left out when it can't tell (no huggingface_hub, or an older probe).
    if isinstance(meta.get("hf_logged_in"), bool):
        result["hf_logged_in"] = meta["hf_logged_in"]
    return result


def relay_host_from_url(url: Optional[str]) -> Optional[str]:
    """Extract the hostname from a relay URL (or None)."""
    if not url:
        return None
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


@dataclass
class WorkerLifecycle:
    """Mutable runtime lifecycle state surfaced in `worker.info.lifecycle`.

    Matches Wave 1 / Wave 2 contract:
    `mode`: `"foreground" | "background" | "ephemeral" | "managed"`
    `shutdown_policy`: `"manual" | "until_jobs_done" | "idle_timeout" | "persistent"`
    `network_scope`: `"local" | "lan" | "remote"`
    """

    mode: str = "foreground"
    started_at: float = field(default_factory=time.time)
    shutdown_policy: str = "manual"
    idle_timeout_secs: Optional[float] = None
    idle_shutdown_at: Optional[float] = None
    max_lifetime_at: Optional[float] = None
    network_scope: str = "local"
    relay_host: Optional[str] = None
    allow_remote_stop: Optional[bool] = None

    def is_remote_stop_allowed(
        self, paired_devices_count: int, *, ephemeral: bool = False
    ) -> bool:
        """Compute `remote_stop_allowed` per Wave 1 / Wave 2 contract.

        True for:
        - Explicit `--allow-remote-stop` (`allow_remote_stop=True`)
        - `--ephemeral` workers
        - Single-client (`paired_devices_count <= 1`) finite-TTL background or
          foreground workers (`shutdown_policy != "persistent"`)
        False for:
        - Explicit `allow_remote_stop=False`
        - Desktop-supervised `--managed` workers (`mode == "managed"`)
        - Shared multi-client workers (`paired_devices_count > 1`)
        - `--persistent` workers (unless explicitly opted in via `allow_remote_stop=True`)
        """
        if self.allow_remote_stop is not None:
            return bool(self.allow_remote_stop)
        if self.mode == "managed":
            return False
        if ephemeral or self.mode == "ephemeral":
            return True
        if self.shutdown_policy == "persistent":
            return False
        return paired_devices_count <= 1

    def to_dict(
        self,
        *,
        active_clients_count: int,
        paired_devices_count: int,
        ephemeral: bool = False,
        relay_host_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "started_at": self.started_at,
            "shutdown_policy": self.shutdown_policy,
            "idle_timeout_secs": self.idle_timeout_secs,
            "idle_shutdown_at": self.idle_shutdown_at,
            "max_lifetime_at": self.max_lifetime_at,
            "network_scope": self.network_scope,
            "relay_host": (
                relay_host_override
                if relay_host_override is not None
                else self.relay_host
            ),
            "active_clients_count": active_clients_count,
            "remote_stop_allowed": self.is_remote_stop_allowed(
                paired_devices_count, ephemeral=ephemeral
            ),
        }


FEATURES = [
    "shared_folders",
    "path_checks",
    "sleap_outputs",
    "output_dir",
    "media_frame",
    "track_options_v2",
    "labels_url",
    "lifecycle",
    "worker_shutdown",
    "blob_tokens",
    # Inference on box-detector models runs `sleap-nn predict` (`track`
    # refuses them), so clients may send box models' inference here.
    "bbox_inference",
    # Inference post-processing options added in sleap-nn 0.4 (`bbox_vis_beta`,
    # `probpose_threshold`, `chirality_view`, `pose_nms_oks_threshold`,
    # `pose_nms_box_iou`).
    "predict_options_v3",
    # Box inference options from sleap-nn 0.4 predict: `rescore_threshold`,
    # `max_height` / `max_width` (a box detector's input size) and
    # `trim_instances: false`. Workers without this drop those fields.
    "predict_options_v4",
    # `pair.check`: a client can ask, before pairing, whether this worker holds
    # its pairing secret (also announced in `hello.features`).
    "pair_check",
]

# This worker applies a `TrackJobSpec`'s MOT tracker names and options,
# `link_tracklets` and the classic tracker's `candidates_method`,
# `oks_stddev`, `appearance_weight` and `euclidean_scale` (see
# `sleap_connect.jobs.spec`). Advertised only when its sleap-nn takes them
# all (>= 0.3.5, or a version it can't read).
TRACK_OPTIONS_V3 = "track_options_v3"


def worker_features(sleap_nn_version: Optional[str]) -> List[str]:
    """The `worker.info` features, given the worker's sleap-nn version."""
    features = list(FEATURES)
    version = None if sleap_nn_version == "unknown" else sleap_nn_version
    if sleap_nn_supports_mot_trackers(version):
        features.append(TRACK_OPTIONS_V3)
    return features


class WorkerInfoMethods:
    """Registers `worker.info` and `worker.shutdown` on a server."""

    def __init__(
        self,
        server: ProtocolV1Server,
        queue: JobQueue,
        *,
        worker_name: Optional[str] = None,
        ephemeral: bool = False,
        lifecycle: Optional[WorkerLifecycle] = None,
        trust_store: Optional[object] = None,
        get_relay_host: Optional[Callable[[], Optional[str]]] = None,
        on_shutdown_requested: Optional[Callable[[bool], Awaitable[int]]] = None,
        get_active_jobs: Optional[Callable[[], Awaitable[List[Any]]]] = None,
    ):
        self._server = server
        self._queue = queue
        self._worker_name = worker_name or socket.gethostname()
        self._ephemeral = ephemeral
        self._lifecycle = lifecycle or WorkerLifecycle(
            mode="ephemeral" if ephemeral else "foreground"
        )
        self._trust_store = trust_store
        self._get_relay_host = get_relay_host
        self._on_shutdown_requested = on_shutdown_requested
        self._get_active_jobs = get_active_jobs
        self._hardware: Optional[Dict[str, Any]] = None
        self._lock = asyncio.Lock()
        server.register("worker.info", self.info)
        server.register("worker.shutdown", self.shutdown)

    def _paired_count(self) -> int:
        if self._trust_store is None:
            return 0
        try:
            return len(self._trust_store.list_devices())
        except Exception:
            return 0

    async def info(self, params: dict, conn: Connection) -> dict:
        """Handle `worker.info`."""
        async with self._lock:
            if self._hardware is None:
                self._hardware = await asyncio.to_thread(_detect_hardware)
        relay_host = (
            self._get_relay_host() if self._get_relay_host is not None else None
        )
        lifecycle_dict = self._lifecycle.to_dict(
            active_clients_count=self._server.active_clients_count,
            paired_devices_count=self._paired_count(),
            ephemeral=self._ephemeral,
            relay_host_override=relay_host,
        )
        return {
            **self._hardware,
            "busy": self._queue.running > 0,
            "features": worker_features(self._hardware.get("sleap_nn_version")),
            "worker_name": self._worker_name,
            "ephemeral": self._ephemeral,
            "lifecycle": lifecycle_dict,
        }

    async def shutdown(self, params: dict, conn: Connection) -> dict:
        """Handle `worker.shutdown` RPC (gated by `remote_stop_allowed`)."""
        cancel_jobs = params.get("cancel_jobs", False)
        if not isinstance(cancel_jobs, bool):
            raise ProtocolError(JOB_SPEC_INVALID, "cancel_jobs must be a boolean")

        if not conn.is_local_admin:
            allowed = self._lifecycle.is_remote_stop_allowed(
                self._paired_count(), ephemeral=self._ephemeral
            )
            if not allowed:
                raise ProtocolError(
                    AUTH_FORBIDDEN,
                    "Remote shutdown is disabled for this worker. "
                    "Stop it from the host terminal with 'sleap-connect stop'.",
                )

            if cancel_jobs and self._get_active_jobs is not None:
                active = await self._get_active_jobs()
                for job in active:
                    owner = getattr(job, "submitted_by", None)
                    if owner and owner != conn.peer_node_id:
                        raise ProtocolError(
                            AUTH_FORBIDDEN,
                            "Cannot cancel jobs submitted by another paired device.",
                        )

        if self._on_shutdown_requested is not None:
            surviving = await self._on_shutdown_requested(cancel_jobs)
        else:
            surviving = self._queue.running + self._queue.waiting

        return {"stopping": True, "surviving_jobs": int(surviving)}
