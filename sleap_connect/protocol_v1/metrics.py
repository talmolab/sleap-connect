"""Forwards a training job's local ZMQ progress stream as job.metric/job.curve
protocol v2 events.

Connects to sleap-nn's local ZMQ progress stream (a PUB socket for control
commands such as Stop Early, and a SUB socket for progress updates) directly
via `pyzmq` — with zero WebRTC/`aiortc` dependency. Supports both
`tcp://127.0.0.1:<port>` (current sleap-nn) and POSIX `ipc://<path>` inside a
`0o700` directory.

Emits, rate-capped to `EMIT_INTERVAL_SECS`: one `job.epoch` per completed
epoch (persisted, so replaying a job's events rebuilds its epoch loss plot),
`job.curve` (batch-level loss, M4-downsampled, whole curve each time) and a
`job.metric` summary (ETA, best loss, validated wandb link).
"""

import asyncio
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, List, Optional, Tuple
from urllib.parse import urlparse

import zmq

# Rate cap for job.metric/job.curve emission — negligible bandwidth even over
# a deliberately tiny relay throttle (~1 KB/s).
EMIT_INTERVAL_SECS = 1.0

# M4 downsampling caps the WIRE payload at roughly this many points. Each
# bucket can contribute up to 4 points (first/min/max/last), so the bucket
# count is a quarter of the point budget.
MAX_CURVE_POINTS = 1000
MAX_CURVE_BUCKETS = MAX_CURVE_POINTS // 4

EmitFn = Callable[[str, dict], Awaitable[None]]


def validate_wandb_url(url: object) -> Optional[str]:
    """Return `url` if it is a safe HTTPS W&B URL, else None.

    Accepts `https://wandb.ai/...` and `https://*.wandb.ai/...` (plus an
    optional user-configured host via `$SLEAP_CONNECT_WANDB_HOST`, e.g. for
    self-hosted enterprise W&B). Rejects `javascript:`, `http://`, arbitrary
    third-party phishing domains, userinfo (`@`), and control characters.
    """
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned or len(cleaned) > 2048:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme != "https":
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    if host == "wandb.ai" or host.endswith(".wandb.ai"):
        return cleaned
    extra_host = os.environ.get("SLEAP_CONNECT_WANDB_HOST", "").strip().lower()
    if extra_host and host == extra_host:
        return cleaned
    return None


def make_ipc_addresses(data_dir: Path, job_id: str) -> Tuple[str, str]:
    """Return `(control_address, publish_address)` using `ipc://` in `data_dir` on POSIX.

    Creates `<data_dir>/zmq` with mode `0o700` so other local users on shared
    hosts cannot spoof progress events or send stop commands.
    """
    zmq_dir = Path(data_dir) / "zmq"
    zmq_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        try:
            os.chmod(zmq_dir, 0o700)
        except OSError:
            pass
    safe_id = "".join(c for c in job_id if c.isalnum() or c in "-_")[:40] or "job"
    ctrl = zmq_dir / f"{safe_id}.ctrl.sock"
    pub = zmq_dir / f"{safe_id}.pub.sock"
    return f"ipc://{ctrl}", f"ipc://{pub}"


def _finite_or_none(value) -> Optional[float]:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def epoch_event(epoch, train_loss, val_loss) -> dict:
    """A `job.epoch` event payload: one completed epoch's losses."""
    return {
        "epoch": int(epoch),
        "train_loss": _finite_or_none(train_loss),
        "val_loss": _finite_or_none(val_loss),
    }


def read_training_log_epochs(csv_path) -> List[dict]:
    """`job.epoch` payloads for every epoch in sleap-nn's `training_log.csv`.

    sleap-nn's `CSVLoggerCallback` writes one row per epoch (`epoch`,
    `train_loss`, `val_loss`, ...) into the run folder. A restarted worker
    uses this to backfill the epochs that finished while no worker was
    listening to the job's ZMQ stream.
    """
    import csv

    epochs = []
    try:
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    epoch = int(float(row["epoch"]))
                except (KeyError, TypeError, ValueError):
                    continue
                epochs.append(
                    epoch_event(
                        epoch,
                        _to_float(row.get("train_loss")),
                        _to_float(row.get("val_loss")),
                    )
                )
    except FileNotFoundError:
        pass
    return epochs


def _to_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def downsample_m4(
    points: List[Tuple[float, float]], max_buckets: int = MAX_CURVE_BUCKETS
) -> List[Tuple[float, float]]:
    """M4 (min/max/first/last-per-bucket) downsampling of an (x, y) series.

    Visually lossless compared to naive decimation or reservoir sampling —
    every bucket keeps its own min and max y value, so a real loss spike
    always survives.

    Args:
        points: (x, y) pairs, already sorted by non-decreasing x.
        max_buckets: Upper bound on the number of x-buckets.

    Returns:
        A subset of `points` (each returned point is one of the originals,
        never interpolated), no more than `max_buckets * 4` of them.
    """
    if max_buckets <= 0 or len(points) <= max_buckets * 4:
        return list(points)

    x0 = points[0][0]
    x1 = points[-1][0]
    span = x1 - x0
    if span <= 0:
        lo = min(points, key=lambda p: p[1])
        hi = max(points, key=lambda p: p[1])
        out = {points[0], points[-1], lo, hi}
        return sorted(out, key=lambda p: p[1])

    bucket_width = span / max_buckets
    out: List[Tuple[float, float]] = []
    current_bucket = 0
    bucket: List[Tuple[float, float]] = []

    def flush(pts: List[Tuple[float, float]]) -> None:
        if not pts:
            return
        first, last = pts[0], pts[-1]
        lo = min(pts, key=lambda p: p[1])
        hi = max(pts, key=lambda p: p[1])
        seen = set()
        for p in sorted((first, lo, hi, last), key=lambda p: p[0]):
            if p not in seen:
                seen.add(p)
                out.append(p)

    for p in points:
        idx = min(int((p[0] - x0) / bucket_width), max_buckets - 1)
        if idx != current_bucket and bucket:
            flush(bucket)
            bucket = []
            current_bucket = idx
        bucket.append(p)
    flush(bucket)
    return out


class _ZmqProgressReporter:
    """Minimal self-contained ZMQ PUB/SUB listener for training jobs.

    Replaces the legacy `aiortc`-coupled `ProgressReporter` with pure
    stdlib + `pyzmq`. Handles `ipc://` socket permissions (`0o600`) and
    stale socket cleanup on POSIX.
    """

    def __init__(self, control_address: str, progress_address: str):
        self.control_address = control_address
        self.progress_address = progress_address
        self.context: Optional[zmq.Context] = None
        self.ctrl_socket: Optional[zmq.Socket] = None
        self.progress_socket: Optional[zmq.Socket] = None
        self.listener_task: Optional[asyncio.Task] = None
        self.running = False

    def _prepare_ipc_bind(self, address: str) -> Optional[Path]:
        if not address.startswith("ipc://"):
            return None
        sock_path = Path(address[len("ipc://") :])
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                os.chmod(sock_path.parent, 0o700)
            except OSError:
                pass
        try:
            sock_path.unlink(missing_ok=True)
        except OSError:
            pass
        return sock_path

    def _secure_ipc_socket(self, sock_path: Optional[Path]) -> None:
        if sock_path is not None and sys.platform != "win32":
            try:
                os.chmod(sock_path, 0o600)
            except OSError:
                pass

    def start_control_socket(self) -> None:
        if self.context is None:
            self.context = zmq.Context()
        sock_path = self._prepare_ipc_bind(self.control_address)
        sock = self.context.socket(zmq.PUB)
        sock.bind(self.control_address)
        self._secure_ipc_socket(sock_path)
        self.ctrl_socket = sock

    def send_control_message(self, message: str) -> None:
        if self.ctrl_socket is not None:
            self.ctrl_socket.send_string(message)

    async def _listen_loop(self, on_message: Callable[[str], None]) -> None:
        if self.context is None:
            self.context = zmq.Context()
        sock_path = self._prepare_ipc_bind(self.progress_address)
        sock = self.context.socket(zmq.SUB)
        sock.bind(self.progress_address)
        self._secure_ipc_socket(sock_path)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.progress_socket = sock
        self.running = True
        loop = asyncio.get_running_loop()

        def recv_all() -> List[str]:
            messages: List[str] = []
            try:
                while True:
                    messages.append(sock.recv_string(flags=zmq.NOBLOCK))
            except zmq.Again:
                pass
            return messages

        while self.running:
            msgs = await loop.run_in_executor(None, recv_all)
            for msg in msgs:
                try:
                    on_message(msg)
                except Exception as e:
                    logging.error("[metrics] Failed to process ZMQ progress: %s", e)
            await asyncio.sleep(0.05)

    def start_progress_listener_task(
        self, on_message: Callable[[str], None]
    ) -> asyncio.Task:
        self.listener_task = asyncio.create_task(self._listen_loop(on_message))
        return self.listener_task

    async def async_cleanup(self) -> None:
        self.running = False
        if self.listener_task and not self.listener_task.done():
            self.listener_task.cancel()
            await asyncio.wait({self.listener_task}, timeout=2.0)

        if self.ctrl_socket is not None:
            self.ctrl_socket.setsockopt(zmq.LINGER, 0)
            self.ctrl_socket.close()
            self.ctrl_socket = None

        if self.progress_socket is not None:
            self.progress_socket.setsockopt(zmq.LINGER, 0)
            self.progress_socket.close()
            self.progress_socket = None

        if self.context is not None:
            self.context.term()
            self.context = None

        for addr in (self.control_address, self.progress_address):
            if addr.startswith("ipc://"):
                try:
                    Path(addr[len("ipc://") :]).unlink(missing_ok=True)
                except OSError:
                    pass


@dataclass
class _MetricsState:
    epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    latest_train_loss: Optional[float] = None
    latest_val_loss: Optional[float] = None
    best_loss: Optional[float] = None
    wandb_url: Optional[str] = None
    eta_seconds: Optional[float] = None
    curve: List[Tuple[float, float]] = field(default_factory=list)
    pending_epochs: List[dict] = field(default_factory=list)
    dirty: bool = False
    _epoch_started_at: Optional[float] = None
    _epoch_durations: List[float] = field(default_factory=list)


class JobMetricsConsumer:
    """Subscribes to one training job's ZMQ progress stream and emits
    rate-capped `job.metric`/`job.curve` protocol events for it.
    """

    def __init__(
        self,
        control_port: Optional[int] = None,
        publish_port: Optional[int] = None,
        emit: EmitFn = None,  # type: ignore[assignment]
        total_epochs: Optional[int] = None,
        emit_interval: float = EMIT_INTERVAL_SECS,
        *,
        control_address: Optional[str] = None,
        publish_address: Optional[str] = None,
    ):
        ctrl_addr = control_address or f"tcp://127.0.0.1:{control_port}"
        pub_addr = publish_address or f"tcp://127.0.0.1:{publish_port}"
        self._reporter = _ZmqProgressReporter(
            control_address=ctrl_addr,
            progress_address=pub_addr,
        )
        self._emit = emit
        self._state = _MetricsState(total_epochs=total_epochs)
        self._step = 0.0
        self._emit_interval = emit_interval
        self._emit_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        """Bind the ZMQ sockets and start draining + emitting in the background."""
        self._reporter.start_control_socket()
        self._reporter.start_progress_listener_task(self._on_raw_message)
        self._emit_task = asyncio.create_task(self._emit_loop())

    def request_training_stop(self) -> bool:
        """Ask sleap-nn to stop training early, as local Stop Early does."""
        if self._reporter.ctrl_socket is None:
            return False
        self._reporter.send_control_message(json.dumps({"command": "stop"}))
        return True

    async def stop(self) -> None:
        """Stop the emit loop and tear down the ZMQ sockets."""
        if self._emit_task is not None and not self._emit_task.done():
            self._emit_task.cancel()
            try:
                await self._emit_task
            except asyncio.CancelledError:
                pass
        await self._reporter.async_cleanup()

    def _on_raw_message(self, msg: str) -> None:
        if msg.startswith("PROGRESS_REPORT::"):
            msg = msg[len("PROGRESS_REPORT::") :]
        try:
            data = json.loads(msg)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(data, dict):
            return

        event = data.get("event")
        payload = data
        if event is None and isinstance(data.get("py_dict"), dict):
            payload = data["py_dict"]
            event = payload.get("event")

        if event == "train_begin":
            url = validate_wandb_url(payload.get("wandb_url"))
            if url:
                self._state.wandb_url = url
                self._state.dirty = True
            return

        if event == "epoch_end":
            self._record_epoch_end(payload)
            return

        if event == "batch_end":
            logs = payload.get("logs") or {}
            loss = logs.get("loss", logs.get("train/loss"))
            if isinstance(loss, (int, float)) and not isinstance(loss, bool):
                self._step += 1.0
                self._state.curve.append((self._step, float(loss)))
                self._state.dirty = True
            return

    def _record_epoch_end(self, payload: dict) -> None:
        import time

        epoch = payload.get("epoch")
        logs = payload.get("logs") or {}
        train_loss = logs.get("train/loss", logs.get("loss"))
        val_loss = logs.get("val/loss")

        now = time.monotonic()
        if self._state._epoch_started_at is not None:
            self._state._epoch_durations.append(now - self._state._epoch_started_at)
            self._state._epoch_durations = self._state._epoch_durations[-5:]
        self._state._epoch_started_at = now

        if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
            self._state.epoch = int(epoch)
        if isinstance(train_loss, (int, float)) and not isinstance(train_loss, bool):
            self._state.latest_train_loss = float(train_loss)
            if self._state.best_loss is None or train_loss < self._state.best_loss:
                self._state.best_loss = float(train_loss)
        if isinstance(val_loss, (int, float)) and not isinstance(val_loss, bool):
            self._state.latest_val_loss = float(val_loss)
        if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
            self._state.pending_epochs.append(epoch_event(epoch, train_loss, val_loss))

        self._state.eta_seconds = self._estimate_eta()
        self._state.dirty = True

    def _estimate_eta(self) -> Optional[float]:
        durations = self._state._epoch_durations
        total = self._state.total_epochs
        epoch = self._state.epoch
        if not durations or total is None or epoch is None:
            return None
        remaining = total - (epoch + 1)
        if remaining <= 0:
            return 0.0
        avg = sum(durations) / len(durations)
        return avg * remaining

    async def _emit_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._emit_interval)
                if not self._state.dirty:
                    continue
                self._state.dirty = False
                await self._emit_metric_and_curve()
        except asyncio.CancelledError:
            if self._state.dirty:
                self._state.dirty = False
                await self._emit_metric_and_curve()
            raise

    async def _emit_metric_and_curve(self) -> None:
        s = self._state
        try:
            pending, s.pending_epochs = s.pending_epochs, []
            for ev in pending:
                await self._emit("job.epoch", ev)
            await self._emit(
                "job.metric",
                {
                    "epoch": s.epoch,
                    "total_epochs": s.total_epochs,
                    "latest_train_loss": s.latest_train_loss,
                    "latest_val_loss": s.latest_val_loss,
                    "best_loss": s.best_loss,
                    "wandb_url": s.wandb_url,
                    "eta_seconds": s.eta_seconds,
                },
            )
            curve = downsample_m4(s.curve)
            await self._emit(
                "job.curve",
                {"points": [{"x": x, "y": y} for x, y in curve]},
            )
        except Exception:
            logging.exception("[metrics] Failed to emit job.metric/job.curve")
