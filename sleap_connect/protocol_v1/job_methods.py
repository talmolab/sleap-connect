"""Job-lifecycle method handlers for the protocol v1 server.

Wires the SQLite job store, detached execution + reattach, and the job
queue into the wire protocol: `jobs.submit`, `jobs.cancel`, `jobs.status`,
`jobs.list`, `jobs.subscribe`. Also registers `fs.mounts`/`fs.list`/`fs.stat`/
`fs.read` when a `FileManager` is supplied, since that underlying capability
already exists and wiring it up is cheap.

Forwards sleap-nn's ZMQ epoch/loss stream as rate-capped `job.metric`/
`job.curve` events for training jobs (opt-in via `metrics_ports`, since every
existing caller of this class — tests especially — shouldn't suddenly start
binding real ZMQ sockets); see `sleap_connect.protocol_v1.metrics`.
"""

import asyncio
import base64
import binascii
import copy
import json
import logging
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from sleap_connect.jobs.builder import (
    DEFAULT_ZMQ_PORTS,
    CommandBuilder,
    UnsupportedJobError,
)
from sleap_connect.jobs.process import (
    is_alive,
    read_exit_code,
    send_cancel_signal,
    send_stop_signal,
    spawn_detached,
)
from sleap_connect.jobs.queue import JobQueue
from sleap_connect.jobs.spec import TrackJobSpec, TrainJobSpec, parse_job_spec
from sleap_connect.jobs.store import TERMINAL_STATES, JobRecord, JobStore
from sleap_connect.protocol_v1.blobs import (
    BlobIndex,
    chunk_hashes_commitment,
    compute_chunk_hashes,
    hash_file,
)
from sleap_connect.protocol_v1 import managed
from sleap_connect.protocol_v1.envelope import Event
from sleap_connect.protocol_v1.errors import (
    JOB_ACTIVE,
    JOB_NOT_FOUND,
    JOB_SPEC_INVALID,
    ProtocolError,
)
from sleap_connect.jobs.ports import choose_zmq_ports
from sleap_connect.protocol_v1.job_paths import (
    JobPathPolicy,
    config_sets_cache_dir,
    run_name_escapes,
    validate_training_yaml,
)
from sleap_connect.protocol_v1.labels_fetch import (
    URL_CACHE_DIR_NAME,
    LabelsDownloadCanceled,
    fetch_labels_url,
    redact_labels_url,
    validate_labels_url,
)
from sleap_connect.protocol_v1.metrics import (
    JobMetricsConsumer,
    read_training_log_epochs,
)
from sleap_connect.protocol_v1.outputs import (
    bare_run_name,
    predictions_path,
    read_model_dir,
    run_name_for,
    train_output_root,
    write_outputs_record,
)
from sleap_connect.protocol_v1.server import Connection, ProtocolV1Server

# The line sleap-nn's track CLI prints on completion, e.g.
# "Predictions output path: /data/video.predictions.slp" — mirrors the
# legacy worker's job_executor.py capture (grep for it there for the
# original, since-verified-in-production wording this must keep matching).
_OUTPUT_PATH_MARKER = "Predictions output path:"

# How often to poll a job's log file for new lines. Polling (rather than an
# OS-level file-watch) is deliberate: it's portable across platforms with no
# extra dependency, and job.log traffic is inherently low-frequency (line-
# buffered subprocess output, not the high-rate ZMQ batch_end stream).
_LOG_POLL_INTERVAL_SECS = 0.5

# How often an in-place progress bar's current state (a tqdm `\r` redraw) is
# sent as a `job.log` `progress` event. tqdm redraws many times a second;
# forwarding every redraw is what flooded clients' logs.
_PROGRESS_EMIT_INTERVAL_SECS = 1.0


# CSI (ESC [ ... final byte) and OSC (ESC ] ... BEL/ST) sequences, as emitted
# by rich/tqdm progress output. They render invisibly but end up in copied logs.
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def _visible_text(raw: str) -> str:
    """What a terminal shows for `raw`: its last non-empty `\r` segment."""
    raw = _ANSI_RE.sub("", raw)
    for segment in reversed(raw.split("\r")):
        segment = segment.rstrip()
        if segment:
            return segment
    return ""


def generate_job_id() -> str:
    """Generate a short, worker-assigned, URL-safe job identifier."""
    return f"job_{secrets.token_urlsafe(9)}"


class JobMethods:
    """Registers jobs.* (and, optionally, fs.mounts/fs.list) on a server."""

    def __init__(
        self,
        server: ProtocolV1Server,
        store: JobStore,
        queue: JobQueue,
        log_dir: Path,
        file_manager: Optional[object] = None,
        command_builder: Optional[object] = None,
        blob_index: Optional[BlobIndex] = None,
        metrics_ports: Optional[Dict[str, int]] = None,
        check_paths: bool = False,
        *,
        extra_excluded_dirs: Sequence[Path] = (),
        url_cache_dir: Optional[Path] = None,
        allowed_labels_domains: Optional[Sequence[str]] = None,
        on_job_event: Optional[Callable[[str, str], None]] = None,
        gpu_hold: Optional[Callable[[], bool]] = None,
    ):
        self.server = server
        self.store = store
        self.queue = queue
        self.log_dir = Path(log_dir)
        self.runs_dir = self.log_dir.parent / "job-runs"
        self.url_cache_dir = (
            Path(url_cache_dir)
            if url_cache_dir is not None
            else (self.log_dir.parent / URL_CACHE_DIR_NAME)
        )
        self._allowed_labels_domains = (
            list(allowed_labels_domains) if allowed_labels_domains else None
        )
        self._on_job_event = on_job_event
        # `serve --managed`: True while SLEAP Desktop runs a job of its own on
        # this computer's GPU. Queued jobs don't start until it clears.
        self._gpu_hold = gpu_hold
        # Jobs at the head of the queue, held back by `_gpu_hold`.
        self._held: set = set()
        self.file_manager = file_manager
        excluded = [*extra_excluded_dirs, self.url_cache_dir]
        self.path_policy: Optional[JobPathPolicy] = (
            JobPathPolicy(
                lambda: [m.path for m in getattr(file_manager, "mounts", [])],
                self.runs_dir,
                data_dir=self.log_dir.parent,
                extra_excluded_dirs=excluded,
            )
            if check_paths
            else None
        )
        self.blob_index = blob_index
        self.metrics_ports = metrics_ports
        self._builder = (
            command_builder if command_builder is not None else CommandBuilder()
        )
        # Tracks each job's background execution task, so a graceful worker
        # shutdown (or a test) can wait for one to genuinely finish —
        # including its trailing event emits — rather than just polling the
        # store for a terminal state, which races with those emits still
        # landing.
        self._tasks: Dict[str, asyncio.Task] = {}
        # Jobs waiting for a queue slot, in arrival order (the queue is FIFO),
        # so clients can show "#2 in line".
        self._waiting: List[str] = []
        # Cancels that arrived before the job's process existed (queued, or
        # between "running" and spawn): honored before spawning, or signalled
        # right after it if the request landed mid-spawn. mode: "stop"/"cancel".
        self._cancel_requested: Dict[str, str] = {}
        # Running train jobs' metrics consumers, whose controller socket is
        # how jobs.cancel mode "stop" reaches sleap-nn.
        self._metrics_consumers: Dict[str, JobMetricsConsumer] = {}
        # Running jobs a client asked to end ("stop"/"cancel"), so `_finish`
        # records a nonzero exit as canceled rather than failed.
        self._end_requested: Dict[str, str] = {}
        # Jobs `reattach_all` found lost in a restart (see `resume_queued`).
        self._lost_at_restart: List[str] = []
        # Serializes the "are all of this run's siblings completed yet, and
        # has one of them already chained post-inference?" check-and-act in
        # `_chain_post_inference`, keyed by run id (or job id for a run-less
        # single job). Today's `JobQueue` happens to fully serialize job
        # execution (including `_finish`) since `max_concurrent` is always 1
        # in production, but that's a queue capacity decision, not something
        # this correctness guarantee should depend on — see
        # `_chain_post_inference`'s docstring.
        self._run_chain_locks: Dict[str, asyncio.Lock] = {}
        # In-memory-only HTTP headers for `TrainJobSpec.labels_url` (e.g.
        # private SLEAP Share bearer tokens). Stripped before persisting the
        # spec to SQLite and dropped as soon as the job finishes.
        self._url_headers: Dict[str, Dict[str, str]] = {}

        server.register("jobs.submit", self.submit)
        server.register("jobs.cancel", self.cancel)
        server.register("jobs.status", self.status)
        server.register("jobs.list", self.list_jobs)
        server.register("jobs.subscribe", self.subscribe)
        server.register("jobs.delete", self.delete)
        if file_manager is not None:
            server.register("fs.mounts", self.fs_mounts)
            server.register("fs.list", self.fs_list)
            server.register("fs.stat", self.fs_stat)
            server.register("fs.read", self.fs_read)

    async def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> None:
        """Wait for a job's background execution task to fully finish.

        Unlike polling the store for a terminal state, this waits for the
        task itself to complete — including its trailing event emits — so
        there's no window where the job "looks done" in the store but is
        still about to touch it again. Intended for graceful worker
        shutdown and for tests; returns immediately if the job isn't
        currently tracked (never submitted, or already finished).

        Args:
            job_id: The job to wait for.
            timeout: Max seconds to wait, or None to wait indefinitely.
        """
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)

    def _notify_job_event(self, job_id: str, message: str) -> None:
        if self._on_job_event is not None:
            try:
                self._on_job_event(job_id, message)
            except Exception:
                logging.debug("[jobs] on_job_event callback failed", exc_info=True)

    async def cancel_all_active(self) -> int:
        """Cancel all queued/running jobs on this worker. Returns count canceled."""
        canceled = 0
        for record in await self.store.list_jobs():
            if record.state in TERMINAL_STATES:
                continue
            try:
                await self._cancel_job_record(record, mode="cancel")
                canceled += 1
            except Exception:
                logging.debug(
                    "[jobs] Failed to cancel job %s during shutdown",
                    record.job_id,
                    exc_info=True,
                )
        return canceled

    async def submit(self, params: dict, conn: Connection) -> dict:
        """Handle `jobs.submit` — validate the spec, YAML, URL, and paths, then queue."""
        if "spec" not in params or not isinstance(params["spec"], dict):
            raise ProtocolError(
                JOB_SPEC_INVALID, "jobs.submit requires a 'spec' object"
            )
        try:
            spec = parse_job_spec(json.dumps(params["spec"]))
        except Exception as e:
            raise ProtocolError(JOB_SPEC_INVALID, f"Invalid job spec: {e}") from e

        if isinstance(spec, TrainJobSpec):
            if spec.max_epochs is not None and spec.max_epochs < 1:
                raise ProtocolError(JOB_SPEC_INVALID, "max_epochs must be >= 1")
            if spec.batch_size is not None and spec.batch_size < 1:
                raise ProtocolError(JOB_SPEC_INVALID, "batch_size must be >= 1")
            if spec.learning_rate is not None and spec.learning_rate <= 0:
                raise ProtocolError(JOB_SPEC_INVALID, "learning_rate must be > 0")
            # Always validate run_name / model_types against Hydra escape/interpolation.
            for name in [spec.run_name, *(spec.model_types or [])]:
                if name and run_name_escapes(name):
                    raise ProtocolError(
                        JOB_SPEC_INVALID,
                        f"Invalid run_name or model_type: {name!r}",
                    )
            # Always strictly validate inline YAML configs (fail-closed, C2).
            for content in spec.config_contents or []:
                validate_training_yaml(content)
            if spec.labels_url is not None:
                validate_labels_url(
                    spec.labels_url,
                    spec.labels_url_headers,
                    allowed_domains=self._allowed_labels_domains,
                )
            # Validate post_inference entries at submit() time (H2).
            if spec.post_inference:
                for idx, entry in enumerate(spec.post_inference):
                    if not isinstance(entry, dict):
                        raise ProtocolError(
                            JOB_SPEC_INVALID,
                            f"post_inference[{idx}] must be an object",
                        )
                    try:
                        chained = TrackJobSpec.from_dict(
                            {
                                **entry,
                                "type": "track",
                                "data_path": entry.get("data_path")
                                or "placeholder.slp",
                                "model_paths": entry.get("model_paths") or [],
                            }
                        )
                    except Exception as e:
                        raise ProtocolError(
                            JOB_SPEC_INVALID,
                            f"Invalid post_inference[{idx}] spec: {e}",
                        ) from None
                    # Before training for hours, not when the chained job starts.
                    await self._check_supported(chained, f"post_inference[{idx}]: ")

        elif isinstance(spec, TrackJobSpec):
            if spec.batch_size is not None and spec.batch_size < 1:
                raise ProtocolError(JOB_SPEC_INVALID, "batch_size must be >= 1")
            if spec.peak_threshold is not None and spec.peak_threshold < 0:
                raise ProtocolError(JOB_SPEC_INVALID, "peak_threshold must be >= 0")
            await self._check_supported(spec)

        if self.path_policy is not None:
            self.path_policy.check(spec)

        return {
            "job_id": await self._submit_spec(
                spec, submitted_by=getattr(conn, "peer_node_id", None)
            )
        }

    async def _check_supported(self, spec: TrackJobSpec, prefix: str = "") -> None:
        """Refuse a track spec this worker's sleap-nn can't run as asked."""
        check = getattr(self._builder, "check_supported", None)
        if check is None:
            return
        try:
            # May read the sleap-nn version in a subprocess (once).
            await asyncio.to_thread(check, spec)
        except UnsupportedJobError as e:
            raise ProtocolError(JOB_SPEC_INVALID, f"{prefix}{e}") from None

    async def _submit_spec(self, spec, submitted_by: Optional[str] = None) -> str:
        """Create a sanitized job record in SQLite and run the full spec in the background."""
        job_id = generate_job_id()
        if isinstance(spec, TrainJobSpec) and spec.labels_url_headers:
            # Keep auth headers strictly in RAM, never in SQLite jobs.db.
            self._url_headers[job_id] = dict(spec.labels_url_headers)
            spec.labels_url_headers = None

        # Strip bulky base64 labels_content and redact query/userinfo from
        # labels_url before inserting into jobs.sqlite (H1 + M5).
        stored_spec = copy.copy(spec)
        if isinstance(stored_spec, TrainJobSpec):
            stored_spec.labels_content = None
            stored_spec.labels_url_headers = None
            if stored_spec.labels_url:
                stored_spec.labels_url = redact_labels_url(stored_spec.labels_url)

        await self.store.create_job(job_id, stored_spec, submitted_by=submitted_by)
        self._tasks[job_id] = asyncio.create_task(self._run_job(job_id, spec))
        return job_id

    async def _run_job(self, job_id: str, spec) -> None:
        """Run a job to completion: queue, spawn, tail its log, record the result."""
        try:
            await self._run_job_body(job_id, spec)
        finally:
            self._tasks.pop(job_id, None)
            self._url_headers.pop(job_id, None)

    def queue_position(self, job_id: str) -> Optional[int]:
        """1-based place in line of a job waiting for a slot, else None."""
        try:
            return self._waiting.index(job_id) + 1
        except ValueError:
            return None

    async def _run_job_body(self, job_id: str, spec) -> None:
        self._waiting.append(job_id)
        try:
            await self.queue.acquire()
        finally:
            self._waiting.remove(job_id)
        try:
            await self._wait_for_gpu_hold(job_id)
            zmq_ports = self._choose_zmq_ports(spec)
            metrics_consumer = self._make_metrics_consumer(job_id, spec, zmq_ports)
            try:
                await self._run_job_inner(job_id, spec, metrics_consumer, zmq_ports)
            finally:
                # Always torn down, including on an exception mid-run —
                # ports are fixed (one job at a time per worker), so a
                # leaked ZMQ bind here would break the *next* job too.
                if metrics_consumer is not None:
                    await self._stop_metrics_consumer(job_id, metrics_consumer)
        finally:
            self.queue.release()

    async def _wait_for_gpu_hold(self, job_id: str) -> None:
        """Keep the next job queued while a local job holds this computer's GPU.

        Re-checks every `managed.GPU_HOLD_POLL_SECS`, so the job starts soon
        after the hold clears. A cancel ends the wait (and then the job).
        """
        if self._gpu_hold is None:
            return
        announced = False
        try:
            while job_id not in self._cancel_requested:
                try:
                    held = await asyncio.to_thread(self._gpu_hold)
                except Exception:
                    held = False
                if not held:
                    return
                if not announced:
                    announced = True
                    self._held.add(job_id)
                    await self._emit(
                        job_id,
                        "job.status",
                        {"state": "queued", "detail": managed.GPU_HOLD_DETAIL},
                    )
                    self._notify_job_event(
                        job_id, "is waiting: a local job is using this computer's GPU"
                    )
                await asyncio.sleep(managed.GPU_HOLD_POLL_SECS)
        finally:
            self._held.discard(job_id)

    def _queue_detail(self, job_id: str) -> Optional[str]:
        return managed.GPU_HOLD_DETAIL if job_id in self._held else None

    async def _run_job_inner(
        self,
        job_id: str,
        spec,
        metrics_consumer: Optional[JobMetricsConsumer],
        zmq_ports: Optional[Dict[str, int]] = None,
    ) -> None:
        try:
            if await self._honor_early_cancel(job_id):
                return
            await self.store.update_state(job_id, "running")
            await self._emit(job_id, "job.status", {"state": "running"})
            kind = "train" if isinstance(spec, TrainJobSpec) else "track"
            self._notify_job_event(job_id, f"started ({kind})")

            if isinstance(spec, TrainJobSpec):
                job_dir = self._job_dir(job_id)
                job_dir.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(
                    self._materialize_config_contents, spec, job_dir
                )
                is_snapshot = bool(spec.labels_content or spec.labels_url)
                original_labels = spec.labels_path if is_snapshot else None
                await asyncio.to_thread(
                    self._materialize_labels_content, spec, job_dir / "labels.slp"
                )
                if spec.labels_url and not spec.labels_content:
                    await self._materialize_labels_url(job_id, spec)
                # Like SLEAP: models next to the labels file (a snapshot's
                # stay in the job folder), in a run folder of this job's own.
                root = train_output_root(
                    spec,
                    original_labels_path=original_labels,
                    may_write=(
                        self.path_policy.allows
                        if self.path_policy is not None
                        else None
                    ),
                )
                if root is not None and is_snapshot and not spec.output_dir:
                    # So post-training inference puts its predictions there too.
                    spec.output_dir = str(root)
                ckpt_dir = (root / "models") if root else (job_dir / "models")
                spec.ckpt_dir = str(ckpt_dir)
                spec.run_name = run_name_for(spec, ckpt_dir)
                write_outputs_record(job_dir, ckpt_dir / bare_run_name(spec.run_name))
                spec.cache_img_path = self._cache_dir_for(spec, job_dir)
            elif isinstance(spec, TrackJobSpec) and not spec.output_path:
                spec.output_path = str(self._predictions_path_for(job_id, spec))
            missing = _missing_inputs(spec)
            if missing:
                detail = f"not found on worker: {missing[0]}"
                await self.store.update_state(job_id, "failed", error=detail)
                await self._emit(
                    job_id,
                    "job.status",
                    {"state": "failed", "detail": detail, "missing": missing},
                )
                return
            if await self._honor_early_cancel(job_id):
                return
            if zmq_ports is not None:
                # Before spawning, so a restarted worker can rebind them.
                await self.store.set_zmq_ports(job_id, zmq_ports)
                cmd = self._builder.build_command(spec, zmq_ports=zmq_ports)
            else:
                cmd = self._builder.build_command(spec)
            log_path = self.log_dir / f"{job_id}.log"
            if metrics_consumer is not None:
                self._start_metrics_consumer(job_id, metrics_consumer)
            process = await spawn_detached(
                cmd, job_id=job_id, store=self.store, log_path=log_path
            )
            late_cancel = self._cancel_requested.pop(job_id, None)
            if late_cancel is not None:
                # Just spawned: sleap-nn can't have joined the controller
                # socket yet, and nothing has trained, so a stop here is a
                # signal like a cancel.
                self._end_requested[job_id] = late_cancel
                if late_cancel == "stop":
                    send_stop_signal(process.pid)
                else:
                    send_cancel_signal(process.pid)

            tail_task = asyncio.create_task(
                self._tail_log(job_id, log_path, lambda: process.returncode is None)
            )
            try:
                returncode = await process.wait()
                await tail_task  # final read: flush lines written right before exit
            finally:
                # On cancellation (worker shutting down) the tail task would
                # otherwise outlive this one and keep emitting.
                tail_task.cancel()
            await self._finish(job_id, spec, log_path, returncode)
        except LabelsDownloadCanceled:
            self._cancel_requested.pop(job_id, None)
            self._end_requested.pop(job_id, None)
            await self._record_canceled(job_id, "canceled during download")
        except Exception as e:
            self._end_requested.pop(job_id, None)
            logging.exception(f"[jobs] Job {job_id} failed with an unexpected error")
            await self.store.update_state(job_id, "failed", error=str(e))
            await self._emit(
                job_id, "job.status", {"state": "failed", "detail": str(e)}
            )
            await self._cancel_rest_of_run(job_id, spec)

    async def _honor_early_cancel(self, job_id: str) -> bool:
        """End a job as canceled if a cancel arrived before its process exists."""
        if self._cancel_requested.pop(job_id, None) is None:
            return False
        await self._record_canceled(job_id, "canceled before it started")
        return True

    async def _record_canceled(self, job_id: str, detail: str) -> None:
        await self.store.update_state(job_id, "canceled", error=detail)
        await self._emit(job_id, "job.status", {"state": "canceled", "detail": detail})

    async def _cancel_waiting(self, job_id: str, detail: str) -> bool:
        """End a job still waiting for a slot, now rather than when its turn
        comes: its task is canceled out of the queue (so it never runs and
        the jobs behind it move up) and it's recorded as canceled.

        Returns False if the job isn't waiting (running, or already gone).
        """
        if job_id not in self._waiting:
            return False
        task = self._tasks.get(job_id)
        if task is not None:
            task.cancel()
            # Let it leave the queue (and _tasks) before recording the state.
            await asyncio.gather(task, return_exceptions=True)
        self._cancel_requested.pop(job_id, None)
        await self._record_canceled(job_id, detail)
        return True

    async def _cancel_rest_of_run(self, job_id: str, spec) -> None:
        """After a model fails, cancel the jobs of its run still waiting: a
        top-down run is no use without every model, so there's no point in
        training the rest (and the jobs behind them get the worker sooner).
        """
        run_id = (getattr(spec, "run", None) or {}).get("id")
        if not run_id:
            return
        for record in await self.store.list_jobs():
            if record.job_id == job_id or record.state != "queued":
                continue
            if (getattr(record.spec, "run", None) or {}).get("id") != run_id:
                continue
            detail = "canceled: an earlier model of this run failed"
            if not await self._cancel_waiting(record.job_id, detail):
                if record.job_id not in self._tasks:
                    # Left waiting by a previous worker, not queued again yet.
                    await self._record_canceled(record.job_id, detail)

    async def _finish(
        self, job_id: str, spec, log_path: Path, returncode: Optional[int]
    ) -> None:
        """Record a job's terminal state once its process has exited.

        A clean exit is "completed", including a run stopped early over ZMQ.
        A nonzero exit is "canceled" if a client asked the job to end, else
        "failed".
        """
        end_requested = self._end_requested.pop(job_id, None)
        if returncode == 0:
            blobs = await self._register_result_blobs(job_id, spec, log_path)
            result = {"blobs": blobs}
            if isinstance(spec, TrainJobSpec):
                result.update(self._train_outputs(job_id, spec))
            await self.store.update_state(job_id, "completed", result=result)
            if isinstance(spec, TrainJobSpec):
                chained = await self._chain_post_inference(job_id, spec, result)
                if chained is not None:
                    result = chained
            # job.result BEFORE job.status: completed — a client that
            # resolves its "wait for this job" promise as soon as it
            # sees the terminal status (the natural, simplest thing
            # for it to do) must already have the result in hand at
            # that point, or it has no further chance to see it: the
            # instant a client considers a job over, it typically
            # unsubscribes, so a job.result arriving a message later
            # would silently go nowhere.
            await self._emit(job_id, "job.result", result)
            await self._emit(job_id, "job.status", {"state": "completed"})
            self._notify_job_event(job_id, "completed")
        elif end_requested is not None:
            detail = (
                "stopped early by request"
                if end_requested == "stop"
                else "canceled by request"
            )
            await self.store.update_state(job_id, "canceled", error=detail)
            await self._emit(
                job_id, "job.status", {"state": "canceled", "detail": detail}
            )
            self._notify_job_event(job_id, "canceled")
        else:
            if returncode is None:
                detail = (
                    "job's process exited without recording an exit code "
                    "(killed outright, or started by an older worker version)"
                )
            else:
                detail = f"exit code {returncode}"
            await self.store.update_state(job_id, "failed", error=detail)
            await self._emit(
                job_id, "job.status", {"state": "failed", "detail": detail}
            )
            self._notify_job_event(job_id, f"failed ({detail})")
            await self._cancel_rest_of_run(job_id, spec)

    def _job_dir(self, job_id: str) -> Path:
        return self.runs_dir / job_id

    def _train_outputs(self, job_id: str, spec) -> dict:
        """Where a finished train job's model and training labels are.

        `model_dir` is what `sleap-nn track --model_paths` takes, so a client
        can run inference with it as a follow-up track job.
        """
        model_dir = read_model_dir(self._job_dir(job_id))
        if model_dir is None:
            # Jobs from before outputs.json: the newest model in the job folder.
            models = self._job_dir(job_id) / "models"
            model_dirs = sorted(
                (d for d in models.glob("*") if (d / "training_config.yaml").exists()),
                key=lambda d: d.stat().st_mtime,
            )
            model_dir = model_dirs[-1] if model_dirs else None
        labels = self._job_dir(job_id) / "labels.slp"
        return {
            "model_dir": str(model_dir) if model_dir else None,
            "labels_path": str(labels) if labels.exists() else spec.labels_path,
        }

    async def _chain_post_inference(
        self, job_id: str, spec: TrainJobSpec, result: dict
    ) -> Optional[dict]:
        """Submit `post_inference` as chained track jobs once a whole run finishes.

        `job_id` has just been recorded "completed" with `result` (so
        `result["model_dir"]`/`result["labels_path"]` are this job's own
        output). If `spec.run` links it to sibling jobs (e.g. the centroid +
        centered_instance legs of a top-down train), this only proceeds once
        *every* sibling named by `run.count` is itself "completed" — a
        failed or canceled sibling means that condition can never become
        true, so the run simply never chains, with no extra bookkeeping
        needed. A run-less job is its own run of one.

        Exactly once per run: whichever sibling's completion is the one
        that observes "all completed" does the chaining and immediately
        persists a dedupe marker (`chained_job_ids` or `chain_error`, always
        set together inside the same critical section) to that sibling's
        stored result, before releasing `self._run_chain_locks[run id]`. Two
        siblings racing to finish at the same instant would otherwise both
        see "all completed" and both chain — the lock serializes the
        check-chain-persist sequence so the second one, once it gets the
        lock, re-reads the store and finds the marker already there. A
        per-job-id asyncio.Lock (rather than e.g. a SQL transaction) is
        enough here: this all happens within one worker process, and today's
        `JobQueue` even fully serializes job execution anyway (see
        `__init__`) — but that's an orthogonal capacity decision this
        shouldn't rely on for correctness.

        Returns the triggering job's result with chaining fields merged in
        (already persisted to the store), or None if nothing changed (not
        ready to chain yet, nothing to chain, or another sibling already
        did).
        """
        parent = await self.store.get_job(job_id)
        submitted_by = parent.submitted_by if parent is not None else None
        run = spec.run or {}
        run_id = run.get("id")
        count = (run.get("count") if run_id else None) or 1
        lock = self._run_chain_locks.setdefault(run_id or job_id, asyncio.Lock())
        async with lock:
            siblings = await self._run_siblings(job_id, run_id)
            if len(siblings) < count or any(r.state != "completed" for r in siblings):
                return None  # not every sibling has finished yet
            if any(_has_chain_outcome(r.result) for r in siblings):
                return None  # a concurrent finisher already chained this run

            post_inference = spec.post_inference or next(
                (
                    s.post_inference
                    for s in (r.spec for r in siblings)
                    if getattr(s, "post_inference", None)
                ),
                None,
            )
            if not post_inference:
                return None

            ordered = sorted(siblings, key=lambda r: (r.spec.run or {}).get("index", 0))
            model_paths = [(r.result or {}).get("model_dir") for r in ordered]
            merged = dict(result)
            if any(mp is None for mp in model_paths):
                missing = [
                    r.job_id for r, mp in zip(ordered, model_paths) if mp is None
                ]
                logging.error(
                    f"[jobs] post-inference chaining for run {run_id or job_id} "
                    f"skipped: missing model_dir for {missing}"
                )
                merged["chain_error"] = f"missing model_dir for job(s): {missing}"
                await self.store.update_state(job_id, "completed", result=merged)
                return merged

            chained_job_ids: List[str] = []
            chain_error: Optional[str] = None
            # Chained jobs share the training run's id (or the job id for a
            # run-less train job), so a client can show a run's training and
            # inference jobs together. `stage` keeps them out of the
            # training siblings this method counts via `run.count`.
            chain_run_id = run_id or job_id
            for chain_index, entry in enumerate(post_inference):
                try:
                    track_spec = TrackJobSpec.from_dict(
                        {
                            **entry,
                            "type": "track",
                            "data_path": result.get("labels_path"),
                            "model_paths": model_paths,
                            "project": spec.project,
                            # A snapshot run's predictions go with its models.
                            "output_dir": (
                                spec.output_dir
                                if (spec.labels_content or spec.labels_url)
                                else None
                            ),
                            "run": {
                                "id": chain_run_id,
                                "index": chain_index,
                                "count": len(post_inference),
                                "stage": "inference",
                            },
                        }
                    )
                    if self.path_policy is not None:
                        self.path_policy.check(track_spec)
                    chained_job_ids.append(
                        await self._submit_spec(track_spec, submitted_by=submitted_by)
                    )
                except Exception as e:
                    logging.exception(
                        f"[jobs] post-inference chaining for run {run_id or job_id} "
                        "failed to submit a chained track job"
                    )
                    chain_error = str(e)

            merged["chained_job_ids"] = chained_job_ids
            if chain_error is not None:
                merged["chain_error"] = chain_error
            await self.store.update_state(job_id, "completed", result=merged)
            return merged

    async def _run_siblings(
        self, job_id: str, run_id: Optional[str]
    ) -> List[JobRecord]:
        """Every job sharing `run_id` (just `job_id` itself if there's none)."""
        if run_id is None:
            record = await self.store.get_job(job_id)
            return [record] if record is not None else []
        return [
            r
            for r in await self.store.list_jobs()
            if isinstance(r.spec, TrainJobSpec)
            and (r.spec.run or {}).get("id") == run_id
        ]

    def resume_reattached(self, reattach_outcomes: Dict[str, str]) -> None:
        """Take over jobs a previous worker left running (see `reattach_all`).

        A reattached job is no longer this process's child, so nothing would
        otherwise ever notice it finish: it would stay "running" forever. For
        each one still running (or that finished while no worker was up),
        resume tailing its log where the previous worker stopped and record
        its terminal state from the exit code `_exit_code_wrapper.py` wrote.

        For a training job, also resumes live metrics: sleap-nn connects out
        to the worker's ZMQ ports and reconnects on its own once they're
        bound again. Epochs that finished while no worker was listening are
        backfilled from sleap-nn's `training_log.csv`.
        """
        for job_id, outcome in reattach_outcomes.items():
            if outcome in ("reattached", "exited"):
                self._tasks[job_id] = asyncio.create_task(self._run_reattached(job_id))
        # Lost in the restart (marked failed): `resume_queued` ends the rest
        # of their runs before queueing anything again.
        self._lost_at_restart = [
            job_id
            for job_id, outcome in reattach_outcomes.items()
            if outcome == "marked_failed"
        ]

    async def resume_queued(self) -> List[str]:
        """Queue again the jobs a previous worker left waiting.

        The queue itself lives in memory (a task per job waiting for the slot),
        so a restart loses it while the jobs' records stay "queued" in the
        store: without this they'd never run, and a cancel couldn't find them.
        Re-queues them in submission order. Call after `resume_reattached`, so
        a job still running from before keeps the slot and these wait behind
        it.

        A job lost in the restart (`resume_reattached` saw it marked failed)
        counts as its run failing: the rest of that run is canceled first,
        not queued again.

        Returns:
            The re-queued job ids, in queue order.
        """
        for job_id in self._lost_at_restart:
            record = await self.store.get_job(job_id)
            if record is not None:
                await self._cancel_rest_of_run(job_id, record.spec)
        self._lost_at_restart = []
        waiting = sorted(
            (
                r
                for r in await self.store.list_jobs()
                if r.state == "queued" and r.job_id not in self._tasks
            ),
            key=lambda r: r.created_at,
        )
        for record in waiting:
            self._tasks[record.job_id] = asyncio.create_task(
                self._run_job(record.job_id, record.spec)
            )
        if waiting:
            logging.info(
                f"[jobs] Re-queued {len(waiting)} job(s) left waiting by a previous worker"
            )
        return [r.job_id for r in waiting]

    async def _run_reattached(self, job_id: str) -> None:
        try:
            # Holds the queue slot like any running job, so a new submission
            # waits instead of sharing the GPU with it.
            async with self.queue.slot():
                record = await self.store.get_job(job_id)
                log_path = Path(record.log_path)
                events = await self.store.get_events_since(job_id, 0)
                already_emitted = sum(
                    1
                    for ev in events
                    if ev.topic == "job.log" and not ev.data.get("progress")
                )
                # Epochs that finished while no worker was listening, before
                # the live stream takes over again.
                await self._backfill_epochs(job_id)
                metrics_consumer = self._make_metrics_consumer(
                    job_id,
                    record.spec,
                    record.zmq_ports or self._configured_zmq_ports(),
                )
                try:
                    if metrics_consumer is not None:
                        self._start_metrics_consumer(job_id, metrics_consumer)
                    await self._tail_log(
                        job_id,
                        log_path,
                        lambda: is_alive(record.pid, record.process_started_at),
                        skip_lines=already_emitted,
                    )
                finally:
                    if metrics_consumer is not None:
                        await self._stop_metrics_consumer(job_id, metrics_consumer)
                # Anything that slipped between the two (e.g. an epoch ending
                # right as the live stream was rebinding).
                await self._backfill_epochs(job_id)
                await self._finish(
                    job_id, record.spec, log_path, read_exit_code(log_path)
                )
        except Exception as e:
            logging.exception(f"[jobs] Reattached job {job_id} failed unexpectedly")
            await self.store.update_state(job_id, "failed", error=str(e))
            await self._emit(
                job_id, "job.status", {"state": "failed", "detail": str(e)}
            )
        finally:
            self._tasks.pop(job_id, None)

    async def _backfill_epochs(self, job_id: str) -> None:
        """Emit `job.epoch` for epochs in the run's `training_log.csv` that no
        `job.epoch` event reports yet (they finished while no worker was
        listening to the job's ZMQ stream).
        """
        reported = {
            ev.data.get("epoch")
            for ev in await self.store.get_events_since(job_id, 0)
            if ev.topic == "job.epoch"
        }
        models = self._job_dir(job_id) / "models"
        for log_csv in sorted(models.glob("*/training_log.csv")):
            for epoch in read_training_log_epochs(log_csv):
                if epoch["epoch"] not in reported:
                    reported.add(epoch["epoch"])
                    await self._emit(job_id, "job.epoch", epoch)

    @staticmethod
    def _materialize_config_contents(spec, dest_dir: Optional[Path] = None) -> None:
        """Write `spec.config_contents` to temp files and populate
        `spec.config_paths`, since `CommandBuilder` only ever reads
        `config_paths` (it has no notion of inline config text).

        The client sends training config as inline YAML strings
        (`config_contents`) specifically so it doesn't need a separate
        "upload the config file first" round trip — but nothing on this
        (protocol v1) worker path ever materialized those into real files
        for `CommandBuilder` to point sleap-nn at, an integration gap only
        surfaced once a real training job was actually run end-to-end.
        Mirrors the legacy `worker_class.py`'s already-proven behavior
        (same temp-file-per-config + `path_mappings` text substitution),
        which was never ported to this newer path.

        A no-op for `TrackJobSpec` (no `config_contents` concept) and for
        a `TrainJobSpec` that came with `config_paths` already set instead.

        Written into `dest_dir` (the job's folder, as `config_<n>.yaml`) so
        the job keeps a record of exactly what it ran with; a temp file only
        when no folder is given.
        """
        if not isinstance(spec, TrainJobSpec) or not spec.config_contents:
            return

        temp_paths: list[str] = []
        for idx, content in enumerate(spec.config_contents):
            for old_path, new_path in (spec.path_mappings or {}).items():
                content = content.replace(old_path, new_path)
            if dest_dir is not None:
                path = Path(dest_dir) / f"config_{idx}.yaml"
                path.write_text(content)
                temp_paths.append(str(path))
                continue
            fd, temp_path = tempfile.mkstemp(
                suffix=".yaml", prefix=f"job_config_{idx}_"
            )
            with os.fdopen(fd, "w") as f:
                f.write(content)
            temp_paths.append(temp_path)
        spec.config_paths = temp_paths

    def _predictions_path_for(self, job_id: str, spec) -> Path:
        """Where a track job's predictions go when the client didn't say.

        SLEAP's layout (`predictions/` next to the labels file), or the job
        folder if the worker can't write there.
        """
        project_name = (
            (spec.project or {}).get("name") if isinstance(spec.project, dict) else None
        )
        path = predictions_path(
            spec.data_path, output_dir=spec.output_dir, name=project_name
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if os.access(path.parent, os.W_OK):
                return path
        except OSError:
            pass
        fallback = self._job_dir(job_id) / "predictions" / path.name
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback

    @staticmethod
    def _cache_dir_for(spec, job_dir: Path) -> Optional[str]:
        """Where sleap-nn may cache images on disk.

        The job's folder, never wherever a config asks
        (`data_config.cache_img_path`). None when no config sets one
        (sleap-nn then uses the checkpoint folder).
        """
        for path in spec.config_paths or []:
            try:
                if config_sets_cache_dir(Path(path).read_text()):
                    return str(job_dir / "img_cache")
            except OSError:
                continue
        return None

    @staticmethod
    def _materialize_labels_content(spec, dest: Optional[Path] = None) -> None:
        """Write `spec.labels_content` (base64-encoded raw .slp bytes) to a
        temp file and populate `spec.labels_path`, mirroring
        `_materialize_config_contents`'s exact approach for the same reason:
        `CommandBuilder` only ever reads `labels_path`, so an inline-content
        field is useless to it until materialized onto disk.

        A no-op for `TrackJobSpec` (no `labels_content` concept) and for a
        `TrainJobSpec` that didn't set `labels_content` (client resolved the
        labels file to a worker-visible path instead of inlining it).
        """
        if not isinstance(spec, TrainJobSpec) or not spec.labels_content:
            return

        try:
            raw = base64.b64decode(spec.labels_content, validate=True)
        except (ValueError, binascii.Error) as e:
            raise ProtocolError(
                JOB_SPEC_INVALID, f"Invalid labels_content (not valid base64): {e}"
            ) from e

        if dest is None:
            fd, temp_path = tempfile.mkstemp(suffix=".slp", prefix="job_labels_")
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            spec.labels_path = temp_path
        else:
            dest.write_bytes(raw)
            spec.labels_path = str(dest)

    async def _materialize_labels_url(self, job_id: str, spec: TrainJobSpec) -> None:
        """Stream `spec.labels_url` into `<data_dir>/url_cache/` (outside `runs_dir`)."""
        if not spec.labels_url:
            return
        headers = self._url_headers.pop(job_id, None) or spec.labels_url_headers

        async def on_progress(line: str) -> None:
            await self._emit(job_id, "job.log", {"stream": "stdout", "line": line})

        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        private_dest = job_dir / "labels.slp"
        local_path = await fetch_labels_url(
            spec.labels_url,
            self.url_cache_dir,
            job_id=job_id,
            headers=headers,
            on_progress=on_progress,
            is_canceled=lambda: job_id in self._cancel_requested,
            allowed_domains=self._allowed_labels_domains,
            private_dest=private_dest,
        )
        # Materialize cached public downloads into the job's own runs_dir via
        # hardlink (fallback copy) so follow-up track jobs stay within
        # JobPathPolicy while `<data_dir>/url_cache` remains excluded.
        if local_path.resolve() != private_dest.resolve():
            import shutil

            try:
                if private_dest.exists():
                    private_dest.unlink()
                os.link(local_path, private_dest)
            except OSError:
                shutil.copy2(local_path, private_dest)
            local_path = private_dest
        spec.labels_path = str(local_path)

    def _start_metrics_consumer(
        self, job_id: str, metrics_consumer: JobMetricsConsumer
    ) -> None:
        """Start a `JobMetricsConsumer`, degrading to "no metrics" instead of
        failing the whole job if its ZMQ sockets can't bind.

        Once started it's registered for the job, so jobs.cancel mode "stop"
        can reach sleap-nn over its controller socket. That includes a job
        reattached after a worker restart: sleap-nn's SUB socket reconnects to
        the rebound controller on its own.

        `job.metric`/`job.curve` forwarding is best-effort telemetry, not a
        training-correctness concern — a bind failure (e.g. a stale process
        still holding the configured ports) must not turn into the entire
        training job failing before sleap-nn even gets a chance to run.
        """
        try:
            metrics_consumer.start()
        except Exception:
            logging.exception(
                f"[jobs] Job {job_id} could not start metrics forwarding — "
                "continuing without job.metric/job.curve"
            )
            return
        self._metrics_consumers[job_id] = metrics_consumer

    async def _stop_metrics_consumer(
        self, job_id: str, metrics_consumer: JobMetricsConsumer
    ) -> None:
        """Unregister and tear down a job's `JobMetricsConsumer`."""
        self._metrics_consumers.pop(job_id, None)
        await metrics_consumer.stop()

    def _configured_zmq_ports(self) -> Dict[str, int]:
        """The configured (default 9000/9001) ZMQ ports, every name filled in."""
        return {**DEFAULT_ZMQ_PORTS, **(self.metrics_ports or {})}

    def _choose_zmq_ports(self, spec) -> Optional[Dict[str, int]]:
        """The ZMQ ports for a train job about to start: the configured ones
        if free, else free OS-assigned ones (see `choose_zmq_ports`). None if
        metrics forwarding is off or `spec` isn't a `TrainJobSpec`.
        """
        if self.metrics_ports is None or not isinstance(spec, TrainJobSpec):
            return None
        return choose_zmq_ports(self._configured_zmq_ports())

    def _make_metrics_consumer(
        self, job_id: str, spec, zmq_ports: Optional[Dict[str, int]]
    ) -> Optional[JobMetricsConsumer]:
        """Build a `JobMetricsConsumer` for a training job on `zmq_ports`, or
        None if metrics forwarding isn't configured (`metrics_ports` omitted)
        or `spec` isn't a `TrainJobSpec` (track/inference jobs have no
        epoch/loss stream).
        """
        if (
            self.metrics_ports is None
            or zmq_ports is None
            or not isinstance(spec, TrainJobSpec)
        ):
            return None
        return JobMetricsConsumer(
            control_port=zmq_ports["controller"],
            publish_port=zmq_ports["publish"],
            emit=lambda topic, data: self._emit(job_id, topic, data),
            total_epochs=spec.max_epochs,
        )

    async def _tail_log(
        self,
        job_id: str,
        log_path: Path,
        is_running: Callable[[], bool],
        skip_lines: int = 0,
    ) -> None:
        """Poll a job's log file and emit its output as `job.log` events.

        Each finished (newline-terminated) line is one `job.log` event with
        what a terminal would show for it: a line redrawn in place with
        `\r` (a tqdm progress bar) collapses to its final state. That keeps
        lines 1:1 with events, which is what lets a restarted worker resume
        a reattached job's log by skipping the `skip_lines` lines the
        previous worker already emitted.

        A progress bar that is still being redrawn (no newline yet) is sent
        as `{"line": <current state>, "progress": True}` at most every
        `_PROGRESS_EMIT_INTERVAL_SECS`; clients replace the previous progress
        line with it instead of appending.

        Stops once `is_running()` is false (i.e. the subprocess itself has
        exited) — not once the job's *stored* state is no longer "running",
        since that state is only set *after* awaiting this task, which would
        otherwise deadlock the two waiting on each other.
        """
        pos = 0
        partial = ""
        last_progress = ""
        last_progress_at = 0.0
        while True:
            await asyncio.sleep(_LOG_POLL_INTERVAL_SECS)
            done = not is_running()  # checked before reading: no lost tail
            if log_path.exists():
                with open(log_path, "r", errors="replace", newline="") as f:
                    f.seek(pos)
                    new_data = f.read()
                    pos = f.tell()
                lines = (partial + new_data).split("\n")
                partial = lines.pop()
                if done and partial:
                    lines.append(partial)
                    partial = ""
                for line in lines:
                    line = _visible_text(line)
                    if not line:
                        continue
                    last_progress = ""
                    if skip_lines > 0:
                        skip_lines -= 1
                        continue
                    await self._emit(job_id, "job.log", {"line": line})

                if "\r" in partial:
                    # Only the latest redraw matters; don't let a long epoch's
                    # thousands of redraws accumulate in memory.
                    cut = partial.rstrip("\r").rfind("\r")
                    partial = partial[cut:]
                    current = _visible_text(partial)
                    now = time.monotonic()
                    if (
                        current
                        and current != last_progress
                        and now - last_progress_at >= _PROGRESS_EMIT_INTERVAL_SECS
                    ):
                        last_progress, last_progress_at = current, now
                        await self._emit(
                            job_id, "job.log", {"line": current, "progress": True}
                        )

            if done:
                return

    async def _register_result_blobs(self, job_id: str, spec, log_path: Path) -> dict:
        """Register a completed track job's output file as a result blob.

        Only track (inference) jobs produce a result worth fetching back —
        a training job's "result" is a checkpoint left in its own run
        directory, which the client doesn't need streamed to it the same
        way (see the module's connectStore-side counterpart notes). Never
        raises: a hashing/registration failure only means the client can't
        fetch this job's blob, not that the job itself failed — it already
        exited 0 by the time this runs.

        Returns:
            `{"predictions": {"sha256": ..., "size": ...}}` if a result
            file was found and registered, else `{}` — the same shape
            `job.result`'s `blobs` field has always had (spec §6.4).
        """
        if not isinstance(spec, TrackJobSpec) or self.blob_index is None:
            return {}
        try:
            output_path = self._resolve_track_output_path(spec, log_path)
            if output_path is None:
                return {}
            if self.path_policy is not None and not self.path_policy.allows(
                output_path
            ):
                logging.warning(
                    "[jobs] Refusing to register result blob outside allowed paths: %s",
                    output_path,
                )
                return {}
            if not await asyncio.to_thread(output_path.is_file):
                return {}
            sha256, size = await hash_file(output_path)
            chunk_hashes = await compute_chunk_hashes(output_path)
            await self.blob_index.register(sha256, str(output_path), size, chunk_hashes)
            return {
                "predictions": {
                    "sha256": sha256,
                    "size": size,
                    "chunk_hashes_sha256": chunk_hashes_commitment(chunk_hashes),
                }
            }
        except Exception:
            logging.exception(
                f"[jobs] Job {job_id} completed but its result blob could not "
                "be registered — job.result will report no blobs"
            )
            return {}

    @staticmethod
    def _resolve_track_output_path(
        spec: TrackJobSpec, log_path: Path
    ) -> Optional[Path]:
        """Find a completed track job's output file.

        Priority (mirrors the legacy `job_executor.py`'s proven behavior —
        see its own docstring for the original wording this must keep
        matching): (1) `spec.output_path`, if the caller set one explicitly;
        (2) the path sleap-nn itself printed on completion ("Predictions
        output path: ..."), scraped from the job's persisted log file rather
        than a live stdout hook, since protocol v1 already writes the whole
        log to disk; (3) the naming convention sleap-nn falls back to when
        neither of the above applies.
        """
        if spec.output_path is not None:
            return Path(spec.output_path)

        captured = JobMethods._captured_output_path_from_log(log_path)
        if captured is not None:
            return Path(captured)

        base = Path(spec.data_path)
        return base.with_suffix(".predictions" + base.suffix)

    @staticmethod
    def _captured_output_path_from_log(log_path: Path) -> Optional[str]:
        if not log_path.exists():
            return None
        with open(log_path, "r", errors="replace") as f:
            for line in f:
                if _OUTPUT_PATH_MARKER in line:
                    return line.split(_OUTPUT_PATH_MARKER, 1)[1].strip()
        return None

    async def _emit(self, job_id: str, topic: str, data: dict) -> None:
        seq = await self.store.append_event(job_id, topic, data)
        await self.server.events.publish(
            job_id, Event(topic=topic, seq=seq, data=data, job_id=job_id)
        )

    async def cancel(self, params: dict, conn: Connection) -> dict:
        """Handle `jobs.cancel` — graceful stop or hard cancel of a running job."""
        job_id = params["job_id"]
        mode = params.get("mode", "cancel")
        record = await self._get_job_or_raise(job_id)
        await self._cancel_job_record(record, mode=mode)
        return {}

    async def _cancel_job_record(self, record: JobRecord, *, mode: str) -> None:
        job_id = record.job_id
        if record.state in TERMINAL_STATES:
            return

        if (
            record.pid is not None
            and record.process_started_at is not None
            and is_alive(record.pid, record.process_started_at)
        ):
            self._end_requested[job_id] = mode
            consumer = self._metrics_consumers.get(job_id)
            if (
                mode == "stop"
                and consumer is not None
                and consumer.request_training_stop()
            ):
                pass
            elif mode == "stop":
                send_stop_signal(record.pid)
            else:
                send_cancel_signal(record.pid, started_at=record.process_started_at)
        elif await self._cancel_waiting(job_id, "canceled before it started"):
            pass
        elif job_id in self._tasks:
            self._cancel_requested[job_id] = mode
        else:
            detail = "job's subprocess was not running when cancel was requested"
            await self.store.update_state(job_id, "failed", error=detail)
            await self._emit(
                job_id, "job.status", {"state": "failed", "detail": detail}
            )

    async def status(self, params: dict, conn: Connection) -> dict:
        """Handle `jobs.status` — a full snapshot of one job."""
        record = await self._get_job_or_raise(params["job_id"])
        summary = _spec_summary(record.spec)
        return {
            **_record_to_dict(record),
            **summary,
            "queue_position": self.queue_position(record.job_id),
            "queue_detail": self._queue_detail(record.job_id),
        }

    async def list_jobs(self, params: dict, conn: Connection) -> dict:
        """Handle `jobs.list` — a summary of every job this worker knows about.

        Newest first. Each entry is small enough to list hundreds of jobs: no
        full spec (`jobs.status` has it) and never inline labels.
        """
        jobs = []
        for r in await self.store.list_jobs():
            summary = _spec_summary(r.spec)
            summary.pop("spec")
            jobs.append(
                {
                    "job_id": r.job_id,
                    "state": r.state,
                    "created_at": r.created_at,
                    "updated_at": r.updated_at,
                    # When the job's process started (None while queued), so a
                    # client can say "started 5 min ago" rather than counting
                    # from submission.
                    "started_at": r.process_started_at,
                    # The paired device that submitted it (its node_id; see
                    # clients.list for the name).
                    "submitted_by": r.submitted_by,
                    "error": r.error,
                    "queue_position": self.queue_position(r.job_id),
                    # Why a queued job isn't running yet, when it isn't just
                    # its place in line (e.g. a local job holds the GPU).
                    "queue_detail": self._queue_detail(r.job_id),
                    # The trained model's folder name (sleap-nn run name, e.g.
                    # "260922_015758.centroid.n=19"), so a client can label a
                    # finished training job without a jobs.status per row.
                    "model_name": _model_name(r.result),
                    **summary,
                }
            )
        return {"jobs": jobs}

    async def subscribe(self, params: dict, conn: Connection) -> dict:
        """Handle `jobs.subscribe` — replay events-since-N, then live-subscribe."""
        job_id = params["job_id"]
        since_seq = params.get("since_seq", 0)
        await self._get_job_or_raise(job_id)  # 404s before subscribing to a ghost job

        self.server.events.subscribe(job_id, conn)

        backlog = await self.store.get_events_since(job_id, since_seq)
        for ev in backlog:
            await conn.send_event(
                Event(topic=ev.topic, seq=ev.seq, data=ev.data, job_id=job_id)
            )
        return {}

    async def delete(self, params: dict, conn: Connection) -> dict:
        """Handle `jobs.delete` — remove job records for finished runs.

        Only the `jobs`/`job_events` rows are removed — nothing under
        `job-runs/<id>` or the job's log file is touched, so a trained
        model, logs, and predictions all stay on disk; a client that wants
        those gone has to delete them itself (e.g. via `fs.*`/a mount), not
        through this method.

        All-or-nothing across `params["job_ids"]`: every id is checked
        first, and if any is unknown (`JOB_NOT_FOUND`) or active
        (`JOB_ACTIVE`), nothing is deleted. "Active" means this worker is
        currently running it or about to (tracked in `self._tasks`, which
        covers both "running" and "queued, waiting for a slot") — not
        simply "state is queued", since a `queued` job left behind with no
        tracked task (e.g. the worker restarted and nothing resumed it —
        see `resume_reattached`, which only ever resumes a "running" or
        "exited" job) can never finish on its own and is as dead as a
        terminal one, so it's deletable like any other.
        """
        job_ids = params["job_ids"]
        records = [await self._get_job_or_raise(job_id) for job_id in job_ids]
        for record in records:
            if self._is_job_active(record):
                raise ProtocolError(
                    JOB_ACTIVE, f"Job {record.job_id} is active and can't be deleted"
                )

        deleted = await self.store.delete_jobs(job_ids)
        self.server.events.drop(job_ids)
        return {"deleted": deleted}

    def _is_job_active(self, record: JobRecord) -> bool:
        """Whether `record` is currently running, or about to be, on this worker.

        See `delete`'s docstring for why this isn't just "state is queued
        or running".
        """
        return record.job_id in self._tasks or record.state == "running"

    async def fs_mounts(self, params: dict, conn: Connection) -> dict:
        """Handle `fs.mounts` — the shared folders (browsable roots)."""
        mounts = await asyncio.to_thread(self.file_manager.get_mounts)
        serve_folder = await asyncio.to_thread(
            lambda: getattr(self.file_manager, "serve_folder", None)
        )
        return {
            "mounts": mounts,
            "serve_folder": serve_folder,
        }

    async def fs_list(self, params: dict, conn: Connection) -> dict:
        """Handle `fs.list` — directory listing, scoped to configured mounts."""
        return await asyncio.to_thread(
            self.file_manager.list_directory, params["path"], params.get("offset", 0)
        )

    async def fs_stat(self, params: dict, conn: Connection) -> dict:
        """Handle `fs.stat` — metadata for one path, scoped to configured mounts."""
        return await asyncio.to_thread(self.file_manager.stat_path, params["path"])

    async def fs_read(self, params: dict, conn: Connection) -> dict:
        """Handle `fs.read` — a small direct byte range read, scoped to configured mounts."""
        return await asyncio.to_thread(
            self.file_manager.read_file,
            params["path"],
            params.get("offset", 0),
            params.get("length"),
        )

    async def _get_job_or_raise(self, job_id: str) -> JobRecord:
        record = await self.store.get_job(job_id)
        if record is None:
            raise ProtocolError(JOB_NOT_FOUND, f"No such job: {job_id}")
        return record


def _missing_inputs(spec) -> List[str]:
    """Input paths a job names that don't exist on this worker.

    Checked before spawning, so a moved or mistyped file fails the job in
    seconds instead of partway into training. Video files referenced *inside*
    an SLP are not checked here (that would mean parsing it); clients check
    those with `fs.stat` before submitting.
    """
    if isinstance(spec, TrainJobSpec):
        paths = [spec.labels_path, spec.val_labels_path, *spec.config_paths]
    else:
        paths = [spec.data_path, *spec.model_paths]
    return [p for p in paths if p and not Path(p).exists()]


def _model_name(result: Optional[dict]) -> Optional[str]:
    """Basename of a finished train job's `model_dir`, or None."""
    model_dir = (result or {}).get("model_dir")
    return Path(model_dir).name if model_dir else None


def _has_chain_outcome(result: Optional[dict]) -> bool:
    """Whether a completed train job's result already records a post-
    inference chaining attempt (`_chain_post_inference`'s dedupe marker —
    `chained_job_ids` and/or `chain_error`, always set together), meaning
    some sibling already handled chaining for this run.
    """
    return bool(result) and ("chained_job_ids" in result or "chain_error" in result)


def _spec_summary(spec) -> dict:
    """What a client needs to list or re-run a job, minus bulky/secret inline fields."""
    data = spec.to_dict()
    data.pop("labels_content", None)
    data.pop("labels_url_headers", None)
    if isinstance(data.get("labels_url"), str) and data["labels_url"]:
        data["labels_url"] = redact_labels_url(data["labels_url"])
    kind = data.get("type")
    return {
        "kind": kind,
        "model_types": data.get("model_types") or [],
        "labels_path": (
            data.get("labels_path") if kind == "train" else data.get("data_path")
        ),
        "project": data.get("project"),
        "run": data.get("run"),
        "post_inference": bool(data.get("post_inference")),
        "spec": data,
    }


def _record_to_dict(record: JobRecord) -> dict:
    return {
        "job_id": record.job_id,
        "state": record.state,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "started_at": record.process_started_at,
        "result": record.result,
        "error": record.error,
    }
