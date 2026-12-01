"""Durable, transport-independent job log and event store.

Persists job state and per-job events (status transitions, log lines,
training metrics, downsampled loss curves, results) to a local SQLite
database, so that:

- A worker restart can reattach to jobs it was running (the job's own
  ``sleap-nn`` subprocess survives independently; this store is what lets the
  worker rediscover what it was doing).
- A client can disconnect and reconnect hours later and replay everything
  it missed via `get_events_since`, instead of only ever seeing live-only
  forwarded messages.

This module is intentionally standalone: it does not depend on the
websocket/rooms-based signaling protocol in `sleap_connect.worker.state_manager`
or `sleap_connect.worker.job_coordinator`, and is not wired into job execution
yet. It mirrors the job/event model from the sleap-connect protocol v1 spec
(``job.status`` / ``job.log`` / ``job.metric`` / ``job.curve`` / ``job.result``
topics, per-job monotonic ``seq`` for events-since-N replay).
"""

import asyncio
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import aiosqlite

from sleap_connect.jobs.spec import TrackJobSpec, TrainJobSpec, parse_job_spec

DEFAULT_BUSY_TIMEOUT_MS = 5000

JobSpec = Union[TrainJobSpec, TrackJobSpec]

# Job lifecycle states — see protocol v1 spec §4.3.
JOB_STATES = ("queued", "running", "completed", "failed", "canceled")
TERMINAL_STATES = ("completed", "failed", "canceled")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    spec_json TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    result_json TEXT,
    error TEXT,
    pid INTEGER,
    process_started_at REAL,
    log_path TEXT,
    zmq_ports_json TEXT
);

CREATE TABLE IF NOT EXISTS job_events (
    job_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    topic TEXT NOT NULL,
    data_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (job_id, seq),
    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
);
"""

# Columns added after the first release: (name, type). `connect` adds any
# missing from an existing database, so an older jobs.sqlite keeps working.
_ADDED_COLUMNS = (("zmq_ports_json", "TEXT"), ("submitted_by", "TEXT"))


class JobStoreError(Exception):
    """Raised for invalid job-store operations (unknown job, bad state, ...)."""


@dataclass
class JobRecord:
    """A durable job record.

    Attributes:
        job_id: Worker-assigned job identifier.
        spec: The parsed job spec (TrainJobSpec or TrackJobSpec).
        state: Current lifecycle state — one of `JOB_STATES`.
        created_at: Unix timestamp the job was created.
        updated_at: Unix timestamp of the last state change.
        result: Terminal result payload (e.g. blob refs), if any.
        error: Terminal error message, if any.
        pid: PID of the job's detached subprocess, if it has been spawned.
        process_started_at: The subprocess's own start time (from the OS,
            not this record's created_at) — recorded alongside `pid` so a
            later liveness check can guard against PID reuse: a PID match
            with a different start time means it's a different process that
            happens to have recycled the same PID, not the one we spawned.
        log_path: Path to the subprocess's redirected stdout/stderr log file.
            Logging to a file (rather than an in-process pipe) is what makes
            reattachment possible — a pipe's read end dies with whichever
            process originally spawned the child, but a file on disk can be
            tailed by a totally different (e.g. post-restart) process.
        submitted_by: The node_id of the paired device that submitted the
            job (see the trust store for its name), or None for jobs from
            before this was recorded.
        zmq_ports: The ZMQ ports a train job's sleap-nn was launched with
            (``{"controller": ..., "publish": ...}``), so a restarted worker
            rebinds the same ones. None for track jobs, jobs run without
            metrics, and records from before this was stored.
    """

    job_id: str
    spec: JobSpec
    state: str
    created_at: float
    updated_at: float
    result: Optional[dict] = None
    error: Optional[str] = None
    pid: Optional[int] = None
    process_started_at: Optional[float] = None
    log_path: Optional[str] = None
    zmq_ports: Optional[Dict[str, int]] = None
    submitted_by: Optional[str] = None


@dataclass
class JobEvent:
    """A single durable event in a job's event log.

    Attributes:
        job_id: The job this event belongs to.
        seq: Per-job monotonic sequence number, starting at 1.
        topic: Event topic (e.g. "job.status", "job.log", "job.metric").
        data: Topic-specific payload.
        created_at: Unix timestamp the event was recorded.
    """

    job_id: str
    seq: int
    topic: str
    data: dict
    created_at: float


class JobStore:
    """Async SQLite-backed store for job records and their event logs.

    Usage:
        store = JobStore(db_path)
        await store.connect()
        try:
            ...
        finally:
            await store.close()

    Or as an async context manager:
        async with JobStore(db_path) as store:
            ...
    """

    def __init__(self, db_path: Union[str, Path], *, read_only: bool = False):
        """Initialize the store.

        Args:
            db_path: Path to the SQLite database file. Created if it doesn't
                exist (unless `read_only=True`). Use ":memory:" for an ephemeral
                in-process store (mainly useful in tests — an in-memory store
                can't survive a worker restart, which defeats the point in
                production).
            read_only: If True, open an existing database strictly read-only
                (`?mode=ro`) without creating files, running schema DDL, or
                taking write locks.
        """
        self._db_path = str(db_path)
        self._read_only = bool(read_only)
        self._conn: Optional[aiosqlite.Connection] = None
        # Serializes append_event's read-then-write seq assignment per job —
        # see append_event's docstring for why this is needed even though
        # today's only caller happens not to trigger the race in practice.
        self._event_locks: Dict[str, asyncio.Lock] = {}

    async def connect(self) -> None:
        """Open the database connection and ensure WAL mode + schema (when writable)."""
        if self._read_only and self._db_path != ":memory:":
            uri = Path(self._db_path).resolve().as_uri() + "?mode=ro"
            self._conn = await aiosqlite.connect(uri, uri=True)
            self._conn.row_factory = aiosqlite.Row
            await self._conn.execute(f"PRAGMA busy_timeout={DEFAULT_BUSY_TIMEOUT_MS}")
            return

        if self._db_path != ":memory:":
            from sleap_connect.protocol_v1.security import (
                ensure_dir_0700,
                restrict_file_0600,
            )

            ensure_dir_0700(Path(self._db_path).parent)
        self._conn = await aiosqlite.connect(self._db_path)
        if self._db_path != ":memory:":
            restrict_file_0600(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(f"PRAGMA busy_timeout={DEFAULT_BUSY_TIMEOUT_MS}")
        if self._db_path != ":memory:":
            await self._conn.execute("PRAGMA journal_mode=WAL")

        # Skip DDL + commit when schema and migrated columns already exist so
        # re-opening an existing DB doesn't take unnecessary write locks.
        cursor = await self._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name IN ('jobs', 'job_events')"
        )
        tables = {row["name"] for row in await cursor.fetchall()}
        needs_commit = False
        if tables != {"jobs", "job_events"}:
            await self._conn.executescript(_SCHEMA)
            needs_commit = True
        cursor = await self._conn.execute("PRAGMA table_info(jobs)")
        existing = {row["name"] for row in await cursor.fetchall()}
        for name, col_type in _ADDED_COLUMNS:
            if name not in existing:
                await self._conn.execute(
                    f"ALTER TABLE jobs ADD COLUMN {name} {col_type}"
                )
                needs_commit = True
        if needs_commit:
            await self._conn.commit()

    async def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> "JobStore":
        await self.connect()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise JobStoreError("JobStore is not connected — call connect() first")
        return self._conn

    async def create_job(
        self, job_id: str, spec: JobSpec, submitted_by: Optional[str] = None
    ) -> JobRecord:
        """Create a new job record in the "queued" state.

        Args:
            job_id: Worker-assigned job identifier. Must be unique.
            spec: The job's TrainJobSpec or TrackJobSpec.
            submitted_by: The node_id of the paired device that submitted it.

        Returns:
            The created JobRecord.

        Raises:
            JobStoreError: If a job with this job_id already exists.
        """
        conn = self._require_conn()
        now = time.time()
        try:
            await conn.execute(
                """
                INSERT INTO jobs
                    (job_id, spec_json, state, created_at, updated_at, submitted_by)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, spec.to_json(), "queued", now, now, submitted_by),
            )
            await conn.commit()
        except aiosqlite.IntegrityError as e:
            raise JobStoreError(f"Job {job_id!r} already exists") from e

        return JobRecord(
            job_id=job_id, spec=spec, state="queued", created_at=now, updated_at=now
        )

    async def get_job(self, job_id: str) -> Optional[JobRecord]:
        """Fetch a job record by ID.

        Args:
            job_id: The job identifier.

        Returns:
            The JobRecord, or None if no such job exists.
        """
        conn = self._require_conn()
        try:
            cursor = await conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            )
            row = await cursor.fetchone()
        except sqlite3.OperationalError as e:
            if self._read_only and "no such table" in str(e).lower():
                return None
            raise
        if row is None:
            return None
        return self._row_to_record(row)

    async def list_jobs(self) -> List[JobRecord]:
        """List all job records, most recently created first.

        Returns:
            A list of JobRecords.
        """
        conn = self._require_conn()
        try:
            cursor = await conn.execute("SELECT * FROM jobs ORDER BY created_at DESC")
            rows = await cursor.fetchall()
        except sqlite3.OperationalError as e:
            if self._read_only and "no such table" in str(e).lower():
                return []
            raise
        return [self._row_to_record(row) for row in rows]

    async def count_by_state(self) -> Dict[str, int]:
        """Return `{state: count}` across all jobs without deserializing specs."""
        conn = self._require_conn()
        try:
            cursor = await conn.execute(
                "SELECT state, COUNT(*) AS cnt FROM jobs GROUP BY state"
            )
            rows = await cursor.fetchall()
        except sqlite3.OperationalError as e:
            if self._read_only and "no such table" in str(e).lower():
                return {}
            raise
        return {row["state"]: int(row["cnt"]) for row in rows}

    async def update_state(
        self,
        job_id: str,
        state: str,
        *,
        result: Optional[dict] = None,
        error: Optional[str] = None,
    ) -> JobRecord:
        """Update a job's lifecycle state.

        Args:
            job_id: The job identifier.
            state: New state — must be one of `JOB_STATES`.
            result: Terminal result payload (e.g. blob refs). Only meaningful
                for terminal states.
            error: Terminal error message. Only meaningful for terminal states.

        Returns:
            The updated JobRecord.

        Raises:
            JobStoreError: If the job doesn't exist or `state` is invalid.
        """
        if state not in JOB_STATES:
            raise JobStoreError(
                f"Invalid job state {state!r}; must be one of {JOB_STATES}"
            )

        conn = self._require_conn()
        now = time.time()
        result_json = json.dumps(result) if result is not None else None
        cursor = await conn.execute(
            """
            UPDATE jobs
            SET state = ?, updated_at = ?, result_json = ?, error = ?
            WHERE job_id = ?
            """,
            (state, now, result_json, error, job_id),
        )
        await conn.commit()
        if cursor.rowcount == 0:
            raise JobStoreError(f"No such job: {job_id!r}")

        record = await self.get_job(job_id)
        assert record is not None
        return record

    async def set_process_info(
        self, job_id: str, pid: int, process_started_at: float, log_path: str
    ) -> JobRecord:
        """Record the detached subprocess spawned for a job.

        Call this immediately after spawning, before awaiting the process —
        if the worker crashes before this lands, `reattach_all` has nothing
        to find and the job is correctly treated as lost, matching reality.

        Args:
            job_id: The job identifier. Must already exist.
            pid: PID of the spawned subprocess.
            process_started_at: The subprocess's own start time, as reported
                by the OS (not `time.time()` at spawn) — see `JobRecord.
                process_started_at` for why this matters.
            log_path: Path to the subprocess's redirected stdout/stderr log.

        Returns:
            The updated JobRecord.

        Raises:
            JobStoreError: If the job doesn't exist.
        """
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            UPDATE jobs
            SET pid = ?, process_started_at = ?, log_path = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (pid, process_started_at, log_path, time.time(), job_id),
        )
        await conn.commit()
        if cursor.rowcount == 0:
            raise JobStoreError(f"No such job: {job_id!r}")

        record = await self.get_job(job_id)
        assert record is not None
        return record

    async def set_zmq_ports(self, job_id: str, ports: Dict[str, int]) -> None:
        """Record the ZMQ ports a train job's sleap-nn is launched with.

        Raises:
            JobStoreError: If the job doesn't exist.
        """
        conn = self._require_conn()
        cursor = await conn.execute(
            "UPDATE jobs SET zmq_ports_json = ? WHERE job_id = ?",
            (json.dumps(ports), job_id),
        )
        await conn.commit()
        if cursor.rowcount == 0:
            raise JobStoreError(f"No such job: {job_id!r}")

    async def append_event(self, job_id: str, topic: str, data: dict) -> int:
        """Append an event to a job's durable event log.

        Args:
            job_id: The job this event belongs to. Must already exist.
            topic: Event topic (e.g. "job.status", "job.log", "job.metric",
                "job.curve", "job.result").
            data: Topic-specific JSON-serializable payload.

        Returns:
            The event's assigned sequence number (per-job monotonic, starting
            at 1).

        Raises:
            JobStoreError: If the job doesn't exist.

        Note:
            Assigning `next_seq` is a read (``SELECT MAX(seq)``) followed by
            a separate write (``INSERT``), which is not atomic at the SQL
            level — two genuinely concurrent calls for the *same* `job_id`
            could otherwise both read the same max and either collide on
            the ``(job_id, seq)`` primary key or silently assign a
            duplicate. Guarded here with a per-job `asyncio.Lock` so the
            store is correct regardless of caller concurrency, rather than
            relying on callers to serialize their own emits.
        """
        conn = self._require_conn()

        job = await self.get_job(job_id)
        if job is None:
            raise JobStoreError(f"No such job: {job_id!r}")

        lock = self._event_locks.setdefault(job_id, asyncio.Lock())
        async with lock:
            cursor = await conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM job_events WHERE job_id = ?",
                (job_id,),
            )
            row = await cursor.fetchone()
            next_seq = row[0]

            await conn.execute(
                """
                INSERT INTO job_events (job_id, seq, topic, data_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, next_seq, topic, json.dumps(data), time.time()),
            )
            await conn.commit()
            return next_seq

    async def delete_jobs(self, job_ids: List[str]) -> List[str]:
        """Permanently delete job records and their event logs.

        Deletes every id's `job_events` rows, then its `jobs` row, all in
        one transaction (so a crash mid-delete can't leave a job's events
        orphaned, or a job deleted but its events left behind — the FK
        above isn't enforced, so SQLite wouldn't catch that itself). Never
        touches anything on disk (the job's log file, its `job-runs/<id>`
        working directory, a trained model, predictions, ...) — this store
        only owns the rows; whether a job is safe to delete at all (e.g.
        not currently running) is the caller's decision, not this method's
        (see `sleap_connect.protocol_v1.job_methods.JobMethods.delete`).

        Args:
            job_ids: The job ids to delete. All-or-nothing: if any doesn't
                exist, nothing is deleted.

        Returns:
            `job_ids`, unchanged — so a caller can return it straight back
            as `{"deleted": ...}`.

        Raises:
            JobStoreError: If any id in `job_ids` doesn't exist.
        """
        conn = self._require_conn()
        for job_id in job_ids:
            if await self.get_job(job_id) is None:
                raise JobStoreError(f"No such job: {job_id!r}")

        for job_id in job_ids:
            await conn.execute("DELETE FROM job_events WHERE job_id = ?", (job_id,))
            await conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        await conn.commit()

        for job_id in job_ids:
            self._event_locks.pop(job_id, None)
        return list(job_ids)

    async def get_events_since(self, job_id: str, since_seq: int = 0) -> List[JobEvent]:
        """Fetch all events for a job with seq > since_seq, in order.

        Args:
            job_id: The job identifier.
            since_seq: Return only events after this sequence number. 0 (the
                default) returns the full history — this is how a client
                that's never seen a job live still gets its complete log on
                reattach.

        Returns:
            A list of JobEvents, ordered by seq ascending.
        """
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT * FROM job_events
            WHERE job_id = ? AND seq > ?
            ORDER BY seq ASC
            """,
            (job_id, since_seq),
        )
        rows = await cursor.fetchall()
        return [
            JobEvent(
                job_id=row["job_id"],
                seq=row["seq"],
                topic=row["topic"],
                data=json.loads(row["data_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> JobRecord:
        keys = set(row.keys())
        zmq_raw = row["zmq_ports_json"] if "zmq_ports_json" in keys else None
        submitted_by = row["submitted_by"] if "submitted_by" in keys else None
        return JobRecord(
            job_id=row["job_id"],
            spec=parse_job_spec(row["spec_json"]),
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error=row["error"],
            pid=row["pid"],
            process_started_at=row["process_started_at"],
            log_path=row["log_path"],
            zmq_ports=json.loads(zmq_raw) if zmq_raw else None,
            submitted_by=submitted_by,
        )
