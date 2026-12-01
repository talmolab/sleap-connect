"""Tests for the durable SQLite job store."""

import asyncio

import pytest

from sleap_connect.jobs.spec import TrainJobSpec
from sleap_connect.jobs.store import JobStore, JobStoreError


@pytest.fixture
def spec():
    """A minimal valid TrainJobSpec for use in tests."""
    return TrainJobSpec(config_path="/data/centroid.yaml", max_epochs=10)


@pytest.fixture
async def store(tmp_path):
    """A JobStore backed by a temp-file SQLite database, connected and closed."""
    db_path = tmp_path / "jobs.sqlite"
    async with JobStore(db_path) as store:
        yield store


class TestCreateAndGetJob:
    """Tests for create_job / get_job / list_jobs."""

    async def test_create_job_returns_queued_record(self, store, spec):
        record = await store.create_job("job-1", spec)

        assert record.job_id == "job-1"
        assert record.state == "queued"
        assert record.spec.config_path == "/data/centroid.yaml"
        assert record.spec.max_epochs == 10
        assert record.result is None
        assert record.error is None

    async def test_get_job_roundtrips_spec(self, store, spec):
        await store.create_job("job-1", spec)

        fetched = await store.get_job("job-1")

        assert fetched is not None
        assert fetched.job_id == "job-1"
        assert isinstance(fetched.spec, TrainJobSpec)
        assert fetched.spec.config_path == "/data/centroid.yaml"

    async def test_get_job_returns_none_for_unknown_id(self, store):
        assert await store.get_job("does-not-exist") is None

    async def test_create_job_rejects_duplicate_id(self, store, spec):
        await store.create_job("job-1", spec)

        with pytest.raises(JobStoreError):
            await store.create_job("job-1", spec)

    async def test_list_jobs_orders_newest_first(self, store, spec):
        await store.create_job("job-1", spec)
        await store.create_job("job-2", spec)

        jobs = await store.list_jobs()

        assert [j.job_id for j in jobs] == ["job-2", "job-1"]


class TestUpdateState:
    """Tests for update_state."""

    async def test_update_state_transitions_job(self, store, spec):
        await store.create_job("job-1", spec)

        updated = await store.update_state("job-1", "running")

        assert updated.state == "running"
        assert updated.updated_at >= updated.created_at

    async def test_update_state_stores_terminal_result(self, store, spec):
        await store.create_job("job-1", spec)

        updated = await store.update_state(
            "job-1", "completed", result={"predictions": {"sha256": "abc", "size": 42}}
        )

        assert updated.state == "completed"
        assert updated.result == {"predictions": {"sha256": "abc", "size": 42}}

    async def test_update_state_stores_terminal_error(self, store, spec):
        await store.create_job("job-1", spec)

        updated = await store.update_state("job-1", "failed", error="OOM")

        assert updated.state == "failed"
        assert updated.error == "OOM"

    async def test_update_state_rejects_invalid_state(self, store, spec):
        await store.create_job("job-1", spec)

        with pytest.raises(JobStoreError):
            await store.update_state("job-1", "not-a-real-state")

    async def test_update_state_rejects_unknown_job(self, store):
        with pytest.raises(JobStoreError):
            await store.update_state("does-not-exist", "running")


class TestEvents:
    """Tests for append_event / get_events_since."""

    async def test_append_event_assigns_increasing_seq(self, store, spec):
        await store.create_job("job-1", spec)

        seq1 = await store.append_event("job-1", "job.log", {"line": "starting"})
        seq2 = await store.append_event("job-1", "job.log", {"line": "epoch 1"})

        assert seq1 == 1
        assert seq2 == 2

    async def test_append_event_rejects_unknown_job(self, store):
        with pytest.raises(JobStoreError):
            await store.append_event("does-not-exist", "job.log", {"line": "x"})

    async def test_concurrent_appends_to_the_same_job_get_distinct_seqs(
        self, store, spec
    ):
        # Regression test: seq assignment is a read-then-write
        # (SELECT MAX then INSERT), which isn't atomic at the SQL level.
        # Fire many concurrent appends for the same job and confirm every
        # one lands with a unique, gapless seq — no IntegrityError, no lost
        # writes from two calls computing the same next_seq.
        await store.create_job("job-1", spec)

        seqs = await asyncio.gather(
            *[
                store.append_event("job-1", "job.log", {"line": f"line-{i}"})
                for i in range(20)
            ]
        )

        assert sorted(seqs) == list(range(1, 21))

    async def test_get_events_since_zero_returns_full_history(self, store, spec):
        await store.create_job("job-1", spec)
        await store.append_event("job-1", "job.log", {"line": "a"})
        await store.append_event("job-1", "job.log", {"line": "b"})

        events = await store.get_events_since("job-1", since_seq=0)

        assert [e.data["line"] for e in events] == ["a", "b"]
        assert [e.seq for e in events] == [1, 2]

    async def test_get_events_since_n_returns_only_newer(self, store, spec):
        await store.create_job("job-1", spec)
        await store.append_event("job-1", "job.log", {"line": "a"})
        await store.append_event("job-1", "job.log", {"line": "b"})
        await store.append_event("job-1", "job.log", {"line": "c"})

        events = await store.get_events_since("job-1", since_seq=1)

        assert [e.data["line"] for e in events] == ["b", "c"]

    async def test_events_are_scoped_per_job(self, store, spec):
        await store.create_job("job-1", spec)
        await store.create_job("job-2", spec)
        await store.append_event("job-1", "job.log", {"line": "job1-a"})
        await store.append_event("job-2", "job.log", {"line": "job2-a"})

        job1_events = await store.get_events_since("job-1")
        job2_events = await store.get_events_since("job-2")

        assert [e.data["line"] for e in job1_events] == ["job1-a"]
        assert [e.data["line"] for e in job2_events] == ["job2-a"]


class TestDeleteJobs:
    """Tests for `delete_jobs` — removing job + event rows, never files."""

    async def test_deletes_the_job_record(self, store, spec):
        await store.create_job("job-1", spec)

        deleted = await store.delete_jobs(["job-1"])

        assert deleted == ["job-1"]
        assert await store.get_job("job-1") is None

    async def test_deletes_the_jobs_events_too(self, store, spec):
        await store.create_job("job-1", spec)
        await store.append_event("job-1", "job.log", {"line": "a"})
        await store.append_event("job-1", "job.log", {"line": "b"})

        await store.delete_jobs(["job-1"])

        # get_events_since would normally raise nothing even for an unknown
        # job (it's just a SELECT), so check the underlying table directly
        # to prove the rows are actually gone, not just unreachable.
        cursor = await store._conn.execute(
            "SELECT COUNT(*) FROM job_events WHERE job_id = ?", ("job-1",)
        )
        (count,) = await cursor.fetchone()
        assert count == 0

    async def test_deletes_several_jobs_in_one_call(self, store, spec):
        await store.create_job("job-1", spec)
        await store.create_job("job-2", spec)
        await store.create_job("job-3", spec)

        deleted = await store.delete_jobs(["job-1", "job-2"])

        assert sorted(deleted) == ["job-1", "job-2"]
        assert await store.get_job("job-1") is None
        assert await store.get_job("job-2") is None
        assert await store.get_job("job-3") is not None

    async def test_pops_the_jobs_event_lock(self, store, spec):
        await store.create_job("job-1", spec)
        await store.append_event("job-1", "job.log", {"line": "a"})  # creates the lock
        assert "job-1" in store._event_locks

        await store.delete_jobs(["job-1"])

        assert "job-1" not in store._event_locks

    async def test_unknown_id_raises_and_deletes_nothing(self, store, spec):
        await store.create_job("job-1", spec)

        with pytest.raises(JobStoreError):
            await store.delete_jobs(["job-1", "does-not-exist"])

        # All-or-nothing: job-1 must survive a call that also named a
        # nonexistent id.
        assert await store.get_job("job-1") is not None

    async def test_other_jobs_rows_and_events_are_untouched(self, store, spec):
        await store.create_job("job-1", spec)
        await store.create_job("job-2", spec)
        await store.append_event("job-2", "job.log", {"line": "keep me"})

        await store.delete_jobs(["job-1"])

        remaining = await store.get_job("job-2")
        assert remaining is not None
        events = await store.get_events_since("job-2")
        assert [e.data["line"] for e in events] == ["keep me"]


class TestPersistence:
    """Tests that state survives across separate JobStore instances (reattach)."""

    async def test_job_and_events_survive_reconnect(self, tmp_path, spec):
        db_path = tmp_path / "jobs.sqlite"

        async with JobStore(db_path) as store:
            await store.create_job("job-1", spec)
            await store.update_state("job-1", "running")
            await store.append_event("job-1", "job.log", {"line": "hello"})

        # Simulate a worker restart: brand new JobStore instance, same file.
        async with JobStore(db_path) as reopened:
            record = await reopened.get_job("job-1")
            events = await reopened.get_events_since("job-1")

        assert record is not None
        assert record.state == "running"
        assert [e.data["line"] for e in events] == ["hello"]


class TestZmqPorts:
    async def test_set_zmq_ports_round_trips(self, store, spec):
        await store.create_job("job-p", spec)
        await store.set_zmq_ports("job-p", {"controller": 9100, "publish": 9101})
        record = await store.get_job("job-p")
        assert record.zmq_ports == {"controller": 9100, "publish": 9101}

    async def test_zmq_ports_default_to_none(self, store, spec):
        await store.create_job("job-q", spec)
        assert (await store.get_job("job-q")).zmq_ports is None

    async def test_set_zmq_ports_on_unknown_job_raises(self, store):
        with pytest.raises(JobStoreError):
            await store.set_zmq_ports("nope", {"controller": 1, "publish": 2})

    async def test_an_older_database_gains_the_column(self, tmp_path, spec):
        # A jobs.sqlite from before zmq_ports existed keeps working.
        import sqlite3

        db = tmp_path / "old.sqlite"
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY, spec_json TEXT NOT NULL,
                state TEXT NOT NULL, created_at REAL NOT NULL,
                updated_at REAL NOT NULL, result_json TEXT, error TEXT,
                pid INTEGER, process_started_at REAL, log_path TEXT
            );
            """)
        conn.execute(
            "INSERT INTO jobs (job_id, spec_json, state, created_at, updated_at)"
            " VALUES (?, ?, 'completed', 0, 0)",
            ("old-job", spec.to_json()),
        )
        conn.commit()
        conn.close()

        async with JobStore(db) as store:
            old = await store.get_job("old-job")
            assert old.zmq_ports is None
            await store.create_job("new-job", spec)
            await store.set_zmq_ports("new-job", {"controller": 9200, "publish": 9201})
            assert (await store.get_job("new-job")).zmq_ports["publish"] == 9201


class TestWalAndReadOnlyMode:
    """Tests for WAL journal mode, busy_timeout, and read-only queries."""

    async def test_connect_enables_wal_and_busy_timeout(self, tmp_path):
        db = tmp_path / "jobs.sqlite"
        async with JobStore(db) as store:
            cur_mode = await store._conn.execute("PRAGMA journal_mode")
            (mode,) = await cur_mode.fetchone()
            cur_busy = await store._conn.execute("PRAGMA busy_timeout")
            (busy_ms,) = await cur_busy.fetchone()
        assert mode.lower() == "wal"
        assert busy_ms == 5000

    async def test_read_only_count_succeeds_during_concurrent_write_lock(
        self, tmp_path, spec
    ):
        import sqlite3

        db = tmp_path / "jobs.sqlite"
        async with JobStore(db) as store:
            await store.create_job("job-run", spec)
            await store.update_state("job-run", "running")
            await store.create_job("job-q", spec)

        # Hold an open write transaction in a separate connection.
        writer = sqlite3.connect(db)
        try:
            writer.execute("PRAGMA busy_timeout=5000")
            writer.execute("BEGIN IMMEDIATE")
            writer.execute(
                "INSERT INTO jobs (job_id, spec_json, state, created_at, updated_at) "
                "VALUES ('job-uncommitted', ?, 'queued', 0, 0)",
                (spec.to_json(),),
            )
            async with JobStore(db, read_only=True) as ro:
                counts = await ro.count_by_state()
                jobs = await ro.list_jobs()
            assert counts == {"running": 1, "queued": 1}
            assert len(jobs) == 2
        finally:
            writer.rollback()
            writer.close()

    async def test_read_only_handles_empty_db_without_writing_schema(self, tmp_path):
        db = tmp_path / "empty.sqlite"
        db.touch()
        async with JobStore(db, read_only=True) as ro:
            assert await ro.count_by_state() == {}
            assert await ro.list_jobs() == []
            assert await ro.get_job("missing") is None
        assert db.stat().st_size == 0
