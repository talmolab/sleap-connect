"""Tests for detached subprocess spawning, liveness checks, and reattach.

Uses real subprocesses (short-lived Python interpreter invocations) rather
than mocks — the whole point of this module is real OS process-group and
start-time semantics, which mocks can't meaningfully verify.
"""

import asyncio
import os
import signal
import sys

import pytest

from sleap_connect.jobs.process import (
    is_alive,
    reattach_all,
    send_stop_signal,
    read_exit_code,
    spawn_detached,
)
from sleap_connect.jobs.spec import TrainJobSpec
from sleap_connect.jobs.store import JobStore


@pytest.fixture
def spec():
    """A minimal valid TrainJobSpec for use in tests."""
    return TrainJobSpec(config_path="/data/centroid.yaml")


@pytest.fixture
async def store(tmp_path):
    """A JobStore backed by a temp-file SQLite database."""
    async with JobStore(tmp_path / "jobs.sqlite") as store:
        yield store


class TestSpawnDetached:
    """Tests for spawn_detached."""

    async def test_records_process_info_on_the_job(self, store, spec, tmp_path):
        await store.create_job("job-1", spec)
        log_path = tmp_path / "job-1.log"

        process = await spawn_detached(
            [sys.executable, "-c", "print('hello')"],
            job_id="job-1",
            store=store,
            log_path=log_path,
        )
        await process.wait()

        record = await store.get_job("job-1")
        assert record.pid == process.pid
        assert record.process_started_at is not None
        assert record.log_path == str(log_path)

    async def test_subprocess_output_lands_in_the_log_file(self, store, spec, tmp_path):
        await store.create_job("job-1", spec)
        log_path = tmp_path / "job-1.log"

        process = await spawn_detached(
            [sys.executable, "-c", "print('hello from subprocess')"],
            job_id="job-1",
            store=store,
            log_path=log_path,
        )
        await process.wait()

        assert "hello from subprocess" in log_path.read_text()

    async def test_creates_parent_directory_for_log_path(self, store, spec, tmp_path):
        await store.create_job("job-1", spec)
        log_path = tmp_path / "nested" / "dir" / "job-1.log"

        process = await spawn_detached(
            [sys.executable, "-c", "pass"],
            job_id="job-1",
            store=store,
            log_path=log_path,
        )
        await process.wait()

        assert log_path.exists()

    async def test_a_process_that_already_exited_is_still_recorded(
        self, store, spec, tmp_path, monkeypatch
    ):
        """On Windows a command that ends at once can be gone before its
        start time is read (POSIX keeps a zombie). That must not fail the
        job: it's recorded, and wait() still reports how it exited.
        """
        import psutil

        from sleap_connect.jobs import process as process_module

        def _gone(pid):
            raise psutil.NoSuchProcess(pid)

        monkeypatch.setattr(process_module.psutil, "Process", _gone)
        await store.create_job("job-1", spec)

        process = await spawn_detached(
            [sys.executable, "-c", "raise SystemExit(3)"],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )

        assert await process.wait() == 3
        record = await store.get_job("job-1")
        assert record.pid == process.pid
        assert record.process_started_at is not None

    async def test_kills_the_process_if_recording_it_fails(self, store, spec, tmp_path):
        """If store.set_process_info raises after the subprocess is already
        running, we have no other way to find it later — spawn_detached
        must kill it rather than leave an orphan.

        The failure happens *inside* spawn_detached, after the process
        already exists, so the caller never gets a `process` handle back —
        this test captures the PID from the fake store's call instead, and
        checks liveness via that.
        """
        import psutil

        await store.create_job("job-1", spec)
        captured = {}

        class _FailingStore:
            async def set_process_info(self, job_id, pid, started_at, log_path):
                captured["pid"] = pid
                raise RuntimeError("simulated store failure")

        with pytest.raises(RuntimeError, match="simulated store failure"):
            await spawn_detached(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                job_id="job-1",
                store=_FailingStore(),
                log_path=tmp_path / "job-1.log",
            )

        assert "pid" in captured
        pid = captured["pid"]
        for _ in range(20):  # give the kill a moment to land
            if not psutil.pid_exists(pid):
                break
            await asyncio.sleep(0.1)
        assert not psutil.pid_exists(pid), (
            "spawn_detached should have killed the process after "
            "set_process_info failed, but it's still running"
        )


class TestIsAlive:
    """Tests for is_alive."""

    async def test_true_for_a_running_process(self):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(2)"
        )
        try:
            import psutil

            started_at = psutil.Process(process.pid).create_time()
            assert is_alive(process.pid, started_at) is True
        finally:
            process.kill()
            await process.wait()

    async def test_false_after_the_process_exits(self):
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", "pass")
        import psutil

        started_at = psutil.Process(process.pid).create_time()
        await process.wait()

        assert is_alive(process.pid, started_at) is False

    async def test_false_when_start_time_does_not_match(self):
        """Guards against PID reuse: same PID, wrong recorded start time."""
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(2)"
        )
        try:
            wrong_started_at = 1.0  # clearly not this process's real start time
            assert is_alive(process.pid, wrong_started_at) is False
        finally:
            process.kill()
            await process.wait()

    async def test_false_on_access_denied_instead_of_raising(self, monkeypatch):
        """A PID that exists but we can't inspect (e.g. reused by another
        user on a shared machine) must be treated as "not alive", not
        propagate an exception — reattach_all calls this in a loop over
        every "running" job, and one permission error shouldn't abort
        reconciling the rest.
        """
        import os

        import psutil

        def _raise_access_denied(self):
            raise psutil.AccessDenied(pid=self.pid)

        monkeypatch.setattr(psutil.Process, "create_time", _raise_access_denied)

        # Use this test process's own (genuinely alive) PID so the failure
        # comes from the patched create_time(), not from the PID simply not
        # existing.
        assert is_alive(os.getpid(), started_at=100.0) is False


class TestReattachAll:
    """Tests for reattach_all."""

    async def test_leaves_a_genuinely_running_job_running(self, store, spec, tmp_path):
        await store.create_job("job-1", spec)
        await store.update_state("job-1", "running")
        process = await spawn_detached(
            [sys.executable, "-c", "import time; time.sleep(2)"],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )
        try:
            outcomes = await reattach_all(store)

            assert outcomes == {"job-1": "reattached"}
            record = await store.get_job("job-1")
            assert record.state == "running"
        finally:
            process.kill()
            await process.wait()

    async def test_a_job_that_exited_while_no_worker_ran_is_left_to_finalize(
        self, store, spec, tmp_path
    ):
        await store.create_job("job-1", spec)
        await store.update_state("job-1", "running")
        process = await spawn_detached(
            [sys.executable, "-c", "pass"],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )
        await process.wait()  # let it actually exit before reattaching

        outcomes = await reattach_all(store)

        # Its exit code was recorded, so the caller can still tell whether it
        # succeeded — reattach_all must not preemptively mark it failed.
        assert outcomes == {"job-1": "exited"}
        assert (await store.get_job("job-1")).state == "running"
        assert read_exit_code(tmp_path / "job-1.log") == 0

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
    async def test_marks_a_dead_job_with_no_exit_code_failed(
        self, store, spec, tmp_path
    ):
        await store.create_job("job-1", spec)
        await store.update_state("job-1", "running")
        process = await spawn_detached(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )
        # SIGKILL the whole group (e.g. OOM killer, reboot): nothing gets to
        # record an exit code.
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()

        outcomes = await reattach_all(store)

        assert outcomes == {"job-1": "marked_failed"}
        record = await store.get_job("job-1")
        assert record.state == "failed"
        assert "worker restarted" in record.error

    async def test_ignores_jobs_that_are_not_running(self, store, spec):
        await store.create_job("job-1", spec)
        await store.update_state("job-1", "completed", result={"ok": True})
        await store.create_job("job-2", spec)  # stays "queued"

        outcomes = await reattach_all(store)

        assert outcomes == {}
        assert (await store.get_job("job-1")).state == "completed"
        assert (await store.get_job("job-2")).state == "queued"

    async def test_treats_a_job_with_no_recorded_process_as_dead(self, store, spec):
        # A job marked "running" that never got set_process_info called on
        # it (e.g. the worker crashed between create_job and spawn_detached)
        # has no pid to check — it must be treated as lost, not skipped.
        await store.create_job("job-1", spec)
        await store.update_state("job-1", "running")

        outcomes = await reattach_all(store)

        assert outcomes == {"job-1": "marked_failed"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only process groups/signals")
class TestSendCancelSignalTaskTracking:
    """`send_cancel_signal`'s SIGKILL-escalation task must be kept alive by a
    strong reference. asyncio only holds a *weak* reference to a task once
    nothing else does — an untracked fire-and-forget task can be garbage
    collected mid-`sleep()`, silently dropping the SIGKILL escalation.
    """

    async def test_escalation_survives_gc_and_still_kills_the_process(
        self, monkeypatch
    ):
        import gc

        import sleap_connect.jobs.process as process_module

        monkeypatch.setattr(process_module, "_CANCEL_GRACE_SECS", 0.05)

        # Ignores SIGTERM (so send_cancel_signal's initial signal doesn't
        # end it) and sleeps far longer than this test's timeout, so the
        # only thing that can end it is the SIGKILL escalation actually
        # firing. Prints once the handler is installed so the test can wait
        # for that instead of racing send_cancel_signal's SIGTERM against
        # the child's own startup (which would otherwise nondeterministically
        # kill it via the default SIGTERM handler before the ignore handler
        # is even in place).
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import signal, time, sys; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); "
            "time.sleep(30)",
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            await asyncio.wait_for(proc.stdout.readline(), timeout=3.0)

            assert len(process_module._background_tasks) == 0

            process_module.send_cancel_signal(proc.pid)

            assert len(process_module._background_tasks) == 1

            # The exact failure mode this test guards against: forcing a GC
            # pass right after scheduling the escalation task, before it's
            # had a chance to run. Without a strong reference, this can
            # collect the task outright.
            gc.collect()

            await asyncio.wait_for(proc.wait(), timeout=3.0)
            assert proc.returncode is not None
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

        # The done-callback that discards the task runs on the loop's next
        # iteration, not synchronously the instant the coroutine returns —
        # give it a moment.
        await asyncio.sleep(0.05)

        # Cleaned up once it completes — not a permanent leak either.
        assert len(process_module._background_tasks) == 0


class TestExitCodeRecording:
    """`spawn_detached` runs jobs under `_exit_code_wrapper.py`."""

    async def _run(self, store, spec, tmp_path, code):
        await store.create_job("job-1", spec)
        process = await spawn_detached(
            [sys.executable, "-c", code],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )
        return await process.wait()

    async def test_records_success(self, store, spec, tmp_path):
        rc = await self._run(store, spec, tmp_path, "print('hi')")
        assert rc == 0
        assert read_exit_code(tmp_path / "job-1.log") == 0
        assert "hi" in (tmp_path / "job-1.log").read_text()

    async def test_records_and_passes_through_a_failure(self, store, spec, tmp_path):
        rc = await self._run(store, spec, tmp_path, "raise SystemExit(3)")
        assert rc == 3
        assert read_exit_code(tmp_path / "job-1.log") == 3

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
    async def test_a_signal_death_is_recorded_and_passed_through(
        self, store, spec, tmp_path
    ):
        rc = await self._run(
            store,
            spec,
            tmp_path,
            "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
        )
        assert rc == -signal.SIGTERM
        assert read_exit_code(tmp_path / "job-1.log") == -signal.SIGTERM

    async def test_a_missing_command_is_recorded_as_127(self, store, spec, tmp_path):
        await store.create_job("job-1", spec)
        process = await spawn_detached(
            ["definitely-not-a-real-command-xyz"],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )
        assert await process.wait() == 127
        assert "Failed to start" in (tmp_path / "job-1.log").read_text()

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
    def test_a_stop_sent_before_the_job_starts_still_reaches_it(self, tmp_path):
        """A stop/cancel signal that lands after the wrapper starts ignoring
        signals but before it has started the job reaches only the wrapper;
        it must be passed on, or the job runs on as if never stopped.

        Reproduced exactly (not by timing): the wrapper runs in a subprocess
        whose Popen first delivers SIGINT to the wrapper itself, then starts
        the job.
        """
        import subprocess as sp
        import time

        from sleap_connect.jobs import process as process_module

        exit_path = tmp_path / "exit_code"
        driver = (
            "import os, runpy, signal, subprocess, sys\n"
            "real = subprocess.Popen\n"
            "def popen(*a, **k):\n"
            "    os.kill(os.getpid(), signal.SIGINT)  # lands in the gap\n"
            "    return real(*a, **k)\n"
            "subprocess.Popen = popen\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        started = time.monotonic()
        result = sp.run(
            [
                sys.executable,
                "-c",
                driver,
                str(process_module._EXIT_CODE_WRAPPER),
                str(exit_path),
                "--",
                sys.executable,
                "-c",
                "import time; time.sleep(30)",
            ],
            timeout=25,
        )

        assert time.monotonic() - started < 20, "the job never got the stop"
        assert result.returncode != 0
        assert int(exit_path.read_text()) != 0

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
    async def test_graceful_stop_reaches_the_job_and_the_wrapper_records_it(
        self, store, spec, tmp_path
    ):
        await store.create_job("job-1", spec)
        process = await spawn_detached(
            [
                sys.executable,
                "-c",
                "import signal, sys, time\n"
                "signal.signal(signal.SIGINT, lambda *a: sys.exit(7))\n"
                "print('ready', flush=True)\n"
                "time.sleep(30)",
            ],
            job_id="job-1",
            store=store,
            log_path=tmp_path / "job-1.log",
        )
        log = tmp_path / "job-1.log"
        for _ in range(100):
            if log.exists() and "ready" in log.read_text():
                break
            await asyncio.sleep(0.05)
        send_stop_signal(process.pid)
        assert await process.wait() == 7
        assert read_exit_code(log) == 7


class TestJobOutlivesTheWorkerProcess:
    """A real restart: the worker *process* exits with a task still waiting on
    the job. A job launched through asyncio's subprocess support was killed
    then on Linux (the transport kills a still-running child when it's torn
    down), so every `serve` restart left sleap-nn orphaned and the next worker
    found the job "lost". The job must outlive the worker.
    """

    def test_job_still_running_after_the_spawning_worker_exits(self, tmp_path):
        import subprocess

        import psutil

        worker = f"""
import asyncio, sys
from pathlib import Path
from sleap_connect.jobs.process import spawn_detached
from sleap_connect.jobs.spec import TrainJobSpec
from sleap_connect.jobs.store import JobStore

async def main():
    async with JobStore(Path({str(tmp_path / 'jobs.sqlite')!r})) as store:
        await store.create_job("j1", TrainJobSpec(config_path="/c.yaml"))
        proc = await spawn_detached(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            job_id="j1", store=store, log_path={str(tmp_path / 'j1.log')!r},
        )
        print(proc.pid, flush=True)
        asyncio.create_task(proc.wait())  # like serve: a task waits on the job
        await asyncio.sleep(0.5)

asyncio.run(main())  # exits with that task still pending, like serve shutting down
"""
        # The job logs to its own file, so it doesn't hold this pipe open.
        out = subprocess.run(
            [sys.executable, "-c", worker], capture_output=True, text=True, timeout=30
        )
        pid = int(out.stdout.strip().splitlines()[-1])
        try:
            import time

            time.sleep(0.5)
            assert psutil.pid_exists(pid), "the job's process died with the worker"
            assert psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
            assert not (tmp_path / "j1.exit").exists()
        finally:
            # Kill the job and its child (cross-platform: no killpg on Windows).
            try:
                job = psutil.Process(pid)
                for proc in [*job.children(recursive=True), job]:
                    proc.kill()
            except psutil.NoSuchProcess:
                pass


# A job whose main process exits on SIGTERM but leaves a child that ignores
# it (like a data-loader or DDP worker slow to shut down). Logs the child's
# PID once the child has installed its handler.
_JOB_WITH_STUBBORN_CHILD = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', "
    "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    'print("ready", flush=True); time.sleep(60)\'], stdout=subprocess.PIPE)\n'
    "child.stdout.readline()\n"
    "print('child', child.pid, flush=True)\n"
    "time.sleep(60)\n"
)


async def _spawn_job_with_stubborn_child(store, spec, tmp_path):
    """Spawn it as the worker does; returns (process, the child's PID)."""
    import time

    await store.create_job("job-1", spec)
    log_path = tmp_path / "job-1.log"
    process = await spawn_detached(
        [sys.executable, "-c", _JOB_WITH_STUBBORN_CHILD],
        job_id="job-1",
        store=store,
        log_path=log_path,
    )
    deadline = time.monotonic() + 10
    while "child" not in (log_path.read_text() if log_path.exists() else ""):
        assert time.monotonic() < deadline, "job never started its child"
        await asyncio.sleep(0.05)
    return process, int(log_path.read_text().split("child", 1)[1].split()[0])


def _running(pid) -> bool:
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _kill(pid) -> None:
    import psutil

    try:
        psutil.Process(pid).kill()
    except psutil.NoSuchProcess:
        pass


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
class TestCancelReachesTheWholeJob:
    async def test_cancel_kills_a_child_left_after_the_job_exits(
        self, store, spec, tmp_path, monkeypatch
    ):
        """The wrapper exits as soon as the job's main process does; the
        SIGKILL escalation used to give up then, leaving the child running
        (and holding the GPU) while the job showed as canceled.
        """
        import sleap_connect.jobs.process as process_module

        monkeypatch.setattr(process_module, "_CANCEL_GRACE_SECS", 0.5)
        process, child = await _spawn_job_with_stubborn_child(store, spec, tmp_path)
        try:
            process_module.send_cancel_signal(process.pid)
            assert await asyncio.wait_for(process.wait(), 5) == -signal.SIGTERM
            await asyncio.sleep(1.5)

            assert not _running(child)
        finally:
            _kill(child)

    async def test_cancel_with_started_at_kills_stubborn_child_and_guards_reuse(
        self, store, spec, tmp_path, monkeypatch
    ):
        import sleap_connect.jobs.process as process_module

        monkeypatch.setattr(process_module, "_CANCEL_GRACE_SECS", 0.5)
        process, child = await _spawn_job_with_stubborn_child(store, spec, tmp_path)
        record = await store.get_job("job-1")
        try:
            # Mismatched started_at (reused PID) must neither signal nor schedule escalation.
            process_module.send_cancel_signal(
                process.pid, started_at=record.process_started_at - 3600
            )
            assert len(process_module._background_tasks) == 0
            assert _running(process.pid)
            assert _running(child)

            # Matching started_at signals the group and escalates to kill the child.
            process_module.send_cancel_signal(
                process.pid, started_at=record.process_started_at
            )
            assert await asyncio.wait_for(process.wait(), 5) == -signal.SIGTERM
            await asyncio.sleep(1.5)

            assert not _running(child)
        finally:
            _kill(child)

    async def test_kill_job_ends_every_process_without_a_worker(
        self, store, spec, tmp_path, monkeypatch
    ):
        import sleap_connect.jobs.process as process_module

        monkeypatch.setattr(process_module, "_CANCEL_GRACE_SECS", 0.5)
        process, child = await _spawn_job_with_stubborn_child(store, spec, tmp_path)
        record = await store.get_job("job-1")
        try:
            killed = await asyncio.to_thread(
                process_module.kill_job, record.pid, record.process_started_at
            )
            await asyncio.wait_for(process.wait(), 5)

            assert killed == 3  # wrapper, job, child
            assert not _running(child)
        finally:
            _kill(child)

    def test_a_reused_pid_is_not_the_job(self):
        import psutil

        import sleap_connect.jobs.process as process_module

        # Our own PID, recorded as started long before this process was.
        started_at = psutil.Process().create_time() - 3600

        assert process_module.job_processes(os.getpid(), started_at) == []
        assert process_module.kill_job(os.getpid(), started_at) == 0
