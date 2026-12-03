"""Tests for `sleap-connect jobs` (list, queue, show, logs, stop, cancel).

The read commands run against a seeded job store with no worker running —
that they work offline is the point. `stop`/`cancel` run against a real
worker (`start_worker_server`) with a fake command builder, as in
test_job_methods.py, and a pidfile pointing at it, as `serve` writes.
"""

import asyncio
import json
import re
import sqlite3
import sys
import time

import pytest
from click.testing import CliRunner

from sleap_connect.jobs.spec import TrackJobSpec, TrainJobSpec
from sleap_connect.jobs.store import JobStore
from sleap_connect.protocol_v1 import daemon
from sleap_connect.protocol_v1 import job_methods as job_methods_module
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.jobs_cli import jobs
from sleap_connect.protocol_v1.runner import (
    identity_path,
    job_log_dir,
    job_store_path,
    open_trust_store,
    start_worker_server,
)

from .test_job_methods import (
    _FakeCommandBuilder,
    _wait_for_spawned,
    _wait_for_terminal,
)

DEVICE = "device-node-id-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def _invoke(data_dir, *args):
    return CliRunner().invoke(jobs, [*args, "--data-dir", str(data_dir)])


def _text(result) -> str:
    """Output with rich's colors, error-box borders and line wrapping undone.

    Where rich thinks the terminal takes color (CI does), it styles each
    `--option` in a message, so "--force ID" isn't a plain substring.
    """
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    return " ".join(plain.replace("│", " ").split())


def _set_up_worker(data_dir):
    """What `serve`/`pair` leave behind on the worker machine."""
    WorkerIdentity(identity_path(data_dir))
    return data_dir


async def _seed_async(data_dir):
    _set_up_worker(data_dir)
    log_dir = job_log_dir(data_dir)
    log_dir.mkdir(parents=True)
    async with JobStore(job_store_path(data_dir)) as store:
        # Completed training job, with a log full of progress-bar updates.
        await store.create_job(
            "job_done1",
            TrainJobSpec(
                config_path="/c.yaml",
                labels_path="/data/proj/labels.slp",
                model_types=["centroid"],
                labels_content="QUJD",
            ),
            submitted_by=DEVICE,
        )
        log = log_dir / "job_done1.log"
        log.write_text("start\nepoch 1\repoch 1 50%\repoch 1 100%\nsaved\ndone\n")
        await store.set_process_info("job_done1", 1, 1000.0, str(log))
        await store.update_state(
            "job_done1",
            "completed",
            result={"blobs": {}, "model_dir": "/data/proj/models/260922.centroid"},
        )
        # Failed inference job, from a device that has since unpaired.
        await store.create_job(
            "job_fail2",
            TrackJobSpec(
                data_path="/data/proj/video.mp4",
                model_paths=["/m/260922.centroid", "/m/260922.instance"],
            ),
            submitted_by="gone-device-zzzz",
        )
        await store.update_state("job_fail2", "failed", error="exit code 1")
        # Running, then two waiting.
        for job_id in ("job_run3", "job_wait4", "job_wait5"):
            await store.create_job(
                job_id,
                TrainJobSpec(
                    config_path="/c.yaml",
                    labels_path="/data/proj/labels.slp",
                    model_types=["centered_instance"],
                ),
                submitted_by=DEVICE,
            )
        await store.set_process_info("job_run3", 1, 2000.0, str(log_dir / "x.log"))
        await store.update_state("job_run3", "running")
    # Deterministic creation order (the store stamps wall-clock time).
    with sqlite3.connect(job_store_path(data_dir)) as db:
        for i, job_id in enumerate(
            ("job_done1", "job_fail2", "job_run3", "job_wait4", "job_wait5")
        ):
            db.execute(
                "UPDATE jobs SET created_at = ? WHERE job_id = ?",
                (time.time() - 1000 + i, job_id),
            )
    open_trust_store(data_dir).add_trusted(DEVICE, {"device_name": "Rig 4"})


@pytest.fixture
def seeded(tmp_path):
    asyncio.run(_seed_async(tmp_path))
    return tmp_path


class TestJobsList:
    def test_lists_jobs_newest_first_with_device_names(self, seeded):
        result = _invoke(seeded)

        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        assert lines[0].split() == [
            "ID",
            "Kind",
            "Model",
            "State",
            "Device",
            "Started",
            "Labels",
        ]
        ids = [line.split()[0] for line in lines[1:] if line.startswith("job_")]
        assert ids == ["job_wait5", "job_wait4", "job_run3", "job_fail2", "job_done1"]
        done = next(line for line in lines if line.startswith("job_done1"))
        for text in ("train", "centroid", "completed", "Rig 4", "labels.slp"):
            assert text in done
        failed = next(line for line in lines if line.startswith("job_fail2"))
        assert "260922.centroid, 260922.instance" in failed
        assert "unpaired (gone-dev)" in failed

    def test_limit_says_how_many_are_hidden(self, seeded):
        result = _invoke(seeded, "-n", "2")

        assert "job_run3" not in result.output
        assert "Showing the 2 newest of 5 jobs" in result.output

    def test_json(self, seeded):
        result = _invoke(seeded, "--json")

        listing = json.loads(result.output)
        assert [j["job_id"] for j in listing][-1] == "job_done1"
        done = listing[-1]
        assert done["kind"] == "train"
        assert done["state"] == "completed"
        assert done["device"] == "Rig 4"
        assert done["submitted_by"] == DEVICE
        assert done["model_dir"] == "/data/proj/models/260922.centroid"
        assert "labels_content" not in json.dumps(listing)

    def test_no_jobs_yet_creates_nothing(self, tmp_path):
        result = _invoke(_set_up_worker(tmp_path))

        assert result.exit_code == 0
        assert "No jobs yet" in result.output
        assert not job_store_path(tmp_path).exists()


class TestJobsQueue:
    def test_running_then_waiting_in_run_order(self, seeded):
        result = _invoke(seeded, "queue")

        assert result.exit_code == 0, result.output
        rows = [line.split() for line in result.output.splitlines()[1:4]]
        assert [(r[0], r[1]) for r in rows] == [
            ("▶", "job_run3"),
            ("1", "job_wait4"),
            ("2", "job_wait5"),
        ]
        assert "worker isn't running" in result.output

    def test_json_has_queue_positions(self, seeded):
        result = _invoke(seeded, "queue", "--json")

        queue = json.loads(result.output)
        assert [(j["job_id"], j["queue_position"]) for j in queue] == [
            ("job_run3", None),
            ("job_wait4", 1),
            ("job_wait5", 2),
        ]

    def test_empty(self, tmp_path):
        result = _invoke(_set_up_worker(tmp_path), "queue")

        assert "Nothing running or waiting" in result.output


class TestNotTheWorkerMachine:
    @pytest.mark.parametrize(
        "args",
        [
            (),
            ("--json",),
            ("queue",),
            ("show", "job_x"),
            ("logs", "job_x"),
            ("stop", "job_x"),
            ("cancel", "--queued"),
        ],
    )
    def test_says_to_run_it_on_the_worker(self, tmp_path, args):
        result = _invoke(tmp_path / "nothing-here", *args)

        assert result.exit_code == 1
        assert "No sleap-connect worker is set up on this machine" in _text(result)
        assert "on the worker machine" in _text(result)
        assert not (tmp_path / "nothing-here").exists()


class TestJobsShow:
    def test_shows_output_folder_timing_and_log(self, seeded):
        result = _invoke(seeded, "show", "job_done")

        assert result.exit_code == 0, result.output
        out = result.output
        assert out.splitlines()[0] == "job_done1"
        assert "/data/proj/models/260922.centroid" in out
        assert "Rig 4" in out
        assert "Took:" in out
        assert "job_done1.log" in out

    def test_shows_the_error(self, seeded):
        assert "exit code 1" in _invoke(seeded, "show", "job_fail2").output

    def test_ambiguous_prefix(self, seeded):
        result = _invoke(seeded, "show", "job_wait")

        assert result.exit_code == 1
        assert "matches 2 jobs" in _text(result)

    def test_unknown(self, seeded):
        result = _invoke(seeded, "show", "nope")

        assert result.exit_code == 1
        assert 'No job matches "nope"' in _text(result)

    def test_json_has_the_spec_without_inline_labels(self, seeded):
        shown = json.loads(_invoke(seeded, "show", "job_done1", "--json").output)

        assert shown["spec"]["model_types"] == ["centroid"]
        assert "labels_content" not in shown["spec"]
        assert shown["log_path"].endswith("job_done1.log")
        assert shown["result"]["model_dir"] == "/data/proj/models/260922.centroid"


class TestJobsLogs:
    def test_tail_collapses_progress_bars(self, seeded):
        result = _invoke(seeded, "logs", "job_done1", "-n", "3")

        assert result.output.splitlines() == ["epoch 1 100%", "saved", "done"]

    def test_whole_log(self, seeded):
        result = _invoke(seeded, "logs", "job_done1", "-n", "0")

        assert result.output.splitlines()[0] == "start"

    def test_follow_a_finished_job_prints_and_exits(self, seeded):
        result = _invoke(seeded, "logs", "job_done1", "-f")

        assert result.exit_code == 0
        assert "done" in result.output
        assert "Job job_done1 completed." in result.output

    def test_queued_job_has_no_log_yet(self, seeded):
        result = _invoke(seeded, "logs", "job_wait4")

        assert result.exit_code == 0
        assert "hasn't started yet" in result.output


class TestStopCancelWithoutWorker:
    @pytest.mark.parametrize("args", [("stop", "job_run3"), ("cancel", "job_run3")])
    def test_says_the_worker_isnt_running(self, seeded, args):
        result = _invoke(seeded, *args)

        assert result.exit_code == 1
        assert "No worker is running" in _text(result)
        assert "sleap-connect serve" in _text(result)

    def test_already_finished_needs_no_worker(self, seeded):
        result = _invoke(seeded, "cancel", "job_done1")

        assert result.exit_code == 0
        assert "already completed" in result.output

    def test_needs_ids_or_queued(self, seeded):
        assert _invoke(seeded, "cancel").exit_code == 2
        assert _invoke(seeded, "cancel", "job_run3", "--queued").exit_code == 2


class TestCancelForce:
    """`jobs cancel --force` / `--stale`: no worker needed."""

    def test_job_whose_process_is_gone_is_marked_failed(self, seeded):
        # job_run3's recorded PID (1) now belongs to a process that started
        # at another time: it's not the job, and must not be signalled.
        result = _invoke(seeded, "cancel", "--force", "job_run3")

        assert result.exit_code == 0, result.output
        assert "Job job_run3 failed: its process was already gone." in result.output
        record = _load(seeded, "job_run3")
        assert record.state == "failed"
        assert "no longer running" in record.error

    def test_kills_a_running_job_and_marks_it_canceled(self, seeded):
        import psutil

        pid = asyncio.run(_spawn_running(seeded, "job_wait4"))
        job = psutil.Process(pid).children()[0]  # the job, under its wrapper
        try:
            result = _invoke(seeded, "cancel", "--force", "job_wait4")

            assert result.exit_code == 0, result.output
            assert "Job job_wait4 canceled." in result.output
            assert not job.is_running()
            assert not psutil.pid_exists(pid) or (
                psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
            )
            record = _load(seeded, "job_wait4")
            assert (record.state, record.error) == ("canceled", "canceled with --force")
        finally:
            _kill(pid)

    def test_queued_job_is_canceled(self, seeded):
        result = _invoke(seeded, "cancel", "--force", "job_wait5")

        assert result.exit_code == 0, result.output
        assert _load(seeded, "job_wait5").state == "canceled"

    def test_finished_job_is_left_alone(self, seeded):
        result = _invoke(seeded, "cancel", "--force", "job_done1")

        assert "already completed" in result.output
        assert _load(seeded, "job_done1").state == "completed"

    def test_stale_ends_only_running_jobs(self, seeded):
        result = _invoke(seeded, "cancel", "--stale", "-y")

        assert result.exit_code == 0, result.output
        assert "Job job_run3 failed" in result.output
        assert _load(seeded, "job_run3").state == "failed"
        assert _load(seeded, "job_wait4").state == "queued"

    def test_stale_asks_first(self, seeded):
        result = CliRunner().invoke(
            jobs, ["cancel", "--stale", "--data-dir", str(seeded)], input="n\n"
        )

        assert "Cancel 1 job left running?" in result.output
        assert "job_run3" in result.output
        assert "Nothing canceled." in result.output
        assert _load(seeded, "job_run3").state == "running"

    def test_stale_with_nothing_running(self, seeded):
        _invoke(seeded, "cancel", "--stale", "-y")

        result = _invoke(seeded, "cancel", "--stale", "-y")

        assert result.exit_code == 0
        assert "No jobs are stuck running." in result.output

    def test_stale_refuses_while_the_worker_runs(self, seeded):
        daemon.acquire_pidfile(seeded, {"port": 1})
        try:
            result = _invoke(seeded, "cancel", "--stale", "-y")
        finally:
            daemon.release_pidfile(seeded)

        assert result.exit_code == 1
        assert "--force ID" in _text(result)
        assert _load(seeded, "job_run3").state == "running"

    def test_leaves_a_running_workers_queue_to_it(self, seeded):
        daemon.acquire_pidfile(seeded, {"port": 1})
        try:
            result = _invoke(seeded, "cancel", "--force", "job_wait5")
        finally:
            daemon.release_pidfile(seeded)

        assert result.exit_code == 0, result.output
        assert "sleap-connect jobs cancel job_wait5" in result.output
        assert _load(seeded, "job_wait5").state == "queued"

    def test_usage(self, seeded):
        assert _invoke(seeded, "cancel", "--force").exit_code == 2
        assert _invoke(seeded, "cancel", "--force", "--queued").exit_code == 2
        assert _invoke(seeded, "cancel", "--stale", "job_run3").exit_code == 2

    def test_without_force_points_to_it(self, seeded):
        result = _invoke(seeded, "cancel", "job_run3")

        assert result.exit_code == 1
        assert "cancel --force ID" in _text(result)


def _load(data_dir, job_id):
    async def get():
        async with JobStore(job_store_path(data_dir)) as store:
            return await store.get_job(job_id)

    return asyncio.run(get())


async def _spawn_running(data_dir, job_id) -> int:
    """Start `job_id` for real, as a worker would, and mark it running."""
    from sleap_connect.jobs.process import spawn_detached

    log_path = job_log_dir(data_dir) / f"{job_id}.log"
    async with JobStore(job_store_path(data_dir)) as store:
        process = await spawn_detached(
            [
                sys.executable,
                "-c",
                "import time; print('ready', flush=True); " "time.sleep(60)",
            ],
            job_id=job_id,
            store=store,
            log_path=log_path,
        )
        await store.update_state(job_id, "running")
    deadline = time.monotonic() + 10
    while "ready" not in (log_path.read_text() if log_path.exists() else ""):
        assert time.monotonic() < deadline, "job never started"
        await asyncio.sleep(0.05)
    return process.pid


def _kill(pid):
    import psutil

    try:
        for proc in [*psutil.Process(pid).children(recursive=True)]:
            proc.kill()
        psutil.Process(pid).kill()
    except psutil.NoSuchProcess:
        pass


@pytest.fixture
async def live_worker(tmp_path, monkeypatch):
    """A real worker with a long-running fake job command, recorded in a
    pidfile the way `serve` records itself.
    """
    monkeypatch.setattr(job_methods_module, "_missing_inputs", lambda spec: [])
    worker = await start_worker_server(host="127.0.0.1", port=0, data_dir=tmp_path)
    worker.job_methods._builder = _FakeCommandBuilder(
        [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    port = worker.ws_server.sockets[0].getsockname()[1]
    daemon.acquire_pidfile(tmp_path, {"host": "0.0.0.0", "port": port})
    try:
        yield worker
    finally:
        daemon.release_pidfile(tmp_path)
        await worker.close()


async def _invoke_async(data_dir, *args):
    # The CLI runs its own event loop; keep it off the worker's.
    return await asyncio.to_thread(_invoke, data_dir, *args)


class TestStopCancelThroughWorker:
    async def test_cancel_running_and_queued(self, live_worker, tmp_path):
        methods = live_worker.job_methods
        spec = TrainJobSpec(config_path="/c.yaml", model_types=["centroid"])
        first = await methods._submit_spec(spec)
        await _wait_for_spawned(live_worker.store, first)
        second = await methods._submit_spec(spec)
        third = await methods._submit_spec(spec)

        result = await _invoke_async(tmp_path, "cancel", "--queued", "-y")

        assert result.exit_code == 0, result.output
        assert f"Job {second} canceled." in result.output
        assert f"Job {third} canceled." in result.output
        assert (await live_worker.store.get_job(first)).state == "running"

        result = await _invoke_async(tmp_path, "cancel", first)

        assert result.exit_code == 0, result.output
        record = await _wait_for_terminal(methods, live_worker.store, first)
        assert record.state == "canceled"

    async def test_stop(self, live_worker, tmp_path):
        methods = live_worker.job_methods
        job_id = await methods._submit_spec(TrainJobSpec(config_path="/c.yaml"))
        await _wait_for_spawned(live_worker.store, job_id)

        result = await _invoke_async(tmp_path, "stop", job_id)

        assert result.exit_code == 0, result.output
        assert job_id in result.output
        # No ZMQ controller in this fake job, so it's signalled instead.
        record = await _wait_for_terminal(methods, live_worker.store, job_id, 15)
        assert record.error == "stopped early by request"

    async def test_cancel_queued_asks_first(self, live_worker, tmp_path):
        methods = live_worker.job_methods
        spec = TrainJobSpec(config_path="/c.yaml")
        first = await methods._submit_spec(spec)
        await _wait_for_spawned(live_worker.store, first)
        second = await methods._submit_spec(spec)

        result = await asyncio.to_thread(
            CliRunner().invoke,
            jobs,
            ["cancel", "--queued", "--data-dir", str(tmp_path)],
            input="n\n",
        )

        assert "Cancel 1 waiting job?" in result.output
        assert "Nothing canceled." in result.output
        assert (await live_worker.store.get_job(second)).state == "queued"


class TestQueueFromWorker:
    async def test_order_is_the_workers_line_not_the_store(self, live_worker, tmp_path):
        methods = live_worker.job_methods
        spec = TrainJobSpec(config_path="/c.yaml")
        first = await methods._submit_spec(spec)
        await _wait_for_spawned(live_worker.store, first)
        second = await methods._submit_spec(spec)
        third = await methods._submit_spec(spec)
        # Make the store alone suggest the opposite order.
        with sqlite3.connect(job_store_path(tmp_path)) as db:
            db.execute("UPDATE jobs SET created_at = 0 WHERE job_id = ?", (third,))

        result = await _invoke_async(tmp_path, "queue")
        listing = json.loads((await _invoke_async(tmp_path, "queue", "--json")).output)

        assert result.exit_code == 0, result.output
        rows = [line.split()[:2] for line in result.output.splitlines()[1:4]]
        assert rows == [["▶", first], ["1", second], ["2", third]]
        assert "worker isn't running" not in result.output
        assert [(j["job_id"], j["queue_position"]) for j in listing] == [
            (first, None),
            (second, 1),
            (third, 2),
        ]

    def test_unreachable_worker_falls_back_to_the_store(self, seeded):
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            dead_port = s.getsockname()[1]
        daemon.acquire_pidfile(seeded, {"host": "127.0.0.1", "port": dead_port})
        try:
            result = _invoke(seeded, "queue")
        finally:
            daemon.release_pidfile(seeded)

        assert result.exit_code == 0, result.output
        assert [line.split()[1] for line in result.output.splitlines()[1:4]] == [
            "job_run3",
            "job_wait4",
            "job_wait5",
        ]
        assert "Couldn't ask the worker for its queue" in _text(result)
