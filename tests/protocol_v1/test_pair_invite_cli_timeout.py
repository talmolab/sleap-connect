"""`serve --pair` routed through a running worker's `admin.claim_invite`.

The worker waits for the network phase plus the Approve click
(`DEFAULT_INVITE_TIMEOUT_SECS` + `DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS`), so the
CLI must wait at least that long before printing a fallback code. A fake
`_call_worker` stands in for the worker: it takes `answer_after` seconds and,
like the real one, gives up after the `timeout` it was handed.
"""

import asyncio
import base64
import os
import time

import pytest

from sleap_connect.protocol_v1 import cli as v1_cli
from sleap_connect.protocol_v1 import daemon
from sleap_connect.protocol_v1 import jobs_cli
from sleap_connect.protocol_v1 import pair_invite as pair_invite_mod
from sleap_connect.protocol_v1.envelope import Res
from sleap_connect.protocol_v1.pair_code import PairInvite

_SECRET = base64.urlsafe_b64encode(b"0123456789abcdef").rstrip(b"=").decode()
_APP_ID = base64.urlsafe_b64encode(bytes(range(32))).rstrip(b"=").decode()


def _invite(expires_in: float = 600.0) -> PairInvite:
    return PairInvite(
        secret=_SECRET,
        expires_at=time.time() + expires_in,
        app_iroh_id=_APP_ID,
        relay_url=None,
        ws_port=None,
    )


@pytest.fixture
def running_worker(monkeypatch):
    """Make the CLI think a worker is running on the data dir."""
    proc = daemon.ServeProcess(pid=os.getpid(), started_at=time.time())
    monkeypatch.setattr(daemon, "read_running", lambda data_dir, **kw: proc)


@pytest.fixture
def scaled_budgets(monkeypatch):
    """Network 0.2s + approval 0.6s + margin 0.3s = a 1.1s CLI budget."""
    monkeypatch.setattr(pair_invite_mod, "DEFAULT_INVITE_TIMEOUT_SECS", 0.2)
    monkeypatch.setattr(pair_invite_mod, "DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS", 0.6)
    monkeypatch.setattr(v1_cli, "_CLAIM_INVITE_RPC_MARGIN_SECS", 0.3)


def _fake_worker(monkeypatch, *, answer_after: float):
    calls = []

    async def _call_worker(data_dir, call_list, *, timeout):
        calls.append({"methods": [m for m, _ in call_list], "timeout": timeout})
        try:
            await asyncio.wait_for(asyncio.sleep(answer_after), timeout)
        except asyncio.TimeoutError:
            raise v1_cli.click.ClickException(
                f"The worker didn't answer within {timeout:.0f}s."
            ) from None
        return [
            Res(
                id=1,
                result={
                    "node_id": "app-node",
                    "device_name": "Lab Mac",
                    "platform": "tauri",
                },
            )
        ]

    monkeypatch.setattr(jobs_cli, "_call_worker", _call_worker)
    return calls


async def _complete(tmp_path, invite=None) -> bool:
    return await v1_cli._complete_pair_invite_async(
        invite or _invite(),
        tmp_path,
        trust_store_dir=tmp_path,
        worker_name="gpu-node",
        ephemeral=False,
        local_only=False,
    )


class TestClaimInviteThroughARunningWorker:
    async def test_waits_for_the_workers_whole_budget_not_65s(
        self, tmp_path, monkeypatch, running_worker
    ):
        # Production-sized budgets: the CLI must outlast network + approval.
        calls = _fake_worker(monkeypatch, answer_after=0)

        assert await _complete(tmp_path) is True

        budget = (
            pair_invite_mod.DEFAULT_INVITE_TIMEOUT_SECS
            + pair_invite_mod.DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS
        )
        assert calls[0]["methods"] == ["admin.claim_invite"]
        assert calls[0]["timeout"] > budget > 65

    async def test_the_wait_follows_the_pair_invite_constants(
        self, tmp_path, monkeypatch, running_worker
    ):
        monkeypatch.setattr(pair_invite_mod, "DEFAULT_INVITE_TIMEOUT_SECS", 1000.0)
        monkeypatch.setattr(
            pair_invite_mod, "DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS", 2000.0
        )
        assert v1_cli._claim_invite_rpc_timeout() >= 3000.0

    async def test_a_slow_approval_still_pairs(
        self, tmp_path, monkeypatch, capsys, running_worker, scaled_budgets
    ):
        # The worker answers after nearly its whole budget (0.2 + 0.6s).
        calls = _fake_worker(monkeypatch, answer_after=0.75)

        assert await _complete(tmp_path) is True

        out, err = capsys.readouterr()
        assert 'Paired with "Lab Mac"' in out
        assert "Automatic pairing did not complete" not in out
        assert "Waiting for you to approve this worker in SLEAP" in err
        assert "Waiting for you to approve" not in out
        assert len(calls) == 1

    async def test_a_real_timeout_says_what_happened(
        self, tmp_path, monkeypatch, capsys, running_worker, scaled_budgets
    ):
        _fake_worker(monkeypatch, answer_after=30)

        started = time.monotonic()
        assert await _complete(tmp_path) is False
        elapsed = time.monotonic() - started

        out, err = capsys.readouterr()
        plain = " ".join(out.split())
        assert elapsed < 5
        assert "Automatic pairing did not complete" in plain
        assert "The running worker didn't report back within 1s" in plain
        assert "If SLEAP now lists this worker, pairing worked" in plain
        assert "this worker's code instead" in plain
        # Not the RPC layer's generic message.
        assert "didn't answer within" not in plain
        assert "Waiting for you to approve" not in out
        assert "Waiting for you to approve" in err

    async def test_the_waiting_line_reports_the_approval_budget(
        self, tmp_path, monkeypatch, capsys, running_worker
    ):
        _fake_worker(monkeypatch, answer_after=0)

        assert await _complete(tmp_path) is True

        err = capsys.readouterr().err
        assert "up to 2 min 30s" in err

    async def test_the_waiting_line_is_capped_by_the_invite_expiry(
        self, tmp_path, monkeypatch, capsys, running_worker
    ):
        _fake_worker(monkeypatch, answer_after=0)

        assert await _complete(tmp_path, _invite(expires_in=45)) is True

        err = capsys.readouterr().err
        assert "up to 45s" in err or "up to 44s" in err
