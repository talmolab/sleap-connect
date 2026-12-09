"""Plain `serve`'s pairing session: it prints the worker's code, asks for a code
from SLEAP when stdin is a terminal, and replaces the code every 5 minutes.
"""

import asyncio
import base64
import re
import time

import click
import pytest

from sleap_connect.protocol_v1 import cli
from sleap_connect.protocol_v1.pair_code import (
    MSG_EXPIRED_SLEAP_CODE,
    MSG_INCOMPLETE,
    MSG_WORKER_CODE_ON_WORKER,
    PairInvite,
    decode_pair_code,
    encode_pair_code,
    encode_pair_invite,
)
from sleap_connect.protocol_v1.pairing import PairingTicket, PendingPairings
from sleap_connect.protocol_v1.runner import pairing_path

CODE_RE = re.compile(r"sleap-[a-z2-7]{20,}")


def _b64u(n: int, start: int) -> str:
    return (
        base64.urlsafe_b64encode(bytes((start + i) % 256 for i in range(n)))
        .rstrip(b"=")
        .decode()
    )


def _sleap_code(**overrides) -> str:
    fields = dict(secret=_b64u(16, 7), expires_at=time.time() + 3600, ws_port=9631)
    fields.update(overrides)
    return encode_pair_invite(PairInvite(**fields))


def _worker_code() -> str:
    return encode_pair_code(
        PairingTicket(
            node_id=_b64u(32, 1),
            addrs=["ws://127.0.0.1:9631"],
            secret=_b64u(16, 9),
            expires_at=time.time() + 300,
        )
    )


class _Clock:
    """A fake `time.time` the test moves forward."""

    def __init__(self, monkeypatch):
        self.now = 1_800_000_000.0
        monkeypatch.setattr(time, "time", lambda: self.now)


class _Session:
    """Runs `_pairing_session` in the background, fed by a fake terminal."""

    def __init__(self, tmp_path, *, prompt=True, complete=None, **kwargs):
        self.tmp_path = tmp_path
        self.lines = asyncio.Queue() if prompt else None
        self.invites = []
        self.complete = complete
        self.kwargs = kwargs

    async def _complete(self, invite):
        self.invites.append(invite)
        if self.complete is None:
            return True
        return await self.complete(invite)

    def start(self):
        self.task = asyncio.ensure_future(
            cli._pairing_session(
                self.tmp_path,
                complete_invite=self._complete,
                lines=self.lines,
                poll_secs=0.01,
                **self.kwargs,
            )
        )
        return self

    def type(self, text):
        self.lines.put_nowait(text + "\n")

    def pending(self):
        return PendingPairings(path=pairing_path(self.tmp_path))


async def _until(cond, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


def _codes(out: str):
    return CODE_RE.findall(out)


@pytest.fixture(autouse=True)
def _wide_terminal(monkeypatch):
    # Rich box output wraps at 80 columns on CI runners otherwise.
    monkeypatch.setenv("COLUMNS", "200")


class TestPrompt:
    def test_prints_the_code_and_the_prompt(self, tmp_path, capsys):
        async def run():
            s = _Session(tmp_path).start()
            await _until(lambda: s.pending().pending_count() == 1)
            await asyncio.sleep(0.05)
            s.task.cancel()

        asyncio.run(run())
        out = capsys.readouterr().out
        assert len(_codes(out)) == 1
        assert "Pairing code (valid 5 min):" in out
        assert "Paste it into SLEAP" in out and "Add Worker," in out
        assert out.endswith(cli.PAIR_PROMPT)

    def test_a_sleap_code_typed_at_the_prompt_pairs(self, tmp_path, capsys):
        code = _sleap_code()

        async def run():
            s = _Session(tmp_path).start()
            await _until(lambda: s.pending().pending_count() == 1)
            s.type(f"  {code}  ")
            assert await asyncio.wait_for(s.task, 5) is True
            return s

        s = asyncio.run(run())

        assert [i.secret for i in s.invites] == [_b64u(16, 7)]
        # The worker's own code was withdrawn: a late claim says "already paired".
        out = capsys.readouterr().out
        worker_secret = decode_pair_code(_codes(out)[0]).secret
        assert s.pending().claim(worker_secret) is False
        assert s.pending().was_retired(worker_secret) is True

    @pytest.mark.parametrize(
        "typed, message",
        [
            (_worker_code(), MSG_WORKER_CODE_ON_WORKER),
            (_sleap_code()[:-12], MSG_INCOMPLETE),
            (_sleap_code(expires_at=time.time() - 5), MSG_EXPIRED_SLEAP_CODE),
            ("hello", "doesn't look like a pairing code"),
        ],
    )
    def test_bad_input_says_why_and_asks_again(self, tmp_path, capsys, typed, message):
        async def run():
            s = _Session(tmp_path).start()
            await _until(lambda: s.pending().pending_count() == 1)
            s.type(typed)
            await _until(lambda: message in capsys.readouterr().out)
            assert not s.task.done()
            s.task.cancel()
            return s

        s = asyncio.run(run())

        assert s.invites == []

    def test_end_of_input_stops_asking_but_keeps_the_code(self, tmp_path):
        async def run():
            s = _Session(tmp_path).start()
            await _until(lambda: s.pending().pending_count() == 1)
            s.lines.put_nowait(None)
            await asyncio.sleep(0.05)
            assert not s.task.done()
            s.task.cancel()

        asyncio.run(run())


class TestNoTerminal:
    def test_prints_the_code_without_a_prompt(self, tmp_path, capsys):
        async def run():
            s = _Session(tmp_path, prompt=False).start()
            await _until(lambda: s.pending().pending_count() == 1)
            s.task.cancel()

        asyncio.run(run())
        out = capsys.readouterr().out
        assert len(_codes(out)) == 1
        assert "Paste it into SLEAP" in out and "Add Worker." in out
        assert "here:" not in out

    def test_sleap_claiming_the_worker_code_ends_the_session(self, tmp_path, capsys):
        async def run():
            s = _Session(tmp_path, prompt=False).start()
            await _until(lambda: s.pending().pending_count() == 1)
            secret = next(iter(s.pending()._load()))
            assert s.pending().claim(secret) is True  # What pair.claim does.
            assert await asyncio.wait_for(s.task, 5) is True

        asyncio.run(run())
        assert "Paired" in capsys.readouterr().out


class TestRefresh:
    def test_a_fresh_code_replaces_the_old_one_every_ttl(
        self, tmp_path, capsys, monkeypatch
    ):
        clock = _Clock(monkeypatch)
        out = []

        def codes():
            out.append(capsys.readouterr().out)
            return _codes("".join(out))

        async def run():
            s = _Session(tmp_path, prompt=False, ttl=300).start()
            for n in range(1, 4):
                await _until(lambda: len(codes()) == n)
                clock.now += 301
            await _until(lambda: len(codes()) == 4)
            s.task.cancel()
            return s

        s = asyncio.run(run())

        seen = codes()
        assert len(set(seen)) == 4
        assert "".join(out).count("New pairing code (valid 5 min):") == 3
        secrets = [decode_pair_code(c).secret for c in seen]
        pending = s.pending()
        # Only the newest code still works; the old ones were withdrawn.
        assert [pending.is_pending(x) for x in secrets] == [False, False, False, True]
        assert pending.claim(secrets[0]) is False
        assert pending.was_retired(secrets[0]) is False

    def test_the_code_stays_until_it_expires(self, tmp_path, capsys, monkeypatch):
        clock = _Clock(monkeypatch)

        async def run():
            s = _Session(tmp_path, prompt=False, ttl=300).start()
            await _until(lambda: s.pending().pending_count() == 1)
            clock.now += 299
            await asyncio.sleep(0.1)
            s.task.cancel()

        asyncio.run(run())
        assert len(_codes(capsys.readouterr().out)) == 1


class TestFirstPairingWins:
    def test_sleap_taking_the_worker_code_cancels_a_prompt_pairing(
        self, tmp_path, capsys
    ):
        started = None
        cancelled = []

        async def slow(invite):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return True

        async def run():
            nonlocal started
            started = asyncio.Event()
            s = _Session(tmp_path, complete=slow).start()
            await _until(lambda: s.pending().pending_count() == 1)
            worker_secret = next(iter(s.pending()._load()))
            s.type(_sleap_code(ws_port=None, app_iroh_id=_b64u(32, 11)))
            await asyncio.wait_for(started.wait(), 5)
            assert s.pending().claim(worker_secret) is True
            assert await asyncio.wait_for(s.task, 5) is True

        asyncio.run(run())
        assert cancelled == [True]

    def test_a_watched_local_sleap_code_claimed_over_ws_ends_the_session(
        self, tmp_path
    ):
        async def run():
            pending = PendingPairings(path=pairing_path(tmp_path))
            secret = _b64u(16, 7)
            exp = pending.register(secret, time.time() + 3600)
            s = _Session(tmp_path, prompt=False, watch=[(secret, exp)]).start()
            await _until(lambda: s.pending().pending_count() == 2)
            assert s.pending().claim(secret) is True
            assert await asyncio.wait_for(s.task, 5) is True
            return s

        s = asyncio.run(run())
        assert s.pending().pending_count() == 0


class TestPairFlag:
    def test_rejects_a_worker_code(self):
        with pytest.raises(click.BadParameter, match="worker's code"):
            cli._parse_pair_invite(_worker_code())

    def test_rejects_an_expired_code(self):
        with pytest.raises(
            click.BadParameter, match="expired. Make a new one in SLEAP"
        ):
            cli._parse_pair_invite(_sleap_code(expires_at=time.time() - 5))

    def test_accepts_an_old_sleap2_code(self, monkeypatch):
        # An old `sleap2` code from shared_pair_codes.json, with its clock.
        monkeypatch.setattr(time, "time", lambda: 1_700_000_100.0)
        old = "sleap2aibgizlgm5ugs2tlnrww433qofzhgzkt74iclh2eay"

        assert cli._parse_pair_invite(old).ws_port == 9631

    def test_caps_a_long_expiry(self):
        invite = cli._parse_pair_invite(
            _sleap_code(expires_at=time.time() + 10 * 86400)
        )

        assert invite.expires_at <= time.time() + 3600 + 1
