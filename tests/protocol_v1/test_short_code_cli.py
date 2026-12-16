"""Short codes in plain `serve`'s pairing session and in `serve --pair`.

The mailbox is `FakeCodesService` on localhost (no deployed service, no iroh
relay). Short codes are on only where a test sets ``SLEAP_CODES_URL``.
"""

import asyncio
import re

import click
import pytest

from sleap_connect.protocol_v1 import cli
from sleap_connect.protocol_v1.pair_code import decode_pair_code
from sleap_connect.protocol_v1.short_code import (
    MSG_OFF,
    CodesClient,
    ShortCodeError,
)
from sleap_connect.protocol_v1.short_code_words import EVEN_WORDS

from .fake_codes_service import FakeCodesService
from .test_pair_prompt import _b64u, _codes, _Session, _sleap_code, _until

SHORT_RE = re.compile(r"Short code: (?:\x1b\[[0-9;]*m)*(\d+-[a-z]+-[a-z]+)")


@pytest.fixture(autouse=True)
def _wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")


def _client(url):
    return CodesClient(url, poll_wait=1, http_timeout=5)


async def _with_service(monkeypatch, body):
    fake = FakeCodesService()
    url = await fake.start()
    monkeypatch.setenv("SLEAP_CODES_URL", url)
    try:
        return await body(fake, url)
    finally:
        await fake.stop()


def test_serve_offers_a_short_code_for_its_code(tmp_path, capsys, monkeypatch):
    async def body(fake, url):
        s = _Session(tmp_path).start()
        out = ""
        while not SHORT_RE.search(out):
            await asyncio.sleep(0.02)
            out += capsys.readouterr().out
        short = SHORT_RE.search(out).group(1)
        long_code = await _client(url).redeem(short)
        s.task.cancel()
        return out, long_code

    out, long_code = asyncio.run(_with_service(monkeypatch, body))
    # The short code hands over exactly the worker code it printed.
    assert _codes(out) == [long_code]
    decode_pair_code(long_code)
    assert out.rstrip().endswith(cli.PAIR_PROMPT.rstrip())


def test_no_short_code_when_off(tmp_path, capsys):
    async def run():
        s = _Session(tmp_path).start()
        await _until(lambda: s.pending().pending_count() == 1)
        await asyncio.sleep(0.05)
        s.task.cancel()

    asyncio.run(run())
    assert "Short code" not in capsys.readouterr().out


def test_unreachable_service_still_prints_the_long_code(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SLEAP_CODES_URL", "http://127.0.0.1:9")

    seen = []

    async def run():
        s = _Session(tmp_path).start()
        # A refused connection can take seconds on Windows.
        await _until(
            lambda: seen.append(capsys.readouterr().out)
            or "".join(seen).count("sleap-") >= 1
            and cli.PAIR_PROMPT in "".join(seen),
            timeout=15,
        )
        s.task.cancel()

    asyncio.run(run())
    out = "".join(seen)
    assert len(_codes(out)) == 1
    assert "(No short code: " in out


def test_default_service_down_is_one_quiet_line(tmp_path, capsys, monkeypatch):
    """With SLEAP_CODES_URL unset the built-in service is used; when it can't
    be reached (e.g. not deployed yet) serve prints one plain line, not the
    error, and the long code as always.
    """
    from sleap_connect.protocol_v1 import short_code as sc

    monkeypatch.delenv("SLEAP_CODES_URL", raising=False)
    monkeypatch.setattr(sc, "DEFAULT_CODES_URL", "http://127.0.0.1:9")
    seen = []

    async def run():
        s = _Session(tmp_path).start()
        await _until(
            lambda: seen.append(capsys.readouterr().out)
            or cli.PAIR_PROMPT in "".join(seen),
            timeout=15,
        )
        s.task.cancel()

    asyncio.run(run())
    out = "".join(seen)
    assert len(_codes(out)) == 1
    assert out.count(sc.MSG_UNAVAILABLE) == 1
    assert "(No short code" not in out
    assert "127.0.0.1:9" not in out


def test_default_service_down_is_said_once(capsys):
    from sleap_connect.protocol_v1.short_code import MSG_UNAVAILABLE

    client = CodesClient("http://127.0.0.1:9", http_timeout=2, default_service=True)

    async def run():
        for _ in range(3):
            assert await cli._offer_short_code(client, "sleap-x", 60) is None

    asyncio.run(run())
    assert capsys.readouterr().out.count(MSG_UNAVAILABLE) == 1


def test_short_codes_on_by_default(monkeypatch):
    monkeypatch.delenv("SLEAP_CODES_URL", raising=False)
    client = cli._short_codes_client()
    assert client is not None
    assert client.base_url == "https://codes.sleap.ai"
    assert client.default_service
    # A short --pair value is now checked against the service, not refused.
    assert cli._check_short_pair_option("7-guitarist-revenge") == "7-guitarist-revenge"
    monkeypatch.setenv("SLEAP_CODES_URL", "off")
    assert cli._short_codes_client() is None


def test_a_slow_service_never_holds_up_the_long_code(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SLEAP_CODES_URL", "http://127.0.0.1:9650")
    monkeypatch.setattr(cli, "_SHORT_CODE_ALLOCATE_SECS", 0.1)

    async def hang(self, *a, **kw):
        await asyncio.sleep(30)

    monkeypatch.setattr(CodesClient, "offer", hang)
    seen = []

    async def run():
        s = _Session(tmp_path).start()
        await _until(
            lambda: seen.append(capsys.readouterr().out)
            or cli.PAIR_PROMPT in "".join(seen),
            timeout=5,
        )
        s.task.cancel()

    asyncio.run(run())
    out = "".join(seen)
    assert len(_codes(out)) == 1
    assert "didn't answer in time" in out


def test_a_short_code_from_sleap_at_the_prompt_pairs(tmp_path, monkeypatch):
    async def body(fake, url):
        offer = await _client(url).offer(_sleap_code(), ttl=60)  # SLEAP's side.
        sending = asyncio.ensure_future(offer.wait())
        s = _Session(tmp_path).start()
        await _until(lambda: s.pending().pending_count() == 1)
        s.type(offer.code.replace("-", " "))
        assert await asyncio.wait_for(s.task, 10) is True
        await asyncio.wait_for(sending, 5)
        return s

    s = asyncio.run(_with_service(monkeypatch, body))
    assert [i.secret for i in s.invites] == [_b64u(16, 7)]


def test_wrong_words_at_the_prompt_say_so_and_ask_again(tmp_path, capsys, monkeypatch):
    async def body(fake, url):
        offer = await _client(url).offer(_sleap_code(), ttl=60)
        sending = asyncio.ensure_future(offer.wait())
        s = _Session(tmp_path).start()
        await _until(lambda: s.pending().pending_count() == 1)
        n, odd, even = offer.code.split("-")
        wrong = next(w for w in EVEN_WORDS if w != even)
        s.type(f"{n}-{odd}-{wrong}")
        await _until(lambda: "didn't match" in capsys.readouterr().out)
        with pytest.raises(ShortCodeError):
            await asyncio.wait_for(sending, 5)  # SLEAP's side: burnt too.
        assert not s.task.done()
        s.task.cancel()
        return s

    s = asyncio.run(_with_service(monkeypatch, body))
    assert s.invites == []


def test_a_short_code_when_short_codes_are_off(tmp_path, capsys):
    async def run():
        s = _Session(tmp_path).start()
        await _until(lambda: s.pending().pending_count() == 1)
        s.type("7-guitarist-revenge")
        await _until(lambda: "short codes are off" in capsys.readouterr().out)
        s.task.cancel()

    asyncio.run(run())


def test_the_short_code_is_withdrawn_once_paired(tmp_path, capsys, monkeypatch):
    async def body(fake, url):
        s = _Session(tmp_path, prompt=False).start()
        out = ""
        while not SHORT_RE.search(out):
            await asyncio.sleep(0.02)
            out += capsys.readouterr().out
        short = SHORT_RE.search(out).group(1)
        secret = decode_pair_code(_codes(out)[0]).secret
        assert s.pending().claim(secret)  # SLEAP pairs with the long code.
        assert await asyncio.wait_for(s.task, 5) is True
        with pytest.raises(ShortCodeError) as e:
            await _client(url).redeem(short)
        assert e.value.kind == "no_such_code"

    asyncio.run(_with_service(monkeypatch, body))


def test_a_new_long_code_gets_a_new_short_code(tmp_path, capsys, monkeypatch):
    async def body(fake, url):
        s = _Session(tmp_path, prompt=False, ttl=2).start()
        out = ""
        while len(SHORT_RE.findall(out)) < 2:
            await asyncio.sleep(0.05)
            out += capsys.readouterr().out
        first, second = SHORT_RE.findall(out)[:2]
        assert first != second
        with pytest.raises(ShortCodeError) as e:  # The old one was withdrawn.
            await _client(url).redeem(first)
        assert e.value.kind == "no_such_code"
        s.task.cancel()

    asyncio.run(_with_service(monkeypatch, body))


class TestPairOption:
    def test_long_codes_pass_through(self):
        code = _sleap_code()
        assert cli._redeem_pair_option(code) == code

    def test_short_code_is_redeemed(self, monkeypatch):
        monkeypatch.setenv("SLEAP_CODES_URL", "http://127.0.0.1:9650")
        long_code = _sleap_code()
        seen = []

        async def fake_redeem(self, raw, **kw):
            seen.append((self.base_url, raw))
            return long_code

        monkeypatch.setattr(CodesClient, "redeem", fake_redeem)
        assert cli._redeem_pair_option("7-guitarist-revenge") == long_code
        assert seen == [("http://127.0.0.1:9650", "7-guitarist-revenge")]

    def test_short_code_errors_are_usage_errors(self, monkeypatch):
        monkeypatch.setenv("SLEAP_CODES_URL", "http://127.0.0.1:9650")

        async def fake_redeem(self, raw, **kw):
            raise ShortCodeError("That code didn't match.", "bad_code")

        monkeypatch.setattr(CodesClient, "redeem", fake_redeem)
        with pytest.raises(click.BadParameter, match="didn't match"):
            cli._redeem_pair_option("7-guitarist-revenge")

    def test_short_code_when_off(self):
        with pytest.raises(click.BadParameter) as e:
            cli._redeem_pair_option("7-guitarist-revenge")
        assert MSG_OFF in str(e.value)


class TestPairCommand:
    def _invoke(self, tmp_path, *args):
        from click.testing import CliRunner

        return CliRunner().invoke(
            cli.pair, ["--data-dir", str(tmp_path), *args], catch_exceptions=False
        )

    def test_offers_a_short_code_with_the_long_one(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SLEAP_CODES_URL", "http://127.0.0.1:9650")
        calls = []

        async def fake_offer(client, long_code, ticket):
            calls.append((client.base_url, long_code))

        monkeypatch.setattr(cli, "_pair_short_code", fake_offer)
        result = self._invoke(tmp_path)
        assert result.exit_code == 0, result.output
        assert calls == [("http://127.0.0.1:9650", _codes(result.output)[0])]

    def test_off_and_json_never_offer(self, tmp_path, monkeypatch):
        calls = []

        async def fake_offer(*a):
            calls.append(a)

        monkeypatch.setattr(cli, "_pair_short_code", fake_offer)
        assert self._invoke(tmp_path).exit_code == 0
        monkeypatch.setenv("SLEAP_CODES_URL", "http://127.0.0.1:9650")
        assert self._invoke(tmp_path, "--json").exit_code == 0
        assert calls == []


def test_serve_pair_checks_its_ports_before_using_up_a_short_code(tmp_path):
    """A port clash must not burn SLEAP's short code (it works once)."""
    import socket
    import threading

    from click.testing import CliRunner

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    def on_loop(coro):
        return asyncio.run_coroutine_threadsafe(coro, loop)

    fake = FakeCodesService()
    url = on_loop(fake.start()).result(5)
    try:
        offer = on_loop(_client(url).offer(_sleap_code(), ttl=60)).result(5)
        on_loop(offer.wait())  # SLEAP's side, answering if the code is claimed.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = busy.getsockname()[1]
            result = CliRunner().invoke(
                cli.serve,
                [
                    "--local-only",
                    "--foreground",
                    "--no-auto-share-cwd",
                    "--port",
                    str(port),
                    "--data-dir",
                    str(tmp_path / "worker"),
                    "--pair",
                    offer.code,
                ],
                env={
                    "SLEAP_CODES_URL": url,
                    "SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK": "1",
                },
            )
        assert result.exit_code != 0
        assert f"Port {port} is already in use" in result.output
        assert "still unused" in result.output
        assert fake.claims == 0
    finally:
        on_loop(fake.stop()).result(5)
        loop.call_soon_threadsafe(loop.stop)


def test_unreachable_service_message_says_why_in_words(monkeypatch):
    async def run():
        with pytest.raises(ShortCodeError) as e:
            await CodesClient("http://127.0.0.1:9", http_timeout=5).redeem(
                "7-guitarist-revenge"
            )
        return str(e.value)

    msg = asyncio.run(run())
    assert "Error" not in msg  # No raw exception class names.
    assert "nothing is listening there" in msg


def test_a_name_that_does_not_resolve_says_so_in_words():
    """codes.sleap.ai before it's deployed: the name doesn't resolve."""

    async def run():
        with pytest.raises(ShortCodeError) as e:
            await CodesClient("http://codes.invalid", http_timeout=5).redeem(
                "7-guitarist-revenge"
            )
        return e.value

    err = asyncio.run(run())
    assert err.kind == "unreachable"
    assert "Error" not in str(err)
    assert "couldn't be found" in str(err)
