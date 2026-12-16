"""Short pairing codes: format, SPAKE2 vectors, crypto, and the mailbox flow.

The flows run against `FakeCodesService` on localhost, or against a real
sleap-codes service when ``SLEAP_CODES_TEST_URL`` is set (e.g.
``http://127.0.0.1:9650`` from ``uv run sleap-codes`` in sleap-connect-server).
Nothing here reaches a deployed service or an iroh relay.
"""

import asyncio
import json
import os
import random
from pathlib import Path

import pytest

from sleap_connect.protocol_v1 import short_code as sc
from sleap_connect.protocol_v1.short_code import (
    CodesClient,
    ShortCodeError,
    codes_url,
    confirm_tag,
    is_short_code,
    make_code,
    normalize_code,
    parse_code,
    seal,
    unseal,
    words_digest,
)
from sleap_connect.protocol_v1.short_code_words import EVEN_WORDS, ODD_WORDS

from .fake_codes_service import FakeCodesService

VECTORS = json.loads(Path(__file__).with_name("short_code_vectors.json").read_text())
LONG = "sleap-aebqcaz7xmplelongcodeforthetests"


# -- format -------------------------------------------------------------------


def test_word_lists():
    assert len(ODD_WORDS) == len(EVEN_WORDS) == 256
    assert len(set(ODD_WORDS) | set(EVEN_WORDS)) == 512
    assert all(w.isalpha() and w.islower() for w in ODD_WORDS + EVEN_WORDS)
    assert words_digest() == VECTORS["words_sha256"]


@pytest.mark.parametrize("case", VECTORS["normalize"], ids=lambda c: repr(c["in"]))
def test_normalize(case):
    assert normalize_code(case["in"]) == case["out"]


def test_make_code_parses_back():
    rng = random.Random(5)
    for _ in range(200):
        code = make_code(rng.randint(1, 9999), rng)
        n, norm = parse_code(code)
        assert norm == code and code.startswith(f"{n}-")


def test_parse_errors():
    with pytest.raises(ShortCodeError) as e:
        parse_code("sleap-abcdefghijklmnopqrstu")
    assert e.value.kind == "not_a_code"
    with pytest.raises(ShortCodeError) as e:
        parse_code("7-guitarist-revenj")
    assert e.value.kind == "bad_word" and "revenj" in str(e.value)
    with pytest.raises(ShortCodeError) as e:
        parse_code("7-revenge-guitarist")  # Swapped.
    assert e.value.kind == "bad_word" and "swapped" in str(e.value)
    for bad in ("0-guitarist-revenge", "07-guitarist-revenge", "7-guitarist", ""):
        with pytest.raises(ShortCodeError):
            parse_code(bad)


def test_is_short_code_vs_long_code():
    assert is_short_code("7-guitarist-revenge")
    assert is_short_code(" 42 Guitarist Revenge ")
    assert is_short_code("7-guitarist-revenj")  # Shape only; parse_code checks words.
    assert not is_short_code("sleap-aebqcaz7xmplelongcode")
    assert not is_short_code("sleap1abcdef")
    assert not is_short_code("guitarist-revenge")


def test_codes_url():
    # Unset: the real service.
    assert codes_url({}) == "https://codes.sleap.ai"
    assert codes_url({}) == sc.DEFAULT_CODES_URL
    assert sc.codes_url_is_default({})
    # A URL overrides it.
    assert (
        codes_url({"SLEAP_CODES_URL": "http://127.0.0.1:9650/"})
        == "http://127.0.0.1:9650"
    )
    assert not sc.codes_url_is_default({"SLEAP_CODES_URL": "http://127.0.0.1:9650"})
    # Empty or an off word turns short codes off.
    for off in ("", "  ", "off", "OFF", " Off ", "0", "false", "no", "none"):
        assert codes_url({"SLEAP_CODES_URL": off}) is None, off
        assert not sc.codes_url_is_default({"SLEAP_CODES_URL": off})


def test_tests_never_reach_the_real_service():
    # tests/conftest.py turns short codes off unless a test points them at a
    # local fake.
    assert codes_url() is None


# -- SPAKE2 vectors (shared with the app) --------------------------------------


def _entropy(hex_bytes):
    data = bytes.fromhex(hex_bytes)

    def f(n):
        assert n == len(data)
        return data

    return f


@pytest.mark.parametrize("run", VECTORS["runs"], ids=lambda r: r["label"])
def test_spake2_vectors(run):
    a = sc._spake("A", run["maker_code"], _entropy(run["maker_entropy"]))
    b = sc._spake("B", run["claimer_code"], _entropy(run["claimer_entropy"]))
    msg_a, msg_b = a.start(), b.start()
    assert msg_a.hex() == run["msg_a"] and msg_b.hex() == run["msg_b"]
    key_a, key_b = a.finish(msg_b), b.finish(msg_a)
    assert key_a.hex() == run["key_a"] and key_b.hex() == run["key_b"]
    assert (key_a == key_b) is run["match"]
    assert confirm_tag(key_b).hex() == run["confirm_b"]
    if run["match"]:
        blob = seal(key_a, run["long_code"], bytes.fromhex(run["nonce"]))
        assert blob.hex() == run["payload"]
        assert unseal(key_b, blob) == run["long_code"]


def test_spake2_params_pinned():
    from spake2.parameters.ed25519 import ParamsEd25519

    assert ParamsEd25519.M.to_bytes().hex() == VECTORS["M"]
    assert ParamsEd25519.N.to_bytes().hex() == VECTORS["N"]


def test_unseal_rejects_tampering_and_wrong_key():
    key, other = bytes(range(32)), bytes(32)
    blob = bytearray(seal(key, LONG))
    assert unseal(key, bytes(blob)) == LONG
    with pytest.raises(ShortCodeError):
        unseal(other, bytes(blob))
    blob[-1] ^= 1
    with pytest.raises(ShortCodeError):
        unseal(key, bytes(blob))


# -- flows against a mailbox ---------------------------------------------------


@pytest.fixture
async def service():
    real = os.environ.get("SLEAP_CODES_TEST_URL")
    if real:
        yield None, real.rstrip("/")
        return
    fake = FakeCodesService()
    url = await fake.start()
    try:
        yield fake, url
    finally:
        await fake.stop()


def _client(url):
    return CodesClient(url, poll_wait=2, http_timeout=5)


async def test_offer_and_redeem(service):
    _, url = service
    offer = await _client(url).offer(LONG, ttl=60)
    parse_code(offer.code)  # A valid code.
    waiter = asyncio.create_task(offer.wait())
    assert await _client(url).redeem(offer.code) == LONG
    await asyncio.wait_for(waiter, 10)


async def test_redeem_accepts_sloppy_typing(service):
    _, url = service
    offer = await _client(url).offer(LONG, ttl=60)
    waiter = asyncio.create_task(offer.wait())
    sloppy = "  " + offer.code.upper().replace("-", " ") + "\n"
    assert await _client(url).redeem(sloppy) == LONG
    await asyncio.wait_for(waiter, 10)


async def test_wrong_words_burn_the_code(service):
    _, url = service
    offer = await _client(url).offer(LONG, ttl=60)
    waiter = asyncio.create_task(offer.wait())
    n, odd, even = offer.code.split("-")
    wrong_even = next(w for w in EVEN_WORDS if w != even)
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem(f"{n}-{odd}-{wrong_even}")
    assert e.value.kind == "bad_code"
    with pytest.raises(ShortCodeError) as e:
        await asyncio.wait_for(waiter, 10)
    assert e.value.kind == "bad_code"
    # The right words no longer work either: one guess per code.
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem(offer.code)
    assert e.value.kind == "no_such_code"


async def test_wrong_nameplate_is_no_such_code(service):
    _, url = service
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem("9876-guitarist-revenge")
    assert e.value.kind == "no_such_code"


async def test_one_use(service):
    _, url = service
    offer = await _client(url).offer(LONG, ttl=60)
    waiter = asyncio.create_task(offer.wait())
    assert await _client(url).redeem(offer.code) == LONG
    await asyncio.wait_for(waiter, 10)
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem(offer.code)
    assert e.value.kind == "no_such_code"


async def test_expiry(service):
    fake, url = service
    if fake is None:
        pytest.skip("a real service clamps ttl to >= 30 s")
    offer = await _client(url).offer(LONG, ttl=1)
    fake.sessions[offer._session.id].expires_at -= 5  # Fast-forward.
    with pytest.raises(ShortCodeError) as e:
        await asyncio.wait_for(offer.wait(), 10)
    assert e.value.kind == "expired"
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem(offer.code)
    assert e.value.kind == "no_such_code"


async def test_cancel_withdraws(service):
    _, url = service
    offer = await _client(url).offer(LONG, ttl=60)
    await offer.cancel()
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem(offer.code)
    assert e.value.kind == "no_such_code"


async def test_cancelling_wait_withdraws(service):
    _, url = service
    offer = await _client(url).offer(LONG, ttl=60)
    waiter = asyncio.create_task(offer.wait())
    await asyncio.sleep(0.2)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem(offer.code)
    assert e.value.kind == "no_such_code"


async def test_bad_word_never_reaches_the_service(service):
    fake, url = service
    if fake is None:
        pytest.skip("needs the fake to count claims")
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem("7-guitarist-revenj")
    assert e.value.kind == "bad_word" and fake.claims == 0


async def test_rate_limited_and_busy(service):
    fake, url = service
    if fake is None:
        pytest.skip("needs the fake to force a status")
    fake.force_status = 429
    with pytest.raises(ShortCodeError) as e:
        await _client(url).redeem("7-guitarist-revenge")
    assert e.value.kind == "rate_limited"
    fake.force_status = 503
    with pytest.raises(ShortCodeError) as e:
        await _client(url).offer(LONG)
    assert e.value.kind == "unreachable"


async def test_unreachable():
    with pytest.raises(ShortCodeError) as e:
        await CodesClient("http://127.0.0.1:9", http_timeout=2).offer(LONG)
    assert e.value.kind == "unreachable"
    assert "long sleap-" in str(e.value)


async def test_a_service_that_never_connects_gives_up_fast():
    """A host that accepts TCP but never finishes TLS (like a black hole or a
    half-up deploy) fails on the connect timeout, not the request timeout.
    """
    import time

    async def silent(reader, writer):
        await asyncio.sleep(30)

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        client = CodesClient(
            f"https://127.0.0.1:{port}", http_timeout=20, connect_timeout=0.5
        )
        t0 = time.monotonic()
        with pytest.raises(ShortCodeError) as e:
            await client.offer(LONG)
        assert e.value.kind == "unreachable"
        assert time.monotonic() - t0 < 5
    finally:
        server.close()


def test_connect_timeout_defaults_short():
    client = CodesClient("https://codes.sleap.ai")
    assert client.connect_timeout == sc.CONNECT_TIMEOUT_SECS <= 3
    assert not client.default_service
