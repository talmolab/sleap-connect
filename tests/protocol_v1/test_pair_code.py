"""Tests for the one pairing-code format (`sleap-`, version 3).

Round trips are checked with small hand-built codes here and with the
cross-language fixtures in `shared_pair_codes.json`, which sleap-app's TS
decoder is tested against too (its copy is `tests/fixtures/shared_pair_codes.json`).
"""

import base64
import hashlib
import json
import struct
from pathlib import Path

import pytest

from sleap_connect.protocol_v1.iroh_live import build_iroh_section
from sleap_connect.protocol_v1.pair_code import (
    CODE_PREFIX,
    MADE_BY_SLEAP,
    MADE_BY_WORKER,
    MSG_EXPIRED_SLEAP_CODE,
    MSG_EXPIRED_WORKER_CODE,
    MSG_INCOMPLETE,
    MSG_SLEAP_CODE_IN_SLEAP,
    MSG_WORKER_CODE_ON_WORKER,
    RELAY_TABLE,
    PairCodeError,
    PairInvite,
    _b32_encode,
    check_not_expired,
    decode_any_code,
    decode_pair_code,
    decode_pair_invite,
    encode_pair_code,
    encode_pair_invite,
    is_pair_code,
    is_pair_invite,
)
from sleap_connect.protocol_v1.pairing import PairingTicket

SHARED_PATH = Path(__file__).parent / "shared_pair_codes.json"


def _b64u(n: int, start: int = 0) -> str:
    """A deterministic (not random) URL-safe base64 string of `n` bytes."""
    raw = bytes((start + i) % 256 for i in range(n))
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


NODE_ID = _b64u(32, 1)
APP_ID = _b64u(32, 11)
SECRET = _b64u(16, 100)


def _ticket(**overrides) -> PairingTicket:
    defaults = dict(
        node_id=NODE_ID,
        addrs=[],
        secret=SECRET,
        expires_at=1_700_000_000.0,
        iroh=None,
    )
    defaults.update(overrides)
    return PairingTicket(**defaults)


def _invite(**overrides) -> PairInvite:
    defaults = dict(secret=SECRET, expires_at=1_700_003_600.0, ws_port=9631)
    defaults.update(overrides)
    return PairInvite(**defaults)


def _hand_rolled(body: bytes) -> str:
    """A `sleap-` code for `body` with a correct checksum."""
    body = bytes(body) + hashlib.sha256(bytes(body)).digest()[:2]
    return CODE_PREFIX + _b32_encode(body)


class TestWorkerCodes:
    """`decode_pair_code(encode_pair_code(ticket)) == ticket` for every shape."""

    @pytest.mark.parametrize(
        "addrs",
        [
            [],
            ["ws://192.168.1.42:9631"],
            ["ws://[fe80::1]:9631"],
            ["ws://192.168.1.42:9631", "ws://[fe80::1]:9631"],
            ["ws://my-laptop.local:9631"],
            ["wss://tailnet-host.ts.net:9631/"],
        ],
    )
    def test_addrs_round_trip(self, addrs):
        ticket = _ticket(addrs=addrs)

        assert decode_pair_code(encode_pair_code(ticket)) == ticket

    @pytest.mark.parametrize("relay_url", [*RELAY_TABLE, "https://relay.example.org/"])
    def test_relays_round_trip(self, relay_url):
        ticket = _ticket(iroh=build_iroh_section(NODE_ID, relay_url, []))

        decoded = decode_pair_code(encode_pair_code(ticket))

        assert decoded == ticket
        assert decoded.iroh == {
            "node_id": NODE_ID,
            "relay_url": relay_url,
            "direct_addrs": [],
        }

    def test_direct_addrs_are_dropped_from_the_code(self):
        ticket = _ticket(iroh=build_iroh_section(NODE_ID, RELAY_TABLE[0], ["d1", "d2"]))

        assert decode_pair_code(encode_pair_code(ticket)).iroh["direct_addrs"] == []

    def test_ws_only_code_still_carries_the_node_id(self):
        # SLEAP checks that the worker it reaches has this id, so a
        # local-only worker's code must carry it too.
        code = decode_any_code(encode_pair_code(_ticket(addrs=["ws://127.0.0.1:9631"])))

        assert (code.made_by, code.iroh, code.ws) == (MADE_BY_WORKER, False, True)
        assert code.node_id == NODE_ID

    def test_flags_follow_the_ticket(self):
        both = decode_any_code(
            encode_pair_code(
                _ticket(
                    addrs=["ws://127.0.0.1:9631"],
                    iroh=build_iroh_section(NODE_ID, RELAY_TABLE[4], []),
                )
            )
        )
        neither = decode_any_code(encode_pair_code(_ticket()))

        assert (both.iroh, both.ws) == (True, True)
        assert (neither.iroh, neither.ws) == (False, False)

    def test_a_relay_less_iroh_section_sets_no_iroh_flag(self):
        # Without a relay (and with no direct addrs in a code) iroh can't be
        # dialed from the code, so the flag would only mislead the reader.
        ticket = _ticket(iroh=build_iroh_section(NODE_ID, None, ["d1"]))

        assert decode_any_code(encode_pair_code(ticket)).iroh is False


class TestSleapCodes:
    def test_web_code_is_short(self):
        code = encode_pair_invite(_invite())

        assert code.startswith(CODE_PREFIX)
        assert len(code) <= 52
        assert decode_pair_invite(code) == _invite()

    @pytest.mark.parametrize(
        "invite",
        [
            _invite(app_iroh_id=APP_ID, relay_url=RELAY_TABLE[4]),
            _invite(app_iroh_id=APP_ID, relay_url=None, ws_port=None),
            _invite(
                app_iroh_id=APP_ID, relay_url="https://relay.example.org/", ws_port=None
            ),
        ],
    )
    def test_round_trips(self, invite):
        assert decode_pair_invite(encode_pair_invite(invite)) == invite

    def test_needs_a_way_to_reach_sleap(self):
        with pytest.raises(ValueError):
            encode_pair_invite(_invite(ws_port=None))

    def test_rejects_a_plain_http_custom_relay(self):
        with pytest.raises(PairCodeError):
            encode_pair_invite(
                _invite(app_iroh_id=APP_ID, relay_url="http://evil.example/")
            )


class TestCodeShape:
    def test_is_lowercase_rfc4648_base32_with_no_padding(self):
        for code in (
            encode_pair_code(_ticket(addrs=["ws://192.168.1.42:9631"])),
            encode_pair_invite(_invite(app_iroh_id=APP_ID)),
        ):
            body = code[len(CODE_PREFIX) :]
            assert code.startswith("sleap-")
            assert set(body) <= set("abcdefghijklmnopqrstuvwxyz234567")

    def test_desktop_worker_code_size(self):
        code = encode_pair_code(
            _ticket(
                addrs=["ws://127.0.0.1:9631"],
                iroh=build_iroh_section(NODE_ID, RELAY_TABLE[4], []),
            )
        )

        assert len(code) <= 112


class TestWrongSide:
    def test_a_worker_code_on_the_worker(self):
        code = encode_pair_code(_ticket(addrs=["ws://127.0.0.1:9631"]))

        with pytest.raises(PairCodeError) as e:
            decode_pair_invite(code)

        assert e.value.kind == "wrong_side"
        assert str(e.value) == MSG_WORKER_CODE_ON_WORKER

    def test_a_sleap_code_in_sleap(self):
        with pytest.raises(PairCodeError) as e:
            decode_pair_code(encode_pair_invite(_invite()))

        assert e.value.kind == "wrong_side"
        assert str(e.value) == MSG_SLEAP_CODE_IN_SLEAP

    def test_is_helpers_tell_the_makers_apart(self):
        worker = encode_pair_code(_ticket())
        sleap = encode_pair_invite(_invite())

        assert (is_pair_code(worker), is_pair_invite(worker)) == (True, False)
        assert (is_pair_code(sleap), is_pair_invite(sleap)) == (False, True)


class TestExpiry:
    def test_worker_code_expiry_message(self):
        code = decode_any_code(encode_pair_code(_ticket(expires_at=100.0)))

        with pytest.raises(PairCodeError) as e:
            check_not_expired(code, now=101.0)

        assert (e.value.kind, str(e.value)) == ("expired", MSG_EXPIRED_WORKER_CODE)
        check_not_expired(code, now=100.0)  # not yet

    def test_sleap_code_expiry_message(self):
        code = decode_any_code(encode_pair_invite(_invite(expires_at=100.0)))

        with pytest.raises(PairCodeError) as e:
            check_not_expired(code, now=101.0)

        assert str(e.value) == MSG_EXPIRED_SLEAP_CODE


class TestDecodeErrors:
    def test_truncated_code(self):
        code = encode_pair_code(_ticket(addrs=["ws://192.168.1.42:9631"]))

        with pytest.raises(PairCodeError) as e:
            decode_pair_code(code[:-20])

        assert (e.value.kind, str(e.value)) == ("incomplete", MSG_INCOMPLETE)

    def test_a_single_mistyped_character(self):
        code = encode_pair_code(_ticket(addrs=["ws://192.168.1.42:9631"]))
        # The middle: base32's last character can carry unused padding bits.
        i = len(code) // 2
        mistyped = code[:i] + ("a" if code[i] != "a" else "b") + code[i + 1 :]

        with pytest.raises(PairCodeError, match="incomplete"):
            decode_pair_code(mistyped)

    def test_unsupported_version(self):
        secret = base64.urlsafe_b64decode(SECRET + "==")
        code = _hand_rolled(
            bytes([9, 0x06]) + secret + struct.pack(">I", 1) + b"\x24\x9f"
        )

        with pytest.raises(PairCodeError, match="version") as e:
            decode_any_code(code)

        assert e.value.kind == "unsupported"

    @pytest.mark.parametrize(
        "text", ["", "not a pairing code at all", "sleap-connect serve --remote"]
    )
    def test_no_code(self, text):
        with pytest.raises(PairCodeError) as e:
            decode_pair_code(text)

        assert e.value.kind == "not_a_code"


class TestPastedText:
    def test_case_and_whitespace(self):
        ticket = _ticket(addrs=["ws://192.168.1.42:9631"])
        code = encode_pair_code(ticket)
        mixed = "".join(c.upper() if i % 2 == 0 else c for i, c in enumerate(code))

        assert decode_pair_code(code.upper()) == ticket
        assert decode_pair_code(mixed) == ticket
        assert decode_pair_code(f"  \n{code}\t ") == ticket

    def test_line_wraps_and_surrounding_terminal_text(self):
        ticket = _ticket(
            addrs=["ws://192.168.1.42:9631"],
            iroh=build_iroh_section(NODE_ID, RELAY_TABLE[0], []),
        )
        code = encode_pair_code(ticket)

        assert (
            decode_pair_code(f"{code[:40]}\r\n{code[40:80]}  \n{code[80:]}") == ticket
        )
        dirty = f"Pairing code\n  {code[:50]}\n{code[50:]}\nExpires in 5 min.\n"
        assert is_pair_code(dirty) is True
        assert decode_pair_code(dirty) == ticket

    def test_the_command_around_a_sleap_code(self):
        invite = _invite(app_iroh_id=APP_ID, relay_url=RELAY_TABLE[4])
        command = (
            'uvx --from "sleap-connect[nn]>=0.1.0a0" sleap-connect serve --remote '
            f"--pair {encode_pair_invite(invite)}"
        )

        assert decode_pair_invite(command) == invite


@pytest.fixture(scope="module")
def shared():
    return json.loads(SHARED_PATH.read_text())


def _fields(code) -> dict:
    return {
        "made_by": code.made_by,
        "version": code.version,
        "secret": code.secret,
        "expires_at": int(code.expires_at),
        "node_id": code.node_id,
        "relay_url": code.relay_url,
        "addrs": list(code.addrs),
        "ws_port": code.ws_port,
        "iroh": code.iroh,
        "ws": code.ws,
    }


class TestSharedCodes:
    """The fixtures sleap-app's TS tests decode too."""

    def test_covers_both_makers_old_codes_and_errors(self, shared):
        good = shared["good"]
        assert {(g["made_by"], g["version"]) for g in good} == {
            (MADE_BY_WORKER, 3),
            (MADE_BY_SLEAP, 3),
            (MADE_BY_WORKER, 1),
            (MADE_BY_SLEAP, 2),
        }
        assert any(g["expired"] for g in good)
        assert {b["error"] for b in shared["bad"]} >= {
            "incomplete",
            "not_a_code",
            "unsupported",
        }

    def test_good_codes_decode(self, shared):
        for g in shared["good"]:
            code = decode_any_code(g["input"])
            expected = {k: g[k] for k in _fields(code)}

            assert _fields(code) == expected, g["description"]
            assert code.is_expired(shared["now"]) == g["expired"], g["description"]

    def test_good_codes_encode_back(self, shared):
        for g in shared["good"]:
            if not g["encodes_back"]:
                continue
            code = decode_any_code(g["input"])
            again = (
                encode_pair_code(code.to_ticket())
                if code.made_by == MADE_BY_WORKER
                else encode_pair_invite(code.to_invite())
            )

            assert again == g["code"], g["description"]

    def test_each_side_rejects_the_other_sides_codes(self, shared):
        for g in shared["good"]:
            reader = (
                decode_pair_invite
                if g["made_by"] == MADE_BY_WORKER
                else decode_pair_code
            )
            with pytest.raises(PairCodeError) as e:
                reader(g["input"])
            assert e.value.kind == "wrong_side", g["description"]

    def test_bad_codes_fail_with_their_kind(self, shared):
        for b in shared["bad"]:
            with pytest.raises(PairCodeError) as e:
                decode_any_code(b["input"])
            assert e.value.kind == b["error"], b["description"]
