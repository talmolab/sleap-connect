"""Fixtures shared by every test."""

import pytest


@pytest.fixture(autouse=True)
def _never_the_real_settings_folder(tmp_path_factory, monkeypatch):
    """Point the per-user sleap-connect folder at a temporary one.

    With `$SLEAP_CONNECT_HOME` set, nothing reads or writes the real
    `~/.sleap/connect`, and the one-time import of an old `~/.sleap-connect` or
    `~/.sleap-rtc` never runs against the real home folder (an override turns it
    off). Tests of the import itself (`tests/test_home.py`) remove the override
    and point `HOME` at a temporary folder instead.
    """
    monkeypatch.setenv(
        "SLEAP_CONNECT_HOME", str(tmp_path_factory.mktemp("sleap-connect-home"))
    )
    monkeypatch.delenv("SLEAP_RTC_HOME", raising=False)
    monkeypatch.delenv("SLEAP_HOME", raising=False)
    # Unset means the real https://codes.sleap.ai; no test may reach it.
    monkeypatch.setenv("SLEAP_CODES_URL", "off")
