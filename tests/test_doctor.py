"""Tests for the sleap-connect doctor command."""

from click.testing import CliRunner

from sleap_connect.cli import cli


def test_doctor_runs_without_error():
    """Doctor command should run to completion without crashing."""
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor"])
    assert result.exit_code == 0


def test_doctor_shows_core_sections():
    """Doctor covers Python, dependencies, GPU, sleap-nn, and worker state."""
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor"])
    assert result.exit_code == 0
    for section in (
        "Python Environment:",
        "Dependencies:",
        "GPU:",
        "sleap-nn (runs the jobs):",
        "Worker:",
    ):
        assert section in result.output
    for legacy_dep in ("aiortc", "textual", "requests"):
        assert legacy_dep not in result.output
