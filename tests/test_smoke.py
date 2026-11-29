"""Smoke tests for the sleap-connect package.

Verifies that all modern subpackages are importable, the CLI entry point
responds to `--help`, and legacy WebRTC/dashboard packages are gone.
"""

from click.testing import CliRunner

from sleap_connect.cli import cli


class TestSubpackageImports:
    """Each retained sleap_connect subpackage must be importable."""

    def test_import_protocol_v1(self):
        import sleap_connect.protocol_v1  # noqa: F401

    def test_import_worker(self):
        import sleap_connect.worker  # noqa: F401
        from sleap_connect.worker.file_manager import FileManager  # noqa: F401

    def test_import_auth(self):
        import sleap_connect.auth  # noqa: F401
        from sleap_connect.auth.keypair import generate_keypair  # noqa: F401

    def test_import_jobs(self):
        import sleap_connect.jobs  # noqa: F401

    def test_import_sleap_rtc_alias(self):
        import sleap_rtc  # noqa: F401


class TestCLIEntryPoint:
    """The CLI entry point must be reachable and respond to --help."""

    def test_main_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        for command in ("serve", "pair", "status", "doctor", "jobs", "clients"):
            assert command in result.output
        assert "legacy" not in result.output

    def test_serve_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["serve", "--help"])
        assert result.exit_code == 0

    def test_pair_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["pair", "--help"])
        assert result.exit_code == 0

    def test_jobs_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["jobs", "--help"])
        assert result.exit_code == 0
