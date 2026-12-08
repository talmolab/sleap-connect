"""Unified CLI for sleap-connect using rich-click."""

import platform
import sys

import rich_click as click

# =============================================================================
# rich-click Configuration
# =============================================================================

click.rich_click.USE_RICH_MARKUP = True
click.rich_click.STYLE_OPTION = "bold cyan"
click.rich_click.STYLE_ARGUMENT = "bold cyan"
click.rich_click.STYLE_COMMAND = "bold green"
click.rich_click.STYLE_SWITCH = "bold yellow"
click.rich_click.STYLE_METAVAR = "bold magenta"
click.rich_click.STYLE_USAGE = "bold"
click.rich_click.STYLE_HELPTEXT = ""
click.rich_click.SHOW_ARGUMENTS = True
click.rich_click.GROUP_ARGUMENTS_OPTIONS = True
click.rich_click.SHOW_METAVARS_COLUMN = True
click.rich_click.APPEND_METAVARS_HELP = True

_TOP_GROUPS = [
    {"name": "Worker", "commands": ["serve", "stop", "status", "doctor", "shell-hook"]},
    {"name": "Devices", "commands": ["pair", "clients"]},
    {"name": "Jobs", "commands": ["jobs"]},
    {"name": "Shared folders", "commands": ["folders", "add-folder", "remove-folder"]},
]
click.rich_click.COMMAND_GROUPS = {}
for _prog in ("sleap-connect", "sleap-rtc"):
    click.rich_click.COMMAND_GROUPS[_prog] = _TOP_GROUPS


class _Cli(click.RichGroup):
    """Remembers the command line, for `_given_options`."""

    def parse_args(self, ctx, args):
        ctx.meta["sleap_connect.args"] = list(args)
        return super().parse_args(ctx, args)


def _given_options(ctx) -> dict:
    """The options on the command line, subcommands' included, by parameter name:
    what the group needs to know before any subcommand is parsed.
    """
    given: dict = {}
    cmd, rest = ctx.command, ctx.meta["sleap_connect.args"]
    while cmd is not None:
        # Lenient: a bad command line is the subcommand's to report.
        sub = click.Context(cmd, resilient_parsing=True, ignore_unknown_options=True)
        opts, rest, _ = cmd.make_parser(sub).parse_args(list(rest))
        given.update(opts)
        if not rest or not isinstance(cmd, click.Group):
            break
        _, cmd, rest = cmd.resolve_command(sub, rest)
    return given


def _in_a_terminal() -> bool:
    return sys.stderr is not None and sys.stderr.isatty()


@click.group(cls=_Cli)
@click.pass_context
def cli(ctx):
    """Run sleap-nn training and inference on this machine for sleap-app.

    Start the worker in your data folder, pair sleap-app with the code
    'pair' prints, then train or run inference from the app.

    Example:
        cd /path/to/data && sleap-connect serve
        sleap-connect pair
        sleap-connect status
        sleap-connect stop
    """
    from sleap_connect import home

    given = _given_options(ctx)
    as_json = bool(given.get("as_json"))
    managed = bool(given.get("managed"))
    try:
        message = home.migrate_legacy_home()
    except home.HomeBlockedError as e:
        error = click.ClickException(str(e))
        if managed or as_json:
            # What SLEAP Desktop reads, as from the subcommand itself.
            from sleap_connect.protocol_v1.cli import _report_machine_error

            _report_machine_error(error, as_json=as_json)
        raise error from None
    if message:
        click.echo(message, err=True)

    # `status --json` and a worker's ready file carry this too, for SLEAP Desktop.
    note = home.linked_folder_note()
    if note and not as_json:
        click.echo(note, err=True)
        if not managed and _in_a_terminal():
            home.linked_folder_note_seen()


@cli.command(name="doctor")
def doctor():
    """Check that this machine is ready to run a worker.

    Checks Python, core dependencies, GPU availability, sleap-nn, and the
    worker's local state (identity and paired devices).

    Example:
        sleap-connect doctor
    """
    click.echo("")
    click.echo(click.style("sleap-connect Doctor", bold=True))
    click.echo("=" * 40)

    all_ok = True

    click.echo("")
    click.echo(click.style("Python Environment:", bold=True))
    py_version = platform.python_version()
    py_major, py_minor = map(int, py_version.split(".")[:2])
    if py_major >= 3 and py_minor >= 11:
        click.echo(f"  Python version: {py_version} {click.style('✓', fg='green')}")
    else:
        click.echo(
            f"  Python version: {py_version} {click.style('✗ (requires 3.11+)', fg='red')}"
        )
        all_ok = False
    click.echo(f"  Platform: {platform.system()} {platform.release()}")

    click.echo("")
    click.echo(click.style("Dependencies:", bold=True))
    deps_to_check = [
        "iroh",
        "websockets",
        "aiohttp",
        "aiosqlite",
        "cryptography",
        "zmq",
        "rich_click",
        "psutil",
        "yaml",
    ]
    for dep in deps_to_check:
        try:
            __import__(dep)
            click.echo(f"  {dep}: {click.style('✓', fg='green')}")
        except ImportError:
            click.echo(f"  {dep}: {click.style('✗ missing', fg='red')}")
            all_ok = False

    from sleap_connect.protocol_v1.cli import (
        print_doctor_section,
        print_sleap_nn_doctor_section,
    )

    if not print_sleap_nn_doctor_section():
        all_ok = False

    if not print_doctor_section():
        all_ok = False

    click.echo("")
    click.echo("=" * 40)
    if all_ok:
        click.echo(click.style("All checks passed! ✓", fg="green", bold=True))
    else:
        click.echo(
            click.style(
                "Some checks failed. See above for details.", fg="yellow", bold=True
            )
        )


from sleap_connect.protocol_v1.cli import (
    add_folder as protocol_v1_add_folder,
)  # noqa: E402
from sleap_connect.protocol_v1.cli import clients as protocol_v1_clients  # noqa: E402
from sleap_connect.protocol_v1.cli import folders as protocol_v1_folders  # noqa: E402
from sleap_connect.protocol_v1.cli import pair as protocol_v1_pair  # noqa: E402
from sleap_connect.protocol_v1.cli import (
    remove_folder as protocol_v1_remove_folder,
)  # noqa: E402
from sleap_connect.protocol_v1.cli import serve as protocol_v1_serve  # noqa: E402
from sleap_connect.protocol_v1.cli import (
    shell_hook_group as protocol_v1_shell_hook,
)  # noqa: E402
from sleap_connect.protocol_v1.cli import status as protocol_v1_status  # noqa: E402
from sleap_connect.protocol_v1.cli import stop_cmd as protocol_v1_stop  # noqa: E402
from sleap_connect.protocol_v1.jobs_cli import jobs as protocol_v1_jobs  # noqa: E402

cli.add_command(protocol_v1_serve)
cli.add_command(protocol_v1_stop)
cli.add_command(protocol_v1_pair)
cli.add_command(protocol_v1_clients)
cli.add_command(protocol_v1_add_folder)
cli.add_command(protocol_v1_remove_folder)
cli.add_command(protocol_v1_folders)
cli.add_command(protocol_v1_status)
cli.add_command(protocol_v1_shell_hook)
cli.add_command(protocol_v1_jobs)

if __name__ == "__main__":
    cli()
