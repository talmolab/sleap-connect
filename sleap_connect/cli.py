"""Unified CLI for sleap-connect using rich-click."""

import platform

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

_STATEFUL_COMMANDS = {
    "serve",
    "stop",
    "pair",
    "clients",
    "add-folder",
    "remove-folder",
    "folders",
}


_SUBCOMMAND_ARGS = "sleap_connect.subcommand_args"


class _TopGroup(click.RichGroup):
    """Keeps the subcommand's raw arguments so the group callback can parse
    them (click clears them before calling it).

    `Group.parse_args` returns the arguments after the subcommand's name on
    every click 8.x, so this needs no private attribute.
    """

    def parse_args(self, ctx: click.Context, args):
        rest = super().parse_args(ctx, args)
        ctx.meta[_SUBCOMMAND_ARGS] = list(rest)
        return rest


def _subcommand_params(ctx: click.Context) -> dict:
    """The invoked subcommand's options, parsed the way it will parse them."""
    name = ctx.invoked_subcommand
    cmd = ctx.command.get_command(ctx, name) if name else None
    if cmd is None:
        return {}
    try:
        sub = cmd.make_context(
            name,
            list(ctx.meta.get(_SUBCOMMAND_ARGS, [])),
            parent=ctx,
            resilient_parsing=True,
        )
    except Exception:
        return {}
    return sub.params


@click.group(cls=_TopGroup)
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

    try:
        message = home.migrate_legacy_home()
    except home.LegacyWorkerRunning as e:
        sub_params = _subcommand_params(ctx)
        as_json = bool(sub_params.get("as_json"))
        if (ctx.invoked_subcommand == "serve" and sub_params.get("stop")) or (
            ctx.invoked_subcommand == "stop"
        ):
            import json

            from sleap_connect.protocol_v1 import daemon

            legacy_dir = home.legacy_data_dir()
            daemon.stop_running(legacy_dir)
            moved = home.migrate_legacy_home()
            if ctx.invoked_subcommand == "stop" and as_json:
                click.echo(
                    json.dumps(
                        {
                            "stopped": [
                                {
                                    "data_dir": str(legacy_dir.expanduser().resolve()),
                                    "pid": e.pid,
                                    "surviving_jobs": [],
                                }
                            ]
                        },
                        indent=2,
                    )
                )
                ctx.exit(0)
            click.echo(f"Stopped the worker started by sleap-rtc (pid {e.pid}).")
            if moved:
                click.echo(moved)
            click.echo("Start it again with 'sleap-connect serve'.")
            ctx.exit(0)
        warning = (
            f"A worker started by sleap-rtc is still running (pid {e.pid}). Stop it "
            "with 'sleap-connect stop' (its paired devices, shared folders "
            "and jobs then move to ~/.sleap-connect), then start it again with "
            "'sleap-connect serve'."
        )
        if ctx.invoked_subcommand in _STATEFUL_COMMANDS:
            if as_json or sub_params.get("managed"):
                # Plain, like the subcommands' own errors in these modes.
                import json

                if as_json:
                    click.echo(json.dumps({"error": warning}))
                click.echo(f"Error: {warning}", err=True)
                ctx.exit(1)
            raise click.ClickException(warning)
        click.echo(click.style(warning, fg="yellow"), err=True)
        return
    if message:
        click.echo(message, err=True)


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
