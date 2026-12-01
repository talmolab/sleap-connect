"""CLI commands for the protocol v1 worker: `serve`, `pair`, `status`,
`shell-hook`, and an extension to the existing `doctor` command.

Kept in its own module (rather than added directly to the ~4000-line
`cli.py`) so the new, still-evolving protocol v1 surface stays easy to
find; `cli.py` just imports and registers these commands, and calls
`print_doctor_section` from within the existing `doctor` command.

`serve` runs the worker in the background by default (see `daemon.py`;
`--foreground` keeps it attached), and `serve --stop` stops it. The first
background start also adds a new-terminal reminder to the user's shell
startup file (see `shell_hook.py`). OS service installation (`service
install` — systemd --user / LaunchAgent / Windows Task Scheduler), for a
worker that also comes back after a reboot, is a separate follow-up.
"""

import asyncio
import ipaddress
import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
import time
from typing import Optional

import rich_click as click

from sleap_connect.jobs.sleap_nn import (
    MIN_SLEAP_NN_VERSION,
    SleapNNCheck,
    check_sleap_nn,
)
from sleap_connect.protocol_v1 import daemon, shell_hook
from sleap_connect.protocol_v1.runner import (
    DEFAULT_BLOB_PORT_OFFSET,
    DEFAULT_DATA_DIR,
    DEFAULT_PORT,
    devices_path,
    identity_path,
    open_shared_folders,
    open_trust_store,
    pairing_path,
    start_worker_server,
    trust_store_path,
)
from sleap_connect.protocol_v1.shared_folders import (
    SharedFolderFileManager,
    SharedFolders,
    is_broad,
    parse_mount,
    resolve_folder,
)

# `serve`'s bind address: every interface by default, loopback with
# --local-only.
DEFAULT_HOST = "0.0.0.0"
LOCAL_ONLY_HOST = "127.0.0.1"

# How long a pairing code works for (`pair --ttl`'s default, and the code
# `serve` prints at startup).
PAIR_CODE_TTL_SECS = 300

# How long `serve` waits at startup for its iroh endpoint to reach a home
# relay, so the first `pair` ticket is dialable from outside the LAN.
IROH_ONLINE_TIMEOUT_SECS = 10.0


def _can_ask() -> bool:
    """Whether someone is at a terminal to answer a y/N prompt.

    Both ends: a script or test that captures output may still leave stdin
    attached to a console (e.g. on Windows).
    """
    return sys.stdin.isatty() and sys.stdout.isatty()


def _glyph(symbol: str, fallback: str) -> str:
    """`symbol`, or `fallback` where stdout can't encode it (e.g. a
    Windows pipe in a legacy code page).
    """
    try:
        symbol.encode(sys.stdout.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return fallback
    return symbol


def _share_folder(
    shared: SharedFolders,
    path: Path,
    label: Optional[str] = None,
    *,
    yes: bool,
    interactive: bool,
) -> bool:
    """Share `path` after confirming (y/N). True if it's shared now.

    A folder already shared (itself or inside a shared folder) needs no
    confirmation. Without a terminal to ask on, it's left unshared unless
    `yes`.
    """
    if shared.find(path) is not None:
        return True
    if not path.is_dir():
        raise click.ClickException(f"Not a folder: {path}")
    if not yes:
        if not interactive:
            return False
        click.echo(
            f"Share {click.style(str(path), bold=True)} with devices paired to this worker?"
        )
        click.echo(
            "  They can browse it, and their training/inference jobs can read and write inside it."
        )
        if is_broad(path):
            click.echo(
                click.style(
                    "  This is your whole home folder (or more). Consider sharing just "
                    "your data folder instead.",
                    fg="yellow",
                )
            )
        if not click.confirm("Share this folder?", default=True):
            return False
    shared.add(path, label)
    return True


@click.command(name="serve")
@click.argument("folder", required=False)
@click.option(
    "--host",
    default=None,
    help=f"Bind address. [default: {DEFAULT_HOST}, or {LOCAL_ONLY_HOST} with "
    "--local-only]",
)
@click.option("--port", default=DEFAULT_PORT, show_default=True, help="Bind port.")
@click.option(
    "--local-only",
    is_flag=True,
    help=f"Only accept connections from this machine: listen on {LOCAL_ONLY_HOST} "
    "and turn iroh off. For a worker you reach through an SSH tunnel or port "
    "forward (e.g. on Run:ai), so nothing listens on the network.",
)
@click.option(
    "--blob-port",
    default=None,
    type=int,
    help="Bind port for the blob-serving HTTP endpoint (spec §6.3) — a "
    "completed track job's predictions are fetched from here. Defaults "
    "to --port + 1.",
)
@click.option(
    "--data-dir",
    default=str(DEFAULT_DATA_DIR),
    show_default=True,
    help="Where to persist identity, trust store, pairing tickets, and jobs.",
)
@click.option(
    "--mount",
    "mounts",
    multiple=True,
    help="Also share this folder (PATH or PATH:LABEL; relative paths are "
    "fine), like 'sleap-connect add-folder'. Repeatable. Asked once, then "
    "remembered.",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Share the folder 'serve' starts in (and any --mount) without asking.",
)
@click.option(
    "--serve-folder",
    default=None,
    hidden=True,
    help="Internal: the folder the user ran 'serve --daemonize' in.",
)
@click.option(
    "--iroh/--no-iroh",
    default=None,
    help="Also accept connections over iroh (item 2.2) — works even "
    "without a shared network/VPN/Tailscale, via iroh's own "
    "direct-then-relay dialing. Additive: the plain WS binding above is "
    "always available regardless of this flag. [default: on; off with "
    "--local-only]",
)
@click.option(
    "--metrics/--no-metrics",
    default=True,
    show_default=True,
    help="Forward each training job's local ZMQ epoch/loss stream as "
    "job.metric/job.curve events (item 3.1), so a remote client sees live "
    "training progress instead of only raw log lines.",
)
@click.option(
    "--foreground",
    is_flag=True,
    help="Stay attached to this terminal (press Ctrl-C to stop) instead of "
    "running in the background.",
)
@click.option(
    "--daemonize",
    is_flag=True,
    hidden=True,
    help="Run in the background. This is now the default; kept so existing "
    "commands keep working.",
)
@click.option(
    "--stop",
    is_flag=True,
    help="Stop the worker running against --data-dir and exit. Running jobs "
    "keep running and are reattached by the next 'serve'.",
)
@click.option(
    "--ready-file",
    default=None,
    hidden=True,
    help="Internal: written once listening, so 'serve --daemonize' knows "
    "its child is up.",
)
def serve(
    folder: Optional[str],
    host: Optional[str],
    port: int,
    local_only: bool,
    blob_port: Optional[int],
    data_dir: str,
    mounts: tuple,
    yes: bool,
    serve_folder: Optional[str],
    iroh: Optional[bool],
    metrics: bool,
    foreground: bool,
    daemonize: bool,
    stop: bool,
    ready_file: Optional[str],
):
    """Start the worker on this machine, sharing a folder with paired devices.

    It runs in the background: you get your prompt back, and it keeps running
    after you close the terminal or log out, until 'sleap-connect serve --stop'.
    Once it's up, it prints a pairing code to paste into SLEAP ('sleap-connect
    pair' makes a new one).
    (It doesn't come back after a reboot.) Check on it with 'sleap-connect
    status'. New terminals show a one-line reminder while it runs ('sleap-connect
    shell-hook uninstall' removes it). Use --foreground to keep it in this
    terminal instead; Ctrl-C stops it.

    FOLDER (default: the folder you run it in) is shared with paired devices:
    they can browse it, and their jobs can read and write inside it. You're asked
    the first time, then it's remembered. Share more with --mount or
    'sleap-connect add-folder'. Only one worker runs per --data-dir.

    Devices connect over your network when they can reach this machine, and
    through a relay when they can't (--no-iroh turns the relay off).
    --local-only accepts connections from this machine only (no network, no
    relay); reach it from elsewhere through an SSH tunnel or port forward.

    Examples:
        cd /data/project && sleap-connect serve
        sleap-connect serve /data/project --mount /data/videos:lab-data
        sleap-connect serve --local-only
        sleap-connect serve --stop
    """
    data_dir_path = Path(data_dir).expanduser()

    if stop:
        _stop(data_dir_path)
        return

    host, iroh = _resolve_binding(host, iroh, local_only)

    if folder is not None:
        serve_folder_path = resolve_folder(folder)
        if not serve_folder_path.is_dir():
            raise click.BadParameter(
                f"not a folder: {serve_folder_path}", param_hint="FOLDER"
            )
    elif serve_folder:
        serve_folder_path = Path(serve_folder)
    else:
        serve_folder_path = Path.cwd().resolve()
    if ready_file is None:
        # The user's own invocation (not a background child): refresh the
        # reminder scripts so they match this version.
        try:
            shell_hook.write_notice_scripts()
        except OSError:
            pass
    # Ask here, in the user's terminal — before the background child (which
    # has none) is spawned; the child then finds the answers already saved.
    shared = open_shared_folders(data_dir_path)
    interactive = _can_ask() and ready_file is None
    _share_folder(shared, serve_folder_path, yes=yes, interactive=interactive)
    for raw in mounts:
        path, label = parse_mount(raw)
        _share_folder(
            shared, resolve_folder(path), label, yes=yes, interactive=interactive
        )

    if not foreground and ready_file is None:
        # Runs while the worker starts: importing sleap-nn takes seconds.
        sleap_nn_result = _start_sleap_nn_check()
        _daemonize(
            daemon.serve_argv(
                host=host,
                port=port,
                blob_port=blob_port,
                data_dir=data_dir_path,
                mounts=(),
                serve_folder=serve_folder_path,
                iroh=iroh,
                metrics=metrics,
                local_only=local_only,
            ),
            data_dir_path,
        )
        _print_sleap_nn_check(sleap_nn_result())
        message = shell_hook.auto_install(interactive=_can_ask())
        if message:
            click.echo("")
            click.echo(message)
        return

    try:
        daemon.acquire_pidfile(
            data_dir_path,
            {
                "host": host,
                "port": port,
                "blob_port": blob_port,
                "iroh": iroh,
                "local_only": local_only,
                "background": ready_file is not None,
            },
        )
    except daemon.AlreadyRunningError as e:
        raise click.ClickException(_already_running_message(e, data_dir_path))
    try:
        asyncio.run(
            _serve_async(
                host,
                port,
                blob_port,
                data_dir_path,
                serve_folder_path,
                iroh,
                metrics,
                ready_file=Path(ready_file) if ready_file else None,
                local_only=local_only,
            )
        )
    finally:
        daemon.release_pidfile(data_dir_path)


def _is_loopback(host: str) -> bool:
    """Whether `host` is an address only this machine can reach."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _resolve_binding(
    host: Optional[str], iroh: Optional[bool], local_only: bool
) -> tuple:
    """`serve`'s bind address and whether iroh is on, from its options.

    --local-only means nothing on this machine's network interfaces accepts
    a connection: the WS and blob ports listen on loopback, and iroh is off.
    iroh can't be kept: even bound to 127.0.0.1 it still opens a UDP socket
    on every IPv6 interface, and its relay lets any device that has the
    worker's ID reach it from anywhere.

    Returns:
        (host, iroh).

    Raises:
        click.UsageError: --local-only with a non-loopback --host, or --iroh.
    """
    if not local_only:
        return (host or DEFAULT_HOST, True if iroh is None else iroh)
    if host is not None and not _is_loopback(host):
        raise click.UsageError(
            f"--local-only listens on {LOCAL_ONLY_HOST}; it can't be combined with "
            f"--host {host}. Drop one of them."
        )
    if iroh:
        raise click.UsageError(
            "--local-only turns iroh off: iroh listens on the network and lets "
            "devices reach this worker through a public relay. Drop --iroh or "
            "--local-only."
        )
    return (host or LOCAL_ONLY_HOST, False)


def _start_sleap_nn_check():
    """Start `check_sleap_nn` in a thread; returns a function that waits for
    its result (None when SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK is set).
    """
    if os.environ.get("SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK"):
        return lambda: None
    result: dict = {}
    thread = threading.Thread(
        target=lambda: result.update(check=check_sleap_nn()), daemon=True
    )
    thread.start()

    def wait() -> Optional[SleapNNCheck]:
        thread.join()
        return result.get("check")

    return wait


async def _report_sleap_nn() -> None:
    wait = _start_sleap_nn_check()
    _print_sleap_nn_check(await asyncio.to_thread(wait))


def _sleap_nn_device(check: SleapNNCheck) -> Optional[str]:
    if check.torch is None:
        return None
    if check.cuda:
        return f"GPU: {check.gpu}"
    if check.mps:
        return "Apple GPU"
    return "no GPU found, jobs run on the CPU"


def _print_sleap_nn_check(check: Optional[SleapNNCheck]) -> None:
    """The line `serve` prints about the sleap-nn its jobs will run."""
    if check is None:
        return
    click.echo("")
    if check.ok:
        where = "installed with the worker" if check.bundled else check.path
        parts = [f"sleap-nn {check.version or '(version unknown)'} ({where})"]
        device = _sleap_nn_device(check)
        if device:
            parts.append(device)
        click.echo("  " + " · ".join(parts))
        if check.outdated:
            click.echo(
                click.style(
                    _glyph("⚠", "!")
                    + f" sleap-nn {check.version} is older than {MIN_SLEAP_NN_VERSION}:"
                    " box models won't train or run here.",
                    fg="yellow",
                    bold=True,
                )
            )
            click.echo(f"  {check.update_hint()}")
        return
    problem = "isn't installed" if check.path is None else f"can't start: {check.error}"
    click.echo(
        click.style(_glyph("⚠", "!") + f" sleap-nn {problem}", fg="yellow", bold=True)
    )
    click.echo("  Training and inference jobs will fail until this is fixed.")
    hint = check.hint()
    if hint:
        click.echo(f"  {hint}")


def print_sleap_nn_doctor_section() -> bool:
    """The `doctor` sections on the GPU and the sleap-nn jobs run with.

    Returns:
        False if jobs can't run (no sleap-nn, or it can't start).
    """
    from sleap_connect.protocol_v1.worker_info import _detect_gpus

    ok_mark = click.style("✓", fg="green")
    click.echo("")
    click.echo(click.style("GPU:", bold=True))
    gpus = _detect_gpus()
    if gpus["gpu_count"]:
        click.echo(f"  GPU: {gpus['gpu_model']} {ok_mark}")
        click.echo(f"  Memory: {gpus['gpu_memory_mb']} MB")
        click.echo(f"  CUDA: {gpus['cuda_version']}")
    else:
        click.echo(f"  GPU: {click.style('none found', fg='yellow')}")

    click.echo("")
    click.echo(click.style("sleap-nn (runs the jobs):", bold=True))
    check = check_sleap_nn()
    if check.path is None:
        click.echo(f"  sleap-nn: {click.style('✗ not installed', fg='red')}")
        click.echo(f"  {check.hint()}")
        return False
    where = " (installed with sleap-connect)" if check.bundled else ""
    click.echo(f"  Command: {check.path}{where}")
    if check.error:
        click.echo(f"  Starts: {click.style('✗ ' + check.error, fg='red')}")
        click.echo(f"  {check.hint()}")
        return False
    if check.outdated:
        warn = click.style(
            f"older than {MIN_SLEAP_NN_VERSION}: box models won't run", fg="yellow"
        )
        click.echo(f"  Version: {check.version} {warn}")
        click.echo(f"  {check.update_hint()}")
    else:
        click.echo(f"  Version: {check.version or 'unknown'} {ok_mark}")
    if check.torch:
        click.echo(f"  PyTorch: {check.torch}")
        device = _sleap_nn_device(check)
        style = "green" if check.cuda or check.mps else "yellow"
        click.echo(f"  Trains on: {click.style(device, fg=style)}")
    return True


def _already_running_message(e: daemon.AlreadyRunningError, data_dir: Path) -> str:
    return (
        f"A worker is already running against {data_dir} (pid "
        f"{e.running.pid}). Stop it first with 'sleap-connect serve --stop', or "
        f"use a different --data-dir."
    )


def _daemonize(argv: list, data_dir: Path) -> None:
    running = daemon.read_running(data_dir)
    if running is not None:
        raise click.ClickException(
            _already_running_message(daemon.AlreadyRunningError(running), data_dir)
        )

    click.echo("Starting worker in the background...")
    try:
        info = daemon.spawn_daemon(argv, data_dir)
    except daemon.DaemonStartError as e:
        if e.log_tail:
            click.echo("")
            click.echo(e.log_tail, err=True)
            click.echo("")
        raise click.ClickException(f"{e} (full log: {daemon.log_path(data_dir)})")

    click.echo("")
    click.echo(
        click.style(_glyph("✓", "*"), fg="green")
        + click.style(
            f" sleap-connect worker running in the background (pid {info['pid']}).",
            bold=True,
        )
    )
    click.echo("  It keeps running after you close this terminal or log out,")
    click.echo("  until you stop it.")
    click.echo("")
    click.echo(f"  Check status:  sleap-connect status{_data_dir_arg(data_dir)}")
    click.echo(f"  Stop it:       sleap-connect serve --stop{_data_dir_arg(data_dir)}")
    click.echo(f"  Logs:          {shell_hook.display(daemon.log_path(data_dir))}")
    click.echo("")
    _print_startup_pair_code(data_dir)


def _data_dir_arg(data_dir: Path) -> str:
    """` --data-dir <dir>` for a non-default data dir, so a shown command
    targets the same worker; empty for the default.
    """
    if data_dir.expanduser().resolve() == DEFAULT_DATA_DIR.expanduser().resolve():
        return ""
    return f" --data-dir {_quote_arg(str(data_dir))}"


def _quote_arg(arg: str) -> str:
    """`arg` quoted for this OS's shell, for a command shown to copy."""
    if sys.platform == "win32":
        return subprocess.list2cmdline([arg])
    return shlex.quote(arg)


def _stop(data_dir: Path) -> None:
    try:
        stopped = daemon.stop_running(data_dir)
    except TimeoutError as e:
        raise click.ClickException(str(e))
    if stopped is None:
        click.echo(f"No worker is running against {data_dir}.")
    else:
        click.echo(f"Stopped worker (pid {stopped.pid}).")


async def _serve_async(
    host: str,
    port: int,
    blob_port: Optional[int],
    data_dir: Path,
    serve_folder: Optional[Path] = None,
    enable_iroh: bool = True,
    enable_metrics: bool = True,
    ready_file: Optional[Path] = None,
    local_only: bool = False,
) -> None:
    # SIGTERM (`serve --stop`, `kill`, a service manager) gets the same clean
    # shutdown as Ctrl-C instead of dying mid-write. Windows has no SIGTERM
    # delivery to hook (see `daemon.stop_running`).
    if sys.platform != "win32":
        asyncio.get_running_loop().add_signal_handler(
            signal.SIGTERM, asyncio.current_task().cancel
        )

    file_manager = SharedFolderFileManager(
        open_shared_folders(data_dir), data_dir, serve_folder
    )
    worker = await start_worker_server(
        host=host,
        port=port,
        data_dir=data_dir,
        blob_port=blob_port,
        file_manager=file_manager,
        enable_iroh=enable_iroh,
        enable_metrics=enable_metrics,
        iroh_online_timeout=IROH_ONLINE_TIMEOUT_SECS,
    )
    sleap_nn_task = None
    try:
        # The ports the OS actually bound (they differ from the options with
        # --port 0), for the pairing code, `status` and `doctor`.
        port = worker.ws_server.sockets[0].getsockname()[1]
        daemon.update_details(data_dir, {"port": port, "blob_port": worker.blob_port})
        address = f"ws://{_url_host({'host': host})}:{port}"
        click.echo(click.style("sleap-connect worker", bold=True))
        click.echo(f"  node_id:   {worker.identity.node_id}")
        only_here = " (this machine only)" if local_only else ""
        click.echo(f"  address:   {address}{only_here}")
        click.echo(f"  blob port: {worker.blob_port}{only_here}")
        click.echo(f"  data dir:  {worker.data_dir}")
        if worker.iroh_endpoint is not None:
            click.echo(
                "  iroh:      enabled (same node_id as above; a client "
                "reachable only via relay/hole-punch can still connect)"
            )
        elif local_only:
            click.echo("  iroh:      off (--local-only)")

        if worker.reattach_outcomes:
            click.echo("")
            click.echo(click.style("Reattached from a previous run:", bold=True))
            for job_id, outcome in worker.reattach_outcomes.items():
                click.echo(f"  {job_id}: {outcome}")

        if worker.requeued_job_ids:
            n = len(worker.requeued_job_ids)
            click.echo("")
            click.echo(
                f"Re-queued {n} job{'s' if n != 1 else ''} left waiting by the previous run."
            )

        _print_shared_folders(file_manager)

        n_devices = len(worker.trust_store.list_trusted())
        click.echo("")
        if n_devices:
            click.echo(f"Paired devices: {n_devices} (see 'sleap-connect clients')")
        else:
            click.echo(
                click.style(
                    "No paired devices yet.",
                    fg="yellow",
                )
            )

        if ready_file is None:
            # The background child's output is the log file: its parent
            # (in the user's terminal) prints the code instead.
            click.echo("")
            _print_startup_pair_code(data_dir)

        click.echo("")
        click.echo("Listening. Press Ctrl-C to stop.")
        if ready_file is None:
            # In the foreground (the background child's parent checks instead).
            sleap_nn_task = asyncio.create_task(_report_sleap_nn())
        if ready_file is not None:
            daemon.write_ready(
                ready_file,
                {
                    "pid": os.getpid(),
                    "node_id": worker.identity.node_id,
                    "address": address,
                    "blob_port": worker.blob_port,
                },
            )
        await worker.ws_server.wait_closed()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if sleap_nn_task is not None:
            sleap_nn_task.cancel()
        await worker.close()


@click.command(name="pair")
@click.option(
    "--addr",
    "addrs",
    multiple=True,
    help="A direct address a client can dial (e.g. ws://192.168.1.42:9631). "
    "Repeatable. If omitted, the ticket carries no address hints — the "
    "client must already know how to reach this worker.",
)
@click.option(
    "--ttl",
    default=PAIR_CODE_TTL_SECS,
    show_default=True,
    help="How many seconds the pairing secret stays valid.",
)
@click.option(
    "--data-dir",
    default=str(DEFAULT_DATA_DIR),
    show_default=True,
    help="Must match the --data-dir a running 'sleap-connect serve' is using.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the full ticket as JSON (today's format: node_id, addrs, "
    "secret, expires_at, and — if iroh is live — an iroh section including "
    "direct_addrs) instead of the default one-line pairing code. For "
    "scripts, or a client that wants to dial iroh direct addresses "
    "without going through a relay first.",
)
def pair(addrs: tuple, ttl: int, data_dir: str, as_json: bool):
    """Print a one-time code to pair a device (sleap-app) with this worker.

    Copy the one-line code (it starts with sleap1) and paste it into sleap-app's
    Connect window. It works once and expires after --ttl seconds. Run it while
    the worker is running ('sleap-connect serve'): the code then includes how to
    reach it, and you're warned if it doesn't. Pass --json for the full pairing
    details as JSON, for scripts.

    Examples:
        sleap-connect pair
        sleap-connect pair --addr ws://192.168.1.42:9631
    """
    from sleap_connect.protocol_v1.pair_code import encode_pair_code

    data_dir_path = Path(data_dir)
    if not addrs:
        addrs = _local_only_addrs(data_dir_path)
    ticket, iroh_section = _mint_ticket(data_dir_path, addrs, ttl)

    if as_json:
        click.echo(click.style("Pairing ticket", bold=True))
        click.echo(json.dumps(ticket.to_dict(), indent=2))
        click.echo("")
        if iroh_section is not None:
            click.echo(
                "This ticket includes iroh dial info from the running worker, so "
                "the client can connect even without a shared network."
            )
            click.echo("")
        click.echo(textwrap.dedent(f"""\
                Give this to the new client — it's single-use and expires in
                {ttl} seconds. The client sends a 'pair.claim' request with this
                ticket's secret and its own node_id to establish trust.
                """))
        return

    click.echo(click.style("Pairing code", bold=True))
    click.echo(encode_pair_code(ticket))
    click.echo("")
    arrow = _glyph("→", "->")
    click.echo(f"In SLEAP: Connect {arrow} Pair a worker {arrow} paste the code")
    click.echo(f"Expires in {ttl} seconds.")
    _warn_if_unreachable(data_dir_path, iroh_section, addrs)


def _mint_ticket(data_dir: Path, addrs: tuple = (), ttl: int = PAIR_CODE_TTL_SECS):
    """A new one-time pairing ticket, with the running worker's relay if
    it has published one. Returns (ticket, iroh_section or None).

    Tickets are kept in a file, so a running worker sees ones minted by
    another process (`pair`) as well as its own.
    """
    from sleap_connect.protocol_v1.identity import WorkerIdentity
    from sleap_connect.protocol_v1.iroh_live import iroh_live_path, read_iroh_live
    from sleap_connect.protocol_v1.pairing import PendingPairings

    identity = WorkerIdentity(identity_path(data_dir))
    pending_pairings = PendingPairings(ttl_secs=ttl, path=pairing_path(data_dir))
    iroh_section = read_iroh_live(iroh_live_path(data_dir), identity.node_id)
    ticket = pending_pairings.create(identity.node_id, list(addrs), iroh=iroh_section)
    return ticket, iroh_section


def _print_startup_pair_code(data_dir: Path) -> None:
    """The pairing code `serve` prints once the worker is up, so setting up is
    one install and one command. `pair` makes another when it expires.
    """
    from sleap_connect.protocol_v1.pair_code import encode_pair_code

    addrs = _local_only_addrs(data_dir)
    try:
        ticket, iroh_section = _mint_ticket(data_dir, addrs)
    except Exception as e:  # never fail a started worker over this
        click.echo(f"  (Couldn't make a pairing code: {e}. Run 'sleap-connect pair'.)")
        return
    mins = PAIR_CODE_TTL_SECS // 60
    click.echo(
        click.style("  Pair a device", bold=True)
        + f" {_glyph('—', '-')} in SLEAP: Connect {_glyph('→', '->')} Pair a worker "
        f"{_glyph('→', '->')} paste this code:"
    )
    click.echo(f"    {encode_pair_code(ticket)}")
    click.echo(
        f"  Works once, expires in {mins} min. New code: "
        f"sleap-connect pair{_data_dir_arg(data_dir)}"
    )
    _warn_if_unreachable(data_dir, iroh_section, addrs)


def _local_ports(details: dict) -> tuple:
    """(WS port, blob port) a running worker recorded in its pidfile."""
    port = details.get("port", DEFAULT_PORT)
    blob_port = details.get("blob_port")
    if blob_port is None:
        blob_port = port + DEFAULT_BLOB_PORT_OFFSET
    return port, blob_port


def _running_local_only(data_dir: Path) -> Optional[dict]:
    """The running worker's pidfile details if it's --local-only, else None."""
    if daemon.read_running(data_dir) is None:
        return None
    details = daemon.read_details(data_dir)
    return details if details.get("local_only") else None


def _local_only_addrs(data_dir: Path) -> tuple:
    """The address a pairing code carries for a --local-only worker.

    Its own loopback address: a device on another computer dials that on its
    own machine, which works once an SSH tunnel / port forward maps the same
    port numbers to this worker. Empty when the worker isn't --local-only.
    """
    details = _running_local_only(data_dir)
    if details is None:
        return ()
    port, _ = _local_ports(details)
    return (f"ws://{_url_host(details)}:{port}",)


def _url_host(details: dict) -> str:
    """A worker's bind address as it goes in a URL ([::1] for IPv6)."""
    host = details.get("host") or (
        LOCAL_ONLY_HOST if details.get("local_only") else DEFAULT_HOST
    )
    return f"[{host}]" if ":" in host else host


def _warn_if_unreachable(data_dir: Path, iroh_section, addrs: tuple) -> None:
    """Say so when a device can't connect with the code just printed.

    The code only tells a device how to reach the worker (its relay, from
    the running worker) when `serve` is running, or when --addr is given.
    For a --local-only worker, explain the tunnel it needs instead.
    """
    local_only = _running_local_only(data_dir)
    if local_only is not None:
        port, blob_port = _local_ports(local_only)
        host = _url_host(local_only)
        click.echo("")
        click.echo(
            "This worker only accepts connections from this machine (--local-only)."
        )
        click.echo(
            "From another computer, forward both of its ports first, keeping "
            "the port numbers, e.g.:"
        )
        click.echo(
            f"  ssh -L {port}:{host}:{port} -L {blob_port}:{host}:{blob_port} "
            "<you>@<this machine>"
        )
        return
    if daemon.read_running(data_dir) is None:
        problem = (
            "No worker is running, so a device can't connect with this code. "
            f"Start it with 'sleap-connect serve{_data_dir_arg(data_dir)}', then run "
            f"'sleap-connect pair{_data_dir_arg(data_dir)}' again for a code that works."
        )
    elif iroh_section is None and not addrs:
        problem = (
            "This code doesn't say how to reach the worker: it was started with "
            "--no-iroh. Add the address devices should use, e.g. "
            "'sleap-connect pair --addr ws://<this machine's IP>:9631'."
        )
    else:
        return
    click.echo("", err=True)
    click.echo(click.style(_glyph("⚠", "!") + " " + problem, fg="yellow"), err=True)


def _print_shared_folders(file_manager: SharedFolderFileManager) -> None:
    """The startup "what can paired devices see" section."""
    mounts = file_manager.get_mounts()
    click.echo("")
    if not mounts:
        click.echo(
            click.style(
                "No shared folders — paired devices can't browse files on this "
                "worker. Share one with 'sleap-connect add-folder <folder>', or run "
                "'serve' in your data folder.",
                fg="yellow",
            )
        )
        return
    click.echo(
        click.style("Shared folders", bold=True)
        + " — paired devices can browse these, and their jobs can read and write inside them:"
    )
    width = max(len(m["label"]) for m in mounts)
    for m in mounts:
        click.echo(f"  {m['label']:<{width}}  {m['path']}")


def _ago(ts: Optional[float]) -> str:
    """How long ago Unix time `ts` was ("5 min ago"), or "never" if None."""
    if ts is None:
        return "never"
    secs = max(0, int(time.time() - ts))
    for unit, size in (("day", 86400), ("hr", 3600), ("min", 60)):
        if secs >= size:
            n = secs // size
            return f"{n} {unit}{'s' if n != 1 and unit == 'day' else ''} ago"
    return "just now"


_DATA_DIR_OPTION = click.option(
    "--data-dir",
    default=None,
    help=f"Worker data directory (same as 'serve'). [default: {DEFAULT_DATA_DIR}]",
)


def _platform_label(d) -> str:
    label = {"tauri": "desktop", "web": "browser"}.get(
        d.platform or "", d.platform or "—"
    )
    return f"{label} {d.app_version}" if d.app_version else label


def _describe(d) -> str:
    """One line for a device in prompts: name, app, last seen, short ID."""
    return (
        f'"{d.name or "(unnamed)"}" ({_platform_label(d)}, '
        f"last seen {_ago(d.last_seen_at)}, ID {d.node_id[:12]})"
    )


@click.group(name="clients", invoke_without_command=True)
@_DATA_DIR_OPTION
@click.pass_context
def clients(ctx: click.Context, data_dir: Optional[str]):
    """List the devices paired with this worker.

    Shows each device's name, app and version, when it paired and when it was
    last seen. Works whether or not the worker is running. Unpair with
    'sleap-connect clients remove'.

    Examples:
        sleap-connect clients
        sleap-connect clients remove "Rig 4"
    """
    ctx.obj = {"data_dir": data_dir}
    if ctx.invoked_subcommand is not None:
        return
    data_dir = Path(data_dir or DEFAULT_DATA_DIR).expanduser()
    data_dir = Path(data_dir).expanduser()
    if not (devices_path(data_dir).exists() or trust_store_path(data_dir).exists()):
        click.echo("No paired devices yet. Pair one with 'sleap-connect pair'.")
        return
    devices = open_trust_store(data_dir).list_devices()
    if not devices:
        click.echo("No paired devices yet. Pair one with 'sleap-connect pair'.")
        return

    rows = [
        (
            d.name or "(unnamed)",
            _platform_label(d),
            _ago(d.paired_at) if d.paired_at else "—",
            _ago(d.last_seen_at),
            d.node_id[:12],
        )
        for d in devices
    ]
    headers = ("Device", "App", "Paired", "Last seen", "ID")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(f"{{:<{w}}}" for w in widths)
    click.echo(click.style(line.format(*headers), bold=True))
    for r in rows:
        click.echo(line.format(*r))
    click.echo(f"\n{len(devices)} paired device{'s' if len(devices) != 1 else ''}.")


@clients.command(name="remove")
@click.argument("targets", nargs=-1)
@click.option(
    "--all",
    "remove_all",
    is_flag=True,
    help="Unpair every device and invalidate every unused pairing code.",
)
@click.option("--yes", "-y", is_flag=True, help="Don't ask for confirmation.")
@_DATA_DIR_OPTION
@click.pass_context
def clients_remove(
    ctx: click.Context,
    targets: tuple,
    remove_all: bool,
    yes: bool,
    data_dir: Optional[str],
):
    """Unpair devices, by name or ID prefix (as 'sleap-connect clients' shows).

    A removed device can't use this worker any more; if it's connected now, it's
    disconnected. Jobs it submitted keep running. It can pair again with a new
    code from 'sleap-connect pair'. Works whether or not the worker is running.

    Examples:
        sleap-connect clients remove "Rig 4"
        sleap-connect clients remove 7HV7KAOR
        sleap-connect clients remove --all
    """
    data_dir_path = Path(
        data_dir or (ctx.obj or {}).get("data_dir") or DEFAULT_DATA_DIR
    ).expanduser()
    if remove_all == bool(targets):
        raise click.UsageError("Name the devices to remove, or pass --all.")
    store = open_trust_store(data_dir_path)
    devices = store.list_devices()

    if remove_all:
        from sleap_connect.protocol_v1.pairing import PendingPairings

        pairings = PendingPairings(path=pairing_path(data_dir_path))
        n_codes = pairings.pending_count()
        if not devices and not n_codes:
            click.echo("No paired devices and no unused pairing codes.")
            return
        prompt = (
            f"Remove ALL {len(devices)} paired device{'s' if len(devices) != 1 else ''}"
            f" and invalidate {n_codes} unused pairing code{'s' if n_codes != 1 else ''}?"
        )
        if not yes and not click.confirm(prompt, default=False):
            click.echo("Nothing removed.")
            return
        n_devices = store.remove_all()
        n_codes = pairings.clear()
        click.echo(
            f"Removed {n_devices} device{'s' if n_devices != 1 else ''}; invalidated "
            f"{n_codes} pairing code{'s' if n_codes != 1 else ''}. "
            "Pair again with 'sleap-connect pair'."
        )
        return

    chosen = []
    for target in targets:
        matches = _match_devices(devices, target)
        if not matches:
            raise click.ClickException(
                f"No paired device matches \"{target}\". See 'sleap-connect clients'."
            )
        if len(matches) > 1:
            listing = "\n".join(f"  {_describe(d)}" for d in matches)
            raise click.ClickException(
                f'"{target}" matches {len(matches)} devices:\n{listing}\n'
                "Use the full name or a longer ID prefix."
            )
        if matches[0] not in chosen:
            chosen.append(matches[0])

    if not yes:
        listing = "\n".join(f"  {_describe(d)}" for d in chosen)
        if not click.confirm(
            f"Remove {len(chosen)} device(s)?\n{listing}\n", default=False
        ):
            click.echo("Nothing removed.")
            return
    store.remove([d.node_id for d in chosen])
    for d in chosen:
        click.echo(f'Removed "{d.name or "(unnamed)"}" ({d.node_id[:12]}).')


def _match_devices(devices, target: str) -> list:
    """Devices whose name is `target` (any case), else whose ID starts with it."""
    by_name = [d for d in devices if d.name and d.name.casefold() == target.casefold()]
    if by_name:
        return by_name
    return [d for d in devices if d.node_id.startswith(target)]


def print_doctor_section(data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    """Print the "Worker" section for the `doctor` command.

    Args:
        data_dir: Same default `serve`/`pair` use.

    Returns:
        True if everything checked out; False if something looks wrong
        (mirrors the existing `doctor` command's `all_ok` convention).
    """
    all_ok = True

    click.echo("")
    click.echo(click.style("Worker:", bold=True))

    for dep in ("psutil", "aiosqlite", "websockets", "cryptography"):
        try:
            __import__(dep)
            click.echo(f"  {dep}: {click.style('✓', fg='green')}")
        except ImportError:
            click.echo(f"  {dep}: {click.style('✗ missing', fg='red')}")
            all_ok = False

    id_path = identity_path(data_dir)
    if id_path.exists():
        from sleap_connect.protocol_v1.identity import WorkerIdentity

        identity = WorkerIdentity(id_path)
        click.echo(f"  Identity: {click.style('✓', fg='green')} ({identity.node_id})")
    else:
        click.echo(
            f"  Identity: {click.style('not yet generated', fg='yellow')} "
            f"(created on first 'sleap-connect serve' or 'sleap-connect pair')"
        )

    if devices_path(data_dir).exists() or trust_store_path(data_dir).exists():
        n = len(open_trust_store(data_dir).list_trusted())
        click.echo(f"  Paired clients: {n} (see 'sleap-connect clients')")
    else:
        click.echo("  Paired clients: 0 (no trust store yet)")

    click.echo(f"  Running: {_doctor_running_line(data_dir)}")

    return all_ok


def _doctor_running_line(data_dir: Path) -> str:
    """Whether a worker runs against `data_dir`, and who can reach it."""
    if daemon.read_running(data_dir) is None:
        return "no (start one with 'sleap-connect serve')"
    details = daemon.read_details(data_dir)
    if "port" not in details:
        return "yes"
    port, blob_port = _local_ports(details)
    address = f"ws://{_url_host(details)}:{port}"
    if details.get("local_only"):
        return (
            f"yes, {address} and blob port {blob_port}, this machine only "
            "(--local-only; iroh off)"
        )
    reach = "your network" + (" and iroh" if details.get("iroh") else "")
    return f"yes, {address}, reachable over {reach}"


def _duration(secs: float) -> str:
    """A short duration: "3h 12m", "2d 4h", "45s"."""
    secs = int(max(0, secs))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {mins}m"
    if mins:
        return f"{mins}m"
    return f"{secs}s"


async def _job_counts(store_path: Path) -> dict:
    from sleap_connect.jobs.store import JobStore

    async with JobStore(store_path) as store:
        jobs = await store.list_jobs()
    counts: dict = {}
    for record in jobs:
        counts[record.state] = counts.get(record.state, 0) + 1
    return counts


def _print_worker_status(data_dir: Path, running: daemon.ServeProcess) -> None:
    details = daemon.read_details(data_dir)
    mode = "in the background" if details.get("background", True) else "in a terminal"
    click.echo(
        click.style(_glyph("●", "*"), fg="green")
        + click.style(" sleap-connect worker: running ", bold=True)
        + f"{mode} (pid {running.pid}, up {_duration(time.time() - running.started_at)})"
    )

    rows = []
    if "port" in details:
        address = f"ws://{_url_host(details)}:{details['port']}"
        if details.get("iroh"):
            address += " · iroh"
        if details.get("local_only"):
            address += " (this machine only: --local-only)"
        rows.append(("Address", address))
    rows.append(("Data dir", shell_hook.display(data_dir)))

    shared = open_shared_folders(data_dir).list()
    rows.append(
        ("Shared folders", ", ".join(f.path for f in shared) if shared else "none")
    )

    has_store = devices_path(data_dir).exists() or trust_store_path(data_dir).exists()
    devices = open_trust_store(data_dir).list_devices() if has_store else []
    names = ", ".join(d.name or "(unnamed)" for d in devices)
    rows.append(("Paired devices", f"{len(devices)} ({names})" if devices else "0"))

    store_path = data_dir / "jobs.sqlite"
    counts = asyncio.run(_job_counts(store_path)) if store_path.exists() else {}
    rows.append(
        (
            "Jobs",
            f"{counts.get('running', 0)} running, {counts.get('queued', 0)} queued",
        )
    )
    if details.get("background", True):
        rows.append(("Log", shell_hook.display(daemon.log_path(data_dir))))

    width = max(len(label) for label, _ in rows) + 1
    for label, value in rows:
        click.echo(f"  {label + ':':<{width}} {value}")
    click.echo("")
    click.echo(
        f"Stop: sleap-connect serve --stop{_data_dir_arg(data_dir)} · "
        f"pair a device: sleap-connect pair{_data_dir_arg(data_dir)}"
    )


@click.command(name="status")
@_DATA_DIR_OPTION
def status(data_dir: Optional[str]):
    """Show whether the worker is running, and what it's doing.

    Shows its process, uptime, address, shared folders, paired devices, jobs and
    log file. Exits with status 1 when no worker is running.

    Example:
        sleap-connect status
    """
    if data_dir is not None:
        path = _data_dir(data_dir)
        found = [(path, r)] if (r := daemon.read_running(path)) else []
    else:
        found = daemon.list_running()
        # A worker started by an older version isn't in the registry.
        default = DEFAULT_DATA_DIR.expanduser()
        if not any(d.resolve() == default.resolve() for d, _ in found):
            if (r := daemon.read_running(default)) is not None:
                found.append((default, r))

    if not found:
        click.echo(
            click.style(_glyph("○", "-"), fg="yellow")
            + click.style(" sleap-connect worker: not running", bold=True)
        )
        click.echo(
            "  Start one in your data folder:  cd /path/to/data && sleap-connect serve"
        )
        raise SystemExit(1)

    for i, (path, running) in enumerate(found):
        if i:
            click.echo("")
        _print_worker_status(path, running)


@click.group(name="shell-hook", invoke_without_command=True)
@click.pass_context
def shell_hook_group(ctx: click.Context):
    """Manage the new-terminal reminder shown while a worker is running.

    The first 'sleap-connect serve' adds a small block to your shell's startup
    file (~/.zshrc, ~/.bashrc, fish config.fish, or the PowerShell profile)
    so new terminals show a one-line notice while a worker runs. Set
    SLEAP_CONNECT_NO_SHELL_HOOK=1 to stop 'serve' from adding it.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(shell_hook_status)


@shell_hook_group.command(name="install")
@click.option(
    "--shell",
    type=click.Choice(shell_hook.SHELLS),
    default=None,
    help="Shell to add the reminder for. [default: your current shell]",
)
def shell_hook_install(shell: Optional[str]):
    """Add the new-terminal reminder to your shell's startup file."""
    shell = shell or shell_hook.detect_shell()
    if shell is None:
        raise click.ClickException(
            "Couldn't tell which shell you use. Pass --shell "
            f"({', '.join(shell_hook.SHELLS)})."
        )
    result = shell_hook.install(shell)
    for path in result.added:
        click.echo(f"Added the reminder to {shell_hook.display(path)}.")
    for path in result.already:
        click.echo(f"{shell_hook.display(path)} already has the reminder.")
    if result.added:
        click.echo("It shows up in terminals you open from now on.")


@shell_hook_group.command(name="uninstall")
def shell_hook_uninstall():
    """Remove the new-terminal reminder (and stop 'serve' re-adding it)."""
    changed = shell_hook.uninstall()
    for path in changed:
        click.echo(f"Removed the reminder from {shell_hook.display(path)}.")
    if not changed:
        click.echo("No startup file had the reminder.")
    click.echo(
        "'sleap-connect serve' won't add it again ('sleap-connect shell-hook install' to undo)."
    )


@shell_hook_group.command(name="status")
def shell_hook_status():
    """Show which startup files have the new-terminal reminder."""
    files = shell_hook.installed_files()
    if files:
        for path in files:
            click.echo(f"Reminder installed in {shell_hook.display(path)}.")
    else:
        click.echo(
            "The new-terminal reminder isn't installed ('sleap-connect shell-hook install')."
        )


def _data_dir(data_dir: Optional[str]) -> Path:
    return Path(data_dir or DEFAULT_DATA_DIR).expanduser()


@click.command(name="add-folder")
@click.argument("folder", default=".", required=False)
@click.option(
    "--label", default=None, help="Display name (default: the folder's name)."
)
@click.option("--yes", "-y", is_flag=True, help="Don't ask for confirmation.")
@_DATA_DIR_OPTION
def add_folder(folder: str, label: Optional[str], yes: bool, data_dir: Optional[str]):
    """Share a folder with the devices paired to this worker.

    They can browse it, and their training and inference jobs can read and write
    inside it. FOLDER may be relative (default: the current folder). A running
    worker picks it up right away.

    Examples:
        sleap-connect add-folder /data/videos
        sleap-connect add-folder . --label lab-data
    """
    path = resolve_folder(folder)
    shared = open_shared_folders(_data_dir(data_dir))
    already = shared.find(path)
    if already is not None:
        click.echo(f'Already shared (as part of "{already.label}": {already.path}).')
        return
    if not _share_folder(shared, path, label, yes=yes, interactive=_can_ask()):
        if _can_ask():
            click.echo("Not shared.")
        else:
            raise click.ClickException(
                "Not shared: pass --yes to share without a prompt."
            )
        return
    added = shared.find(path)
    click.echo(f'Shared {added.path} as "{added.label}".')


@click.command(name="remove-folder")
@click.argument("folder")
@_DATA_DIR_OPTION
def remove_folder(folder: str, data_dir: Optional[str]):
    """Stop sharing a folder (by path or label, as 'sleap-connect folders' shows).

    Paired devices can no longer browse it. A running worker applies this right
    away.

    Example:
        sleap-connect remove-folder lab-data
    """
    removed = open_shared_folders(_data_dir(data_dir)).remove(folder)
    if removed is None:
        raise click.ClickException(
            f"No shared folder matches \"{folder}\". See 'sleap-connect folders'."
        )
    click.echo(f'Stopped sharing "{removed.label}" ({removed.path}).')


@click.command(name="folders")
@_DATA_DIR_OPTION
def folders(data_dir: Optional[str]):
    """List the folders shared with the devices paired to this worker.

    Example:
        sleap-connect folders
    """
    shared = open_shared_folders(_data_dir(data_dir)).list()
    if not shared:
        click.echo(
            "No shared folders. Run 'sleap-connect serve' in your data folder, or "
            "'sleap-connect add-folder <folder>'."
        )
        return
    rows = [
        (
            f.label,
            f.path + ("" if Path(f.path).is_dir() else "  (missing)"),
            _ago(f.added_at),
        )
        for f in shared
    ]
    headers = ("Label", "Path", "Shared")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(f"{{:<{w}}}" for w in widths)
    click.echo(click.style(line.format(*headers), bold=True))
    for r in rows:
        click.echo(line.format(*r))
