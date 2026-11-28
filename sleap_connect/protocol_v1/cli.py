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
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path
import time
from typing import Optional, Tuple

from click.core import ParameterSource
import rich_click as click

from sleap_connect.jobs.sleap_nn import SleapNNCheck, check_sleap_nn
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
    shared_folders_path,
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

# Environment variables indicating a non-interactive job scheduler or container
# where detaching into the background would cause the job allocation to exit
# immediately.
_SCHEDULER_ENV_VARS = (
    ("SLURM_JOB_ID", "SLURM"),
    ("PBS_JOBID", "PBS"),
    ("LSB_JOBID", "LSF"),
    ("SGE_TASK_ID", "SGE"),
    ("RUNAI_JOB_NAME", "Run:ai"),
    ("KUBERNETES_SERVICE_HOST", "Kubernetes"),
)


def _is_ephemeral_cli() -> bool:
    """Whether `sleap-connect` was likely launched via `uvx` rather than installed."""
    exe = sys.executable.replace("\\", "/").lower()
    if "/archive-v0/" in exe or "/uv/cache/" in exe:
        return True
    return shutil.which("sleap-connect") is None


def _cli_prefix() -> str:
    """Command prefix to show in user-facing hints (`uvx sleap-connect` vs `sleap-connect`)."""
    return "uvx sleap-connect" if _is_ephemeral_cli() else "sleap-connect"


def _detect_scheduler() -> Optional[Tuple[str, Optional[str]]]:
    """Return `(scheduler_name, job_id)` if running inside a job scheduler/container."""
    for env_var, name in _SCHEDULER_ENV_VARS:
        val = os.environ.get(env_var)
        if val:
            return name, val if name != "Kubernetes" else None
    return None


def _default_worker_name(worker_name: Optional[str], ephemeral: bool) -> str:
    """Display name advertised to SLEAP for this worker."""
    if worker_name and worker_name.strip():
        return worker_name.strip()
    host = socket.gethostname()
    if ephemeral:
        slurm_id = os.environ.get("SLURM_JOB_ID")
        if slurm_id:
            return f"{host} (SLURM {slurm_id})"
    return host


def _create_ephemeral_data_dir(base_data_dir: Path) -> Path:
    """Create an isolated runtime data dir for `--ephemeral`, inheriting shared folders."""
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    prefix = f"sleap-connect-{slurm_job_id}-" if slurm_job_id else "sleap-connect-"
    if slurm_tmpdir and Path(slurm_tmpdir).is_dir():
        runtime_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=slurm_tmpdir))
    else:
        runtime_dir = Path(tempfile.mkdtemp(prefix=prefix))
    src_folders = shared_folders_path(base_data_dir)
    if src_folders.is_file():
        try:
            shutil.copy2(src_folders, shared_folders_path(runtime_dir))
        except OSError:
            pass
    return runtime_dir


def _auto_share_folder(
    shared: SharedFolders,
    path: Path,
    label: Optional[str] = None,
    *,
    announce: bool = True,
) -> bool:
    """Auto-share `path` without blocking on a prompt; prints a 1-line notice.

    Used by `serve` so interactive terminals and non-interactive SLURM scripts
    behave identically while keeping paired devices jailed to shared folders.
    """
    if not path.is_dir():
        raise click.ClickException(f"Not a folder: {path}")
    existing = shared.find(path)
    if existing is None:
        shared.add(path, label)
    if announce:
        click.echo(
            f"Sharing {click.style(str(path), bold=True)} "
            f"{_glyph('—', '-')} paired devices can browse it and its subfolders."
        )
        if existing is None and is_broad(path):
            click.echo(
                click.style(
                    f"  {_glyph('⚠', '!')} This is your whole home folder (or drive root). "
                    "Consider running in a specific data folder instead.",
                    fg="yellow",
                )
            )
    return True


def _print_pair_code_box(code: str, indent: str = "") -> None:
    """Print `code` visually highlighted on its own clean, selectable line."""
    rule_char = _glyph("─", "-")
    rule = click.style(
        indent + rule_char * min(max(len(code), 40), 72), fg="bright_black"
    )
    click.echo(rule)
    click.echo(indent + click.style(code, bold=True, fg="bright_cyan"))
    click.echo(rule)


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
    hidden=True,
    help="Kept for backwards compatibility (`serve` now shares FOLDER automatically).",
)
@click.option(
    "--serve-folder",
    default=None,
    hidden=True,
    help="Internal: the folder the user ran 'serve --daemonize' in.",
)
@click.option(
    "--trust-store-dir",
    default=None,
    hidden=True,
    help="Internal: directory holding devices.sqlite for an --ephemeral child.",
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
    "--background",
    is_flag=True,
    help="Run in the background even when inside a job scheduler (SLURM, PBS, "
    "Run:ai, Kubernetes).",
)
@click.option(
    "--daemonize",
    is_flag=True,
    hidden=True,
    help="Run in the background. This is now the default; kept so existing "
    "commands keep working.",
)
@click.option(
    "--ephemeral",
    is_flag=True,
    help="Run with an isolated per-job runtime directory (for parallel multi-node "
    "SLURM/cluster jobs), inheriting paired devices and shared folders from "
    "--data-dir.",
)
@click.option(
    "--worker-name",
    default=None,
    help="Display name shown for this worker in SLEAP. [default: hostname, or "
    "'<hostname> (SLURM <job_id>)' with --ephemeral]",
)
@click.option(
    "--pair",
    "pair_invite",
    default=None,
    envvar="SLEAP_CONNECT_PAIR",
    help="One-time sleap2... invite code generated by SLEAP for zero-copy-back "
    "pairing (also read from $SLEAP_CONNECT_PAIR).",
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
@click.pass_context
def serve(
    ctx: click.Context,
    folder: Optional[str],
    host: Optional[str],
    port: int,
    local_only: bool,
    blob_port: Optional[int],
    data_dir: str,
    mounts: tuple,
    yes: bool,
    serve_folder: Optional[str],
    trust_store_dir: Optional[str],
    iroh: Optional[bool],
    metrics: bool,
    foreground: bool,
    background: bool,
    daemonize: bool,
    ephemeral: bool,
    worker_name: Optional[str],
    pair_invite: Optional[str],
    stop: bool,
    ready_file: Optional[str],
):
    """Start the worker on this machine, sharing a folder with paired devices.

    By default it runs in the background (or stays in the foreground
    automatically inside SLURM/PBS/Run:ai/Kubernetes jobs; pass --foreground
    or --background to override). Check on it with 'sleap-connect status' and
    stop it with 'sleap-connect serve --stop'.

    FOLDER (default: the folder you run it in) is shared automatically with
    paired devices: they can browse it and its subfolders, and their jobs can
    read and write inside it. Share more with --mount or 'sleap-connect
    add-folder'. Pass --pair sleap2... (from SLEAP's Connect panel) to pair
    automatically without copying a code back.

    Examples:
        cd /data/project && sleap-connect serve
        sleap-connect serve --pair sleap2...
        sleap-connect serve --ephemeral --worker-name "GPU Node 1"
        sleap-connect serve --local-only
        sleap-connect serve --stop
    """
    base_data_dir = Path(data_dir).expanduser()

    if stop:
        _stop(base_data_dir)
        return

    if foreground and (background or daemonize):
        raise click.UsageError(
            "Cannot combine --foreground with --background/--daemonize."
        )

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

    invite_obj = None
    if pair_invite and ready_file is None:
        invite_obj = _parse_pair_invite(pair_invite)

    effective_worker_name = _default_worker_name(worker_name, ephemeral)

    # Auto-foreground inside non-interactive job schedulers / containers unless
    # the user explicitly asked for --background / --daemonize.
    if not foreground and not background and not daemonize and ready_file is None:
        scheduler = _detect_scheduler()
        if scheduler is not None:
            sched_name, _job_id = scheduler
            foreground = True
            click.echo(
                f"Detected {sched_name} environment {_glyph('—', '-')} running in "
                "the foreground (pass --background to detach)."
            )

    if ready_file is None:
        # The user's own invocation (not a background child): refresh the
        # reminder scripts if already installed so they match this version.
        try:
            shell_hook.write_notice_scripts()
        except OSError:
            pass

    # Ephemeral mode creates an isolated per-job runtime directory while
    # inheriting paired clients (`devices.sqlite`) and `shared_folders.json`
    # from `base_data_dir`.
    cleanup_runtime_dir = False
    if ephemeral and ready_file is None:
        data_dir_path = _create_ephemeral_data_dir(base_data_dir)
        trust_store_dir_path = base_data_dir
        cleanup_runtime_dir = True
    else:
        data_dir_path = base_data_dir
        trust_store_dir_path = (
            Path(trust_store_dir).expanduser()
            if trust_store_dir is not None
            else base_data_dir
        )

    # Idempotent `serve`: if a compatible worker is already running against
    # this `--data-dir` on this machine, reuse it instead of failing.
    if not ephemeral and ready_file is None:
        running = daemon.read_running(data_dir_path)
        if running is not None:
            _check_running_compatible(
                ctx,
                running,
                data_dir_path,
                host=host,
                port=port,
                local_only=local_only,
                iroh=iroh,
                foreground=foreground,
            )
            shared = open_shared_folders(data_dir_path)
            _auto_share_folder(shared, serve_folder_path, announce=True)
            for raw in mounts:
                m_path, m_label = parse_mount(raw)
                _auto_share_folder(
                    shared, resolve_folder(m_path), m_label, announce=True
                )
            click.echo("")
            click.echo(
                click.style(_glyph("✓", "*"), fg="green")
                + click.style(
                    f" sleap-connect worker is already running (pid {running.pid}, "
                    f"up {_duration(time.time() - running.started_at)}).",
                    bold=True,
                )
            )
            if invite_obj is not None:
                _complete_pair_invite_sync(
                    invite_obj,
                    data_dir_path,
                    trust_store_dir=trust_store_dir_path,
                    worker_name=effective_worker_name,
                    ephemeral=False,
                    local_only=bool(
                        daemon.read_details(data_dir_path).get("local_only", False)
                    ),
                )
            else:
                click.echo("")
                _print_startup_pair_code(data_dir_path)
            return

    # Silently auto-share the current/specified folder and any --mount paths
    # before spawning a background child so it sees them immediately.
    shared = open_shared_folders(data_dir_path)
    announce = ready_file is None
    _auto_share_folder(shared, serve_folder_path, announce=announce)
    for raw in mounts:
        m_path, m_label = parse_mount(raw)
        _auto_share_folder(shared, resolve_folder(m_path), m_label, announce=announce)

    if invite_obj is not None:
        from sleap_connect.protocol_v1.pairing import PendingPairings

        PendingPairings(path=pairing_path(data_dir_path)).register(
            invite_obj.secret, invite_obj.expires_at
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
                worker_name=(
                    effective_worker_name if (worker_name or ephemeral) else None
                ),
                ephemeral=ephemeral,
                base_data_dir=trust_store_dir_path if ephemeral else None,
            ),
            data_dir_path,
            invite=invite_obj,
            trust_store_dir=trust_store_dir_path,
            worker_name=effective_worker_name,
            ephemeral=ephemeral,
            local_only=local_only,
        )
        _print_sleap_nn_check(sleap_nn_result())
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
                "worker_name": effective_worker_name,
                "ephemeral": ephemeral,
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
                worker_name=effective_worker_name,
                ephemeral=ephemeral,
                trust_store_dir=trust_store_dir_path,
                invite=invite_obj,
            )
        )
    finally:
        daemon.release_pidfile(data_dir_path)
        if cleanup_runtime_dir or (ephemeral and ready_file is not None):
            shutil.rmtree(data_dir_path, ignore_errors=True)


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
    click.echo(f"  Version: {check.version or 'unknown'} {ok_mark}")
    if check.torch:
        click.echo(f"  PyTorch: {check.torch}")
        device = _sleap_nn_device(check)
        style = "green" if check.cuda or check.mps else "yellow"
        click.echo(f"  Trains on: {click.style(device, fg=style)}")
    return True


def _parse_pair_invite(raw: str):
    """Decode and validate a `--pair sleap2...` invite code."""
    from sleap_connect.protocol_v1.pair_code import PairCodeError, decode_pair_invite

    try:
        invite = decode_pair_invite(raw)
    except PairCodeError as e:
        raise click.BadParameter(str(e), param_hint="--pair") from e
    if invite.expires_at < time.time():
        raise click.BadParameter(
            "This invite code has expired. Generate a fresh one in SLEAP's Connect panel.",
            param_hint="--pair",
        )
    return invite


def _check_running_compatible(
    ctx: click.Context,
    running: daemon.ServeProcess,
    data_dir: Path,
    *,
    host: str,
    port: int,
    local_only: bool,
    iroh: bool,
    foreground: bool,
) -> None:
    """Raise `ClickException` if an already-running worker cannot be reused."""
    if daemon.is_different_host(running):
        raise click.ClickException(
            _already_running_message(
                daemon.DifferentHostRunningError(running), data_dir
            )
        )
    if foreground:
        raise click.ClickException(
            _already_running_message(daemon.AlreadyRunningError(running), data_dir)
        )

    details = daemon.read_details(data_dir)
    mismatches = []
    if (
        ctx.get_parameter_source("port") == ParameterSource.COMMANDLINE
        and port != 0
        and details.get("port") is not None
        and details.get("port") != port
    ):
        mismatches.append(f"--port {port} (running on {details.get('port')})")
    if (
        ctx.get_parameter_source("local_only") == ParameterSource.COMMANDLINE
        and bool(details.get("local_only", False)) != local_only
    ):
        mismatches.append("--local-only")
    if (
        ctx.get_parameter_source("host") == ParameterSource.COMMANDLINE
        and details.get("host")
        and details.get("host") != host
    ):
        mismatches.append(f"--host {host} (running on {details.get('host')})")
    if (
        ctx.get_parameter_source("iroh") == ParameterSource.COMMANDLINE
        and details.get("iroh") is not None
        and bool(details.get("iroh")) != iroh
    ):
        mismatches.append("--iroh/--no-iroh")

    if mismatches:
        reason = ", ".join(mismatches)
        raise click.ClickException(
            f"{_already_running_message(daemon.AlreadyRunningError(running), data_dir)} "
            f"(conflicting option: {reason})"
        )


async def _complete_pair_invite_async(
    invite,
    data_dir: Path,
    *,
    trust_store_dir: Path,
    worker_name: str,
    ephemeral: bool,
    local_only: bool,
    iroh_endpoint=None,
) -> bool:
    """Complete a `--pair sleap2...` handshake over loopback WS or iroh."""
    from sleap_connect.protocol_v1.identity import WorkerIdentity
    from sleap_connect.protocol_v1.iroh_live import (
        iroh_live_path,
        read_iroh_live,
        snapshot_iroh_section,
    )
    from sleap_connect.protocol_v1.pair_invite import (
        PairInviteError,
        claim_invite_over_iroh,
    )
    from sleap_connect.protocol_v1.pairing import PendingPairings

    pending = PendingPairings(path=pairing_path(data_dir))
    # Give a same-machine loopback poller a brief head start before dialing iroh.
    if invite.has_local_ws:
        for _ in range(6):
            if not pending.is_pending(invite.secret):
                click.echo("")
                click.echo(
                    click.style(_glyph("✓", "*"), fg="green")
                    + click.style(
                        f" Paired with SLEAP {_glyph('—', '-')} switch back to SLEAP.",
                        bold=True,
                    )
                )
                return True
            await asyncio.sleep(0.1)

    if invite.has_iroh and not local_only:
        identity = WorkerIdentity(identity_path(data_dir))
        trust_store = open_trust_store(trust_store_dir)
        iroh_section = (
            snapshot_iroh_section(iroh_endpoint, identity.node_id)
            if iroh_endpoint is not None
            else read_iroh_live(iroh_live_path(data_dir), identity.node_id)
        )
        addrs = list(_local_only_addrs(data_dir))
        click.echo("Connecting to SLEAP to complete pairing...")
        try:
            client = await claim_invite_over_iroh(
                invite,
                identity,
                trust_store,
                pending_pairings=pending,
                worker_name=worker_name,
                ephemeral=ephemeral,
                iroh_section=iroh_section,
                addrs=addrs,
                iroh_endpoint=iroh_endpoint,
            )
            label = f'"{client.device_name}"' if client.device_name else "SLEAP"
            click.echo("")
            click.echo(
                click.style(_glyph("✓", "*"), fg="green")
                + click.style(
                    f" Paired with {label} {_glyph('—', '-')} switch back to SLEAP.",
                    bold=True,
                )
            )
            return True
        except PairInviteError as e:
            click.echo("")
            click.echo(
                click.style(
                    f"{_glyph('⚠', '!')} Automatic pairing did not complete: {e}",
                    fg="yellow",
                )
            )
            click.echo("  You can still pair manually with this fallback code:")
            click.echo("")
            _print_startup_pair_code(data_dir)
            return False

    # Browser / local-only path: wait briefly for the browser loopback poller.
    for _ in range(25):
        if not pending.is_pending(invite.secret):
            click.echo("")
            click.echo(
                click.style(_glyph("✓", "*"), fg="green")
                + click.style(
                    f" Paired with SLEAP {_glyph('—', '-')} switch back to SLEAP.",
                    bold=True,
                )
            )
            return True
        await asyncio.sleep(0.1)

    details = daemon.read_details(data_dir)
    port, _ = _local_ports(details)
    mins = max(1, int((invite.expires_at - time.time()) // 60))
    click.echo("")
    click.echo(
        f"Ready for SLEAP on ws://127.0.0.1:{port} (waiting up to {mins} min "
        "for your browser tab to pair automatically)."
    )
    click.echo("  Or paste this fallback code in SLEAP:")
    click.echo("")
    _print_startup_pair_code(data_dir)
    return False


def _complete_pair_invite_sync(
    invite,
    data_dir: Path,
    *,
    trust_store_dir: Path,
    worker_name: str,
    ephemeral: bool,
    local_only: bool,
) -> bool:
    return asyncio.run(
        _complete_pair_invite_async(
            invite,
            data_dir,
            trust_store_dir=trust_store_dir,
            worker_name=worker_name,
            ephemeral=ephemeral,
            local_only=local_only,
        )
    )


def _already_running_message(e: daemon.AlreadyRunningError, data_dir: Path) -> str:
    prefix = _cli_prefix()
    if isinstance(e, daemon.DifferentHostRunningError):
        return (
            f"A worker is already running against {data_dir} on host "
            f"{e.running.hostname!r} (pid {e.running.pid}). On shared storage "
            f"(e.g. NFS across SLURM nodes), pass --ephemeral or a separate "
            f"--data-dir to run another worker in parallel."
        )
    return (
        f"A worker is already running against {data_dir} (pid "
        f"{e.running.pid}). Stop it first with '{prefix} serve --stop', or "
        f"use a different --data-dir."
    )


def _daemonize(
    argv: list,
    data_dir: Path,
    *,
    invite=None,
    trust_store_dir: Optional[Path] = None,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    local_only: bool = False,
) -> None:
    running = daemon.read_running(data_dir)
    if running is not None:
        err = (
            daemon.DifferentHostRunningError(running)
            if daemon.is_different_host(running)
            else daemon.AlreadyRunningError(running)
        )
        raise click.ClickException(_already_running_message(err, data_dir))

    click.echo("Starting worker in the background...")
    try:
        info = daemon.spawn_daemon(argv, data_dir)
    except daemon.DaemonStartError as e:
        if e.log_tail:
            click.echo("")
            click.echo(e.log_tail, err=True)
            click.echo("")
        raise click.ClickException(f"{e} (full log: {daemon.log_path(data_dir)})")

    prefix = _cli_prefix()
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
    click.echo(f"  Check status:  {prefix} status{_data_dir_arg(data_dir)}")
    click.echo(f"  Stop it:       {prefix} serve --stop{_data_dir_arg(data_dir)}")
    click.echo(f"  Add folders:   {prefix} add-folder <dir>{_data_dir_arg(data_dir)}")
    click.echo(f"  Logs:          {shell_hook.display(daemon.log_path(data_dir))}")
    if invite is not None:
        click.echo("")
        _complete_pair_invite_sync(
            invite,
            data_dir,
            trust_store_dir=trust_store_dir or data_dir,
            worker_name=worker_name or socket.gethostname(),
            ephemeral=ephemeral,
            local_only=local_only,
        )
    else:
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
    except daemon.DifferentHostRunningError as e:
        raise click.ClickException(
            f"The worker for {data_dir} is running on another host "
            f"{e.running.hostname!r} (pid {e.running.pid}). Run "
            f"'{_cli_prefix()} serve --stop' on {e.running.hostname} instead."
        )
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
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    trust_store_dir: Optional[Path] = None,
    invite=None,
) -> None:
    # SIGTERM (`serve --stop`, `kill`, a service manager) gets the same clean
    # shutdown as Ctrl-C instead of dying mid-write. Windows has no SIGTERM
    # delivery to hook (see `daemon.stop_running`).
    if sys.platform != "win32":
        asyncio.get_running_loop().add_signal_handler(
            signal.SIGTERM, asyncio.current_task().cancel
        )

    extra_excluded = (
        (trust_store_dir,)
        if trust_store_dir is not None
        and trust_store_dir.resolve() != data_dir.resolve()
        else ()
    )
    file_manager = SharedFolderFileManager(
        open_shared_folders(data_dir),
        data_dir,
        serve_folder,
        extra_excluded_dirs=extra_excluded,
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
        worker_name=worker_name,
        ephemeral=ephemeral,
        trust_store_dir=trust_store_dir,
    )
    sleap_nn_task = None
    try:
        # The ports the OS actually bound (they differ from the options with
        # --port 0), for the pairing code, `status` and `doctor`.
        port = worker.ws_server.sockets[0].getsockname()[1]
        daemon.update_details(data_dir, {"port": port, "blob_port": worker.blob_port})
        address = f"ws://{_url_host({'host': host})}:{port}"
        click.echo(click.style("sleap-connect worker", bold=True))
        if worker_name:
            ephem_tag = " (ephemeral)" if ephemeral else ""
            click.echo(f"  name:      {worker_name}{ephem_tag}")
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
            click.echo(f"Paired devices: {n_devices} (see '{_cli_prefix()} clients')")
        else:
            click.echo(
                click.style(
                    "No paired devices yet.",
                    fg="yellow",
                )
            )

        if ready_file is None:
            # The background child's output is the log file: its parent
            # (in the user's terminal) handles pairing/code display instead.
            if invite is not None:
                click.echo("")
                await _complete_pair_invite_async(
                    invite,
                    data_dir,
                    trust_store_dir=trust_store_dir or data_dir,
                    worker_name=worker_name or socket.gethostname(),
                    ephemeral=ephemeral,
                    local_only=local_only,
                    iroh_endpoint=worker.iroh_endpoint,
                )
            else:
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
    _print_pair_code_box(encode_pair_code(ticket))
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

    prefix = _cli_prefix()
    addrs = _local_only_addrs(data_dir)
    try:
        ticket, iroh_section = _mint_ticket(data_dir, addrs)
    except Exception as e:  # never fail a started worker over this
        click.echo(f"  (Couldn't make a pairing code: {e}. Run '{prefix} pair'.)")
        return
    mins = PAIR_CODE_TTL_SECS // 60
    click.echo(
        click.style("  Pair a device", bold=True)
        + f" {_glyph('—', '-')} in SLEAP: Connect {_glyph('→', '->')} Pair a worker "
        f"{_glyph('→', '->')} paste this code:"
    )
    _print_pair_code_box(encode_pair_code(ticket), indent="  ")
    click.echo(
        f"  Works once, expires in {mins} min. New code: "
        f"{prefix} pair{_data_dir_arg(data_dir)}"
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
    prefix = _cli_prefix()
    details = daemon.read_details(data_dir)
    if daemon.is_different_host(running):
        mode = f"on {running.hostname}"
    else:
        mode = (
            "in the background" if details.get("background", True) else "in a terminal"
        )
    click.echo(
        click.style(_glyph("●", "*"), fg="green")
        + click.style(" sleap-connect worker: running ", bold=True)
        + f"{mode} (pid {running.pid}, up {_duration(time.time() - running.started_at)})"
    )

    rows = []
    if details.get("worker_name"):
        ephem = " (ephemeral)" if details.get("ephemeral") else ""
        rows.append(("Name", f"{details['worker_name']}{ephem}"))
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
        f"Stop: {prefix} serve --stop{_data_dir_arg(data_dir)} · "
        f"pair a device: {prefix} pair{_data_dir_arg(data_dir)}"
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
    prefix = _cli_prefix()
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
            f"  Start one in your data folder:  cd /path/to/data && {prefix} serve"
        )
        raise SystemExit(1)

    for i, (path, running) in enumerate(found):
        if i:
            click.echo("")
        _print_worker_status(path, running)


@click.group(name="shell-hook", invoke_without_command=True)
@click.pass_context
def shell_hook_group(ctx: click.Context):
    """Manage the optional new-terminal reminder shown while a worker is running.

    Strictly opt-in: run 'sleap-connect shell-hook install' to add a small block
    to your shell's startup file (~/.zshrc, ~/.bashrc, fish config.fish, or the
    PowerShell profile) so new terminals show a one-line notice while a worker
    runs.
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
    if shell == "powershell":
        policy = shell_hook.powershell_execution_policy()
        if shell_hook.is_powershell_policy_restricted(policy):
            click.echo(
                click.style(
                    f"{_glyph('⚠', '!')} PowerShell execution policy is {policy!r}, "
                    "which blocks profile scripts. To enable it, run: "
                    "Set-ExecutionPolicy -Scope CurrentUser RemoteSigned",
                    fg="yellow",
                )
            )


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
