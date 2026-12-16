"""CLI commands for the protocol v2 worker: `serve`, `stop`, `pair`, `status`,
`clients`, `folders`, `add-folder`, `remove-folder`, `shell-hook`, and `doctor`.

Lifecycle & exposure defaults (Wave 1):
- `serve` runs in the **foreground** by default (`Ctrl-C` immediately closes
  all sockets/iroh; detached GPU jobs survive with an honest 3s double-Ctrl-C
  cancel prompt).
- `serve` defaults to **`local`-only** (`127.0.0.1` loopback WS + capability-
  token Blob HTTP, iroh OFF). Use `--lan` for iroh direct-only (QUIC E2EE,
  relay OFF) or `--remote` for iroh direct + `relay.sleap.ai`. Plaintext
  `0.0.0.0` binding is completely removed.
- Opt-in `--background` / `-d` defaults to `--until-jobs-done` (30m initial
  submission grace -> drain queue/chained jobs -> 15m fetch grace -> exit),
  unless `--idle-timeout <dur>` or `--persistent` is passed.
- Session-only folder sharing: CWD (or explicit `FOLDERS...` / `--share`) is
  shared for this session only (not persisted to `shared_folders.json` unless
  `--save-folders`, and never silently appended on daemon reuse).
- Every `serve`, `status`, `pair`, and `stop` scans `daemon.list_running()`
  and prints an active background-worker banner so forgotten daemons are
  never invisible.
"""

import asyncio
import json
import os
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import rich_click as click

from sleap_connect.config import load_policy
from sleap_connect.home import linked_folder_note
from sleap_connect.jobs.process import is_alive, send_cancel_signal
from sleap_connect.jobs.sleap_nn import (
    MIN_SLEAP_NN_VERSION,
    SleapNNCheck,
    check_sleap_nn,
    sleap_connect_package_spec,
)
from sleap_connect.jobs.store import TERMINAL_STATES
from sleap_connect.path_containment import excluded_by_any, same_path, within_any
from sleap_connect.protocol_v1 import daemon, shell_hook
from sleap_connect.protocol_v1 import managed as managed_mod
from sleap_connect.protocol_v1.pairing import MAX_TICKET_TTL_SECS
from sleap_connect.protocol_v1.runner import (
    DEFAULT_BLOB_PORT_OFFSET,
    DEFAULT_DATA_DIR_DISPLAY,
    DEFAULT_PORT,
    default_data_dir,
    devices_path,
    identity_path,
    job_store_path,
    open_shared_folders,
    open_trust_store,
    pairing_path,
    shared_folders_path,
    start_worker_server,
    trust_store_path,
)
from sleap_connect.protocol_v1.security import (
    ensure_dir_0700,
    is_loopback_host,
    sensitive_excluded_paths,
    validate_loopback_host,
)
from sleap_connect.protocol_v1.shared_folders import (
    SharedFolder,
    SharedFolderFileManager,
    SharedFolders,
    is_broad,
    make_session_folder,
    parse_mount,
    resolve_folder,
)
from sleap_connect.protocol_v1.worker_info import (
    WorkerLifecycle,
    relay_host_from_url,
)

DEFAULT_HOST = "127.0.0.1"
LOCAL_ONLY_HOST = "127.0.0.1"

PAIR_CODE_TTL_SECS = 300
IROH_ONLINE_TIMEOUT_SECS = 10.0

# Default `--until-jobs-done` grace windows (overridable via env for tests).
DEFAULT_SUBMIT_GRACE_SECS = 30 * 60.0  # 30 minutes
DEFAULT_FETCH_GRACE_SECS = 15 * 60.0  # 15 minutes
DEFAULT_IDLE_TIMEOUT_SECS = 4 * 3600.0  # 4 hours

_SCHEDULER_ENV_VARS = (
    ("SLURM_JOB_ID", "SLURM"),
    ("PBS_JOBID", "PBS"),
    ("LSB_JOBID", "LSF"),
    ("SGE_TASK_ID", "SGE"),
    ("RUNAI_JOB_NAME", "Run:ai"),
    ("KUBERNETES_SERVICE_HOST", "Kubernetes"),
)

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms]?)", re.IGNORECASE)
_DURATION_UNITS = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0, "": 1.0}


def parse_duration(raw: str) -> float:
    """Parse a human duration like `'4h'`, `'30m'`, `'1h30m'`, `'90s'`, or `'0'` into seconds."""
    if not isinstance(raw, str) or not raw.strip():
        raise click.BadParameter(f"Invalid duration: {raw!r}")
    s = raw.strip()
    if s == "0":
        return 0.0
    pos = 0
    total = 0.0
    for match in _DURATION_PART_RE.finditer(s):
        if match.start() != pos:
            raise click.BadParameter(
                f"Invalid duration {raw!r} (expected e.g. '30m', '4h', '1h30m', '90s')"
            )
        if not match.group(0):
            break
        val = float(match.group(1))
        unit = match.group(2).lower()
        total += val * _DURATION_UNITS[unit]
        pos = match.end()
    if pos != len(s) or total < 0:
        raise click.BadParameter(
            f"Invalid duration {raw!r} (expected e.g. '30m', '4h', '1h30m', '90s')"
        )
    return total


def _is_ephemeral_cli() -> bool:
    exe = sys.executable.replace("\\", "/").lower()
    if "/archive-v0/" in exe or "/uv/cache/" in exe:
        return True
    return shutil.which("sleap-connect") is None


def _cli_prefix() -> str:
    if not _is_ephemeral_cli():
        return "sleap-connect"
    spec = sleap_connect_package_spec()
    if spec != "sleap-connect":
        return f'uvx --from "{spec}" sleap-connect'
    return "uvx sleap-connect"


def _detect_scheduler() -> Optional[Tuple[str, Optional[str]]]:
    for env_var, name in _SCHEDULER_ENV_VARS:
        val = os.environ.get(env_var)
        if val:
            return name, val if name != "Kubernetes" else None
    return None


def _is_ssh_session() -> bool:
    return bool(
        os.environ.get("SSH_CONNECTION")
        or os.environ.get("SSH_TTY")
        or os.environ.get("SSH_CLIENT")
    )


def _default_worker_name(worker_name: Optional[str], ephemeral: bool) -> str:
    if worker_name and worker_name.strip():
        return worker_name.strip()
    host = socket.gethostname()
    if ephemeral:
        slurm_id = os.environ.get("SLURM_JOB_ID")
        if slurm_id:
            return f"{host} (SLURM {slurm_id})"
    return host


def _create_ephemeral_data_dir(base_data_dir: Path) -> Path:
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    prefix = f"sleap-connect-{slurm_job_id}-" if slurm_job_id else "sleap-connect-"
    if slurm_tmpdir and Path(slurm_tmpdir).is_dir():
        runtime_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=slurm_tmpdir))
    else:
        runtime_dir = Path(tempfile.mkdtemp(prefix=prefix))
    ensure_dir_0700(runtime_dir)
    src_folders = shared_folders_path(base_data_dir)
    if src_folders.is_file():
        try:
            shutil.copy2(src_folders, shared_folders_path(runtime_dir))
        except OSError:
            pass
    return runtime_dir


def _warn_broad_folder(path: Path) -> None:
    if is_broad(path):
        click.echo(
            click.style(
                f"  {_glyph('⚠', '!')} Warning: sharing {path} exposes your whole home "
                "directory or root filesystem (~/.sleap/connect, ~/.sleap/app, ~/.ssh, ~/.aws, ~/.gnupg, "
                "etc. remain hard-excluded). Consider cd-ing into a project folder instead.",
                fg="yellow",
                bold=True,
            )
        )


def _print_pair_code_box(code: str, indent: str = "") -> None:
    rule_char = _glyph("─", "-")
    rule = click.style(
        indent + rule_char * min(max(len(code), 40), 72), fg="bright_black"
    )
    click.echo(rule)
    click.echo(indent + click.style(code, bold=True, fg="bright_cyan"))
    click.echo(rule)


def _silence_std_streams() -> None:
    """Point stdout/stderr at the null device (the reader is gone), so later
    writes and the interpreter's final flush can't raise BrokenPipeError.
    """
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return
    try:
        for stream in (sys.stdout, sys.stderr):
            try:
                os.dup2(devnull, stream.fileno())
            except (OSError, ValueError, AttributeError):
                pass
    finally:
        os.close(devnull)


def _managed_echo(msg: str) -> None:
    """One `--managed` log line for the app. If the app's end of the pipe is
    gone, send the rest of this process's output to the null device instead
    of crashing the shutdown path.
    """
    try:
        click.echo(msg)
        sys.stdout.flush()
    except (OSError, ValueError):
        _silence_std_streams()


class _MachineReadableCommand(click.RichCommand):
    """Under `--managed` or `--json`, report a failure as one plain line on
    stderr (plus `{"error": ...}` on stdout with `--json`) instead of
    rich-click's box: SLEAP Desktop shows the last lines of stderr as is.
    """

    def make_context(self, info_name, args, parent=None, **extra):
        # Bad arguments fail here, before `invoke`: e.g. a newer app passing a
        # flag this worker doesn't know yet. Judge the mode from the raw args.
        raw = list(args)
        try:
            return super().make_context(info_name, args, parent=parent, **extra)
        except click.UsageError as e:
            if extra.get("resilient_parsing") or not (
                "--managed" in raw or "--json" in raw
            ):
                raise
            _report_machine_error(e, as_json="--json" in raw)

    def invoke(self, ctx: click.Context):
        try:
            return super().invoke(ctx)
        except click.ClickException as e:
            as_json = bool(ctx.params.get("as_json"))
            if not (as_json or ctx.params.get("managed")):
                raise
            _report_machine_error(e, as_json=as_json)
        except (click.exceptions.Exit, click.Abort, SystemExit, KeyboardInterrupt):
            raise
        except Exception as e:
            as_json = bool(ctx.params.get("as_json"))
            if not (as_json or ctx.params.get("managed")):
                raise
            detail = str(e).strip()
            msg = f"{type(e).__name__}: {detail}" if detail else type(e).__name__
            _report_machine_error(click.ClickException(msg), as_json=as_json)


def _report_machine_error(e: click.ClickException, *, as_json: bool) -> None:
    """One plain `Error: ...` line on stderr (plus `{"error": ...}` on stdout
    with `--json`), then exit with the error's status (2 for usage errors).
    """
    message = " ".join(e.format_message().split())
    try:
        if as_json:
            click.echo(json.dumps({"error": message}))
        click.echo(f"Error: {message}", err=True)
    except (OSError, ValueError):
        pass
    raise SystemExit(e.exit_code) from None


def _can_ask() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _glyph(symbol: str, fallback: str) -> str:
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
    """Share `path` persistently after confirming (used by `add-folder`)."""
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
            _warn_broad_folder(path)
        if not click.confirm("Share this folder?", default=True):
            return False
    shared.add(path, label)
    return True


def _short_fingerprint(node_id: Optional[str]) -> Optional[str]:
    if not node_id or len(node_id) < 8:
        return None
    return f"{node_id[:4]}-{node_id[4:8]}"


def _is_default_data_dir(data_dir: Path) -> bool:
    return same_path(data_dir.expanduser(), default_data_dir())


def _dedupe_paths(paths: Sequence[str]) -> List[str]:
    """`paths` without repeats of the same folder however it's spelled
    (case, Unicode form, short names; see `path_containment`).
    """
    out: List[str] = []
    for p in paths:
        if not any(same_path(p, q) for q in out):
            out.append(p)
    return out


def _format_access_line(
    network_scope: str,
    port: Optional[int] = None,
    relay_host: Optional[str] = None,
    host: Optional[str] = None,
) -> str:
    """Single consistent human-readable `Access:` description used everywhere."""
    if network_scope == "local":
        if port is not None:
            h = host or DEFAULT_HOST
            display_host = f"[{h}]" if ":" in h and not h.startswith("[") else h
            return f"This machine only ({display_host}:{port})"
        return "This machine only"
    if network_scope == "lan":
        return "Local network (E2E encrypted direct P2P · no relay)"
    rhost = relay_host or "relay.sleap.ai"
    return f"Remote via {rhost} (E2E encrypted · paired devices only)"


def _format_scope_short(network_scope: str, relay_host: Optional[str] = None) -> str:
    if network_scope == "local":
        return "this machine only"
    if network_scope == "lan":
        return "local network"
    return f"remote via {relay_host or 'relay.sleap.ai'}"


def _format_policy_short(
    shutdown_policy: str,
    idle_timeout_secs: Optional[float] = None,
    mode: Optional[str] = None,
) -> str:
    if mode == "managed":
        return "managed by SLEAP"
    if shutdown_policy == "until_jobs_done":
        return "after jobs finish"
    if shutdown_policy == "idle_timeout":
        if idle_timeout_secs is not None:
            return f"after {_duration(idle_timeout_secs)} idle"
        return "idle timeout"
    if shutdown_policy == "persistent":
        return "persistent"
    return "foreground"


def _print_running_banner(
    *,
    exclude_data_dir: Optional[Path] = None,
    force_stale: bool = False,
) -> List[Tuple[Path, daemon.ServeProcess]]:
    """Scan `daemon.list_running()` and print a loud banner if any worker is alive."""
    running = daemon.list_running(force_stale=force_stale)
    excluded = exclude_data_dir.expanduser() if exclude_data_dir else None
    others = [
        (d, p)
        for d, p in running
        if excluded is None or not same_path(d.expanduser(), excluded)
    ]
    if not others:
        return running

    prefix = _cli_prefix()
    click.echo(
        click.style(
            f"{_glyph('⚠', '!')} Active worker(s) running on this machine:",
            fg="yellow",
            bold=True,
        ),
        err=True,
    )
    for d, p in others:
        details = daemon.read_details(d)
        scope = details.get("network_scope") or (
            "local"
            if details.get("local_only")
            else ("remote" if details.get("iroh") else "local")
        )
        policy = details.get("shutdown_policy") or "manual"
        idle_secs = details.get("idle_timeout_secs")
        rhost = details.get("relay_host")
        scope_label = _format_scope_short(scope, rhost)
        policy_label = _format_policy_short(policy, idle_secs, mode=details.get("mode"))
        host_tag = f" on {p.hostname}" if daemon.is_different_host(p) else ""
        up = _duration(time.time() - p.started_at)
        has_store = devices_path(d).exists() or trust_store_path(d).exists()
        n_dev = len(open_trust_store(d).list_devices()) if has_store else 0
        click.echo(
            click.style(
                f"  • pid {p.pid}{host_tag} · up {up} · {scope_label} · "
                f"{policy_label} · {n_dev} paired device{'s' if n_dev != 1 else ''}",
                fg="yellow",
            ),
            err=True,
        )
    click.echo(
        click.style(f"  Stop all with: {prefix} stop --all", fg="yellow"),
        err=True,
    )
    return running


def _resolve_network_scope(
    *,
    host: Optional[str],
    local_only: bool,
    lan: bool,
    remote: bool,
    iroh: Optional[bool],
) -> Tuple[str, str]:
    """Validate and resolve `(bind_host, network_scope)` enforcing loopback WS."""
    chosen_flags = sum(1 for flag in (local_only, lan, remote) if flag)
    if chosen_flags > 1:
        raise click.UsageError(
            "Choose at most one of --local-only, --lan, or --remote."
        )

    if local_only and iroh is True:
        raise click.UsageError(
            "--local-only turns iroh off. Drop --iroh or use --lan / --remote."
        )
    if (lan or remote) and iroh is False:
        raise click.UsageError(
            "--lan and --remote use iroh QUIC E2EE and cannot be combined with --no-iroh."
        )

    effective_host = host or DEFAULT_HOST
    try:
        validate_loopback_host(effective_host)
    except ValueError as e:
        raise click.UsageError(str(e)) from None

    if remote:
        scope = "remote"
    elif lan:
        scope = "lan"
    elif local_only:
        scope = "local"
    elif iroh is True:
        scope = "remote"
    else:
        # Default: local-only (127.0.0.1, iroh OFF).
        scope = "local"

    if scope == "remote":
        policy = load_policy()
        if policy.disable_relay:
            raise click.ClickException(
                "Relay connections are disabled by host policy "
                "(SLEAP_CONNECT_DISABLE_RELAY or /etc/sleap-connect/policy.toml). "
                "Use --lan (iroh direct-only) or --local-only instead."
            )

    return effective_host, scope


def _resolve_shutdown_policy(
    *,
    is_background: bool,
    until_jobs_done: bool,
    idle_timeout: Optional[str],
    max_lifetime: Optional[str],
    persistent: bool,
) -> Tuple[str, Optional[float], Optional[float]]:
    """Resolve `(shutdown_policy, idle_timeout_secs, max_lifetime_secs)`."""
    if persistent and until_jobs_done:
        raise click.UsageError("Cannot combine --persistent with --until-jobs-done.")

    idle_secs: Optional[float] = None
    if idle_timeout is not None:
        idle_secs = parse_duration(idle_timeout)
        if persistent and idle_secs > 0:
            raise click.UsageError("Cannot combine --persistent with --idle-timeout.")
        if until_jobs_done and idle_secs > 0:
            raise click.UsageError(
                "Cannot combine --until-jobs-done with --idle-timeout."
            )

    max_life_secs: Optional[float] = None
    if max_lifetime is not None:
        max_life_secs = parse_duration(max_lifetime)
        if max_life_secs <= 0:
            raise click.UsageError("--max-lifetime must be > 0.")

    if persistent or (idle_secs is not None and idle_secs == 0.0):
        policy_name = "persistent"
        idle_secs = None
    elif idle_secs is not None:
        policy_name = "idle_timeout"
    elif until_jobs_done or is_background:
        policy_name = "until_jobs_done"
    else:
        policy_name = "manual"

    # Enforce host IT policy max_idle_timeout_secs if configured.
    it_policy = load_policy()
    if it_policy.max_idle_timeout_secs is not None:
        cap = it_policy.max_idle_timeout_secs
        if policy_name == "idle_timeout" and idle_secs is not None:
            idle_secs = min(idle_secs, cap)
        elif policy_name == "persistent" and is_background:
            policy_name = "idle_timeout"
            idle_secs = cap

    return policy_name, idle_secs, max_life_secs


def _active_running_jobs_sync(data_dir: Path) -> List[str]:
    """Return job IDs currently alive on GPU/CPU in `data_dir/jobs.sqlite`."""
    store_path = job_store_path(data_dir)
    if not store_path.exists():
        return []
    from sleap_connect.jobs.store import JobStore

    async def _query():
        async with JobStore(store_path, read_only=True) as store:
            records = await store.list_jobs()
        live = []
        for r in records:
            if (
                r.state == "running"
                and r.pid is not None
                and r.process_started_at is not None
                and is_alive(r.pid, r.process_started_at)
            ):
                live.append(r.job_id)
        return live

    try:
        return asyncio.run(_query())
    except Exception:
        return []


def _cancel_running_jobs_sync(data_dir: Path, job_ids: Sequence[str]) -> int:
    """Send cancel signals directly to detached running job PIDs."""
    store_path = job_store_path(data_dir)
    if not store_path.exists() or not job_ids:
        return 0
    from sleap_connect.jobs.store import JobStore

    async def _cancel():
        canceled = 0
        async with JobStore(store_path) as store:
            for jid in job_ids:
                r = await store.get_job(jid)
                if (
                    r is not None
                    and r.pid is not None
                    and r.process_started_at is not None
                    and is_alive(r.pid, r.process_started_at)
                ):
                    send_cancel_signal(r.pid, started_at=r.process_started_at)
                    await store.update_state(
                        jid, "canceled", error="canceled on worker Ctrl-C"
                    )
                    canceled += 1
        return canceled

    try:
        return asyncio.run(_cancel())
    except Exception:
        return 0


def _reject_flags_managed_ignores(**given) -> None:
    """`--managed` has its own lifecycle, sharing and pairing: refuse flags it
    would otherwise silently ignore.
    """
    names = {
        "folders": "FOLDERS (use --share)",
        "mounts": "--mount (use --share)",
        "serve_folder": "--serve-folder",
        "ephemeral": "--ephemeral",
        "stop": "--stop",
        "pair_invite": "--pair",
        "pair_stdin": "--pair-stdin",
        "idle_timeout": "--idle-timeout",
        "until_jobs_done": "--until-jobs-done",
        "max_lifetime": "--max-lifetime",
        "persistent": "--persistent",
        "allow_remote_stop": "--allow-remote-stop/--no-allow-remote-stop",
        "reuse": "--reuse",
        "save_folders": "--save-folders",
    }
    bad = [names[k] for k, v in given.items() if v is not None and v is not False]
    if bad:
        raise click.UsageError(f"Cannot combine --managed with {', '.join(bad)}.")


def _check_parent_pid(pid: int) -> Optional[float]:
    """Refuse a `--parent-pid` that can't be the app, before binding anything.

    Returns the parent's create time, so a later reuse of its pid by another
    process counts as the parent being gone.
    """
    if pid in (0, 1) or pid == os.getpid():
        raise click.UsageError(f"--parent-pid {pid} can't be the app's process.")
    if not managed_mod.pid_alive(pid):
        raise click.UsageError(f"--parent-pid {pid} is not a running process.")
    return managed_mod.process_create_time(pid)


def _check_managed_shares(
    folders: Sequence[Path], data_dir: Path, trust_store_dir: Path
) -> None:
    """Refuse a `--managed --share` inside a folder that's never shared (the
    worker's own data, ~/.ssh, ...) instead of listing it and denying later.
    """
    never = [data_dir, trust_store_dir, *sensitive_excluded_paths()]
    for folder in folders:
        if excluded_by_any(folder, never):
            raise click.UsageError(
                f"--share {folder} is inside a folder that is never shared "
                "(the worker's own data, or credentials such as ~/.ssh)."
            )


class _NoSavedFolders(SharedFolders):
    """`--managed` shares only its `--share` folders, never `shared_folders.json`."""

    def __init__(self):
        super().__init__(os.devnull)

    def list(self) -> list:
        return []


# `serve` exit status when a worker already holds --data-dir and nothing was done.
EXIT_ALREADY_RUNNING = 3


def _ask_about_running_worker(
    data_dir: Path,
    running: daemon.ServeProcess,
    is_background: bool,
    force_stale: bool,
) -> str:
    """Show the worker running on `data_dir`, then ask what to do about it.

    Returns "reuse" or "replace". For [s] it stops the worker and exits 0.
    Without a TTY, or when the user backs out (Enter, EOF, Ctrl-C), it changes
    nothing and exits `EXIT_ALREADY_RUNNING`.
    """
    _print_worker_status(data_dir, running, show_footer=False)
    click.echo("")
    if not _can_ask():
        click.echo(
            f"A worker is already running on this data dir (pid {running.pid}). "
            "Pass --reuse to use it or --replace to restart it.",
            err=True,
        )
        raise SystemExit(EXIT_ALREADY_RUNNING)

    click.echo("A worker is already running on this data dir.")
    live = _active_running_jobs_sync(data_dir)
    if live:
        n = len(live)
        click.echo(
            click.style(
                f"It has {n} running job{'s' if n != 1 else ''} ({', '.join(live)}). "
                "[f] and [s] stop the worker, not the jobs: they keep running "
                "detached, and the next worker on this data dir picks them up.",
                fg="yellow",
            )
        )
    mode = "background" if is_background else "foreground"
    choices = {"r": "reuse", "f": "replace"}
    while True:
        try:
            answer = click.prompt(
                f"[r] Reuse / [f] Stop & run {mode} / [s] Stop & exit",
                default="",
                show_default=False,
            )
        except click.Abort:
            click.echo("", err=True)
            answer = ""
        answer = answer.strip().lower()
        if answer == "s":
            _stop_one(data_dir, cancel_jobs=False, force_stale=force_stale)
            raise SystemExit(0)
        if answer in choices:
            return choices[answer]
        if not answer:
            click.echo("Nothing changed.", err=True)
            raise SystemExit(EXIT_ALREADY_RUNNING)
        click.echo("Type r, f or s (or press Enter to leave it running).", err=True)


def _print_unshared_folders(data_dir: Path, folders: Sequence[Path]) -> None:
    """On reuse, name the folders asked for here that the running worker doesn't share."""
    details = daemon.read_details(data_dir)
    session_roots = [Path(p) for p in details.get("session_folders") or []]
    saved = open_shared_folders(data_dir)
    prefix = _cli_prefix()
    for raw in _dedupe_paths([str(f.resolve()) for f in folders]):
        folder = Path(raw)
        if saved.find(folder) is not None or within_any(folder, session_roots):
            continue
        click.echo(
            click.style(
                f"{_glyph('⚠', '!')} {folder} is NOT shared with this worker. "
                f"Share it: {prefix} add-folder {_quote_arg(str(folder))}"
                f"{_data_dir_arg(data_dir)}",
                fg="yellow",
            )
        )


@click.command(name="serve", cls=_MachineReadableCommand)
@click.argument("folders", nargs=-1)
@click.option(
    "--host",
    default=None,
    help=f"Loopback bind address (127.0.0.1 or ::1). [default: {DEFAULT_HOST}]",
)
@click.option("--port", default=DEFAULT_PORT, show_default=True, help="Bind port.")
@click.option(
    "--local-only",
    is_flag=True,
    help="Only accept loopback connections (127.0.0.1, iroh off). [default]",
)
@click.option(
    "--lan",
    is_flag=True,
    help="Accept direct LAN/VPN connections over iroh QUIC E2EE (relay off).",
)
@click.option(
    "--remote",
    is_flag=True,
    help="Accept connections from anywhere over iroh QUIC E2EE + relay.sleap.ai.",
)
@click.option(
    "--relay-url",
    "relay_urls",
    multiple=True,
    help="Custom https:// iroh relay URL (repeatable or comma-separated; overrides defaults).",
)
@click.option(
    "--relay-token",
    default=None,
    help="Relay bearer access token (or set $SLEAP_CONNECT_RELAY_TOKEN).",
)
@click.option(
    "--allow-labels-domain",
    "allow_labels_domains",
    multiple=True,
    help="Allow an extra hostname/pattern for `labels_url` downloads (repeatable).",
)
@click.option(
    "--allow-dev-origin",
    is_flag=True,
    help="Allow http://localhost:* and http://127.0.0.1:* browser Origins (for local dev).",
)
@click.option(
    "--blob-port",
    default=None,
    type=int,
    help="Loopback bind port for the authenticated blob HTTP endpoint. [default: --port + 1]",
)
@click.option(
    "--data-dir",
    default=lambda: str(default_data_dir()),
    show_default=DEFAULT_DATA_DIR_DISPLAY,
    help="Where to persist identity, trust store, pairing tickets, and jobs.",
)
@click.option(
    "--share",
    "shares",
    multiple=True,
    help="Share an extra folder for this session (PATH or PATH:LABEL; with --managed the value is always a path). Repeatable.",
)
@click.option(
    "--mount",
    "mounts",
    multiple=True,
    help="Alias for --share (PATH or PATH:LABEL). Repeatable.",
)
@click.option(
    "--save-folders",
    is_flag=True,
    help="Persist this session's shared folders into shared_folders.json.",
)
@click.option(
    "--no-auto-share-cwd",
    is_flag=True,
    help="Do not automatically share the current working directory.",
)
@click.option("--yes", "-y", is_flag=True, hidden=True)
@click.option("--serve-folder", default=None, hidden=True)
@click.option("--trust-store-dir", default=None, hidden=True)
@click.option("--iroh/--no-iroh", default=None, hidden=True)
@click.option(
    "--metrics/--no-metrics",
    default=True,
    show_default=True,
    help="Forward each training job's ZMQ progress stream as job.metric/job.curve events.",
)
@click.option(
    "--foreground",
    is_flag=True,
    help="Run attached to this terminal (default). Press Ctrl-C to stop.",
)
@click.option(
    "--managed",
    is_flag=True,
    help="Run supervised by SLEAP Desktop (foreground, manual lifecycle, remote stop disabled).",
)
@click.option(
    "--parent-pid",
    type=int,
    default=None,
    help="With --managed: stop within ~5s once this process (the app) is gone.",
)
@click.option(
    "-d",
    "--background",
    is_flag=True,
    help="Detach into the background (defaults to --until-jobs-done auto-stop).",
)
@click.option("--daemonize", is_flag=True, hidden=True)
@click.option(
    "--until-jobs-done",
    is_flag=True,
    help="Auto-exit after initial grace (30m) or after all queued/chained jobs finish (+15m fetch grace).",
)
@click.option(
    "--idle-timeout",
    default=None,
    help="Auto-exit after being idle with no jobs/clients for this duration (e.g. 4h, 30m).",
)
@click.option(
    "--max-lifetime",
    default=None,
    help="Hard maximum worker lifetime before auto-exit (e.g. 12h, 24h).",
)
@click.option(
    "--persistent",
    is_flag=True,
    help="Run indefinitely without idle auto-exit (disables remote Stop button by default).",
)
@click.option(
    "--allow-remote-stop/--no-allow-remote-stop",
    default=None,
    help="Explicitly allow or forbid paired clients from stopping this worker via `worker.shutdown`.",
)
@click.option(
    "--ephemeral",
    is_flag=True,
    help="Isolated per-job runtime directory (for SLURM/cluster jobs), inheriting paired devices.",
)
@click.option(
    "--worker-name",
    default=None,
    help="Display name shown for this worker in SLEAP.",
)
@click.option(
    "--pair",
    "pair_invite",
    default=None,
    envvar="SLEAP_CONNECT_PAIR",
    help="One-time pairing code from SLEAP, sleap-... (also read from $SLEAP_CONNECT_PAIR).",
)
@click.option(
    "--pair-stdin",
    is_flag=True,
    help="Read SLEAP's pairing code from stdin (keeps it out of ps and shell history).",
)
@click.option(
    "--reuse",
    is_flag=True,
    help="If a worker is already running on --data-dir, reuse it without asking.",
)
@click.option(
    "--replace",
    is_flag=True,
    help="If a worker is already running on --data-dir, stop it and start a new one without asking.",
)
@click.option(
    "--force-stale",
    is_flag=True,
    help="Clear a stale remote-host NFS pidfile on --data-dir.",
)
@click.option(
    "--stop",
    is_flag=True,
    help="Alias for 'sleap-connect stop --data-dir ...'.",
)
@click.option("--ready-file", default=None, hidden=True)
@click.pass_context
def serve(
    ctx: click.Context,
    folders: tuple,
    host: Optional[str],
    port: int,
    local_only: bool,
    lan: bool,
    remote: bool,
    relay_urls: tuple,
    relay_token: Optional[str],
    allow_labels_domains: tuple,
    allow_dev_origin: bool,
    blob_port: Optional[int],
    data_dir: str,
    shares: tuple,
    mounts: tuple,
    save_folders: bool,
    no_auto_share_cwd: bool,
    yes: bool,
    serve_folder: Optional[str],
    trust_store_dir: Optional[str],
    iroh: Optional[bool],
    metrics: bool,
    foreground: bool,
    managed: bool,
    parent_pid: Optional[int],
    background: bool,
    daemonize: bool,
    until_jobs_done: bool,
    idle_timeout: Optional[str],
    max_lifetime: Optional[str],
    persistent: bool,
    allow_remote_stop: Optional[bool],
    ephemeral: bool,
    worker_name: Optional[str],
    pair_invite: Optional[str],
    pair_stdin: bool,
    reuse: bool,
    replace: bool,
    force_stale: bool,
    stop: bool,
    ready_file: Optional[str],
):
    """Start the sleap-connect worker (foreground + local-only by default).

    Runs attached to your terminal on loopback (`127.0.0.1`, iroh off) by
    default. Pass `--lan` for direct iroh QUIC E2EE on your campus/VPN network,
    or `--remote` for iroh direct + `relay.sleap.ai`. Pass `--background` (`-d`)
    to detach (defaults to `--until-jobs-done` auto-stop).

    If a worker is already running on `--data-dir`, `serve` shows it and asks:
    [r] reuse it, [f] stop it and start this one, or [s] stop it and exit.
    Without a terminal to ask in, pass `--reuse` or `--replace`; otherwise
    `serve` changes nothing and exits with status 3 (as it does if you back
    out of the question). `--pair` always reuses a running worker.

    Pairing: without `--pair`, `serve` prints a code to paste into SLEAP
    (Connect, Add Worker) and, in a terminal, also asks for a code from
    SLEAP; whichever pairs first wins. The code works once, and a fresh one
    replaces it every 5 minutes until a device pairs. `--pair CODE` takes
    SLEAP's code directly.

    `--managed` is how SLEAP Desktop runs a worker: foreground, stopped by the
    app (or within ~5s of `--parent-pid` exiting), sharing only its `--share`
    folders (each value taken as a literal path; never the current folder),
    never asking anything, and reporting errors, including bad arguments, as
    one plain line on stderr. It refuses `FOLDERS`, `--mount`,
    `--serve-folder`, `--ephemeral`, `--stop`, `--pair`, `--reuse`,
    `--save-folders`, the lifecycle flags, a `--share` inside a folder that's
    never shared, and a `--parent-pid` that isn't another running process.
    Exit status: 0 when stopped (including because the parent exited), 1 on
    an error such as an occupied data dir or a port in use, 2 on a usage
    error.

    Examples:
        cd /data/project && sleap-connect serve
        sleap-connect serve --remote /data/project --pair sleap-...
        sleap-connect serve --lan --background --until-jobs-done
        sleap-connect serve --remote --background --persistent
        sleap-connect stop
    """
    # Strip SLEAP_CONNECT_PAIR immediately so child daemons/jobs never inherit it (H3).
    os.environ.pop("SLEAP_CONNECT_PAIR", None)

    base_data_dir = Path(data_dir).expanduser()

    parent_create_time: Optional[float] = None
    if parent_pid is not None and not managed:
        raise click.UsageError("--parent-pid needs --managed.")
    if managed:
        from click.core import ParameterSource

        if ctx.get_parameter_source("pair_invite") is not ParameterSource.COMMANDLINE:
            pair_invite = None  # A stray $SLEAP_CONNECT_PAIR doesn't apply.
        _reject_flags_managed_ignores(
            folders=bool(folders),
            mounts=bool(mounts),
            serve_folder=serve_folder,
            ephemeral=ephemeral,
            stop=stop,
            pair_invite=pair_invite,
            pair_stdin=pair_stdin,
            idle_timeout=idle_timeout,
            until_jobs_done=until_jobs_done,
            max_lifetime=max_lifetime,
            persistent=persistent,
            allow_remote_stop=allow_remote_stop is not None,
            reuse=reuse,
            save_folders=save_folders,
        )
        # Only `--share` folders, whether or not the app also passes the flag.
        no_auto_share_cwd = True
        if parent_pid is not None:
            parent_create_time = _check_parent_pid(parent_pid)

    if stop:
        if not _stop_one(base_data_dir, cancel_jobs=False, force_stale=force_stale):
            raise SystemExit(1)
        return

    if reuse and replace:
        raise click.UsageError("Cannot combine --reuse and --replace.")

    is_background = bool(background or daemonize)
    if managed and is_background:
        raise click.UsageError(
            "Cannot combine --managed with --background/--daemonize."
        )
    if foreground and is_background:
        raise click.UsageError(
            "Cannot combine --foreground with --background/--daemonize."
        )

    is_daemon_child = (ready_file is not None) and (not managed)

    if pair_stdin and pair_invite:
        raise click.UsageError("Cannot combine --pair and --pair-stdin.")
    if pair_stdin and not is_daemon_child:
        raw_stdin = sys.stdin.read().strip()
        if not raw_stdin:
            raise click.UsageError("--pair-stdin was set, but stdin was empty.")
        pair_invite = raw_stdin

    effective_host, network_scope = _resolve_network_scope(
        host=host, local_only=local_only, lan=lan, remote=remote, iroh=iroh
    )
    use_iroh = network_scope in ("lan", "remote")
    effective_local_only = network_scope == "local"

    # Resolve session folders (CWD by default unless --no-auto-share-cwd).
    session_specs: List[Tuple[Path, Optional[str]]] = []
    serve_folder_path: Optional[Path] = None
    if folders:
        for raw_f in folders:
            p = resolve_folder(raw_f)
            if not p.is_dir():
                raise click.BadParameter(f"not a folder: {p}", param_hint="FOLDERS")
            session_specs.append((p, None))
        serve_folder_path = session_specs[0][0]
    elif serve_folder:
        serve_folder_path = Path(serve_folder).resolve()
        if not serve_folder_path.is_dir():
            raise click.BadParameter(
                f"not a folder: {serve_folder_path}", param_hint="--serve-folder"
            )
        session_specs.append((serve_folder_path, None))
    elif not no_auto_share_cwd:
        serve_folder_path = Path.cwd().resolve()
        session_specs.append((serve_folder_path, None))

    for raw_m in (*shares, *mounts):
        # The app passes folder paths verbatim: "/x/proj:v2" is a folder.
        m_path, m_label = (raw_m, None) if managed else parse_mount(raw_m)
        resolved = resolve_folder(m_path)
        if not resolved.is_dir():
            raise click.BadParameter(f"not a folder: {resolved}", param_hint="--share")
        session_specs.append((resolved, m_label))

    invite_obj = None
    # A short code works once, so it is only redeemed once this worker can
    # start (its ports are free) or once it hands the code to a running one.
    short_pair: Optional[str] = None
    if pair_invite and not is_daemon_child:
        short_pair = _check_short_pair_option(pair_invite)
        if short_pair is None:
            invite_obj = _parse_pair_invite(pair_invite)
    has_invite = invite_obj is not None or short_pair is not None

    effective_worker_name = _default_worker_name(worker_name, ephemeral)

    # Scheduler environments stay foreground unless --background explicitly passed.
    if not is_background and not foreground and not managed and not is_daemon_child:
        scheduler = _detect_scheduler()
        if scheduler is not None:
            sched_name, _job_id = scheduler
            click.echo(
                f"Detected {sched_name} environment {_glyph('—', '-')} running in "
                "the foreground."
            )

    # Only refresh shell-hook notice scripts if the user has installed them (M1).
    if not is_daemon_child and not managed:
        try:
            shell_hook.refresh_notice_scripts_if_installed()
        except OSError:
            pass

    # Scan global registry and print banner of any other running background workers.
    if not is_daemon_child and not managed:
        _print_running_banner(
            exclude_data_dir=None if ephemeral else base_data_dir,
            force_stale=force_stale,
        )

    cleanup_runtime_dir = False
    if ephemeral and not is_daemon_child:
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

    if managed:
        _check_managed_shares(
            [spath for spath, _ in session_specs], data_dir_path, trust_store_dir_path
        )

    # Already-running worker on the same `--data-dir`: `--pair` / `--reuse` reuse
    # it, `--replace` restarts it, otherwise ask (exit 3 without a TTY).
    # `--managed` never asks.
    if not ephemeral and not is_daemon_child:
        if managed:
            if replace and daemon.read_running(data_dir_path, force_stale=force_stale):
                _stop_one(
                    data_dir_path,
                    cancel_jobs=False,
                    force_stale=force_stale,
                    quiet=True,
                )
        else:
            running = daemon.read_running(data_dir_path, force_stale=force_stale)
            if running is not None:
                if daemon.is_different_host(running):
                    raise click.ClickException(
                        _already_running_message(
                            daemon.DifferentHostRunningError(running), data_dir_path
                        )
                    )

                asked = not (replace or reuse or has_invite)
                if asked:  # Prompts; exits after [s], or with 3 if it can't ask.
                    choice = _ask_about_running_worker(
                        data_dir_path, running, is_background, force_stale
                    )
                    replace, reuse = choice == "replace", choice == "reuse"

                if replace:
                    _stop_one(data_dir_path, cancel_jobs=False, force_stale=force_stale)
                elif has_invite or reuse:
                    if not asked:
                        _print_worker_status(data_dir_path, running, show_footer=False)
                    # Never silently append CWD to shared_folders.json on daemon reuse!
                    if save_folders:
                        shared = open_shared_folders(data_dir_path)
                        for spath, slabel in session_specs:
                            shared.add(spath, slabel)
                    else:
                        _print_unshared_folders(
                            data_dir_path, [spath for spath, _ in session_specs]
                        )
                    if short_pair is not None:
                        invite_obj = _parse_pair_invite(_redeem_pair_option(short_pair))
                    if invite_obj is not None:
                        if invite_obj.has_local_ws:
                            from sleap_connect.protocol_v1.pairing import (
                                PendingPairings,
                            )

                            PendingPairings(path=pairing_path(data_dir_path)).register(
                                invite_obj.secret, invite_obj.expires_at
                            )
                        running_details = daemon.read_details(data_dir_path)
                        _complete_pair_invite_sync(
                            invite_obj,
                            data_dir_path,
                            trust_store_dir=trust_store_dir_path,
                            worker_name=effective_worker_name,
                            ephemeral=False,
                            local_only=bool(
                                running_details.get("network_scope") == "local"
                                or running_details.get("local_only", False)
                            ),
                            relay_token=relay_token,
                        )
                    else:
                        click.echo("")
                        _print_startup_pair_code(data_dir_path)
                    return

    if managed:
        shutdown_policy, idle_timeout_secs, max_lifetime_secs = "manual", None, None
    else:
        shutdown_policy, idle_timeout_secs, max_lifetime_secs = (
            _resolve_shutdown_policy(
                is_background=is_background or is_daemon_child,
                until_jobs_done=until_jobs_done,
                idle_timeout=idle_timeout,
                max_lifetime=max_lifetime,
                persistent=persistent,
            )
        )

    # Build session-only SharedFolder objects (only persist if `--save-folders`).
    shared_store = _NoSavedFolders() if managed else open_shared_folders(data_dir_path)
    persisted_paths = [Path(f.path) for f in shared_store.list()]
    taken_labels = [f.label for f in shared_store.list()]
    session_folder_objs: List[SharedFolder] = []
    seen_session_paths: List[Path] = []
    for spath, slabel in session_specs:
        if any(same_path(spath, seen) for seen in seen_session_paths):
            continue
        seen_session_paths.append(spath)
        if not is_daemon_child:
            _warn_broad_folder(spath)
        if save_folders:
            added = shared_store.add(spath, slabel)
            persisted_paths.append(spath)
            taken_labels.append(added.label)
        elif not any(same_path(spath, p) for p in persisted_paths):
            sf = make_session_folder(spath, slabel, taken_labels)
            taken_labels.append(sf.label)
            session_folder_objs.append(sf)

    if short_pair is not None:
        busy = _ports_in_use(effective_host, port, blob_port)
        if busy:
            raise click.ClickException(_ports_in_use_message(busy))
        invite_obj = _parse_pair_invite(_redeem_pair_option(short_pair))

    # Register invite secret only when needed for local WS polling (capped TTL).
    if invite_obj is not None and invite_obj.has_local_ws:
        from sleap_connect.protocol_v1.pairing import PendingPairings

        PendingPairings(path=pairing_path(data_dir_path)).register(
            invite_obj.secret, invite_obj.expires_at
        )

    if is_background and not is_daemon_child:
        sleap_nn_result = _start_sleap_nn_check()
        share_args = [f"{p}:{lbl}" if lbl else str(p) for p, lbl in session_specs]
        child_argv = daemon.serve_argv(
            host=effective_host,
            port=port,
            blob_port=blob_port,
            data_dir=data_dir_path,
            iroh=use_iroh,
            metrics=metrics,
            serve_folder=serve_folder_path,
            local_only=effective_local_only,
            network_scope=network_scope,
            worker_name=(effective_worker_name if (worker_name or ephemeral) else None),
            ephemeral=ephemeral,
            base_data_dir=trust_store_dir_path if ephemeral else None,
            session_folders=share_args,
            save_folders=save_folders,
            no_auto_share_cwd=no_auto_share_cwd,
            relay_urls=relay_urls,
            relay_token=relay_token,
            allow_labels_domains=allow_labels_domains,
            allow_dev_origin=allow_dev_origin,
            until_jobs_done=(shutdown_policy == "until_jobs_done"),
            idle_timeout=idle_timeout if shutdown_policy == "idle_timeout" else None,
            max_lifetime=max_lifetime,
            persistent=(shutdown_policy == "persistent"),
            allow_remote_stop=allow_remote_stop,
        )
        _daemonize(
            child_argv,
            data_dir_path,
            invite=invite_obj,
            trust_store_dir=trust_store_dir_path,
            worker_name=effective_worker_name,
            ephemeral=ephemeral,
            local_only=effective_local_only,
            network_scope=network_scope,
            shutdown_policy=shutdown_policy,
            idle_timeout_secs=idle_timeout_secs,
            max_lifetime_secs=max_lifetime_secs,
            relay_token=relay_token,
        )
        _print_sleap_nn_check(sleap_nn_result())
        return

    lifecycle_mode = (
        "managed"
        if managed
        else (
            "ephemeral"
            if ephemeral
            else ("background" if is_daemon_child else "foreground")
        )
    )
    effective_allow_remote_stop = False if managed else allow_remote_stop
    now = time.time()
    lifecycle = WorkerLifecycle(
        mode=lifecycle_mode,
        started_at=now,
        shutdown_policy=shutdown_policy,
        idle_timeout_secs=idle_timeout_secs,
        idle_shutdown_at=(
            now + idle_timeout_secs if idle_timeout_secs is not None else None
        ),
        max_lifetime_at=(
            now + max_lifetime_secs if max_lifetime_secs is not None else None
        ),
        network_scope=network_scope,
        allow_remote_stop=effective_allow_remote_stop,
    )

    pid_details = {
        "host": effective_host,
        "port": port,
        "blob_port": blob_port,
        "iroh": use_iroh,
        "local_only": effective_local_only,
        "network_scope": network_scope,
        "mode": lifecycle_mode,
        "background": is_daemon_child,
        "shutdown_policy": shutdown_policy,
        "idle_timeout_secs": idle_timeout_secs,
        "max_lifetime_secs": max_lifetime_secs,
        "worker_name": effective_worker_name,
        "ephemeral": ephemeral,
        "session_folders": [f.path for f in session_folder_objs],
    }
    if not same_path(trust_store_dir_path, data_dir_path):
        pid_details["trust_store_dir"] = str(trust_store_dir_path.resolve())
    if managed:
        pid_details["gpu_lock_path"] = str(managed_mod.gpu_lock_path(data_dir_path))
        pid_details["parent_pid"] = parent_pid

    try:
        daemon.acquire_pidfile(
            data_dir_path,
            pid_details,
            force_stale=force_stale,
        )
    except daemon.AlreadyRunningError as e:
        if managed:
            raise click.ClickException(
                f"A worker is already running on {data_dir_path} (pid "
                f"{e.running.pid}). Stop it, or start with --replace."
            ) from None
        raise click.ClickException(_already_running_message(e, data_dir_path))

    interrupted = False
    try:
        interrupted = asyncio.run(
            _serve_async(
                effective_host,
                port,
                blob_port,
                data_dir_path,
                serve_folder_path,
                network_scope=network_scope,
                enable_metrics=metrics,
                ready_file=Path(ready_file) if ready_file else None,
                managed=managed,
                worker_name=effective_worker_name,
                ephemeral=ephemeral,
                trust_store_dir=trust_store_dir_path,
                invite=invite_obj,
                session_folders=session_folder_objs,
                relay_urls=relay_urls,
                relay_token=relay_token,
                allow_labels_domains=allow_labels_domains,
                allow_dev_origin=allow_dev_origin,
                lifecycle=lifecycle,
                parent_pid=parent_pid,
                parent_create_time=parent_create_time,
            )
        )
    finally:
        daemon.release_pidfile(data_dir_path)
        if cleanup_runtime_dir or (ephemeral and is_daemon_child):
            shutil.rmtree(data_dir_path, ignore_errors=True)

    # Immediate, clean Ctrl-C exit (no blocking sleep, always emits trailing newline).
    if interrupted and not is_daemon_child and not managed:
        live_jobs = (
            _active_running_jobs_sync(data_dir_path) if not cleanup_runtime_dir else []
        )
        if live_jobs:
            prefix = _cli_prefix()
            arg = _data_dir_arg(data_dir_path)
            ids = ", ".join(live_jobs)
            plural = "s" if len(live_jobs) != 1 else ""
            click.echo("")
            click.echo(
                click.style(
                    f"Stopped worker (no remote access). {len(live_jobs)} job{plural} "
                    f"still running on GPU: {ids}. Cancel with "
                    f"'{prefix} jobs cancel {live_jobs[0]}{arg}' or reattach with "
                    f"'{prefix} serve{arg}'.",
                    fg="yellow",
                    bold=True,
                )
            )
        else:
            click.echo("\nStopped worker.")


def _is_loopback(host: str) -> bool:
    return is_loopback_host(host)


def _start_sleap_nn_check():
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


def _sleap_nn_device(check: SleapNNCheck) -> Optional[str]:
    if check.torch is None:
        return None
    if check.cuda:
        return f"GPU: {check.gpu}"
    if check.mps:
        return "Apple GPU"
    return "no GPU found, jobs run on the CPU"


def _print_sleap_nn_check(check: Optional[SleapNNCheck]) -> None:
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
                    " bbox_detr, pretrained backbones, and SLP 3.0 won't run here.",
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
            f"older than {MIN_SLEAP_NN_VERSION}: "
            "bbox_detr, pretrained backbones, and SLP 3.0 won't run",
            fg="yellow",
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


def _read_sleap_code(raw: str):
    """Decode, check and TTL-cap a SLEAP-made code (from `--pair` or the prompt).

    Raises:
        PairCodeError: Not a code, incomplete, a worker's code, or expired.
    """
    from dataclasses import replace as dc_replace

    from sleap_connect.protocol_v1.pair_code import check_not_expired, decode_any_code

    code = decode_any_code(raw)
    invite = code.to_invite()  # A worker's code: "paste it into SLEAP instead".
    check_not_expired(code)
    capped = min(invite.expires_at, time.time() + MAX_TICKET_TTL_SECS)
    return dc_replace(invite, expires_at=capped)


def _parse_pair_invite(raw: str):
    """`_read_sleap_code` for `--pair`, as a usage error."""
    from sleap_connect.protocol_v1.pair_code import PairCodeError

    try:
        return _read_sleap_code(raw)
    except PairCodeError as e:
        raise click.BadParameter(str(e), param_hint="--pair") from e


def _short_codes_client():
    """A client for the short-code service, or `None` when short codes are off."""
    from sleap_connect.protocol_v1.short_code import (
        CodesClient,
        codes_url,
        codes_url_is_default,
    )

    url = codes_url()
    if not url:
        return None
    return CodesClient(url, default_service=codes_url_is_default())


def _check_short_pair_option(raw: str) -> Optional[str]:
    """The short code a `--pair` value is, checked locally, or `None`.

    Spelling and whether short codes are on are checked here, before
    anything is sent, so a typo never uses the code up.
    """
    from sleap_connect.protocol_v1.short_code import (
        MSG_OFF,
        ShortCodeError,
        is_short_code,
        normalize_code,
        parse_code,
    )

    if not is_short_code(raw):
        return None
    if _short_codes_client() is None:
        raise click.BadParameter(MSG_OFF, param_hint="--pair")
    try:
        parse_code(raw)
    except ShortCodeError as e:
        raise click.BadParameter(str(e), param_hint="--pair") from e
    return normalize_code(raw)


def _ports_in_use(host: str, port: int, blob_port: Optional[int]) -> List[int]:
    """The worker's ports (WebSocket, blob) something already listens on."""
    import socket

    blob = blob_port if blob_port is not None else port + DEFAULT_BLOB_PORT_OFFSET
    busy = []
    for bind_host, p in ((host, port), (DEFAULT_HOST, blob)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if sys.platform != "win32":
                # Like the servers: a port left in TIME_WAIT is free to use.
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((bind_host, p))
            except OSError:
                busy.append(p)
    return busy


def _ports_in_use_message(busy: List[int]) -> str:
    ports = " and ".join(str(p) for p in busy)
    noun = "Port" if len(busy) == 1 else "Ports"
    verb = "is" if len(busy) == 1 else "are"
    return (
        f"{noun} {ports} {verb} already in use, probably by another worker. "
        "The short code is still unused: stop the other worker, or pick free "
        "ports with --port and --blob-port, then run this again."
    )


def _redeem_pair_option(raw: str) -> str:
    """The long code a short `--pair` code stands for (other codes unchanged)."""
    from sleap_connect.protocol_v1.short_code import (
        MSG_OFF,
        ShortCodeError,
        is_short_code,
    )

    if not is_short_code(raw):
        return raw
    client = _short_codes_client()
    if client is None:
        raise click.BadParameter(MSG_OFF, param_hint="--pair")
    try:
        return asyncio.run(client.redeem(raw))
    except ShortCodeError as e:
        raise click.BadParameter(str(e), param_hint="--pair") from e


async def _redeem_at_prompt(line: str) -> str:
    """The long code for a short code typed at the prompt (others unchanged).

    Raises:
        ShortCodeError: Short codes off, wrong words (the code is burnt), …
    """
    from sleap_connect.protocol_v1.short_code import (
        MSG_OFF,
        ShortCodeError,
        is_short_code,
    )

    if not is_short_code(line):
        return line
    client = _short_codes_client()
    if client is None:
        raise ShortCodeError(MSG_OFF, "off")
    click.echo("Checking the short code...")
    return await client.redeem(line)


_SHORT_CODE_ALLOCATE_SECS = 3.0


async def _offer_short_code(client, long_code: str, ttl: float):
    """Put `long_code` on offer under a short code; `None` (with a note) if not."""
    from sleap_connect.protocol_v1.short_code import MSG_UNAVAILABLE, ShortCodeError

    if client is None or ttl < 1:
        return None
    try:
        # Never hold up the long code for long: it's printed after this.
        return await asyncio.wait_for(
            client.offer(long_code, ttl=ttl), _SHORT_CODE_ALLOCATE_SECS
        )
    except (asyncio.TimeoutError, ShortCodeError) as e:
        unreachable = not isinstance(e, ShortCodeError) or e.kind == "unreachable"
        if unreachable and getattr(client, "default_service", False):
            # The built-in service is down (or not deployed yet): one quiet
            # line the first time, then just the long code.
            if not getattr(client, "said_unavailable", False):
                client.said_unavailable = True
                click.echo(click.style(MSG_UNAVAILABLE, dim=True))
            return None
        if isinstance(e, ShortCodeError):
            click.echo(click.style(f"(No short code: {e})", fg="yellow"))
        else:
            msg = "the pairing service didn't answer in time"
            click.echo(click.style(f"(No short code: {msg}.)", fg="yellow"))
        return None


_SHORT_CODE_RETRIES = 3


async def _keep_short_code(client, offer, long_code: str, expires_at: float, again):
    """Wait on a short-code offer; after a wrong guess, offer a fresh one.

    `again()` reprints the prompt after a message. Returns `True` once a short
    code was used, else `None`. Never raises (but can be cancelled, which
    withdraws the code).
    """
    from sleap_connect.protocol_v1.short_code import ShortCodeError

    for attempt in range(_SHORT_CODE_RETRIES):
        try:
            await offer.wait()
            return True
        except ShortCodeError as e:
            if e.kind != "bad_code":
                if e.kind not in ("expired", "cancelled"):
                    click.echo("")
                    click.echo(click.style(f"(Short code stopped: {e})", fg="yellow"))
                    again()
                return
            click.echo("")
            click.echo(click.style(str(e), fg="yellow"))
            if attempt + 1 >= _SHORT_CODE_RETRIES:
                again()
                return
            offer = await _offer_short_code(client, long_code, expires_at - time.time())
            if offer is None:
                again()
                return
            _print_short_code(offer.code, fresh=True)
            again()


def _print_short_code(code: str, *, fresh: bool = False, indent: str = "") -> None:
    head = "New short code" if fresh else "Short code"
    click.echo(
        f"{indent}{head}: "
        + click.style(code, bold=True, fg="bright_cyan")
        + " (type it instead of the long one; works once)"
    )


# Slack on top of the running worker's own invite budget (network + approval) for
# the loopback round trip, so the CLI never gives up while the worker still waits.
_CLAIM_INVITE_RPC_MARGIN_SECS = 15.0


def _claim_invite_rpc_timeout() -> float:
    """How long to wait for a running worker's `admin.claim_invite` to answer."""
    from sleap_connect.protocol_v1 import pair_invite

    return (
        pair_invite.DEFAULT_INVITE_TIMEOUT_SECS
        + pair_invite.DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS
        + _CLAIM_INVITE_RPC_MARGIN_SECS
    )


def _echo_waiting_for_approval(invite) -> None:
    """Tell the user (on stderr) to approve in SLEAP.

    The running worker reports its own progress to its log, not this terminal.
    """
    from sleap_connect.protocol_v1 import pair_invite

    budget = min(
        pair_invite.DEFAULT_INVITE_APPROVAL_TIMEOUT_SECS,
        max(0.0, invite.expires_at - time.time()),
    )
    click.echo(
        "Waiting for you to approve this worker in SLEAP (click Approve on the "
        f"pairing card; up to {pair_invite._format_secs(budget)})...",
        err=True,
    )


def _claim_invite_rpc_timeout_message(rpc_timeout: float) -> str:
    from sleap_connect.protocol_v1.pair_invite import _format_secs

    return (
        "The running worker didn't report back within "
        f"{_format_secs(rpc_timeout)}. If SLEAP now lists this worker, pairing "
        "worked; otherwise run the command again and click Approve on the "
        "pairing card in SLEAP."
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
    relay_token: Optional[str] = None,
    fallback: bool = True,
) -> bool:
    """Complete pairing with a SLEAP-made code over loopback WS or iroh.

    With `fallback`, a failure also prints a worker code to paste into SLEAP
    instead (plain `serve` has its own, so it passes `False`).
    """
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
    if local_only and not invite.has_local_ws:
        click.echo(
            click.style(
                f"{_glyph('⚠', '!')} This worker is local-only, so it can't reach "
                "SLEAP with that code. Restart it with --remote, or paste this "
                "worker's code into SLEAP instead.",
                fg="yellow",
            )
        )
        if fallback:
            click.echo("")
            _print_startup_pair_code(data_dir)
        return False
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
        addrs = list(_local_only_addrs(data_dir))
        click.echo("Connecting to SLEAP to complete pairing...")
        try:
            if iroh_endpoint is None and daemon.read_running(data_dir) is not None:
                # Route through the running daemon's live iroh endpoint over
                # loopback `auth.local` so we never open a duplicate EndpointId
                # on the relay and `conn.remote_id() == worker_node_id` holds.
                from sleap_connect.protocol_v1.jobs_cli import _call_worker
                from sleap_connect.protocol_v1.pair_code import encode_pair_invite
                from sleap_connect.protocol_v1.pair_invite import PairedClientInfo

                rpc_timeout = _claim_invite_rpc_timeout()
                _echo_waiting_for_approval(invite)
                try:
                    replies = await asyncio.wait_for(
                        _call_worker(
                            data_dir,
                            [
                                (
                                    "admin.claim_invite",
                                    {
                                        "code": encode_pair_invite(invite),
                                        "addrs": addrs,
                                        "worker_name": worker_name,
                                    },
                                )
                            ],
                            # The outer wait_for owns the deadline and its message.
                            timeout=rpc_timeout + 5.0,
                        ),
                        rpc_timeout,
                    )
                except asyncio.TimeoutError:
                    raise PairInviteError(
                        _claim_invite_rpc_timeout_message(rpc_timeout)
                    ) from None
                reply = replies[0]
                if reply.error:
                    raise PairInviteError(
                        reply.error.get("msg") or "Daemon failed to claim invite"
                    )
                res = reply.result or {}
                client = PairedClientInfo(
                    node_id=str(res.get("node_id") or ""),
                    device_name=res.get("device_name"),
                    platform=res.get("platform"),
                )
            else:
                iroh_section = (
                    snapshot_iroh_section(iroh_endpoint, identity.node_id)
                    if iroh_endpoint is not None
                    else read_iroh_live(iroh_live_path(data_dir), identity.node_id)
                )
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
                    relay_token=relay_token,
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
        except (PairInviteError, click.ClickException) as e:
            # Clean up pending secret on iroh failure if not waiting on local WS (H3).
            if not invite.has_local_ws:
                pending.remove(invite.secret)
            click.echo("")
            click.echo(
                click.style(
                    f"{_glyph('⚠', '!')} Automatic pairing did not complete: {e}",
                    fg="yellow",
                )
            )
            if fallback:
                click.echo("  You can still pair with this worker's code instead:")
                click.echo("")
                _print_startup_pair_code(data_dir)
            return False

    if invite.has_local_ws:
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
        f"Ready for SLEAP on ws://127.0.0.1:{port}: click Approve in SLEAP when "
        f"it asks (within {mins} min)."
    )
    if fallback:
        click.echo("  Or paste this worker's code into SLEAP:")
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
    relay_token: Optional[str] = None,
) -> bool:
    return asyncio.run(
        _complete_pair_invite_async(
            invite,
            data_dir,
            trust_store_dir=trust_store_dir,
            worker_name=worker_name,
            ephemeral=ephemeral,
            local_only=local_only,
            relay_token=relay_token,
        )
    )


def _already_running_message(e: daemon.AlreadyRunningError, data_dir: Path) -> str:
    prefix = _cli_prefix()
    if isinstance(e, daemon.DifferentHostRunningError):
        return (
            f"A worker is already running against {data_dir} on host "
            f"{e.running.hostname!r} (pid {e.running.pid}). On shared storage "
            f"(e.g. NFS across SLURM nodes), pass --ephemeral, a separate --data-dir, "
            f"or --force-stale if that host crashed."
        )
    return (
        f"A worker is already running against {data_dir} (pid "
        f"{e.running.pid}). Stop it first with '{prefix} stop', pass --reuse / --replace, "
        f"or use a different --data-dir."
    )


def _format_policy_line(
    shutdown_policy: str,
    idle_timeout_secs: Optional[float],
    max_lifetime_secs: Optional[float],
    *,
    mode: Optional[str] = None,
) -> str:
    if mode == "managed" and shutdown_policy == "manual":
        base = "Managed by SLEAP (stops when sharing is turned off or app quits)"
    elif shutdown_policy == "until_jobs_done":
        base = "Auto-stops after jobs finish (30m before first job, 15m after last)"
    elif shutdown_policy == "idle_timeout" and idle_timeout_secs is not None:
        base = f"Auto-stops after {_duration(idle_timeout_secs)} idle"
    elif shutdown_policy == "persistent":
        base = "Persistent (runs until stopped)"
    else:
        base = "Foreground (stops on Ctrl-C or terminal close)"
    if max_lifetime_secs is not None:
        base += f" · max lifetime {_duration(max_lifetime_secs)}"
    return base


def _print_sharing_rows(
    saved_paths: Sequence[str],
    session_paths: Sequence[str],
    *,
    label_width: int = 12,
) -> None:
    """Print the unified `Sharing:` block aligned to `label_width`."""
    entries: List[str] = []
    seen: List[str] = []
    for p in _dedupe_paths([str(p) for p in session_paths]):
        seen.append(p)
        saved = any(same_path(p, q) for q in saved_paths)
        entries.append(f"{p}{'' if saved else ' (this session only)'}")
    for p in saved_paths:
        if any(same_path(p, q) for q in seen):
            continue
        seen.append(str(p))
        entries.append(str(p))

    indent = "  " + " " * (label_width + 1)
    if not entries:
        click.echo(
            f"  {'Sharing:':<{label_width}} "
            + click.style("None (paired devices cannot browse files)", fg="yellow")
        )
        return
    click.echo(f"  {'Sharing:':<{label_width}} {entries[0]}")
    for extra in entries[1:]:
        click.echo(f"{indent}{extra}")
    click.echo(
        click.style(
            f"{indent}Sensitive dotfiles (~/.ssh, ~/.aws, ~/.sleap/connect) are always excluded.",
            dim=True,
        )
    )


def _daemonize(
    argv: list,
    data_dir: Path,
    *,
    invite=None,
    trust_store_dir: Optional[Path] = None,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    local_only: bool = True,
    network_scope: str = "local",
    shutdown_policy: str = "until_jobs_done",
    idle_timeout_secs: Optional[float] = None,
    max_lifetime_secs: Optional[float] = None,
    relay_token: Optional[str] = None,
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
    details = daemon.read_details(data_dir)
    fp = _short_fingerprint(info.get("node_id") or details.get("node_id"))
    display_name = worker_name or details.get("worker_name") or socket.gethostname()
    name_val = f"{display_name} ({fp})" if fp else display_name
    if ephemeral:
        name_val += " (ephemeral)"
    effective_scope = (
        info.get("network_scope") or details.get("network_scope") or network_scope
    )
    effective_port = details.get("port")
    effective_host = details.get("host") or DEFAULT_HOST
    rhost = details.get("relay_host")

    click.echo("")
    click.echo(
        click.style(_glyph("✓", "*"), fg="green")
        + click.style(
            f" sleap-connect worker running in the background (pid {info['pid']}).",
            bold=True,
        )
    )
    lw = 14
    click.echo(f"  {'Name:':<{lw}} {name_val}")
    click.echo(
        f"  {'Access:':<{lw}} "
        f"{_format_access_line(effective_scope, effective_port, rhost, effective_host)}"
    )
    click.echo(
        f"  {'Policy:':<{lw}} "
        f"{_format_policy_line(shutdown_policy, idle_timeout_secs, max_lifetime_secs)}"
    )
    if not _is_default_data_dir(data_dir):
        click.echo(f"  {'Data dir:':<{lw}} {shell_hook.display(data_dir)}")
    saved_folders = [f.path for f in open_shared_folders(data_dir).list()]
    session_list = list(details.get("session_folders") or [])
    _print_sharing_rows(saved_folders, session_list, label_width=lw)
    tdir = trust_store_dir or data_dir
    devices = (
        open_trust_store(tdir).list_devices()
        if (devices_path(tdir).exists() or trust_store_path(tdir).exists())
        else []
    )
    if devices:
        dnames = ", ".join(d.name or d.node_id[:12] for d in devices)
        paired_val = f"{len(devices)} ({dnames})"
    else:
        paired_val = "0 devices"
    click.echo(f"  {'Paired:':<{lw}} {paired_val}")
    click.echo("")
    click.echo(f"  {'Check status:':<{lw}} {prefix} status{_data_dir_arg(data_dir)}")
    click.echo(f"  {'Stop it:':<{lw}} {prefix} stop{_data_dir_arg(data_dir)}")
    click.echo(f"  {'Logs:':<{lw}} {shell_hook.display(daemon.log_path(data_dir))}")
    if shutdown_policy == "persistent" and not shell_hook.installed_files():
        click.echo(
            f"  {'Tip:':<{lw}} Add a new-terminal reminder with '{prefix} shell-hook install'"
        )
    if invite is not None:
        click.echo("")
        _complete_pair_invite_sync(
            invite,
            data_dir,
            trust_store_dir=trust_store_dir or data_dir,
            worker_name=worker_name or socket.gethostname(),
            ephemeral=ephemeral,
            local_only=local_only,
            relay_token=relay_token,
        )
    else:
        click.echo("")
        _print_startup_pair_code(data_dir)


def _data_dir_arg(data_dir: Path) -> str:
    if _is_default_data_dir(data_dir):
        return ""
    return f" --data-dir {_quote_arg(str(data_dir))}"


def _quote_arg(arg: str) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline([arg])
    return shlex.quote(arg)


def _stop_one(
    data_dir: Path,
    *,
    cancel_jobs: bool = False,
    force_stale: bool = False,
    quiet: bool = False,
) -> Optional[dict]:
    """Stop one worker against `data_dir`. Returns result dict if stopped, else None."""
    live_before = _active_running_jobs_sync(data_dir)
    try:
        stopped = daemon.stop_running(
            data_dir, cancel_jobs=cancel_jobs, force_stale=force_stale
        )
    except daemon.DifferentHostRunningError as e:
        raise click.ClickException(
            f"The worker for {data_dir} is running on another host "
            f"{e.running.hostname!r} (pid {e.running.pid}). Run "
            f"'{_cli_prefix()} stop' on {e.running.hostname} (or pass --force-stale if it crashed)."
        )
    except TimeoutError as e:
        raise click.ClickException(str(e))

    if stopped is None:
        if not quiet:
            click.echo(f"No worker is running against {data_dir}.")
        return None

    surviving_jobs: List[str] = []
    if live_before:
        surviving_jobs = _active_running_jobs_sync(data_dir)

    if not quiet:
        click.echo(f"Stopped worker (pid {stopped.pid}).")
        if surviving_jobs and not cancel_jobs:
            click.echo(
                click.style(
                    f"  {_glyph('⚠', '!')} {len(surviving_jobs)} detached job(s) still running on GPU: "
                    f"{', '.join(surviving_jobs)}. Reattach with '{_cli_prefix()} serve' or "
                    "stop with --cancel-jobs next time.",
                    fg="yellow",
                )
            )
    return {
        "data_dir": str(data_dir.expanduser().resolve()),
        "pid": stopped.pid,
        "surviving_jobs": surviving_jobs,
    }


@click.command(name="stop", cls=_MachineReadableCommand)
@click.option(
    "--all",
    "stop_all",
    is_flag=True,
    help="Stop every running worker registered on this machine.",
)
@click.option(
    "--cancel-jobs",
    is_flag=True,
    help="Cancel running/queued GPU jobs before stopping the worker.",
)
@click.option(
    "--force-stale",
    is_flag=True,
    help="Clear stale remote-host NFS pidfiles.",
)
@click.option(
    "--data-dir",
    default=None,
    help=f"Worker data directory. [default: {DEFAULT_DATA_DIR_DISPLAY}]",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print stopped worker info as JSON.",
)
def stop_cmd(
    stop_all: bool,
    cancel_jobs: bool,
    force_stale: bool,
    data_dir: Optional[str],
    as_json: bool,
):
    """Stop a running sleap-connect worker.

    By default running GPU jobs stay detached and finish writing checkpoints;
    pass `--cancel-jobs` to terminate them too. Pass `--all` to stop every
    worker running on this machine (workers another host registered on a
    shared home are skipped).

    Exits 1 if no worker was running, or if `--all` couldn't stop one.

    With `--json`, prints `{"stopped": [...]}` (plus `"skipped"` for `--all`
    workers registered by another host and `"failed"` for workers that
    wouldn't stop) and exits 0, including when nothing was running; it exits
    1 only if a worker failed to stop.
    """
    if stop_all:
        found = daemon.list_running(force_stale=force_stale)
        default = default_data_dir()
        if not any(same_path(d.expanduser(), default) for d, _ in found):
            if (r := daemon.read_running(default, force_stale=force_stale)) is not None:
                found.append((default, r))
        if as_json:
            _stop_json(
                found,
                cancel_jobs=cancel_jobs,
                force_stale=force_stale,
                skip_other_hosts=True,
            )
            return
        if not found:
            click.echo("No running workers found.")
            return
        failed = 0
        for path, proc in found:
            if daemon.is_different_host(proc):
                click.echo(
                    f"Skipped the worker for {path}: it runs on host "
                    f"{proc.hostname!r} (pid {proc.pid}). Stop it there."
                )
                continue
            try:
                _stop_one(path, cancel_jobs=cancel_jobs, force_stale=force_stale)
            except click.ClickException as e:
                click.echo(
                    f"Couldn't stop the worker for {path}: {e.message}", err=True
                )
                failed += 1
        if failed:
            raise SystemExit(1)
        return

    target = _data_dir(data_dir)
    if as_json:
        _stop_json(
            [(target, None)],
            cancel_jobs=cancel_jobs,
            force_stale=force_stale,
            skip_other_hosts=False,
        )
        return
    _print_running_banner(exclude_data_dir=target, force_stale=force_stale)
    if not _stop_one(target, cancel_jobs=cancel_jobs, force_stale=force_stale):
        raise SystemExit(1)


def _stop_json(
    targets: Sequence[Tuple[Path, Optional[daemon.ServeProcess]]],
    *,
    cancel_jobs: bool,
    force_stale: bool,
    skip_other_hosts: bool,
) -> None:
    """`stop --json`: try every target, print one JSON object, exit 1 only if
    a worker that should have stopped didn't.
    """
    stopped: List[dict] = []
    skipped: List[dict] = []
    failed: List[dict] = []
    for path, proc in targets:
        resolved = str(path.expanduser().resolve())
        if skip_other_hosts and proc is not None and daemon.is_different_host(proc):
            skipped.append(
                {"data_dir": resolved, "pid": proc.pid, "hostname": proc.hostname}
            )
            continue
        try:
            res = _stop_one(
                path, cancel_jobs=cancel_jobs, force_stale=force_stale, quiet=True
            )
        except click.ClickException as e:
            item = {"data_dir": resolved, "error": e.format_message()}
            if proc is not None:
                item["pid"] = proc.pid
            failed.append(item)
            continue
        if res is not None:
            stopped.append(res)
    payload: dict = {"stopped": stopped}
    if skipped:
        payload["skipped"] = skipped
    if failed:
        payload["failed"] = failed
    click.echo(json.dumps(payload, indent=2))
    if failed:
        raise SystemExit(1)


async def _lifecycle_watchdog(
    worker,
    data_dir: Path,
    lifecycle: WorkerLifecycle,
    *,
    is_foreground: bool,
    parent_pid: Optional[int] = None,
    parent_create_time: Optional[float] = None,
    on_parent_gone: Optional[Callable[[], None]] = None,
) -> None:
    """Periodic heartbeat + auto-shutdown watchdog (`--until-jobs-done`, `--idle-timeout`, `--max-lifetime`, `--parent-pid`)."""
    submit_grace = float(
        os.environ.get("SLEAP_CONNECT_SUBMIT_GRACE_SECS", DEFAULT_SUBMIT_GRACE_SECS)
    )
    fetch_grace = float(
        os.environ.get("SLEAP_CONNECT_FETCH_GRACE_SECS", DEFAULT_FETCH_GRACE_SECS)
    )
    last_heartbeat = time.monotonic()
    idle_since: Optional[float] = None
    saw_job = False
    jobs_drained_at: Optional[float] = None

    def _on_activity() -> None:
        nonlocal idle_since
        idle_since = None

    worker.server.on_activity(_on_activity)

    while not worker.shutdown_event.is_set():
        await asyncio.sleep(1.0)
        now_mono = time.monotonic()
        now_wall = time.time()

        if now_mono - last_heartbeat >= daemon.HEARTBEAT_INTERVAL_SECS:
            last_heartbeat = now_mono
            await asyncio.to_thread(daemon.touch_heartbeat, data_dir)

        # `--parent-pid`: the app that runs this managed worker is gone. Stop
        # the same way SIGTERM does (jobs stay detached).
        if parent_pid is not None and not await asyncio.to_thread(
            managed_mod.same_process_alive, parent_pid, parent_create_time
        ):
            if on_parent_gone is not None:
                on_parent_gone()
            worker.shutdown_event.set()
            return

        # Hard max lifetime ceiling.
        if (
            lifecycle.max_lifetime_at is not None
            and now_wall >= lifecycle.max_lifetime_at
        ):
            if is_foreground:
                click.echo(
                    f"[{time.strftime('%H:%M')}] Max lifetime reached; shutting down."
                )
            worker.shutdown_event.set()
            return

        active_jobs = (
            worker.job_methods.queue.running + worker.job_methods.queue.waiting
        )
        active_clients = worker.server.active_clients_count
        if active_jobs > 0:
            saw_job = True
            jobs_drained_at = None
            idle_since = None
            lifecycle.idle_shutdown_at = None
            continue

        if lifecycle.shutdown_policy == "idle_timeout" and lifecycle.idle_timeout_secs:
            if active_clients == 0:
                if idle_since is None:
                    idle_since = now_wall
                lifecycle.idle_shutdown_at = idle_since + lifecycle.idle_timeout_secs
                if now_wall >= lifecycle.idle_shutdown_at:
                    if is_foreground:
                        click.echo(
                            f"[{time.strftime('%H:%M')}] Idle timeout reached; shutting down."
                        )
                    worker.shutdown_event.set()
                    return
            else:
                idle_since = None
                lifecycle.idle_shutdown_at = None

        elif lifecycle.shutdown_policy == "until_jobs_done":
            # Also check if any job exists in store since startup.
            if not saw_job:
                try:
                    all_jobs = await worker.store.list_jobs()
                    if any(r.created_at >= lifecycle.started_at for r in all_jobs):
                        saw_job = True
                except Exception:
                    pass

            if not saw_job:
                # Waiting for initial job submission within submit_grace.
                deadline = lifecycle.started_at + submit_grace
                lifecycle.idle_shutdown_at = deadline
                if now_wall >= deadline and active_clients == 0:
                    if is_foreground:
                        click.echo(
                            f"[{time.strftime('%H:%M')}] No jobs submitted within grace window; shutting down."
                        )
                    worker.shutdown_event.set()
                    return
            else:
                # All submitted/chained jobs drained -> start fetch grace window.
                if jobs_drained_at is None:
                    jobs_drained_at = now_wall
                deadline = jobs_drained_at + fetch_grace
                lifecycle.idle_shutdown_at = deadline
                if now_wall >= deadline:
                    if is_foreground:
                        click.echo(
                            f"[{time.strftime('%H:%M')}] All jobs finished and fetch grace elapsed; shutting down."
                        )
                    worker.shutdown_event.set()
                    return


async def _serve_async(
    host: str,
    port: int,
    blob_port: Optional[int],
    data_dir: Path,
    serve_folder: Optional[Path] = None,
    *,
    network_scope: str = "local",
    enable_metrics: bool = True,
    ready_file: Optional[Path] = None,
    managed: bool = False,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    trust_store_dir: Optional[Path] = None,
    invite=None,
    session_folders: Sequence[SharedFolder] = (),
    relay_urls: Sequence[str] = (),
    relay_token: Optional[str] = None,
    allow_labels_domains: Sequence[str] = (),
    allow_dev_origin: bool = False,
    lifecycle: Optional[WorkerLifecycle] = None,
    parent_pid: Optional[int] = None,
    parent_create_time: Optional[float] = None,
) -> bool:
    """Run the worker server loop. Returns True if stopped via KeyboardInterrupt/SIGINT."""
    interrupted = False
    is_foreground = managed or (ready_file is None)
    gpu_lock = managed_mod.gpu_lock_path(data_dir) if managed else None

    def _emit_log(msg: str) -> None:
        if managed:
            _managed_echo(msg)
        else:
            click.echo(msg)

    def _on_parent_gone() -> None:
        _emit_log(
            f"[{time.strftime('%H:%M')}] Parent process {parent_pid} is gone; "
            "stopping."
        )
        # Nobody is reading our output any more.
        _silence_std_streams()

    # Start sleap-nn check in parallel with server/iroh startup so its status or
    # warning prints BEFORE `Listening. Press Ctrl-C to stop.` (skipped before
    # ready-file in `--managed` mode so Desktop startup is never blocked on torch).
    sleap_nn_wait = (
        _start_sleap_nn_check() if (is_foreground and not managed) else (lambda: None)
    )

    def _on_sigterm() -> None:
        if worker_ref:
            worker_ref[0].shutdown_event.set()
        else:
            task = asyncio.current_task()
            if task:
                task.cancel()

    def _on_sigint() -> None:
        nonlocal interrupted
        interrupted = True
        _on_sigterm()

    worker_ref: list = []
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
        if is_foreground:
            loop.add_signal_handler(signal.SIGINT, _on_sigint)
            loop.add_signal_handler(signal.SIGHUP, _on_sigterm)

    extra_excluded = (
        (trust_store_dir,)
        if trust_store_dir is not None and not same_path(trust_store_dir, data_dir)
        else ()
    )
    shared_store = _NoSavedFolders() if managed else open_shared_folders(data_dir)
    file_manager = SharedFolderFileManager(
        shared_store,
        data_dir,
        serve_folder,
        extra_excluded_dirs=extra_excluded,
        session_folders=session_folders,
    )

    def _log_job_event(job_id: str, msg: str) -> None:
        if is_foreground:
            _emit_log(f"[{time.strftime('%H:%M')}] Job {job_id} {msg}")

    worker = await start_worker_server(
        host=host,
        port=port,
        data_dir=data_dir,
        blob_port=blob_port,
        file_manager=file_manager,
        network_scope=network_scope,
        relay_urls=relay_urls or None,
        relay_token=relay_token,
        enable_metrics=enable_metrics,
        iroh_online_timeout=(
            IROH_ONLINE_TIMEOUT_SECS if network_scope == "remote" else None
        ),
        worker_name=worker_name,
        ephemeral=ephemeral,
        trust_store_dir=trust_store_dir,
        allow_dev_origin=allow_dev_origin or None,
        allowed_labels_domains=allow_labels_domains or None,
        lifecycle=lifecycle,
        on_job_event=_log_job_event,
        gpu_hold=((lambda: managed_mod.gpu_hold_active(gpu_lock)) if managed else None),
    )
    worker_ref.append(worker)

    # Live foreground connection activity stream.
    if is_foreground:

        def _on_auth(conn) -> None:
            agent = conn.peer_agent or {}
            name = agent.get("device_name") or (conn.peer_node_id or "")[:12]
            _emit_log(
                f'[{time.strftime("%H:%M")}] Connected: "{name}" via {conn.transport_kind}'
            )

        def _on_disc(conn) -> None:
            if conn.authenticated and not conn.is_local_admin:
                _emit_log(
                    f"[{time.strftime('%H:%M')}] Disconnected "
                    f"({worker.server.active_clients_count} active client"
                    f"{'s' if worker.server.active_clients_count != 1 else ''})"
                )

        worker.server.on_authenticated(_on_auth)
        worker.server.on_disconnect(_on_disc)

    watchdog_task = None
    pairing_task = None
    run_pairing_session = False
    session_watch: List[Tuple[str, float]] = []
    try:
        port = worker.ws_server.sockets[0].getsockname()[1]
        live_relay_host = worker.lifecycle.relay_host
        if worker.iroh_endpoint is not None:
            try:
                live_url = worker.iroh_endpoint.addr().relay_url()
                if live_url:
                    live_relay_host = relay_host_from_url(live_url) or live_relay_host
            except Exception:
                pass
        daemon.update_details(
            data_dir,
            {
                "port": port,
                "blob_port": worker.blob_port,
                "network_scope": worker.network_scope,
                "relay_host": live_relay_host,
                "node_id": worker.identity.node_id,
            },
        )
        address = f"ws://{_url_host({'host': host})}:{port}"
        prefix = _cli_prefix()

        fp = _short_fingerprint(worker.identity.node_id)
        display_name = worker_name or socket.gethostname()

        async def _complete_invite(code) -> bool:
            return await _complete_pair_invite_async(
                code,
                data_dir,
                trust_store_dir=trust_store_dir or data_dir,
                worker_name=display_name,
                ephemeral=ephemeral,
                local_only=(worker.network_scope == "local"),
                iroh_endpoint=worker.iroh_endpoint,
                relay_token=relay_token,
                fallback=False,
            )

        name_val = f"{display_name} ({fp})" if fp else display_name
        if ephemeral:
            name_val += " (ephemeral)"
        active_shared = [f.path for f in file_manager.all_shared_folders()]

        if managed:
            access_summary = _format_access_line(
                worker.network_scope, port, live_relay_host, host
            )
            _emit_log(
                f"[{time.strftime('%H:%M')}] Managed worker ready: {name_val} · {access_summary}"
            )
            if active_shared:
                _emit_log(
                    f"[{time.strftime('%H:%M')}] Sharing {len(active_shared)} folder"
                    f"{'s' if len(active_shared) != 1 else ''}: {', '.join(active_shared)}"
                )
            else:
                _emit_log(f"[{time.strftime('%H:%M')}] Sharing: none")
            if worker.reattach_outcomes:
                items = ", ".join(
                    f"{jid}={outcome}"
                    for jid, outcome in worker.reattach_outcomes.items()
                )
                _emit_log(f"[{time.strftime('%H:%M')}] Reattached jobs: {items}")
            if worker.requeued_job_ids:
                n = len(worker.requeued_job_ids)
                _emit_log(
                    f"[{time.strftime('%H:%M')}] Re-queued {n} waiting job"
                    f"{'s' if n != 1 else ''}"
                )
        else:
            # Startup Exposure & Trust Banner.
            lw = 11
            max_life_secs = (
                worker.lifecycle.max_lifetime_at - worker.lifecycle.started_at
                if worker.lifecycle.max_lifetime_at
                else None
            )
            click.echo(click.style("sleap-connect worker", bold=True))
            click.echo(f"  {'Name:':<{lw}} {name_val}")
            click.echo(
                f"  {'Access:':<{lw}} "
                f"{_format_access_line(worker.network_scope, port, live_relay_host, host)}"
            )
            click.echo(
                f"  {'Policy:':<{lw}} "
                f"{_format_policy_line(worker.lifecycle.shutdown_policy, worker.lifecycle.idle_timeout_secs, max_life_secs)}"
            )
            if not _is_default_data_dir(data_dir):
                click.echo(
                    f"  {'Data dir:':<{lw}} {shell_hook.display(worker.data_dir)}"
                )

            saved_paths = [f.path for f in shared_store.list()]
            session_paths = [f.path for f in session_folders]
            _print_sharing_rows(saved_paths, session_paths, label_width=lw)

            devices = worker.trust_store.list_devices()
            if devices:
                names = ", ".join(d.name or d.node_id[:12] for d in devices)
                click.echo(
                    f"  {'Paired:':<{lw}} {len(devices)} ({names}) · manage: '{prefix} clients'"
                )
            else:
                click.echo(
                    f"  {'Paired:':<{lw}} "
                    + click.style("0 devices (none yet)", fg="yellow")
                )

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

            if is_foreground:
                run_pairing_session = True
                if invite is not None:
                    click.echo("")
                    run_pairing_session = not await _complete_invite(invite)
                    if run_pairing_session and invite.has_local_ws:
                        session_watch.append((invite.secret, invite.expires_at))

                click.echo("")
                if _is_ssh_session():
                    click.echo(
                        click.style(
                            "Tip: To keep running if SSH disconnects, use tmux or add "
                            "--background (auto-stops after jobs finish, or add --idle-timeout 4h).",
                            dim=True,
                        )
                    )
                else:
                    click.echo(
                        click.style(
                            "Tip: To keep running after closing this terminal, add "
                            "--background (auto-stops after jobs finish, or add --idle-timeout 4h).",
                            dim=True,
                        )
                    )

                # Wait for the parallel sleap-nn check and print BEFORE Listening.
                _print_sleap_nn_check(await asyncio.to_thread(sleap_nn_wait))

            click.echo("")
            click.echo("Listening. Press Ctrl-C to stop.")

        if ready_file is not None:
            ready_info = {
                "pid": os.getpid(),
                "node_id": worker.identity.node_id,
                "worker_name": display_name,
                "address": address,
                "port": port,
                "blob_port": worker.blob_port,
                "network_scope": worker.network_scope,
                "relay_host": live_relay_host,
                "mode": worker.lifecycle.mode,
                "shared_folders": active_shared,
            }
            if gpu_lock is not None:
                ready_info["gpu_lock_path"] = str(gpu_lock)
            if (notice := linked_folder_note()) is not None:
                ready_info["notice"] = notice
            daemon.write_ready(ready_file, ready_info)

        if managed and not os.environ.get("SLEAP_CONNECT_SKIP_SLEAP_NN_CHECK"):

            def _bg_sleap_nn_log() -> None:
                try:
                    check = check_sleap_nn()
                    if worker.shutdown_event.is_set():
                        return
                    if check.ok:
                        parts = [f"sleap-nn {check.version or 'unknown'}"]
                        device = _sleap_nn_device(check)
                        if device:
                            parts.append(device)
                        _emit_log(f"[{time.strftime('%H:%M')}] " + " · ".join(parts))
                    else:
                        problem = (
                            "isn't installed"
                            if check.path is None
                            else f"can't start: {check.error}"
                        )
                        _emit_log(
                            f"[{time.strftime('%H:%M')}] Warning: sleap-nn {problem}"
                        )
                except Exception:
                    pass

            threading.Thread(target=_bg_sleap_nn_log, daemon=True).start()

        if run_pairing_session:
            lines = _stdin_lines() if _stdin_is_terminal() else None
            pairing_task = asyncio.create_task(
                _pairing_session_logged(
                    data_dir,
                    complete_invite=_complete_invite,
                    lines=lines,
                    watch=session_watch,
                )
            )

        watchdog_task = asyncio.create_task(
            _lifecycle_watchdog(
                worker,
                data_dir,
                worker.lifecycle,
                is_foreground=is_foreground,
                parent_pid=parent_pid,
                parent_create_time=parent_create_time,
                on_parent_gone=_on_parent_gone,
            )
        )
        wait_closed = asyncio.create_task(worker.ws_server.wait_closed())
        wait_shutdown = asyncio.create_task(worker.shutdown_event.wait())
        done, pending = await asyncio.wait(
            {wait_closed, wait_shutdown}, return_when=asyncio.FIRST_COMPLETED
        )
        for t in pending:
            t.cancel()
    except KeyboardInterrupt:
        interrupted = True
    except asyncio.CancelledError:
        pass
    finally:
        if pairing_task is not None:
            pairing_task.cancel()
            try:
                await pairing_task
            except (asyncio.CancelledError, Exception):
                pass
        if watchdog_task is not None:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except (asyncio.CancelledError, Exception):
                pass
        await worker.close()
        if managed:
            _emit_log(f"[{time.strftime('%H:%M')}] Managed worker stopped.")
    return interrupted


@click.command(name="pair", cls=_MachineReadableCommand)
@click.option(
    "--addr",
    "addrs",
    multiple=True,
    help="Direct WS address hint (e.g. ws://127.0.0.1:9631). Repeatable.",
)
@click.option(
    "--ttl",
    default=PAIR_CODE_TTL_SECS,
    show_default=True,
    help="How many seconds the pairing secret stays valid.",
)
@click.option(
    "--data-dir",
    default=lambda: str(default_data_dir()),
    show_default=DEFAULT_DATA_DIR_DISPLAY,
    help="Must match the --data-dir a running 'sleap-connect serve' is using.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the full ticket as JSON; its `code` is the one-line sleap- code.",
)
def pair(addrs: tuple, ttl: int, data_dir: str, as_json: bool):
    """Print a one-time code to pair a device (sleap-app) with this worker.

    With `--json`: prints the ticket (including `code` and `expires_at`) and
    exits 0; on an error, prints `{"error": "..."}` and exits 1.
    """
    from sleap_connect.protocol_v1.pair_code import encode_pair_code

    data_dir_path = Path(data_dir).expanduser()
    if not as_json:
        _print_running_banner(exclude_data_dir=data_dir_path)

    if not addrs:
        addrs = _local_only_addrs(data_dir_path)
    ticket, iroh_section = _mint_ticket(data_dir_path, addrs, ttl)

    if as_json:
        payload = {
            **ticket.to_dict(),
            "code": encode_pair_code(ticket),
            "expires_at": ticket.expires_at,
        }
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(click.style(f"Pairing code (valid {_format_ttl(ttl)}):", bold=True))
    _print_pair_code_box(encode_pair_code(ticket))
    click.echo(f"Paste it into {_paste_target()}. It works once.")
    _warn_if_unreachable(data_dir_path, iroh_section, addrs)
    codes = _short_codes_client()
    if codes is not None:
        asyncio.run(_pair_short_code(codes, encode_pair_code(ticket), ticket))


async def _pair_short_code(client, long_code: str, ticket) -> None:
    """`pair` with short codes on: also offer a short code, and wait for it."""
    offer = await _offer_short_code(client, long_code, ticket.expires_at - time.time())
    if offer is None:
        return
    _print_short_code(offer.code)
    click.echo(
        "Waiting for SLEAP to use it (Ctrl+C stops the short code; the long "
        "code keeps working)..."
    )
    if await _keep_short_code(
        client, offer, long_code, ticket.expires_at, lambda: None
    ):
        click.echo(
            click.style(_glyph("✓", "*"), fg="green")
            + " SLEAP has the code; it finishes pairing from there."
        )


def _mint_ticket(data_dir: Path, addrs: tuple = (), ttl: int = PAIR_CODE_TTL_SECS):
    from sleap_connect.protocol_v1.identity import WorkerIdentity
    from sleap_connect.protocol_v1.iroh_live import iroh_live_path, read_iroh_live
    from sleap_connect.protocol_v1.pairing import PendingPairings

    identity = WorkerIdentity(identity_path(data_dir))
    pending_pairings = PendingPairings(ttl_secs=ttl, path=pairing_path(data_dir))
    iroh_section = read_iroh_live(iroh_live_path(data_dir), identity.node_id)
    ticket = pending_pairings.create(identity.node_id, list(addrs), iroh=iroh_section)
    return ticket, iroh_section


def _print_startup_pair_code(data_dir: Path) -> None:
    from sleap_connect.protocol_v1.pair_code import encode_pair_code

    prefix = _cli_prefix()
    addrs = _local_only_addrs(data_dir)
    try:
        ticket, iroh_section = _mint_ticket(data_dir, addrs)
    except Exception as e:
        click.echo(f"  (Couldn't make a pairing code: {e}. Run '{prefix} pair'.)")
        return
    click.echo(
        click.style(
            f"  Pairing code (valid {_format_ttl(PAIR_CODE_TTL_SECS)}):", bold=True
        )
    )
    _print_pair_code_box(encode_pair_code(ticket), indent="  ")
    click.echo(f"  Paste it into {_paste_target()}. It works once.")
    click.echo(f"  New code: {prefix} pair{_data_dir_arg(data_dir)}")
    _warn_if_unreachable(data_dir, iroh_section, addrs)


def _paste_target() -> str:
    arrow = _glyph("▸", ">")
    return f"SLEAP {arrow} Connect {arrow} Add Worker"


def _format_ttl(secs: float) -> str:
    secs = int(secs)
    if secs >= 60 and secs % 60 == 0:
        return f"{secs // 60} min"
    return f"{secs} s"


PAIR_PROMPT = "or paste a code from SLEAP here: "
PAIR_PROMPT_AGAIN = "Paste a code from SLEAP here: "


def _stdin_is_terminal() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, OSError):
        return False


def _stdin_lines() -> "asyncio.Queue[Optional[str]]":
    """Lines typed on stdin, read by a daemon thread (so exit never waits on
    it); `None` marks the end of input.
    """
    loop = asyncio.get_running_loop()
    queue: "asyncio.Queue[Optional[str]]" = asyncio.Queue()

    def read() -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except (ValueError, OSError):
                line = ""
            try:
                loop.call_soon_threadsafe(queue.put_nowait, line or None)
            except RuntimeError:  # The loop has closed.
                return
            if not line:
                return

    threading.Thread(target=read, name="pair-prompt", daemon=True).start()
    return queue


def _print_session_code(
    code: str,
    ttl: float,
    *,
    prompt: bool,
    fresh: bool,
    short_code: Optional[str] = None,
) -> None:
    click.echo("")
    head = "New pairing code" if fresh else "Pairing code"
    click.echo(click.style(f"{head} (valid {_format_ttl(ttl)}):", bold=True))
    click.echo(click.style(code, bold=True, fg="bright_cyan"))
    if short_code:
        _print_short_code(short_code)
    if prompt:
        click.echo(f"Paste it into {_paste_target()},")
        click.echo(PAIR_PROMPT, nl=False)
    else:
        click.echo(f"Paste it into {_paste_target()}.")


async def _pairing_session(
    data_dir: Path,
    *,
    complete_invite: Callable,
    lines: "Optional[asyncio.Queue[Optional[str]]]" = None,
    watch: Sequence[Tuple[str, float]] = (),
    ttl: float = PAIR_CODE_TTL_SECS,
    poll_secs: float = 1.0,
) -> bool:
    """Keep a worker code on offer until a device pairs (plain `serve`).

    Prints the code and, given `lines` (a terminal on stdin), asks for a code
    from SLEAP too; whichever pairing completes first wins, and the other code
    is withdrawn. When the code expires, a fresh one (with a new secret)
    replaces it. `watch` lists `(secret, expires_at)` of SLEAP codes already
    registered for SLEAP to claim over local WS.

    Args:
        complete_invite: `async (PairInvite) -> bool`, the handshake for a
            SLEAP-made code pasted at the prompt.

    Returns:
        `True` once paired (it never returns otherwise; cancel it to stop).
    """
    from sleap_connect.protocol_v1.pair_code import PairCodeError, encode_pair_code
    from sleap_connect.protocol_v1.pairing import PendingPairings
    from sleap_connect.protocol_v1.short_code import ShortCodeError

    pending = PendingPairings(path=pairing_path(data_dir))
    addrs = _local_only_addrs(data_dir)
    watched: List[Tuple[str, float]] = list(watch)
    fresh = False
    # Short codes (unless SLEAP_CODES_URL=off): one rides along with each
    # worker code and is withdrawn with it.
    codes = _short_codes_client()
    short_task: "Optional[asyncio.Future]" = None

    def prompt_again() -> None:
        if lines is not None:
            click.echo(PAIR_PROMPT_AGAIN, nl=False)

    async def stop_short_code() -> None:
        nonlocal short_task
        task, short_task = short_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass

    def paired_by(secrets: Sequence[Tuple[str, float]]) -> bool:
        now = time.time()
        return any(now < exp and not pending.is_pending(s) for s, exp in secrets)

    def withdraw_all(ticket_secret: str) -> None:
        pending.retire(ticket_secret)
        for s, _ in watched:
            pending.retire(s)

    def echo_paired() -> None:
        click.echo("")
        click.echo(
            click.style(_glyph("✓", "*"), fg="green")
            + click.style(
                f" Paired {_glyph('—', '-')} switch back to SLEAP.", bold=True
            )
        )

    try:
        while True:
            ticket, iroh_section = _mint_ticket(data_dir, addrs, int(ttl))
            if not fresh:
                _warn_if_unreachable(data_dir, iroh_section, addrs)
            long_code = encode_pair_code(ticket)
            offer = await _offer_short_code(
                codes, long_code, ticket.expires_at - time.time()
            )
            _print_session_code(
                long_code,
                ttl,
                prompt=lines is not None,
                fresh=fresh,
                short_code=offer.code if offer else None,
            )
            if offer is not None:
                short_task = asyncio.ensure_future(
                    _keep_short_code(
                        codes, offer, long_code, ticket.expires_at, prompt_again
                    )
                )
            fresh = True
            mine = [(ticket.secret, ticket.expires_at)]
            while True:
                if paired_by(mine + watched):
                    withdraw_all(ticket.secret)
                    echo_paired()
                    return True
                left = ticket.expires_at - time.time()
                if left <= 0:
                    break
                if lines is None:
                    await asyncio.sleep(min(poll_secs, left))
                    continue
                try:
                    line = await asyncio.wait_for(lines.get(), min(poll_secs, left))
                except asyncio.TimeoutError:
                    continue
                if line is None:  # End of input: keep offering the code, stop asking.
                    lines = None
                    click.echo("")
                    continue
                if not line.strip():
                    click.echo(PAIR_PROMPT_AGAIN, nl=False)
                    continue
                try:
                    invite = _read_sleap_code(await _redeem_at_prompt(line))
                except (PairCodeError, ShortCodeError) as e:
                    click.echo(click.style(str(e), fg="yellow"))
                    click.echo(PAIR_PROMPT_AGAIN, nl=False)
                    continue
                if invite.has_local_ws:
                    pending.register(invite.secret, invite.expires_at)
                    watched.append((invite.secret, invite.expires_at))
                click.echo("")
                attempt = asyncio.ensure_future(complete_invite(invite))
                try:
                    while not attempt.done():
                        if paired_by(mine):  # SLEAP took the worker's code first.
                            attempt.cancel()
                            withdraw_all(ticket.secret)
                            echo_paired()
                            return True
                        await asyncio.wait({attempt}, timeout=poll_secs)
                finally:
                    if not attempt.done():
                        attempt.cancel()
                if not attempt.cancelled() and attempt.exception() is None:
                    if attempt.result():
                        withdraw_all(ticket.secret)
                        return True
                click.echo(PAIR_PROMPT_AGAIN, nl=False)
            # Expired unused: withdraw it (a late claim fails) and offer a fresh one.
            await stop_short_code()
            pending.remove(ticket.secret)
    finally:
        await stop_short_code()


async def _pairing_session_logged(data_dir: Path, **kwargs) -> None:
    """`_pairing_session`, whose failure never stops the worker."""
    try:
        await _pairing_session(data_dir, **kwargs)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        prefix = _cli_prefix()
        click.echo("")
        click.echo(
            f"(Pairing stopped: {e}. Get a code with '{prefix} pair"
            f"{_data_dir_arg(data_dir)}'.)"
        )


def _local_ports(details: dict) -> tuple:
    port = details.get("port", DEFAULT_PORT)
    blob_port = details.get("blob_port")
    if blob_port is None:
        blob_port = port + DEFAULT_BLOB_PORT_OFFSET
    return port, blob_port


def _running_local_only(data_dir: Path) -> Optional[dict]:
    if daemon.read_running(data_dir) is None:
        return None
    details = daemon.read_details(data_dir)
    is_local = details.get("network_scope") == "local" or (
        "network_scope" not in details and details.get("local_only")
    )
    return details if is_local else None


def _local_only_addrs(data_dir: Path) -> tuple:
    details = _running_local_only(data_dir)
    if details is None:
        return ()
    port, _ = _local_ports(details)
    return (f"ws://{_url_host(details)}:{port}",)


def _url_host(details: dict) -> str:
    host = details.get("host") or DEFAULT_HOST
    return f"[{host}]" if ":" in host else host


def _warn_if_unreachable(data_dir: Path, iroh_section, addrs: tuple) -> None:
    local_only = _running_local_only(data_dir)
    if local_only is not None:
        port, blob_port = _local_ports(local_only)
        host = _url_host(local_only)
        click.echo("")
        click.echo(
            "Local-only by default. To connect from another machine, restart with "
            "--remote (or --lan), or forward ports over SSH:"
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
            f"'sleap-connect pair{_data_dir_arg(data_dir)}' again."
        )
    elif iroh_section is None and not addrs:
        problem = (
            "This code has no network address yet. Restart with --lan or --remote "
            "for direct/relayed iroh access."
        )
    else:
        return
    click.echo("", err=True)
    click.echo(click.style(_glyph("⚠", "!") + " " + problem, fg="yellow"), err=True)


def _ago(ts: Optional[float]) -> str:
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
    help=f"Worker data directory (same as 'serve'). [default: {DEFAULT_DATA_DIR_DISPLAY}]",
)


def _platform_label(d) -> str:
    label = {"tauri": "desktop", "web": "browser"}.get(
        d.platform or "", d.platform or "—"
    )
    return f"{label} {d.app_version}" if d.app_version else label


def _describe(d) -> str:
    return (
        f'"{d.name or "(unnamed)"}" ({_platform_label(d)}, '
        f"last seen {_ago(d.last_seen_at)}, ID {d.node_id[:12]})"
    )


@click.group(name="clients", invoke_without_command=True)
@_DATA_DIR_OPTION
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print paired devices as JSON.",
)
@click.pass_context
def clients(ctx: click.Context, data_dir: Optional[str], as_json: bool):
    """List the devices paired with this worker."""
    ctx.obj = {"data_dir": data_dir}
    if ctx.invoked_subcommand is not None:
        return
    data_dir_path = Path(data_dir or default_data_dir()).expanduser()
    has_store = (
        devices_path(data_dir_path).exists() or trust_store_path(data_dir_path).exists()
    )
    devices = open_trust_store(data_dir_path).list_devices() if has_store else []
    if as_json:
        click.echo(json.dumps({"clients": [d.to_dict() for d in devices]}, indent=2))
        return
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
    """Unpair devices, by name or ID prefix."""
    data_dir_path = Path(
        data_dir or (ctx.obj or {}).get("data_dir") or default_data_dir()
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
    by_name = [d for d in devices if d.name and d.name.casefold() == target.casefold()]
    if by_name:
        return by_name
    return [d for d in devices if d.node_id.startswith(target)]


def print_doctor_section(data_dir: Optional[Path] = None) -> bool:
    data_dir = data_dir if data_dir is not None else default_data_dir()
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
    if daemon.read_running(data_dir) is None:
        return "no (start one with 'sleap-connect serve')"
    details = daemon.read_details(data_dir)
    if "port" not in details:
        return "yes"
    port, blob_port = _local_ports(details)
    address = f"ws://{_url_host(details)}:{port}"
    scope = details.get("network_scope") or (
        "local"
        if details.get("local_only")
        else ("remote" if details.get("iroh") else "local")
    )
    if scope == "local":
        return f"yes, {address} and blob port {blob_port}, local only (iroh off)"
    if scope == "lan":
        return f"yes, {address}, LAN direct (iroh QUIC E2EE, relay off)"
    rhost = details.get("relay_host") or "relay.sleap.ai"
    return f"yes, {address}, remote via iroh (relay: {rhost})"


def _duration(secs: float) -> str:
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

    if not store_path.exists():
        return {}
    try:
        async with JobStore(store_path, read_only=True) as store:
            return await store.count_by_state()
    except sqlite3.OperationalError:
        if not store_path.exists():
            return {}
        raise


def _active_shared_folders(data_dir: Path, details: dict) -> List[str]:
    """Return deduplicated active shared folder paths (persisted + session)."""
    # A managed worker shares only its `--share` folders.
    saved = (
        []
        if details.get("mode") == "managed"
        else [f.path for f in open_shared_folders(data_dir).list()]
    )
    session = [p for p in (details.get("session_folders") or []) if isinstance(p, str)]
    return _dedupe_paths([*saved, *session])


def _worker_parent_pid(details: dict) -> Optional[int]:
    pid = details.get("parent_pid")
    if details.get("mode") != "managed" or isinstance(pid, bool):
        return None
    return pid if isinstance(pid, int) else None


def _worker_gpu_hold(details: dict) -> bool:
    raw = details.get("gpu_lock_path")
    if details.get("mode") != "managed" or not isinstance(raw, str) or not raw:
        return False
    return managed_mod.gpu_hold_active(Path(raw))


def _resolve_worker_node_id(data_dir: Path, details: dict) -> Optional[str]:
    node_id = details.get("node_id")
    if isinstance(node_id, str) and node_id:
        return node_id
    if identity_path(data_dir).exists():
        try:
            from sleap_connect.protocol_v1.identity import WorkerIdentity

            return WorkerIdentity(identity_path(data_dir)).node_id
        except Exception:
            return None
    return None


def _worker_status_dict(data_dir: Path, running: daemon.ServeProcess) -> dict:
    """Serialize a running worker to the Wave 2 `status --json` schema."""
    details = daemon.read_details(data_dir)
    mode = details.get("mode") or (
        "ephemeral"
        if details.get("ephemeral")
        else ("background" if details.get("background") else "foreground")
    )
    scope = details.get("network_scope") or (
        "local"
        if details.get("local_only")
        else ("remote" if details.get("iroh") else "local")
    )
    port = details.get("port")
    blob_port = details.get("blob_port")
    if blob_port is None and port is not None:
        blob_port = port + DEFAULT_BLOB_PORT_OFFSET

    tdir_raw = details.get("trust_store_dir")
    tdir = (
        Path(tdir_raw).expanduser()
        if isinstance(tdir_raw, str) and tdir_raw
        else data_dir
    )
    has_store = devices_path(tdir).exists() or trust_store_path(tdir).exists()
    devices = open_trust_store(tdir).list_devices() if has_store else []

    store_path = data_dir / "jobs.sqlite"
    counts = asyncio.run(_job_counts(store_path)) if store_path.exists() else {}

    return {
        "data_dir": str(data_dir.expanduser().resolve()),
        "pid": running.pid,
        "hostname": running.hostname,
        "different_host": daemon.is_different_host(running),
        "mode": mode,
        "background": bool(details.get("background", False)),
        "started_at": running.started_at,
        "uptime_secs": round(max(0.0, time.time() - running.started_at), 3),
        "worker_name": details.get("worker_name")
        or running.hostname
        or socket.gethostname(),
        "node_id": _resolve_worker_node_id(data_dir, details),
        "network_scope": scope,
        "relay_host": details.get("relay_host"),
        "port": port,
        "blob_port": blob_port,
        "shutdown_policy": details.get("shutdown_policy") or "manual",
        "shared_folders": _active_shared_folders(data_dir, details),
        # True while SLEAP Desktop's own job holds this computer's GPU, so a
        # managed worker keeps its queued jobs waiting.
        "gpu_hold": _worker_gpu_hold(details),
        # The app process a managed worker stops with (`--parent-pid`), so
        # the app can tell its own (or an orphaned) worker from another's.
        "parent_pid": _worker_parent_pid(details),
        "paired_devices": [d.to_dict() for d in devices],
        "jobs": {
            "running": int(counts.get("running", 0)),
            "queued": int(counts.get("queued", 0)),
        },
    }


def _print_worker_status(
    data_dir: Path,
    running: daemon.ServeProcess,
    *,
    show_footer: bool = True,
) -> None:
    prefix = _cli_prefix()
    details = daemon.read_details(data_dir)
    if daemon.is_different_host(running):
        mode = f"on {running.hostname}"
    elif details.get("mode") == "managed":
        mode = "managed by SLEAP"
    else:
        mode = (
            "in the background" if details.get("background", False) else "in a terminal"
        )
    click.echo(
        click.style(_glyph("●", "*"), fg="green")
        + click.style(" sleap-connect worker: running ", bold=True)
        + f"{mode} (pid {running.pid}, up {_duration(time.time() - running.started_at)})"
    )

    lw = 11
    node_id = _resolve_worker_node_id(data_dir, details)
    fp = _short_fingerprint(node_id)
    if details.get("worker_name") or fp:
        wname = details.get("worker_name") or socket.gethostname()
        name_val = f"{wname} ({fp})" if fp else wname
        if details.get("ephemeral"):
            name_val += " (ephemeral)"
        click.echo(f"  {'Name:':<{lw}} {name_val}")

    scope = details.get("network_scope") or (
        "local"
        if details.get("local_only")
        else ("remote" if details.get("iroh") else "local")
    )
    port = details.get("port")
    host = details.get("host") or DEFAULT_HOST
    rhost = details.get("relay_host")
    click.echo(f"  {'Access:':<{lw}} {_format_access_line(scope, port, rhost, host)}")

    policy = details.get("shutdown_policy")
    if policy:
        click.echo(
            f"  {'Policy:':<{lw}} "
            f"{_format_policy_line(policy, details.get('idle_timeout_secs'), details.get('max_lifetime_secs'), mode=details.get('mode'))}"
        )
    if not _is_default_data_dir(data_dir):
        click.echo(f"  {'Data dir:':<{lw}} {shell_hook.display(data_dir)}")

    saved_paths = (
        []
        if details.get("mode") == "managed"
        else [f.path for f in open_shared_folders(data_dir).list()]
    )
    session_paths = list(details.get("session_folders") or [])
    _print_sharing_rows(saved_paths, session_paths, label_width=lw)

    tdir_raw = details.get("trust_store_dir")
    tdir = (
        Path(tdir_raw).expanduser()
        if isinstance(tdir_raw, str) and tdir_raw
        else data_dir
    )
    has_store = devices_path(tdir).exists() or trust_store_path(tdir).exists()
    devices = open_trust_store(tdir).list_devices() if has_store else []
    names = ", ".join(d.name or "(unnamed)" for d in devices)
    click.echo(
        f"  {'Paired:':<{lw}} {f'{len(devices)} ({names})' if devices else '0 devices'}"
    )

    store_path = data_dir / "jobs.sqlite"
    counts = asyncio.run(_job_counts(store_path)) if store_path.exists() else {}
    click.echo(
        f"  {'Jobs:':<{lw}} {counts.get('running', 0)} running, {counts.get('queued', 0)} queued"
    )
    if details.get("background", False):
        click.echo(f"  {'Log:':<{lw}} {shell_hook.display(daemon.log_path(data_dir))}")

    if show_footer:
        click.echo("")
        click.echo(
            f"Stop: {prefix} stop{_data_dir_arg(data_dir)} · "
            f"pair a device: {prefix} pair{_data_dir_arg(data_dir)}"
        )


@click.command(name="status", cls=_MachineReadableCommand)
@_DATA_DIR_OPTION
@click.option(
    "--force-stale", is_flag=True, help="Prune stale remote-host NFS pidfiles."
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print running worker status as JSON.",
)
def status(data_dir: Optional[str], force_stale: bool, as_json: bool):
    """Show whether the worker is running, and what it's doing.

    Exits 1 if no worker is running. With `--json`: prints
    `{"managed_api": 1, "workers": [...]}` and exits 0, including when the
    list is empty; on an error, prints `{"error": "..."}` and exits 1 (2 for
    a usage error). Each worker includes `gpu_hold` and `parent_pid` (the
    `--parent-pid` of a managed worker, else null). A `notice`, if present,
    is a line to show the user.
    """
    prefix = _cli_prefix()
    if data_dir is not None:
        path = _data_dir(data_dir)
        if not as_json:
            _print_running_banner(exclude_data_dir=path, force_stale=force_stale)
        found = (
            [(path, r)]
            if (r := daemon.read_running(path, force_stale=force_stale))
            else []
        )
    else:
        found = daemon.list_running(force_stale=force_stale)
        default = default_data_dir()
        if not any(same_path(d.expanduser(), default) for d, _ in found):
            if (r := daemon.read_running(default, force_stale=force_stale)) is not None:
                found.append((default, r))

    if as_json:
        payload = {
            "managed_api": managed_mod.MANAGED_API_VERSION,
            "workers": [_worker_status_dict(path, running) for path, running in found],
        }
        if (notice := linked_folder_note()) is not None:
            payload["notice"] = notice
        click.echo(json.dumps(payload, indent=2))
        return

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
    """Manage the optional new-terminal reminder shown while a worker is running."""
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
    """Remove the new-terminal reminder."""
    changed = shell_hook.uninstall()
    for path in changed:
        click.echo(f"Removed the reminder from {shell_hook.display(path)}.")
    if not changed:
        click.echo("No startup file had the reminder.")
    click.echo(
        "The reminder has been uninstalled ('sleap-connect shell-hook install' to undo)."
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
    return Path(data_dir or default_data_dir()).expanduser()


@click.command(name="add-folder")
@click.argument("folder", default=".", required=False)
@click.option(
    "--label", default=None, help="Display name (default: the folder's name)."
)
@click.option("--yes", "-y", is_flag=True, help="Don't ask for confirmation.")
@_DATA_DIR_OPTION
def add_folder(folder: str, label: Optional[str], yes: bool, data_dir: Optional[str]):
    """Persistently share a folder with the devices paired to this worker."""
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
    """Stop persistently sharing a folder (by path or label)."""
    removed = open_shared_folders(_data_dir(data_dir)).remove(folder)
    if removed is None:
        raise click.ClickException(
            f"No shared folder matches \"{folder}\". See 'sleap-connect folders'."
        )
    click.echo(f'Stopped sharing "{removed.label}" ({removed.path}).')


@click.command(name="folders")
@_DATA_DIR_OPTION
def folders(data_dir: Optional[str]):
    """List the persistently shared folders."""
    shared = open_shared_folders(_data_dir(data_dir)).list()
    if not shared:
        click.echo(
            "No permanently shared folders. 'serve' shares its current folder for "
            "each session, or add permanent ones with 'sleap-connect add-folder <folder>'."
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
