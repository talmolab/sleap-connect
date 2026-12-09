"""Assembles and starts the protocol v2 worker server.

Wires together identity, trust store, pending pairings, job store, job queue,
loopback-only WebSocket & authenticated Blob HTTP servers, optional iroh QUIC
endpoint (`preset_minimal()` + direct-only `--lan` or custom `relay.sleap.ai`
`--remote`), lifecycle tracking, and local `0o600` per-boot `admin.token`.
"""

import asyncio
import importlib.metadata
import logging
import secrets
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from websockets.asyncio.server import Server

from sleap_connect.jobs.builder import DEFAULT_ZMQ_PORTS
from sleap_connect.jobs.process import reattach_all
from sleap_connect.jobs.queue import JobQueue
from sleap_connect.jobs.store import TERMINAL_STATES, JobStore
from sleap_connect.protocol_v1.auth import AuthMethods
from sleap_connect.protocol_v1.blob_http import (
    BoundedThreadingHTTPServer,
    make_blob_http_server,
    run_blob_http_server_in_thread,
)
from sleap_connect.protocol_v1.blobs import BlobIndex
from sleap_connect.protocol_v1.identity import WorkerIdentity
from sleap_connect.protocol_v1.iroh_live import (
    iroh_live_path,
    keep_iroh_live_updated,
    remove_iroh_live,
    snapshot_iroh_section,
    write_iroh_live,
)
from sleap_connect.protocol_v1.job_methods import JobMethods
from sleap_connect.protocol_v1.media import MediaMethods
from sleap_connect.protocol_v1.pairing import PendingPairings
from sleap_connect.protocol_v1.security import (
    BlobTokenManager,
    atomic_write_secret,
    build_iroh_relay_mode,
    ensure_dir_0700,
    resolve_relay_config,
    validate_loopback_host,
)
from sleap_connect.protocol_v1.server import ProtocolV1Server
from sleap_connect.protocol_v1.shared_folders import SharedFolders
from sleap_connect.protocol_v1.trust_store import TrustStore
from sleap_connect.protocol_v1.worker_info import (
    WorkerInfoMethods,
    WorkerLifecycle,
    relay_host_from_url,
)

#: How the default data dir is shown in help texts (see `default_data_dir`).
DEFAULT_DATA_DIR_DISPLAY = "~/.sleap/connect/protocol_v1"
DEFAULT_PORT = 9631
DEFAULT_BLOB_PORT_OFFSET = 1


def default_data_dir() -> Path:
    """The worker's data dir unless `--data-dir` says otherwise.

    `protocol_v1` in the per-user sleap-connect folder (`~/.sleap/connect`, see
    `sleap_connect.home`). Resolved on each call, not at import: the folder
    depends on `$SLEAP_CONNECT_HOME`/`$SLEAP_HOME` and on whether the old
    `~/.sleap-connect` has been imported yet.
    """
    from sleap_connect.home import home_dir

    return home_dir() / "protocol_v1"


DISTRIBUTION_NAMES = ("sleap-connect", "sleap-rtc")


def worker_version() -> str:
    """This worker's installed version, whichever name it was installed as."""
    for name in DISTRIBUTION_NAMES:
        version = _package_version(name)
        if version != "unknown":
            return version
    return "unknown"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def identity_path(data_dir: Path) -> Path:
    """Where a worker's identity keypair lives under `data_dir`."""
    return data_dir / "identity.json"


def admin_token_path(data_dir: Path) -> Path:
    """Where this worker boot's `0o600` local CLI admin token lives."""
    return data_dir / "admin.token"


def trust_store_path(data_dir: Path) -> Path:
    """Where the old trusted-client allowlist (JSON) lived under `data_dir`."""
    return data_dir / "trusted_clients.json"


def devices_path(data_dir: Path) -> Path:
    """Where the paired-device record (the trust store) lives under `data_dir`."""
    return data_dir / "devices.sqlite"


def open_trust_store(data_dir: Path) -> TrustStore:
    """The worker's paired devices, importing an old JSON allowlist once."""
    return TrustStore(
        devices_path(data_dir), legacy_json_path=trust_store_path(data_dir)
    )


def shared_folders_path(data_dir: Path) -> Path:
    """Where the list of folders shared with paired devices lives under `data_dir`."""
    return data_dir / "shared_folders.json"


def open_shared_folders(data_dir: Path) -> SharedFolders:
    """The worker's shared-folder list (see `shared_folders.py`)."""
    return SharedFolders(shared_folders_path(data_dir))


def pairing_path(data_dir: Path) -> Path:
    """Where pending pairing tickets live under `data_dir`."""
    return data_dir / "pairing_tickets.json"


def job_store_path(data_dir: Path) -> Path:
    """Where the SQLite job store lives under `data_dir`."""
    return data_dir / "jobs.sqlite"


def job_log_dir(data_dir: Path) -> Path:
    """Where per-job subprocess logs live under `data_dir`."""
    return data_dir / "job-logs"


def blob_index_path(data_dir: Path) -> Path:
    """Where the result-blob index lives under `data_dir`."""
    return data_dir / "blobs.sqlite"


def url_cache_dir(data_dir: Path) -> Path:
    """Where `labels_url` downloads are cached (strictly outside `job-runs/`)."""
    return data_dir / "url_cache"


@dataclass
class WorkerServer:
    """A fully-assembled, running protocol v2 worker."""

    server: ProtocolV1Server
    identity: WorkerIdentity
    trust_store: TrustStore
    pending_pairings: PendingPairings
    job_methods: JobMethods
    store: JobStore
    ws_server: Server
    data_dir: Path
    reattach_outcomes: Dict[str, str]
    blob_index: BlobIndex
    blob_port: int
    blob_token_manager: BlobTokenManager
    admin_token: str
    lifecycle: WorkerLifecycle
    shutdown_event: asyncio.Event
    _blob_http_server: BoundedThreadingHTTPServer
    _blob_http_thread: threading.Thread
    iroh_endpoint: Optional[Any] = None
    _iroh_serve_task: Optional[asyncio.Task] = None
    _iroh_live_task: Optional[asyncio.Task] = None
    requeued_job_ids: List[str] = field(default_factory=list)
    network_scope: str = "local"
    relay_urls: List[str] = field(default_factory=list)

    async def close(self) -> None:
        """Stop listening, delete per-boot admin token, and close stores."""
        try:
            admin_token_path(self.data_dir).unlink(missing_ok=True)
        except OSError:
            pass
        self.ws_server.close()
        await self.ws_server.wait_closed()
        await self.store.close()
        self._blob_http_server.shutdown()
        self._blob_http_server.server_close()
        self._blob_http_thread.join(timeout=5)
        self.blob_index.close()
        if self.iroh_endpoint is not None:
            if self._iroh_live_task is not None:
                self._iroh_live_task.cancel()
            remove_iroh_live(iroh_live_path(self.data_dir))
            await self.iroh_endpoint.close()
            if self._iroh_serve_task is not None:
                self._iroh_serve_task.cancel()


def _ensure_home_if_inside(data_dir: Path) -> None:
    """Create the per-user folder owner-only before a data dir inside it, so
    `ensure_dir_0700(data_dir)` doesn't leave its parent with default modes.
    """
    from sleap_connect.home import ensure_home_dir, home_dir
    from sleap_connect.path_containment import is_within

    if is_within(data_dir, home_dir()):
        ensure_home_dir()


async def start_worker_server(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    data_dir: Optional[Path] = None,
    file_manager: Optional[object] = None,
    blob_port: Optional[int] = None,
    enable_iroh: bool = False,
    network_scope: Optional[str] = None,
    iroh_preset: Optional[Any] = None,
    relay_urls: Optional[Sequence[str]] = None,
    relay_token: Optional[str] = None,
    enable_metrics: bool = False,
    iroh_online_timeout: Optional[float] = None,
    worker_name: Optional[str] = None,
    ephemeral: bool = False,
    trust_store_dir: Optional[Path] = None,
    allow_dev_origin: Optional[bool] = None,
    allowed_labels_domains: Optional[Sequence[str]] = None,
    lifecycle: Optional[WorkerLifecycle] = None,
    on_job_event: Optional[Callable[[str, str], None]] = None,
    gpu_hold: Optional[Callable[[], bool]] = None,
) -> WorkerServer:
    """Assemble every protocol v2 piece and start listening.

    Always binds WS and Blob HTTP strictly to loopback (`127.0.0.1` / `::1`).
    `network_scope`:
      - `"local"` (default): loopback WS + Blob HTTP only, iroh OFF.
      - `"lan"`: loopback WS + iroh direct-only (`preset_minimal()`, relay OFF).
      - `"remote"`: loopback WS + iroh direct + custom `relay.sleap.ai` relays.
    """
    validate_loopback_host(host)

    # Resolve network scope with backward compatibility for `enable_iroh=True`.
    if network_scope is None:
        if enable_iroh:
            effective_scope = (
                "lan" if (iroh_preset is not None and not relay_urls) else "remote"
            )
        else:
            effective_scope = "local"
    else:
        if network_scope not in ("local", "lan", "remote"):
            raise ValueError(f"Invalid network_scope: {network_scope!r}")
        effective_scope = network_scope
        if effective_scope in ("lan", "remote"):
            enable_iroh = True

    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    _ensure_home_if_inside(data_dir)
    ensure_dir_0700(data_dir)
    if blob_port is None:
        blob_port = 0 if port == 0 else port + DEFAULT_BLOB_PORT_OFFSET

    resolved_trust_dir = (
        Path(trust_store_dir) if trust_store_dir is not None else data_dir
    )
    ensure_dir_0700(resolved_trust_dir)

    identity = WorkerIdentity(identity_path(data_dir))
    trust_store = open_trust_store(resolved_trust_dir)
    pending_pairings = PendingPairings(path=pairing_path(data_dir))

    admin_token = secrets.token_urlsafe(32)
    atomic_write_secret(admin_token_path(data_dir), admin_token, mode=0o600)

    blob_token_manager = BlobTokenManager()
    shutdown_event = asyncio.Event()

    store = JobStore(job_store_path(data_dir))
    await store.connect()

    blob_index = None
    blob_http_server = None
    blob_http_thread = None
    ws_server = None
    iroh_endpoint = None
    configured_relay_urls: List[str] = []
    try:
        reattach_outcomes = await reattach_all(store)
        for job_id, outcome in reattach_outcomes.items():
            logging.info("[serve] Startup reattach: job %s -> %s", job_id, outcome)

        blob_index = BlobIndex(blob_index_path(data_dir))

        server = ProtocolV1Server(
            node_id=identity.node_id,
            blob_port=None,
            blob_index=blob_index,
            sign_nonce=identity.sign,
            agent_version=worker_version(),
            agent_platform=sys.platform,
            allow_dev_origin=allow_dev_origin,
        )
        AuthMethods(
            server,
            identity,
            trust_store,
            pending_pairings,
            admin_token=admin_token,
            blob_token_manager=blob_token_manager,
        )
        queue = JobQueue(max_concurrent=1)

        extra_excluded: List[Path] = []
        if trust_store_dir is not None:
            extra_excluded.append(resolved_trust_dir)
        extra_excluded.append(url_cache_dir(data_dir))

        job_methods = JobMethods(
            server,
            store,
            queue,
            job_log_dir(data_dir),
            file_manager=file_manager,
            blob_index=blob_index,
            metrics_ports=DEFAULT_ZMQ_PORTS if enable_metrics else None,
            check_paths=file_manager is not None,
            extra_excluded_dirs=extra_excluded,
            url_cache_dir=url_cache_dir(data_dir),
            allowed_labels_domains=allowed_labels_domains,
            on_job_event=on_job_event,
            gpu_hold=gpu_hold,
        )
        server.set_path_policy(job_methods.path_policy)
        MediaMethods(server, path_policy=job_methods.path_policy)

        blob_http_server = make_blob_http_server(
            blob_index,
            host,
            blob_port,
            token_manager=blob_token_manager,
            trust_store=trust_store,
            path_policy=job_methods.path_policy,
            allow_dev_origin=allow_dev_origin,
        )
        blob_port = blob_http_server.server_address[1]
        server.blob_port = blob_port
        blob_http_thread = run_blob_http_server_in_thread(blob_http_server)

        iroh_serve_task = None
        iroh_live_task = None
        if enable_iroh:
            import iroh

            from sleap_connect.protocol_v1.iroh_transport import ALPN

            preset = iroh_preset if iroh_preset is not None else iroh.preset_minimal()
            if effective_scope == "remote":
                resolved_urls, resolved_token, disabled_by_policy = (
                    resolve_relay_config(
                        cli_relay_urls=relay_urls,
                        cli_relay_token=relay_token,
                    )
                )
                if disabled_by_policy:
                    logging.warning(
                        "[serve] Relay disabled by IT policy; running iroh direct-only (lan)"
                    )
                    effective_scope = "lan"
                    relay_mode = iroh.RelayMode.disabled()
                    configured_relay_urls = []
                else:
                    configured_relay_urls = resolved_urls
                    relay_mode = build_iroh_relay_mode(
                        resolved_urls, auth_token=resolved_token
                    )
            else:
                relay_mode = iroh.RelayMode.disabled()
                configured_relay_urls = []

            iroh_endpoint = await iroh.Endpoint.bind(
                iroh.EndpointOptions(
                    preset=preset,
                    secret_key=identity.iroh_secret_key_bytes,
                    alpns=[ALPN],
                    relay_mode=relay_mode,
                )
            )
            iroh_serve_task = asyncio.create_task(server.serve_iroh(iroh_endpoint))
            if iroh_online_timeout is not None and effective_scope == "remote":
                try:
                    await asyncio.wait_for(
                        iroh_endpoint.online(), timeout=iroh_online_timeout
                    )
                except asyncio.TimeoutError:
                    logging.warning(
                        "[serve] iroh endpoint found no home relay within %.0fs; "
                        "continuing with direct addresses until relay connects",
                        iroh_online_timeout,
                    )
            write_iroh_live(
                iroh_live_path(data_dir),
                snapshot_iroh_section(iroh_endpoint, identity.node_id),
            )
            iroh_live_task = asyncio.create_task(
                keep_iroh_live_updated(
                    iroh_endpoint, iroh_live_path(data_dir), identity.node_id
                )
            )

        effective_lifecycle = lifecycle or WorkerLifecycle(
            mode="ephemeral" if ephemeral else "foreground",
            network_scope=effective_scope,
        )
        effective_lifecycle.network_scope = effective_scope
        if configured_relay_urls and not effective_lifecycle.relay_host:
            effective_lifecycle.relay_host = relay_host_from_url(
                configured_relay_urls[0]
            )

        def _get_live_relay_host() -> Optional[str]:
            if iroh_endpoint is not None:
                try:
                    live_url = iroh_endpoint.addr().relay_url()
                    if live_url:
                        return relay_host_from_url(live_url)
                except Exception:
                    pass
            return effective_lifecycle.relay_host

        async def _get_active_jobs():
            return [
                r for r in await store.list_jobs() if r.state not in TERMINAL_STATES
            ]

        async def _on_shutdown_requested(cancel_jobs: bool) -> int:
            if cancel_jobs:
                await job_methods.cancel_all_active()
            surviving = queue.running + queue.waiting
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, shutdown_event.set)
            return surviving

        WorkerInfoMethods(
            server,
            queue,
            worker_name=worker_name,
            ephemeral=ephemeral,
            lifecycle=effective_lifecycle,
            trust_store=trust_store,
            get_relay_host=_get_live_relay_host,
            on_shutdown_requested=_on_shutdown_requested,
            get_active_jobs=_get_active_jobs,
        )

        async def _admin_claim_invite(params: dict, conn) -> dict:
            """Loopback-admin-only RPC to claim a SLEAP-made code via this daemon's live iroh endpoint."""
            from dataclasses import replace as dc_replace
            import time as _time

            from sleap_connect.protocol_v1.errors import (
                AUTH_FORBIDDEN,
                JOB_SPEC_INVALID,
                ProtocolError,
            )
            from sleap_connect.protocol_v1.pair_code import (
                PairCodeError,
                decode_pair_invite,
            )
            from sleap_connect.protocol_v1.pair_invite import (
                DEFAULT_INVITE_TIMEOUT_SECS,
                PairInviteError,
                claim_invite_over_iroh,
            )
            from sleap_connect.protocol_v1.pairing import MAX_TICKET_TTL_SECS

            if not getattr(conn, "is_local_admin", False):
                raise ProtocolError(
                    AUTH_FORBIDDEN,
                    "admin.claim_invite is only available via local admin authentication",
                )
            if iroh_endpoint is None:
                raise ProtocolError(
                    AUTH_FORBIDDEN,
                    "Worker is running in local-only mode (iroh is disabled).",
                )
            code = params.get("code")
            if not isinstance(code, str) or not code:
                raise ProtocolError(JOB_SPEC_INVALID, "Missing invite 'code'")
            try:
                inv = decode_pair_invite(code)
            except PairCodeError as e:
                raise ProtocolError(JOB_SPEC_INVALID, str(e)) from None
            now = _time.time()
            if inv.expires_at < now:
                raise ProtocolError(JOB_SPEC_INVALID, "Invite code has expired")
            inv = dc_replace(
                inv, expires_at=min(inv.expires_at, now + MAX_TICKET_TTL_SECS)
            )

            addrs_param = params.get("addrs") or []
            if not isinstance(addrs_param, list) or not all(
                isinstance(a, str) for a in addrs_param
            ):
                raise ProtocolError(JOB_SPEC_INVALID, "addrs must be a list of strings")
            direct_param = params.get("app_direct_addrs")
            if direct_param is not None and (
                not isinstance(direct_param, list)
                or not all(isinstance(a, str) for a in direct_param)
            ):
                raise ProtocolError(
                    JOB_SPEC_INVALID, "app_direct_addrs must be a list of strings"
                )
            wname = params.get("worker_name")
            if wname is not None and not isinstance(wname, str):
                raise ProtocolError(JOB_SPEC_INVALID, "worker_name must be a string")
            timeout_val = params.get("timeout", DEFAULT_INVITE_TIMEOUT_SECS)
            if isinstance(timeout_val, bool) or not isinstance(
                timeout_val, (int, float)
            ):
                raise ProtocolError(JOB_SPEC_INVALID, "timeout must be a number")
            timeout_clamped = max(1.0, min(float(timeout_val), 120.0))

            try:
                paired = await claim_invite_over_iroh(
                    inv,
                    identity,
                    trust_store,
                    pending_pairings=pending_pairings,
                    worker_name=wname or worker_name,
                    ephemeral=ephemeral,
                    iroh_section=snapshot_iroh_section(iroh_endpoint, identity.node_id),
                    addrs=addrs_param,
                    iroh_endpoint=iroh_endpoint,
                    app_direct_addrs=direct_param or (),
                    relay_token=relay_token,
                    timeout=timeout_clamped,
                )
            except PairInviteError as e:
                raise ProtocolError("auth.pairing_failed", str(e)) from None
            return {
                "node_id": paired.node_id,
                "device_name": paired.device_name,
                "platform": paired.platform,
            }

        server.register("admin.claim_invite", _admin_claim_invite)

        ws_server = await server.serve(host, port)

    except BaseException:
        try:
            admin_token_path(data_dir).unlink(missing_ok=True)
        except OSError:
            pass
        if iroh_endpoint is not None:
            await iroh_endpoint.close()
        if ws_server is not None:
            ws_server.close()
            await ws_server.wait_closed()
        if blob_http_server is not None:
            blob_http_server.shutdown()
            blob_http_server.server_close()
            blob_http_thread.join(timeout=5)
        if blob_index is not None:
            blob_index.close()
        await store.close()
        raise

    job_methods.resume_reattached(reattach_outcomes)
    requeued = await job_methods.resume_queued()

    return WorkerServer(
        server=server,
        identity=identity,
        trust_store=trust_store,
        pending_pairings=pending_pairings,
        job_methods=job_methods,
        store=store,
        blob_index=blob_index,
        blob_port=blob_port,
        blob_token_manager=blob_token_manager,
        admin_token=admin_token,
        lifecycle=effective_lifecycle,
        shutdown_event=shutdown_event,
        _blob_http_server=blob_http_server,
        _blob_http_thread=blob_http_thread,
        ws_server=ws_server,
        data_dir=data_dir,
        reattach_outcomes=reattach_outcomes,
        requeued_job_ids=requeued,
        iroh_endpoint=iroh_endpoint,
        _iroh_serve_task=iroh_serve_task,
        _iroh_live_task=iroh_live_task,
        network_scope=effective_scope,
        relay_urls=configured_relay_urls,
    )
