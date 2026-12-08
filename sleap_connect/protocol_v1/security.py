"""Shared security primitives for sleap-connect protocol v2.

Centralizes:
- Browser Origin allowlist validation (WS CSWSH protection & Blob HTTP CORS)
- Loopback-only host enforcement (no cleartext 0.0.0.0 binding)
- Short-lived per-boot HMAC-SHA256 capability tokens for loopback Blob HTTP
- Atomic `0o600` secret file writes and `0o700` directory creation
- Sensitive home-directory exclusion list (shared by FS and job path policy)
- Custom `relay.sleap.ai` relay defaults, URL validation, and IT policy checks
"""

import base64
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

from sleap_connect.config import PolicyConfig, load_policy
from sleap_connect.home import env_path

# Production browser origins permitted to dial localhost WS / Blob HTTP.
ALLOWED_ORIGINS = frozenset(
    {
        "https://app.sleap.ai",
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
    }
)

# Default Lightsail relays for `--remote` workers (matching sleap-app & message #15).
DEFAULT_RELAYS: Tuple[str, ...] = (
    "https://us.relay.sleap.ai/",
    "https://eu.relay.sleap.ai/",
)

# Default shared relay access token (overridable via `--relay-token` / env).
DEFAULT_RELAY_TOKEN = "slp-relay-v1-a01c7dd95d5605c8e5e7c1e628e97337b106e824db61978b"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Sensitive paths relative to the user's home directory that must NEVER be
# accessible via shared folders, `fs.*`, `media.frame`, or job paths.
#
# Only the sensitive folders of the shared `~/.sleap` (this worker's `connect/`
# and the desktop app's `app/`, plus their old names, which become links to
# them) are listed, not all of `~/.sleap`: its `models/` cache holds nothing
# secret and jobs legitimately read and fill it (`sleap-nn predict -m <URL>`),
# and legacy SLEAP's preferences there are harmless.
#
# The sleap-share Python client keeps its login token in the system keyring or,
# without one, in a `credentials` file in its own config folder, which differs
# per system (`platformdirs.user_config_dir`) and isn't in `~/.sleap`.
SENSITIVE_HOME_SUBPATHS: Tuple[str, ...] = (
    os.path.join(".sleap", "connect"),
    os.path.join(".sleap", "app"),
    ".sleap-connect",
    ".sleap-rtc",
    ".sleap-app",
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".netrc",
    ".git-credentials",
    os.path.join(".config", "gcloud"),
    os.path.join(".config", "sleap-share"),  # Linux
    os.path.join("Library", "Application Support", "sleap-share"),  # macOS
    os.path.join("AppData", "Local", "sleap-share"),  # Windows
)

# Where the folders holding sleap-share's are, if these are set: on Linux and
# macOS, and on Windows.
_CONFIG_FOLDER_ENVS = (
    "XDG_CONFIG_HOME",
    "LOCALAPPDATA",
    "WIN_PD_OVERRIDE_LOCAL_APPDATA",
)


def sensitive_excluded_paths(home: Optional[Path] = None) -> List[Path]:
    """Return resolved paths of sensitive user dotfiles/dotdirs to always exclude."""
    base = (home if home is not None else Path.home()).resolve()
    out: List[Path] = []
    for rel in SENSITIVE_HOME_SUBPATHS:
        candidate = base / rel
        try:
            out.append(candidate.resolve())
        except OSError:
            out.append(candidate)
        # Also include the unresolved path in case it's a link (e.g. ~/.sleap-connect -> ~/.sleap/connect)
        if candidate not in out:
            out.append(candidate)
    # Also wherever overrides put them: SLEAP_CONNECT_HOME / SLEAP_RTC_HOME (this
    # folder itself), SLEAP_HOME (the shared root: its connect/ and app/), and
    # the system's config folder (sleap-share's login token).
    overrides: List[Path] = []
    for env_name in ("SLEAP_CONNECT_HOME", "SLEAP_RTC_HOME"):
        folder = env_path(env_name)
        if folder is not None:
            overrides.append(folder)
    root = env_path("SLEAP_HOME")
    if root is not None:
        overrides += [root / "connect", root / "app"]
    for env_name in _CONFIG_FOLDER_ENVS:
        folder = env_path(env_name)
        if folder is not None:
            overrides.append(folder / "sleap-share")
    for candidate in overrides:
        for p in (candidate, _resolved(candidate)):
            if p not in out:
                out.append(p)
    return out


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def is_dev_origin_enabled(allow_dev_origin: Optional[bool] = None) -> bool:
    """Whether `http://localhost:*` / `http://127.0.0.1:*` Origins are permitted."""
    if allow_dev_origin is not None:
        return bool(allow_dev_origin)
    return os.environ.get("SLEAP_CONNECT_DEV_ORIGIN", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def is_allowed_browser_origin(
    origin: str, *, allow_dev_origin: Optional[bool] = None
) -> bool:
    """Validate a browser `Origin` header value against the strict allowlist."""
    if not isinstance(origin, str) or not origin:
        return False
    if origin in ALLOWED_ORIGINS:
        return True
    if not is_dev_origin_enabled(allow_dev_origin):
        return False
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme != "http":
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path == "/":
        # Browser Origin headers never have trailing slashes.
        return False
    host = (parsed.hostname or "").lower()
    if host not in ("localhost", "127.0.0.1", "::1"):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    return True


def is_ws_origin_allowed(
    origin: Optional[str], *, allow_dev_origin: Optional[bool] = None
) -> bool:
    """Validate a WebSocket `Origin` header: missing is OK (non-browser), present must match allowlist."""
    if origin is None:
        return True
    return is_allowed_browser_origin(origin, allow_dev_origin=allow_dev_origin)


def is_loopback_host(host: str) -> bool:
    """Whether `host` resolves strictly to loopback (`127.0.0.1`, `::1`, or `localhost`)."""
    if not isinstance(host, str) or not host:
        return False
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_loopback_host(host: str) -> str:
    """Ensure `host` is strictly a loopback address; raise ValueError otherwise."""
    if not is_loopback_host(host):
        raise ValueError(
            f"Refusing to bind cleartext server to non-loopback address {host!r}. "
            "WebSocket and Blob HTTP are loopback-only (127.0.0.1 / ::1); "
            "use --lan or --remote (iroh QUIC E2EE) for network access."
        )
    return host


def validate_https_relay_url(url: str) -> str:
    """Validate that a relay URL uses `https://` with a non-empty hostname."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("relay_url must be a non-empty https:// URL")
    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"relay_url must use https:// with a valid host: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"relay_url must not contain credentials: {url!r}")
    return cleaned


def is_sleap_relay_url(url: str) -> bool:
    """Whether `url` points to a talmolab `*.relay.sleap.ai` host."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return host == "relay.sleap.ai" or host.endswith(".relay.sleap.ai")


def resolve_relay_config(
    *,
    cli_relay_urls: Optional[Sequence[str]] = None,
    cli_relay_token: Optional[str] = None,
    policy: Optional[PolicyConfig] = None,
) -> Tuple[List[str], Optional[str], bool]:
    """Resolve effective `(relay_urls, relay_token, disabled_by_policy)`.

    Precedence:
    1. IT policy (`SLEAP_CONNECT_DISABLE_RELAY=1` or `/etc/sleap-connect/policy.toml`):
       if `disable_relay=True`, returns `([], None, True)`.
    2. Relay URLs: policy `relay_urls` > CLI `--relay-url` > `SLEAP_CONNECT_RELAY_URL` > `DEFAULT_RELAYS`.
    3. Relay token: CLI `--relay-token` > `SLEAP_CONNECT_RELAY_TOKEN` > `DEFAULT_RELAY_TOKEN` (when using SLEAP relays).
    """
    pol = policy if policy is not None else load_policy()
    if pol.disable_relay:
        return [], None, True

    raw_urls: List[str] = []
    if pol.relay_urls:
        raw_urls = list(pol.relay_urls)
    elif cli_relay_urls:
        for item in cli_relay_urls:
            raw_urls.extend(u.strip() for u in item.split(",") if u.strip())
    else:
        env_urls = os.environ.get("SLEAP_CONNECT_RELAY_URL", "").strip()
        if env_urls:
            raw_urls = [u.strip() for u in env_urls.split(",") if u.strip()]
        else:
            raw_urls = list(DEFAULT_RELAYS)

    validated = [validate_https_relay_url(u) for u in raw_urls]

    token: Optional[str] = None
    if cli_relay_token is not None:
        token = cli_relay_token or None
    elif "SLEAP_CONNECT_RELAY_TOKEN" in os.environ:
        env_tok = os.environ.get("SLEAP_CONNECT_RELAY_TOKEN", "").strip()
        token = env_tok or None
    elif any(is_sleap_relay_url(u) for u in validated):
        token = DEFAULT_RELAY_TOKEN

    return validated, token, False


def build_iroh_relay_mode(urls: Sequence[str], auth_token: Optional[str] = None):
    """Construct an `iroh.RelayMode` (`disabled()` if empty, else `custom()`)."""
    import iroh

    if not urls:
        return iroh.RelayMode.disabled()

    rmap = iroh.RelayMap.empty()
    for url in urls:
        validated = validate_https_relay_url(url)
        tok = auth_token if auth_token else None
        rmap.insert(iroh.RelayConfig(url=validated, quic_port=7842, auth_token=tok))
    return iroh.RelayMode.custom(rmap)


def ensure_dir_0700(path: Union[str, Path]) -> Path:
    """Create directory `path` (and parents) and restrict permissions to `0o700` on POSIX."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass
    return p


def restrict_file_0600(path: Union[str, Path]) -> None:
    """Best-effort restrict an existing file to owner read/write (`0o600` on POSIX)."""
    p = Path(path)
    if sys.platform != "win32":
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass


def atomic_write_secret(
    path: Union[str, Path],
    content: Union[str, bytes],
    mode: int = 0o600,
) -> None:
    """Atomically write `content` to `path` with `0o600` permissions from creation.

    Uses `os.open(..., O_CREAT | O_EXCL | O_WRONLY, mode)` with a unique
    temporary filename so secret bytes are never readable by other users even
    briefly, and concurrent writers never clobber a shared `.tmp` path.
    """
    target = Path(path)
    ensure_dir_0700(target.parent)
    data = content.encode("utf-8") if isinstance(content, str) else content

    tmp_path = (
        target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    )
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    fd = os.open(str(tmp_path), flags, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        if sys.platform != "win32":
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


DEFAULT_BLOB_TOKEN_TTL_SECS = 900.0  # 15 minutes


class BlobTokenManager:
    """Mints and verifies per-boot HMAC-SHA256 capability tokens for loopback Blob HTTP.

    Wire format (matching Wave 1 contract): ``"<hmac-b64url>.<exp>"`` where
    `exp` is integer Unix seconds and `hmac-b64url` is unpadded URL-safe base64
    of `HMAC-SHA256(boot_secret, f"{sha256}:{exp}:{peer_node_id}")`.
    """

    def __init__(
        self,
        secret: Optional[bytes] = None,
        default_ttl: float = DEFAULT_BLOB_TOKEN_TTL_SECS,
        max_cached_tokens: int = 4096,
    ):
        self._secret = secret if secret is not None else secrets.token_bytes(32)
        self._default_ttl = float(default_ttl)
        self._max_cached = max_cached_tokens
        self._lock = threading.Lock()
        # Maps token -> (sha256, exp_int, peer_node_id)
        self._issued: Dict[str, Tuple[str, int, str]] = {}

    def _compute_mac(self, sha256: str, exp_int: int, peer_node_id: str) -> str:
        msg = f"{sha256}:{exp_int}:{peer_node_id}".encode("utf-8")
        digest = hmac.new(self._secret, msg, hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, (_, exp, _) in self._issued.items() if exp < now]
        for tok in expired:
            self._issued.pop(tok, None)
        if len(self._issued) >= self._max_cached:
            # Evict oldest by expiry
            by_exp = sorted(self._issued.items(), key=lambda kv: kv[1][1])
            for tok, _ in by_exp[: len(self._issued) - self._max_cached + 1]:
                self._issued.pop(tok, None)

    def mint(
        self,
        sha256: str,
        peer_node_id: str,
        ttl: Optional[float] = None,
    ) -> Tuple[str, float]:
        """Mint a capability token bound to `(sha256, exp, peer_node_id)`."""
        if not isinstance(sha256, str) or not _SHA256_RE.match(sha256):
            raise ValueError("sha256 must be a 64-character lowercase hex digest")
        if not isinstance(peer_node_id, str) or not peer_node_id:
            raise ValueError("peer_node_id must be a non-empty string")
        now = time.time()
        ttl_secs = self._default_ttl if ttl is None else float(ttl)
        exp_int = int(now + ttl_secs)
        mac = self._compute_mac(sha256, exp_int, peer_node_id)
        token = f"{mac}.{exp_int}"
        with self._lock:
            self._prune_locked(now)
            self._issued[token] = (sha256, exp_int, peer_node_id)
        return token, float(exp_int)

    def verify(self, token: str, sha256: str) -> Optional[str]:
        """Verify `token` for `sha256`; returns bound `peer_node_id` or None."""
        if not isinstance(token, str) or not isinstance(sha256, str):
            return None
        parts = token.split(".")
        if len(parts) != 2:
            return None
        mac_str, exp_str = parts
        if not mac_str or not exp_str.isdigit():
            return None
        exp_int = int(exp_str)
        now = time.time()
        if now > exp_int:
            return None

        with self._lock:
            entry = self._issued.get(token)
        if entry is None:
            return None
        bound_sha256, bound_exp, peer_node_id = entry
        if bound_sha256 != sha256 or bound_exp != exp_int:
            return None
        expected_mac = self._compute_mac(sha256, exp_int, peer_node_id)
        if not hmac.compare_digest(mac_str, expected_mac):
            return None
        return peer_node_id


DEFAULT_MAX_RATE_LIMIT_BUCKETS = 1024


class PeerFailureRateLimiter:
    """Bounded per-peer sliding-window failure rate limiter.

    Tracks failed attempts independently per peer key so a single misbehaving
    peer cannot lock out other peers or local admin commands, while capping
    tracked buckets to prevent unbounded memory growth under ephemeral-peer
    floods.
    """

    def __init__(
        self,
        max_failures: int = 20,
        window_secs: float = 60.0,
        max_buckets: int = DEFAULT_MAX_RATE_LIMIT_BUCKETS,
    ):
        self._max = max_failures
        self._window = float(window_secs)
        self._max_buckets = max(1, int(max_buckets))
        self._buckets: "OrderedDict[str, Deque[float]]" = OrderedDict()

    @property
    def bucket_count(self) -> int:
        """Number of currently tracked peer buckets."""
        return len(self._buckets)

    def _prune_bucket(self, key: str, now: float) -> Optional[Deque[float]]:
        bucket = self._buckets.get(key)
        if bucket is None:
            return None
        cutoff = now - self._window
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if not bucket:
            self._buckets.pop(key, None)
            return None
        return bucket

    def _evict_if_full(self, now: float) -> None:
        if len(self._buckets) < self._max_buckets:
            return
        cutoff = now - self._window
        expired_keys = []
        for k, q in self._buckets.items():
            while q and q[0] < cutoff:
                q.popleft()
            if not q:
                expired_keys.append(k)
        for k in expired_keys:
            self._buckets.pop(k, None)
        while len(self._buckets) >= self._max_buckets:
            self._buckets.popitem(last=False)

    def is_allowed(self, key: str) -> bool:
        """Return whether `key` is currently below the failure limit."""
        if self._max <= 0:
            return False
        now = time.monotonic()
        bucket = self._prune_bucket(key, now)
        return bucket is None or len(bucket) < self._max

    def record_failure(self, key: str) -> None:
        """Record a failed attempt for `key` within the sliding window."""
        if self._max <= 0:
            return
        now = time.monotonic()
        bucket = self._prune_bucket(key, now)
        if bucket is None:
            self._evict_if_full(now)
            bucket = deque(maxlen=self._max)
            self._buckets[key] = bucket
        else:
            self._buckets.move_to_end(key)
        bucket.append(now)
