"""Hardened streaming download and local caching for `TrainJobSpec.labels_url`.

Security invariants (H1 remediation):
- HTTPS-only by default (explicit `_allow_unsafe_localhost=True` reserved for
  local unit-test fixtures only).
- Default domain allowlist (`slp.sh`, `data.slp.sh`, `staging.slp.sh`,
  `staging-data.slp.sh`, `*.r2.cloudflarestorage.com`), extensible via
  `allowed_domains`, `$SLEAP_CONNECT_ALLOW_LABELS_DOMAINS`, or
  `/etc/sleap-connect/policy.toml`. Checked on initial URL AND every redirect.
- DNS-pinning `aiohttp` resolver (`_GlobalOnlyResolver`) rejecting ALL
  non-global IPs (loopback, RFC1918 private, link-local/IMDS `169.254.169.254`,
  multicast, unspecified, reserved, IPv4-mapped IPv6) on every redirect hop.
- Hard `max_bytes` download ceiling (default 10 GiB), finite total timeout
  (default 30 min), `auto_decompress=False` (prevents gzip bombs), and LRU
  disk-quota eviction on `cache_dir` (default 20 GiB).
- Cache lives strictly outside `runs_dir` (`<data_dir>/url_cache`).
- Requests carrying auth/non-safe headers NEVER read from or write to the
  shared URL cache (downloads go to a private per-job file instead).
- Cross-origin redirects strip ALL headers except an explicit safe allowlist
  (`Accept`, `If-None-Match`, `If-Modified-Since`).
- `redact_labels_url()` strips query strings, fragments, and userinfo before
  persisting or returning URLs in `jobs.sqlite` / `jobs.status`.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import ipaddress
import json
import os
import socket
import time
from pathlib import Path
from typing import Awaitable, Callable, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urljoin, urlparse, urlunparse

import aiohttp
from aiohttp.abc import AbstractResolver, ResolveResult

from sleap_connect.config import load_policy
from sleap_connect.protocol_v1.errors import JOB_SPEC_INVALID, ProtocolError
from sleap_connect.protocol_v1.security import atomic_write_secret, ensure_dir_0700

URL_CACHE_DIR_NAME = "url_cache"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_MAX_REDIRECTS = 10
_PROGRESS_INTERVAL_SECS = 2.0
_PROGRESS_MIN_DELTA_BYTES = 25 * 1024 * 1024  # 25 MiB

DEFAULT_MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024 * 1024  # 10 GiB
DEFAULT_CACHE_QUOTA_BYTES = 20 * 1024 * 1024 * 1024  # 20 GiB
DEFAULT_TOTAL_TIMEOUT_SECS = 1800.0  # 30 minutes

DEFAULT_ALLOWED_LABELS_DOMAINS: tuple[str, ...] = (
    "slp.sh",
    "data.slp.sh",
    "staging.slp.sh",
    "staging-data.slp.sh",
    "*.r2.cloudflarestorage.com",
)

# Headers allowed to survive cross-origin redirects (strict allowlist).
_CROSS_ORIGIN_SAFE_HEADERS = frozenset(
    {"accept", "if-none-match", "if-modified-since"}
)
# Headers considered non-sensitive for cache sharing (anything else disables shared cache).
_CACHE_SAFE_HEADERS = frozenset({"accept", "if-none-match", "if-modified-since"})


def _is_global_ip(raw_ip: str) -> bool:
    """Return True iff `raw_ip` is a globally routable unicast IP address."""
    try:
        ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_unspecified
        and not ip.is_reserved
    )


def _effective_allowed_domains(
    extra_domains: Optional[Sequence[str]] = None,
) -> List[str]:
    """Merge default allowlist, IT policy, env var, and caller-provided domains."""
    patterns: List[str] = list(DEFAULT_ALLOWED_LABELS_DOMAINS)
    policy = load_policy()
    if policy.allow_labels_domains:
        patterns.extend(policy.allow_labels_domains)
    env_raw = os.environ.get("SLEAP_CONNECT_ALLOW_LABELS_DOMAINS", "").strip()
    if env_raw:
        patterns.extend(d.strip().lower() for d in env_raw.split(",") if d.strip())
    if extra_domains:
        patterns.extend(d.strip().lower() for d in extra_domains if d.strip())
    # Deduplicate preserving order
    seen = set()
    out: List[str] = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _host_matches_allowlist(host: str, patterns: Iterable[str]) -> bool:
    host_l = host.lower().rstrip(".")
    for pat in patterns:
        pat_l = pat.lower().rstrip(".")
        if not pat_l:
            continue
        if pat_l.startswith("*."):
            suffix = pat_l[1:]  # ".r2.cloudflarestorage.com"
            if host_l.endswith(suffix) and len(host_l) > len(suffix):
                return True
        elif "*" in pat_l:
            if fnmatch.fnmatchcase(host_l, pat_l):
                return True
        elif host_l == pat_l:
            return True
    return False


def _has_private_headers(headers: Optional[Dict[str, str]]) -> bool:
    if not headers:
        return False
    return any(k.lower() not in _CACHE_SAFE_HEADERS for k in headers)


def redact_labels_url(url: str) -> str:
    """Strip query string, fragment, and userinfo while preserving scheme/host/path."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    return urlunparse((parsed.scheme, netloc, parsed.path or "/", "", "", ""))


def validate_labels_url(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    *,
    allowed_domains: Optional[Sequence[str]] = None,
    _allow_unsafe_localhost: bool = False,
) -> None:
    """Validate `labels_url` and optional `labels_url_headers` before queuing/fetching.

    Raises:
        ProtocolError(JOB_SPEC_INVALID): if the scheme, hostname, IP literal,
            domain allowlist, or headers fail validation.
    """
    if not isinstance(url, str) or not url.strip():
        raise ProtocolError(JOB_SPEC_INVALID, "labels_url must be a non-empty URL")
    cleaned = url.strip()
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ProtocolError(
            JOB_SPEC_INVALID, "labels_url contains invalid control characters"
        )
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if parsed.username is not None or parsed.password is not None:
        raise ProtocolError(
            JOB_SPEC_INVALID, "labels_url must not contain embedded userinfo"
        )

    if not host:
        raise ProtocolError(
            JOB_SPEC_INVALID, "labels_url must include a valid hostname"
        )

    if _allow_unsafe_localhost:
        if scheme not in ("http", "https"):
            raise ProtocolError(
                JOB_SPEC_INVALID,
                f"labels_url must be http:// or https:// (got {scheme or 'missing'})",
            )
    else:
        if scheme != "https":
            raise ProtocolError(
                JOB_SPEC_INVALID,
                f"labels_url must use https:// (got {scheme or 'missing scheme'})",
            )

        # Reject IP literals unless global AND explicitly allowlisted (never private/IMDS).
        try:
            ipaddress.ip_address(host.strip("[]"))
            is_ip_literal = True
        except ValueError:
            is_ip_literal = False
        if is_ip_literal and not _is_global_ip(host.strip("[]")):
            raise ProtocolError(
                JOB_SPEC_INVALID,
                f"labels_url cannot target non-global IP address {host!r}",
            )

        effective_domains = _effective_allowed_domains(allowed_domains)
        if not _host_matches_allowlist(host, effective_domains):
            raise ProtocolError(
                JOB_SPEC_INVALID,
                f"labels_url host {host!r} is not in allowed domains. "
                "Start the worker with --allow-labels-domain to permit additional hosts.",
            )

    if headers is not None:
        if not isinstance(headers, dict):
            raise ProtocolError(
                JOB_SPEC_INVALID, "labels_url_headers must be a mapping of strings"
            )
        for k, v in headers.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ProtocolError(
                    JOB_SPEC_INVALID,
                    "labels_url_headers keys and values must be strings",
                )
            if not k.strip() or any(c in k or c in v for c in ("\r", "\n", "\x00")):
                raise ProtocolError(
                    JOB_SPEC_INVALID, "labels_url_headers contains invalid characters"
                )


class _GlobalOnlyResolver(AbstractResolver):
    """DNS-pinning aiohttp resolver that rejects all non-global IP addresses.

    Pins the validated IP directly into `ResolveResult` so aiohttp connects to
    the exact IP we checked (mitigating DNS rebinding TOCTOU).
    """

    def __init__(self, *, allow_unsafe_localhost: bool = False):
        self._allow_unsafe_localhost = allow_unsafe_localhost

    async def resolve(
        self, host: str, port: int = 0, family: int = socket.AF_UNSPEC
    ) -> List[ResolveResult]:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(
            host,
            port,
            family=family,
            type=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
        )
        results: List[ResolveResult] = []
        rejected: List[str] = []
        for fam, socktype, proto, canonname, sockaddr in infos:
            ip_str = sockaddr[0]
            if not self._allow_unsafe_localhost and not _is_global_ip(ip_str):
                rejected.append(ip_str)
                continue
            results.append(
                {
                    "hostname": host,
                    "host": ip_str,
                    "port": sockaddr[1],
                    "family": fam,
                    "proto": proto,
                    "flags": socket.AI_NUMERICHOST,
                }
            )
        if not results:
            if rejected:
                raise ProtocolError(
                    JOB_SPEC_INVALID,
                    f"Blocked labels_url resolution of {host!r} to non-global IP(s)",
                )
            raise OSError(f"Could not resolve host {host!r}")
        return results

    async def close(self) -> None:
        return None


def sanitize_url_for_log(url: str) -> str:
    """Return `host/path` without query string, fragment, or userinfo."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    path = parsed.path or "/"
    return f"{host}{path}" if host else url


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _origin(url: str) -> tuple:
    p = urlparse(url)
    scheme = p.scheme.lower()
    default_port = 443 if scheme == "https" else 80
    return (scheme, (p.hostname or "").lower(), p.port or default_port)


def cache_paths_for_url(cache_dir: Path, url: str) -> tuple[Path, Path]:
    """Return `(slp_path, meta_path)` inside `cache_dir` for `url`."""
    parsed = urlparse(url)
    key_url = parsed._replace(fragment="").geturl()
    digest = hashlib.sha256(key_url.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{digest}.slp", cache_dir / f"{digest}.meta.json"


def _read_meta(meta_path: Path) -> Dict[str, object]:
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_meta(meta_path: Path, meta: Dict[str, object]) -> None:
    atomic_write_secret(meta_path, json.dumps(meta, indent=2), mode=0o600)


def _evict_cache_lru(cache_dir: Path, quota_bytes: int, preserve: Optional[Path] = None) -> None:
    """Evict oldest cached `.slp` files until `cache_dir` is within `quota_bytes`."""
    if quota_bytes <= 0 or not cache_dir.is_dir():
        return
    entries = []
    total = 0
    for p in cache_dir.glob("*.slp"):
        try:
            st = p.stat()
        except OSError:
            continue
        total += st.st_size
        entries.append((st.st_mtime, st.st_size, p))
    if total <= quota_bytes:
        return
    entries.sort(key=lambda item: item[0])  # oldest mtime first
    for _, size, p in entries:
        if total <= quota_bytes:
            break
        if preserve is not None and p == preserve:
            continue
        try:
            p.unlink(missing_ok=True)
            p.with_suffix(".meta.json").unlink(missing_ok=True)
            total -= size
        except OSError:
            continue


def _max_bytes_from_env(explicit: Optional[int]) -> int:
    if explicit is not None:
        return explicit
    raw = os.environ.get("SLEAP_CONNECT_MAX_LABELS_BYTES", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_MAX_DOWNLOAD_BYTES


class LabelsDownloadCanceled(Exception):
    """Raised when a job is canceled while downloading `labels_url`."""


async def fetch_labels_url(
    url: str,
    cache_dir: Path,
    *,
    job_id: str,
    headers: Optional[Dict[str, str]] = None,
    on_progress: Optional[Callable[[str], Awaitable[None]]] = None,
    is_canceled: Optional[Callable[[], bool]] = None,
    session: Optional[aiohttp.ClientSession] = None,
    allowed_domains: Optional[Sequence[str]] = None,
    max_bytes: Optional[int] = None,
    total_timeout: float = DEFAULT_TOTAL_TIMEOUT_SECS,
    cache_quota_bytes: int = DEFAULT_CACHE_QUOTA_BYTES,
    private_dest: Optional[Path] = None,
    _allow_unsafe_localhost: bool = False,
) -> Path:
    """Download `url` safely with SSRF DNS-pinning, size/timeout caps, and isolated caching.

    When non-safe headers (e.g. `Authorization` or `Cookie`) are present, the
    shared URL cache is completely bypassed (neither read nor written) and the
    download is saved to `private_dest` (or a job-private path) instead.
    """
    validate_labels_url(
        url,
        headers,
        allowed_domains=allowed_domains,
        _allow_unsafe_localhost=_allow_unsafe_localhost,
    )
    ensure_dir_0700(cache_dir)
    effective_max_bytes = _max_bytes_from_env(max_bytes)
    use_shared_cache = not _has_private_headers(headers)

    if use_shared_cache:
        dest, meta_path = cache_paths_for_url(cache_dir, url)
    else:
        dest = (
            Path(private_dest)
            if private_dest is not None
            else (cache_dir / f"private_{job_id}.slp")
        )
        ensure_dir_0700(dest.parent)
        meta_path = None

    display = sanitize_url_for_log(url)

    cache_valid = False
    cached_size: Optional[int] = None
    cached_etag: Optional[str] = None
    cached_last_mod: Optional[str] = None
    if use_shared_cache and meta_path is not None and dest.is_file():
        existing_meta = _read_meta(meta_path)
        cached_size = dest.stat().st_size
        cached_etag = (
            existing_meta.get("etag")
            if isinstance(existing_meta.get("etag"), str)
            else None
        )
        cached_last_mod = (
            existing_meta.get("last_modified")
            if isinstance(existing_meta.get("last_modified"), str)
            else None
        )
        cached_expected_size = (
            existing_meta.get("content_length")
            if isinstance(existing_meta.get("content_length"), int)
            else None
        )
        cache_valid = (
            cached_size > 0
            and (cached_expected_size is None or cached_expected_size == cached_size)
        )

    owns_session = session is None
    if session is None:
        resolver = _GlobalOnlyResolver(
            allow_unsafe_localhost=_allow_unsafe_localhost
        )
        connector = aiohttp.TCPConnector(
            resolver=resolver,
            use_dns_cache=False,
        )
        timeout = aiohttp.ClientTimeout(
            total=total_timeout, sock_connect=30, sock_read=120
        )
        session = aiohttp.ClientSession(connector=connector, timeout=timeout)

    part_path = dest.parent / f"{dest.stem}.{job_id}.part"
    try:
        req_url = url.strip()
        req_headers: Dict[str, str] = dict(headers or {})
        if cache_valid:
            if cached_etag:
                req_headers.setdefault("If-None-Match", cached_etag)
            elif cached_last_mod:
                req_headers.setdefault("If-Modified-Since", cached_last_mod)

        origin_initial = _origin(req_url)
        resp: Optional[aiohttp.ClientResponse] = None
        for _ in range(_MAX_REDIRECTS + 1):
            if is_canceled and is_canceled():
                raise LabelsDownloadCanceled("Download canceled")
            if _origin(req_url) != origin_initial:
                # Strict allowlist cross-origin: strip Authorization, Cookie,
                # Metadata-Flavor, and any other custom headers.
                current_headers = {
                    k: v
                    for k, v in req_headers.items()
                    if k.lower() in _CROSS_ORIGIN_SAFE_HEADERS
                }
            else:
                current_headers = dict(req_headers)
            resp = await session.get(
                req_url,
                headers=current_headers,
                allow_redirects=False,
                auto_decompress=False,
            )
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                await resp.release()
                if not loc:
                    raise RuntimeError(
                        f"Redirect ({resp.status}) without Location header from {display}"
                    )
                next_url = urljoin(req_url, loc)
                validate_labels_url(
                    next_url,
                    allowed_domains=allowed_domains,
                    _allow_unsafe_localhost=_allow_unsafe_localhost,
                )
                req_url = next_url
                continue
            break
        else:
            raise RuntimeError(f"Too many redirects downloading {display}")

        assert resp is not None
        try:
            if resp.status == 304 and cache_valid:
                try:
                    os.utime(dest, None)
                except OSError:
                    pass
                if on_progress:
                    await on_progress(
                        f"[sleap-connect] Using cached labels from {display} ({_format_bytes(cached_size or 0)})"
                    )
                return dest

            if resp.status >= 400:
                raise RuntimeError(
                    f"Failed to download labels from {display} (HTTP {resp.status})"
                )

            content_length_raw = resp.headers.get("Content-Length")
            total_bytes: Optional[int] = None
            if content_length_raw and content_length_raw.isdigit():
                total_bytes = int(content_length_raw)
                if total_bytes > effective_max_bytes:
                    raise RuntimeError(
                        f"Labels file at {display} ({_format_bytes(total_bytes)}) "
                        f"exceeds maximum allowed size ({_format_bytes(effective_max_bytes)})"
                    )

            etag = resp.headers.get("ETag")
            last_mod = resp.headers.get("Last-Modified")

            if (
                cache_valid
                and etag
                and cached_etag == etag
                and (total_bytes is None or total_bytes == cached_size)
            ):
                try:
                    os.utime(dest, None)
                except OSError:
                    pass
                if on_progress:
                    await on_progress(
                        f"[sleap-connect] Using cached labels from {display} ({_format_bytes(cached_size or 0)})"
                    )
                return dest

            if on_progress:
                size_note = f" ({_format_bytes(total_bytes)})" if total_bytes else ""
                await on_progress(
                    f"[sleap-connect] Downloading labels from {display}{size_note}..."
                )

            written = 0
            last_report_time = time.monotonic()
            last_report_bytes = 0
            flags = os.O_CREAT | os.O_TRUNC | os.O_WRONLY
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(str(part_path), flags, 0o600)
            with os.fdopen(fd, "wb") as f:
                async for chunk in resp.content.iter_chunked(_CHUNK_BYTES):
                    if is_canceled and is_canceled():
                        raise LabelsDownloadCanceled("Download canceled")
                    written += len(chunk)
                    if written > effective_max_bytes:
                        raise RuntimeError(
                            f"Download from {display} exceeded maximum allowed size "
                            f"({_format_bytes(effective_max_bytes)})"
                        )
                    await asyncio.to_thread(f.write, chunk)
                    now = time.monotonic()
                    if on_progress and (
                        now - last_report_time >= _PROGRESS_INTERVAL_SECS
                        or written - last_report_bytes >= _PROGRESS_MIN_DELTA_BYTES
                    ):
                        if total_bytes and total_bytes > 0:
                            pct = min(100, int((written * 100) / total_bytes))
                            await on_progress(
                                f"[sleap-connect] Downloading labels: {_format_bytes(written)} / {_format_bytes(total_bytes)} ({pct}%)"
                            )
                        else:
                            await on_progress(
                                f"[sleap-connect] Downloading labels: {_format_bytes(written)}"
                            )
                        last_report_time = now
                        last_report_bytes = written

            if written == 0:
                raise RuntimeError(f"Downloaded empty labels file from {display}")
            if total_bytes is not None and written != total_bytes:
                raise RuntimeError(
                    f"Incomplete download from {display}: got {written} of {total_bytes} bytes"
                )

            os.replace(part_path, dest)
            if use_shared_cache and meta_path is not None:
                _write_meta(
                    meta_path,
                    {
                        "etag": etag,
                        "last_modified": last_mod,
                        "content_length": written,
                        "fetched_at": int(time.time()),
                    },
                )
                await asyncio.to_thread(
                    _evict_cache_lru, cache_dir, cache_quota_bytes, dest
                )
            if on_progress:
                await on_progress(
                    f"[sleap-connect] Downloaded labels ({_format_bytes(written)})"
                )
            return dest
        finally:
            await resp.release()
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        if owns_session:
            await session.close()
