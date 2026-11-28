"""Streaming download and local caching for `TrainJobSpec.labels_url`.

When a client opens a `.pkg.slp` directly from a URL (e.g. SLEAP Share / `slp.sh`),
the worker downloads the file directly into `<runs_dir>/_url_cache/` in 1 MiB
chunks instead of forcing the browser to buffer and base64-encode gigabytes
inline inside `jobs.submit`.

Security and reliability invariants:
- Only `http://` and `https://` URLs are allowed (never `file://` or custom schemes).
- Optional request headers (e.g. `Authorization: Bearer ...` for private SLEAP Share
  datasets) are validated against CR/LF injection, stripped on cross-origin redirects,
  and never written to SQLite, logs, or cache metadata.
- Downloads stream to a temporary `.part` file and atomically replace the cache entry
  on success; cancel/error cleans up the `.part` file.
- Cached files are revalidated with `If-None-Match` (ETag) / `If-Modified-Since` so
  multi-model pipelines and repeat runs on the same URL reuse the local copy without
  re-downloading gigabytes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Awaitable, Callable, Dict, Optional
from urllib.parse import urljoin, urlparse

import aiohttp

from sleap_connect.protocol_v1.errors import JOB_SPEC_INVALID, ProtocolError

URL_CACHE_DIR_NAME = "_url_cache"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_MAX_REDIRECTS = 10
_PROGRESS_INTERVAL_SECS = 2.0
_PROGRESS_MIN_DELTA_BYTES = 25 * 1024 * 1024  # 25 MiB
_ALLOWED_SCHEMES = {"http", "https"}


def validate_labels_url(url: str, headers: Optional[Dict[str, str]] = None) -> None:
    """Validate `labels_url` and optional `labels_url_headers` before queuing a job.

    Raises:
        ProtocolError(JOB_SPEC_INVALID): if the URL scheme/host is invalid or any
            header contains control characters.
    """
    if not isinstance(url, str) or not url.strip():
        raise ProtocolError(JOB_SPEC_INVALID, "labels_url must be a non-empty URL")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ProtocolError(
            JOB_SPEC_INVALID,
            f"labels_url must be an http:// or https:// URL (got {parsed.scheme or 'missing scheme'})",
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
    # Hash the canonical URL without fragment; never include headers/tokens.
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
    tmp = meta_path.with_suffix(".meta.tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, meta_path)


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
) -> Path:
    """Download `url` to `cache_dir` (or reuse a validated cached copy) and return its path.

    Streams in 1 MiB chunks directly to disk so multi-GB `.pkg.slp` files never
    sit in RAM. Handles redirects manually so sensitive headers (`Authorization`)
    are stripped if a redirect crosses origins (e.g. `slp.sh` -> presigned R2).
    """
    validate_labels_url(url, headers)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest, meta_path = cache_paths_for_url(cache_dir, url)
    display = sanitize_url_for_log(url)

    existing_meta = _read_meta(meta_path) if dest.is_file() else {}
    cached_size = dest.stat().st_size if dest.is_file() else None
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
        dest.is_file()
        and cached_size is not None
        and cached_size > 0
        and (cached_expected_size is None or cached_expected_size == cached_size)
    )

    owns_session = session is None
    if session is None:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120)
        session = aiohttp.ClientSession(timeout=timeout)

    part_path = cache_dir / f"{dest.stem}.{job_id}.part"
    try:
        req_url = url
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
            current_headers = dict(req_headers)
            if _origin(req_url) != origin_initial:
                # Never forward Authorization or Cookie across origins (e.g. R2 presigned URLs).
                current_headers = {
                    k: v
                    for k, v in current_headers.items()
                    if k.lower() not in ("authorization", "cookie")
                }
            resp = await session.get(
                req_url, headers=current_headers, allow_redirects=False
            )
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                await resp.release()
                if not loc:
                    raise RuntimeError(
                        f"Redirect ({resp.status}) without Location header from {display}"
                    )
                next_url = urljoin(req_url, loc)
                validate_labels_url(next_url)
                req_url = next_url
                continue
            break
        else:
            raise RuntimeError(f"Too many redirects downloading {display}")

        assert resp is not None
        try:
            if resp.status == 304 and cache_valid:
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
            etag = resp.headers.get("ETag")
            last_mod = resp.headers.get("Last-Modified")

            # Fallback cache hit if server doesn't honor conditional GET (no 304)
            # but returned matching ETag + Content-Length.
            if (
                cache_valid
                and etag
                and cached_etag == etag
                and (total_bytes is None or total_bytes == cached_size)
            ):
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
            with open(part_path, "wb") as f:
                async for chunk in resp.content.iter_chunked(_CHUNK_BYTES):
                    if is_canceled and is_canceled():
                        raise LabelsDownloadCanceled("Download canceled")
                    await asyncio.to_thread(f.write, chunk)
                    written += len(chunk)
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
            _write_meta(
                meta_path,
                {
                    "etag": etag,
                    "last_modified": last_mod,
                    "content_length": written,
                    "fetched_at": int(time.time()),
                },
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
