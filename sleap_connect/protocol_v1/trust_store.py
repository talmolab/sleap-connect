"""Persisted record of the devices paired with this worker.

Uses SQLite `PRAGMA data_version` (M4 remediation) so revocations take effect
immediately even when a write occurs within the same filesystem mtime tick
(e.g. NFS or Windows coarse mtime resolution).
"""

import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple, Union

from sleap_connect.protocol_v1.security import ensure_dir_0700, restrict_file_0600

DEFAULT_TRUST_STORE_PATH = Path.home() / ".sleap-connect" / "protocol_v1_devices.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS paired_devices (
    node_id TEXT PRIMARY KEY,
    name TEXT,
    platform TEXT,
    app_version TEXT,
    paired_at REAL,
    last_seen_at REAL
);
"""

_MAX_NAME_LEN = 120


@dataclass
class PairedDevice:
    """A device paired with this worker."""

    node_id: str
    name: Optional[str]
    platform: Optional[str]
    app_version: Optional[str]
    paired_at: Optional[float]
    last_seen_at: Optional[float]

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "platform": self.platform,
            "app_version": self.app_version,
            "paired_at": self.paired_at,
            "last_seen_at": self.last_seen_at,
        }


def _text(agent: dict, key: str, limit: int) -> Optional[str]:
    value = agent.get(key)
    if not isinstance(value, str):
        return None
    return value.strip()[:limit] or None


def _agent_fields(agent: Optional[dict]) -> tuple:
    agent = agent or {}
    return (
        _text(agent, "device_name", _MAX_NAME_LEN),
        _text(agent, "platform", 32),
        _text(agent, "version", 64),
    )


class TrustStore:
    """The devices paired with this worker, in SQLite."""

    def __init__(
        self,
        path: Union[str, Path] = DEFAULT_TRUST_STORE_PATH,
        legacy_json_path: Optional[Union[str, Path]] = None,
    ):
        self._path = Path(path)
        self._lock = threading.Lock()
        self._cached_ids: Set[str] = set()
        self._cached_key: Optional[Tuple[int, int]] = None  # (data_version, ino)
        self._cache_conn: Optional[sqlite3.Connection] = None

        ensure_dir_0700(self._path.parent)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
        restrict_file_0600(self._path)
        if legacy_json_path is not None:
            self._import_legacy(Path(legacy_json_path))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def _get_cache_conn_locked(self, ino: int) -> sqlite3.Connection:
        if self._cache_conn is not None and (
            self._cached_key is None or self._cached_key[1] == ino
        ):
            return self._cache_conn
        if self._cache_conn is not None:
            try:
                self._cache_conn.close()
            except sqlite3.Error:
                pass
        conn = sqlite3.connect(self._path, timeout=5, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        self._cache_conn = conn
        self._cached_key = None
        return conn

    def close(self) -> None:
        """Close the internal cached-read connection if open."""
        with self._lock:
            if self._cache_conn is not None:
                try:
                    self._cache_conn.close()
                except sqlite3.Error:
                    pass
                self._cache_conn = None
                self._cached_key = None

    def _import_legacy(self, json_path: Path) -> None:
        if not json_path.exists():
            return
        try:
            node_ids = json.loads(json_path.read_text(encoding="utf-8")).get(
                "trusted_node_ids", []
            )
        except (OSError, ValueError):
            return
        with closing(self._connect()) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO paired_devices (node_id) VALUES (?)",
                [(n,) for n in node_ids if isinstance(n, str)],
            )
        json_path.rename(json_path.with_name(json_path.name + ".imported"))

    def is_trusted(self, node_id: str) -> bool:
        """Check whether `node_id` has been paired with this worker."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT 1 FROM paired_devices WHERE node_id = ?", (node_id,)
            ).fetchone()
        return row is not None

    def is_trusted_cached(self, node_id: Optional[str]) -> bool:
        """Fast revocation-safe trust check keyed on SQLite `PRAGMA data_version`."""
        if node_id is None:
            return False
        with self._lock:
            try:
                st = os.stat(self._path)
                conn = self._get_cache_conn_locked(st.st_ino)
                version = conn.execute("PRAGMA data_version").fetchone()[0]
                key = (int(version), st.st_ino)
                if key != self._cached_key:
                    rows = conn.execute(
                        "SELECT node_id FROM paired_devices"
                    ).fetchall()
                    self._cached_ids = {r["node_id"] for r in rows}
                    self._cached_key = key
            except (OSError, sqlite3.Error):
                self._cached_key = None
                if self._cache_conn is not None:
                    try:
                        self._cache_conn.close()
                    except sqlite3.Error:
                        pass
                    self._cache_conn = None
                return False
            return node_id in self._cached_ids

    def remove(self, node_ids: Iterable[str]) -> int:
        """Unpair these devices. Returns how many were paired."""
        ids = list(node_ids)
        with closing(self._connect()) as db, db:
            removed = db.executemany(
                "DELETE FROM paired_devices WHERE node_id = ?", [(n,) for n in ids]
            ).rowcount
        with self._lock:
            self._cached_key = None
        return removed

    def remove_all(self) -> int:
        """Unpair every device. Returns how many there were."""
        with closing(self._connect()) as db, db:
            removed = db.execute("DELETE FROM paired_devices").rowcount
        with self._lock:
            self._cached_key = None
        return removed

    def add_trusted(self, node_id: str, agent: Optional[dict] = None) -> None:
        """Pair `node_id` (idempotent), recording what its hello reported."""
        now = time.time()
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO paired_devices (node_id, paired_at, last_seen_at) "
                "VALUES (?, ?, ?) ON CONFLICT(node_id) DO NOTHING",
                (node_id, now, now),
            )
        self.record_seen(node_id, agent)
        with self._lock:
            self._cached_key = None

    def record_seen(self, node_id: str, agent: Optional[dict] = None) -> None:
        """Mark `node_id` seen now, with the name/platform/version it reports."""
        name, platform, version = _agent_fields(agent)
        with closing(self._connect()) as db, db:
            db.execute(
                """
                UPDATE paired_devices SET
                    last_seen_at = ?,
                    name = COALESCE(?, name),
                    platform = COALESCE(?, platform),
                    app_version = COALESCE(?, app_version)
                WHERE node_id = ?
                """,
                (time.time(), name, platform, version, node_id),
            )

    def list_trusted(self) -> Set[str]:
        """Return the paired node_ids."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT node_id FROM paired_devices").fetchall()
        return {r["node_id"] for r in rows}

    def list_devices(self) -> List[PairedDevice]:
        """Every paired device, most recently seen first."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM paired_devices "
                "ORDER BY last_seen_at IS NULL, last_seen_at DESC"
            ).fetchall()
        return [
            PairedDevice(
                node_id=r["node_id"],
                name=r["name"],
                platform=r["platform"],
                app_version=r["app_version"],
                paired_at=r["paired_at"],
                last_seen_at=r["last_seen_at"],
            )
            for r in rows
        ]
