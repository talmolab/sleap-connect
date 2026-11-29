"""Minimal configuration and enterprise IT policy loading for sleap-connect.

This module intentionally does NOT load configuration files from the current
working directory (which would allow an untrusted project folder to hijack
worker settings). System administrators can enforce host-wide defaults via
`/etc/sleap-connect/policy.toml` (or `$SLEAP_CONNECT_POLICY_PATH`).
"""

import logging
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

DEFAULT_POLICY_PATH = Path("/etc/sleap-connect/policy.toml")


@dataclass
class MountConfig:
    """Configuration for a single filesystem mount point.

    Attributes:
        path: Absolute path to the mount point directory.
        label: Human-readable display name for the mount.
    """

    path: str
    label: str

    def __post_init__(self):
        """Validate mount configuration after initialization."""
        if not self.path:
            raise ValueError("Mount path cannot be empty")
        if not self.label:
            raise ValueError("Mount label cannot be empty")

    def validate(self) -> bool:
        """Validate that the mount path exists and is a directory.

        Returns:
            True if valid, False otherwise.
        """
        mount_path = Path(self.path)
        if not mount_path.exists():
            logger.warning("Mount path does not exist: %s", self.path)
            return False
        if not mount_path.is_dir():
            logger.warning("Mount path is not a directory: %s", self.path)
            return False
        return True


@dataclass(frozen=True)
class PolicyConfig:
    """Enterprise / university IT policy loaded from `/etc/sleap-connect/policy.toml`.

    Attributes:
        disable_relay: If True, forbid relay connections (even under `--remote`).
        relay_urls: Optional list of permitted/pinned relay URLs.
        max_idle_timeout_secs: Optional maximum idle timeout in seconds.
        allow_labels_domains: Optional extra allowed hostnames/patterns for `labels_url`.
    """

    disable_relay: bool = False
    relay_urls: Optional[List[str]] = None
    max_idle_timeout_secs: Optional[float] = None
    allow_labels_domains: Optional[List[str]] = None


def load_policy(path: Optional[Path] = None) -> PolicyConfig:
    """Load optional IT policy from `/etc/sleap-connect/policy.toml` and env vars.

    Env `SLEAP_CONNECT_DISABLE_RELAY=1` always enables `disable_relay=True`.
    Missing or unreadable policy files return defaults (missing is normal;
    malformed policy files log a warning and fail safe on `disable_relay` if
    partially set).
    """
    env_disable = os.environ.get("SLEAP_CONNECT_DISABLE_RELAY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    policy_path = path
    if policy_path is None:
        env_path = os.environ.get("SLEAP_CONNECT_POLICY_PATH")
        policy_path = Path(env_path) if env_path else DEFAULT_POLICY_PATH

    data: dict = {}
    if policy_path.is_file():
        try:
            with open(policy_path, "rb") as f:
                loaded = tomllib.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, tomllib.TOMLDecodeError) as e:
            logger.warning("Failed to parse policy file %s: %s", policy_path, e)

    disable_relay = env_disable or bool(data.get("disable_relay", False))

    raw_relays = data.get("relay_urls")
    relay_urls: Optional[List[str]] = None
    if isinstance(raw_relays, list) and all(isinstance(u, str) for u in raw_relays):
        cleaned = [u.strip() for u in raw_relays if u.strip()]
        if cleaned:
            relay_urls = cleaned

    raw_idle = data.get("max_idle_timeout_secs")
    max_idle_timeout_secs: Optional[float] = None
    if (
        isinstance(raw_idle, (int, float))
        and not isinstance(raw_idle, bool)
        and raw_idle > 0
    ):
        max_idle_timeout_secs = float(raw_idle)

    raw_domains = data.get("allow_labels_domains")
    allow_labels_domains: Optional[List[str]] = None
    if isinstance(raw_domains, list) and all(isinstance(d, str) for d in raw_domains):
        cleaned_domains = [d.strip().lower() for d in raw_domains if d.strip()]
        if cleaned_domains:
            allow_labels_domains = cleaned_domains

    return PolicyConfig(
        disable_relay=disable_relay,
        relay_urls=relay_urls,
        max_idle_timeout_secs=max_idle_timeout_secs,
        allow_labels_domains=allow_labels_domains,
    )
