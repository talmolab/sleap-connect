# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0a0] - Unreleased

Pre-release for SLEAP 3.0: sleap-nn 0.4, sleap-io 0.10 and sleap-app 0.2.

### Breaking

- **Protocol 2 only.** Workers and apps must be upgraded together: 0.1 works with sleap-app 0.2 and doesn't talk to older sleap-app releases or to sleap-connect 0.0.8 and earlier. Signatures in `hello`, `auth.prove`, `pair.claim` and the `sleap2` invite are domain-separated. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **The WebSocket and result-download ports listen on loopback only** (`127.0.0.1` / `::1`), so there is no more LAN access at `ws://<worker>:9631`. Reach a worker from another machine with `serve --lan` / `--remote` (iroh) or an SSH tunnel. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **`serve` runs in the foreground and local-only by default** (loopback, iroh off). `--background` (`-d`) detaches; `--lan` and `--remote` turn iroh on. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **New relays.** `--remote` uses SLEAP's own iroh relays, `us.relay.sleap.ai` and `eu.relay.sleap.ai`, instead of the public n0 relays. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **The legacy workflow is removed:** the `sleap-connect legacy` commands and the old top-level names (accounts, rooms, `train` / `track`), the WebRTC signaling client, the dashboard, the TUI, GitHub login, and loading `sleap-rtc.toml` from the current folder. Dependencies `aiortc`, `boto3`, `jsonpickle`, `pyjwt`, `pyotp`, `pycrdt` and `textual` are gone. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Folders shared by `serve` are for that session only**; pass `--save-folders` or use `add-folder` to keep them. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **`serve` on a data folder that already has a worker no longer exits 0 having done nothing.** In a terminal it asks `[r] Reuse / [f] Stop & run foreground / [s] Stop & exit`; without one it exits 3 unless you pass `--reuse` or `--replace`. `--pair` still reuses the running worker, and reusing it from another folder says that folder isn't shared. `stop` (and `serve --stop`) exits 1 when no worker was running; `stop --all` skips workers registered by another host instead of aborting, and the Ctrl-C message names `jobs cancel`, not `jobs stop`. ([#130](https://github.com/talmolab/sleap-connect/pull/130))
- **The `nn` extra requires pre-releases** `sleap-nn[torch,backbones]>=0.4.0a0,<0.5.0` and `sleap-io>=0.10.0a0,<0.11.0`. ([#125](https://github.com/talmolab/sleap-connect/pull/125))

### Added

- **`sleap2` invite pairing:** `serve --pair sleap2...` (or `$SLEAP_CONNECT_PAIR`, `--pair-stdin`) pairs the worker with the app that made the invite, with nothing to copy back. The worker waits up to 2 min 30 s for you to click Approve in SLEAP, with a waiting line on stderr, including when `serve --pair` hands the invite to a worker that is already running. ([#125](https://github.com/talmolab/sleap-connect/pull/125), [#129](https://github.com/talmolab/sleap-connect/pull/129))
- **sleap-nn 0.4 parity** for training and inference options, including centroid-only `sleap-nn predict`, tracking and pretrained backbones; the `nn` extra bundles `[backbones]`. ([#125](https://github.com/talmolab/sleap-connect/pull/125))
- **`labels_url` downloads:** the worker fetches `.slp` / `.pkg.slp` packages from SLEAP Share (`slp.sh`) and allowed HTTPS hosts itself, with a cache and progress logs. HTTPS only, with an allowlist (`--allow-labels-domain`), size and time limits, and checks on every redirect. ([#125](https://github.com/talmolab/sleap-connect/pull/125), [#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Lifecycle options:** `--until-jobs-done` (the default with `--background`), `--idle-timeout`, `--max-lifetime`, `--persistent`, `--allow-remote-stop`; `--reuse` / `--replace` when a worker is already running. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **`serve --managed`** for SLEAP Desktop: a foreground worker the app runs and stops (`--parent-pid`), sharing only its `--share` folders, with a ready file, a GPU hold while the app runs its own job, plain one-line errors, and `--json` output for `status`, `pair`, `clients` and `stop`. `--no-auto-share-cwd` turns off sharing the current folder. Supersedes [#128](https://github.com/talmolab/sleap-connect/pull/128).
- **`sleap-connect stop`** as a top-level command, with `--all` and `--cancel-jobs`. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Clusters:** `serve --ephemeral` and `--worker-name` for multi-node jobs sharing one `$HOME`; `serve` reports when it detects SLURM, PBS, LSF, SGE, Run:ai or Kubernetes. ([#125](https://github.com/talmolab/sleap-connect/pull/125), [#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Relay options:** `--relay-url`, and `SLEAP_CONNECT_DISABLE_RELAY=1` or `/etc/sleap-connect/policy.toml` for IT policy. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **`serve --local-only`** for workers reached through an SSH tunnel or port forward ([#123](https://github.com/talmolab/sleap-connect/pull/123)); now the default.
- **`serve` prints a pairing code**, and `pair` warns when its code can't connect. ([#121](https://github.com/talmolab/sleap-connect/pull/121))

### Security

- Local CLI control (`jobs`, `stop`, invites) authenticates over loopback with a per-boot token instead of trusting the worker's own key over the network.
- WebSocket `Origin` allowlist, pre-auth frame and connection limits, and authenticated result downloads.
- Shared-folder jailing for frame previews, inference outputs and prediction paths; `~/.sleap-connect`, `~/.sleap-rtc`, `~/.ssh`, `~/.aws`, `~/.gnupg` and similar folders are never shared.
- Training configs with `hydra:`, `defaults:`, `_target_` or `${...}` interpolation are rejected, and jobs run with a scrubbed environment.

All in [#126](https://github.com/talmolab/sleap-connect/pull/126).

## [0.0.8] - 2026-11-04

First release with the new worker and first release as **`sleap-connect`** on PyPI ([release notes](https://github.com/talmolab/sleap-connect/releases/tag/v0.0.8)).

- Pair sleap-app with `sleap-connect serve` + `sleap-connect pair`, connecting over the network or through iroh, with no account, room or server (protocol 1).
- Jobs that survive app disconnects and worker restarts, shared folders, paired-device management (`clients`), and `sleap-connect jobs`.
- `[nn]` extra that installs sleap-nn with the worker.
- **Breaking:** renamed from sleap-rtc: module `sleap_connect` (`sleap_rtc` kept as a shim), `~/.sleap-rtc` moves to `~/.sleap-connect` on first run, `SLEAP_CONNECT_*` environment variables (old `SLEAP_RTC_*` still read). The room/account commands moved under `sleap-connect legacy`.

## [0.0.7] - 2026-04-01

Legacy dashboard: inference job submission, multi-config training with stop-early and cancel, and reconnection fixes ([release notes](https://github.com/talmolab/sleap-connect/releases/tag/v0.0.7)).

## [0.0.6] - 2026-03-23

Worker reconnection to the signaling server with backoff and heartbeats, graceful Ctrl-C, a production Docker image, and GPU and sleap-nn checks in `doctor` ([release notes](https://github.com/talmolab/sleap-connect/releases/tag/v0.0.6)).

## [0.0.5] - 2026-03-18

Account keys and Ed25519 keypair authentication, `sleap-rtc key` commands, and dashboard job submission and monitoring ([release notes](https://github.com/talmolab/sleap-connect/releases/tag/v0.0.5)).

## [0.0.4] - 2026-03-09

Corrected video paths for training (including image sequences), training progress display fixes, and a more reliable worker shutdown ([release notes](https://github.com/talmolab/sleap-connect/releases/tag/v0.0.4)).

## [0.0.3] - 2026-02-27

### Fixed

- **`ModuleNotFoundError: No module named 'yaml'`** — `pyyaml` was in `[optional-dependencies.dev]` only, absent from the installed wheel. Worker startup crashed at import in `jobs/validator.py`. ([#56](https://github.com/talmolab/sleap-rtc/pull/56))

## [0.0.2] - 2026-02-27

### Fixed

- **`ModuleNotFoundError: No module named 'sleap_rtc.worker'`** — `sleap_rtc/`, `sleap_rtc/worker/`, and `sleap_rtc/client/` were missing `__init__.py` files, so hatchling excluded those sub-packages from the wheel. ([#55](https://github.com/talmolab/sleap-rtc/pull/55))
- **Explicit build backend** — Added `[build-system]` table declaring `hatchling` so the build backend is never left implicit. ([#55](https://github.com/talmolab/sleap-rtc/pull/55))
- **Wheel bloat** — Excluded Dockerfiles, static HTML assets, devcontainer configs, and nested `pyproject.toml` files from the distribution. ([#55](https://github.com/talmolab/sleap-rtc/pull/55))

### Added

- **Package smoke test** — CI now installs the built wheel and imports each top-level package to catch missing sub-packages before release. ([#55](https://github.com/talmolab/sleap-rtc/pull/55))
- **Windows test matrix** — CI runs the full test suite on `windows-latest` in addition to `ubuntu-latest` and `macos-latest`. Cross-platform fixes include `posixpath` for remote Linux filesystem navigation, `os.replace()` for atomic credential writes, and `.as_posix()` for Linux worker command paths. ([#55](https://github.com/talmolab/sleap-rtc/pull/55))

## [0.0.1] - 2026-02-26

Initial release.
