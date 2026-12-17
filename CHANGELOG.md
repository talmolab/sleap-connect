# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0a3] - 2026-12-17

One `sleap-` pairing code for both directions. Upgrade workers along with SLEAP: a code SLEAP makes now needs this version (SLEAP's command pins it).

### Added

- **`pair.check`: SLEAP asks before offering a worker for approval.** Before pairing, a client can send `pair.check` with `secret_hash` (SHA-256 hex of `sleap-connect:v2:pair-check:<worker nonce>:<secret>`) and learn `{"pending": true|false}`: whether this worker holds that pairing secret. The secret never travels and nothing is used up; a "no" isn't counted as a failed attempt (calls are rate limited per device instead). Workers announce it as `pair_check` in `hello.features` (new, optional; older clients ignore it) and `worker.info.features`. SLEAP uses it so a worker on `127.0.0.1:9631` that wasn't given SLEAP's code never shows an Approve card. ([#153](https://github.com/talmolab/sleap-connect/pull/153))
- **Remote jobs run sleap-nn's MOT trackers and identity linking.** A track job's `tracker` also takes `sort`, `deepsort`, `strongsort`, `bytetrack`, `botsort`, `ocsort` and `deepocsort` (sleap-nn >= 0.3.5), with `similarity` as the tracker's scoring method (`oks`, `iou` or `euclidean_dist`; unset means the tracker's preset). ([#150](https://github.com/talmolab/sleap-connect/pull/150)) New optional fields, named like sleap-nn's flags:
  - for the MOT trackers: `track_buffer`, `min_hits`, `track_high_threshold`, `track_low_threshold`, `new_track_threshold`, `min_match_similarity`, and `appearance_threshold` (a number or `"auto"`; appearance trackers only);
  - for either tracker: `link_tracklets`, and `oks_stddev` when scoring by OKS;
  - for the classic tracker: `candidates_method`, `appearance_weight` (simple tracker only) and `euclidean_scale`.
  - `jobs.submit` refuses a new option the chosen tracker can't take, as sleap-nn would (for example `track_buffer` with the classic tracker, or `oks_stddev` with a MOT tracker not scoring by OKS). The classic tracker's original options sent next to a MOT tracker are left out of its command, since sleap-nn refuses them.
  - Workers advertise `track_options_v3` in `worker.info.features` when their sleap-nn takes these options. With an older sleap-nn, `jobs.submit` refuses a job that asks for them, naming the sleap-nn each needs; for a train job, that includes its `post_inference` entries. On sleap-nn older than 0.3.2 (the legacy `track` command), that includes `candidates_method` and `oks_stddev` too.
- **Box inference options in track jobs.** New optional fields, named like sleap-nn's flags: `rescore_threshold` (with `rescore`; sleap-nn >= 0.4.0a0), `max_height` / `max_width` (a box detector's input size) and `trim_instances: false` (`--no-trim_instances`; sleap-nn >= 0.4.0a3). SLEAP already sent them; older workers dropped them. Workers advertise `predict_options_v4` in `worker.info.features`; with an older sleap-nn, `jobs.submit` refuses a job that asks for the last two. ([#151](https://github.com/talmolab/sleap-connect/pull/151))
- **`worker.info` reports more about the machine,** for SLEAP to grey out what a worker can't run: `gpu_compute_capability` (e.g. `"8.6"`; bf16 is fast from 8.0, MXFP8/NVFP4 engines need 10.0) and `hf_logged_in` (whether sleap-nn's environment has a Hugging Face token, needed for gated models; only the yes/no is reported, never the token). Both are left out when unknown. ([#151](https://github.com/talmolab/sleap-connect/pull/151))

### Changed

- **One pairing code for both directions.** Both sides now make the same `sleap-...` code, and it is always pasted on the other side. A worker's code (`serve`, `pair`) goes into SLEAP; SLEAP's code goes to `serve --pair` or the worker's prompt. Pasted on the wrong side, a code says so; an expired or incomplete paste says that too. ([#145](https://github.com/talmolab/sleap-connect/pull/145))
  - The separate `sleap1...` (worker) and `sleap2...` (SLEAP) codes are gone: every code is `sleap-...`. Old codes are still read for this release, so a worker and an app upgraded at different times can pair, but they are never printed.
  - A SLEAP code from this version needs this worker version (SLEAP's command already pins it).
- **Plain `serve` in a terminal asks for SLEAP's code** as well as printing its own: whichever pairs first wins, and the other code stops working ("already paired"). Without a terminal it only prints. Its code is replaced by a fresh one every 5 minutes until a device pairs. ([#146](https://github.com/talmolab/sleap-connect/pull/146))
- A track job naming an unknown `tracker` is refused instead of running the classic tracker. ([#150](https://github.com/talmolab/sleap-connect/pull/150))

## [0.1.0a2] - 2026-12-08

Settings move to the shared `~/.sleap` folder. Upgrading from 0.1.0a1 moves them for you the first time you run `sleap-connect`.

### Changed

- **Settings move to `~/.sleap/connect`:** the per-user folder joins the shared `~/.sleap` used by sleap-nn's model cache and the SLEAP desktop app (layout specified in sleap-io's docs, `docs/sleap-home.md`). `$SLEAP_HOME` moves the root; `$SLEAP_CONNECT_HOME` still moves just this folder. ([#141](https://github.com/talmolab/sleap-connect/pull/141))
  - An existing `~/.sleap-connect` (or `~/.sleap-rtc`) is moved there with one rename on first run, and the old name is left as a link (a directory junction on Windows), so recorded absolute paths keep working. Nothing is merged into an existing `~/.sleap/connect`, and legacy SLEAP's version folders are never touched.
  - While a worker started from the old folder runs, sleap-connect keeps using that folder and moves it once the worker has stopped.
  - While `$SLEAP_HOME` (or `$SLEAP_CONNECT_HOME`) is set, the old folders are neither imported, linked nor used. If something that isn't a folder is in the way there, commands stop with an error that names it. ([#142](https://github.com/talmolab/sleap-connect/pull/142))
  - **An old folder that is itself a link** (a symlink or a junction, for example to another disk) is not imported: sleap-connect starts with empty settings in `~/.sleap/connect` and leaves the link and what it points to alone. To keep using those settings, make `~/.sleap/connect` a link to the same place, or set `$SLEAP_CONNECT_HOME` to it. Commands say so until you've seen it in a terminal; `status --json` and the ready file carry it as `notice`. ([#142](https://github.com/talmolab/sleap-connect/pull/142))
  - sleap-connect says so when the move has to wait or can't be completed: the old name couldn't be made a link, an old folder is ignored because `~/.sleap/connect` was already in use, the two are on different disks, or the worker holding it up runs on another machine. A move interrupted partway finishes on the next run. ([#142](https://github.com/talmolab/sleap-connect/pull/142))
- The default `--data-dir` is resolved at run time, so it now follows `$SLEAP_CONNECT_HOME` too. ([#141](https://github.com/talmolab/sleap-connect/pull/141))

### Fixed

- A blank `$SLEAP_CONNECT_HOME` (or `$SLEAP_RTC_HOME`) counts as unset, and spaces around its value are ignored. ([#142](https://github.com/talmolab/sleap-connect/pull/142))

### Security

- `~/.sleap/connect`, `~/.sleap/app` and `~/.sleap-app` join the folders never shared or exposed to jobs (`~/.sleap/models` stays reachable). ([#141](https://github.com/talmolab/sleap-connect/pull/141))
- So does the folder where the `sleap-share` Python client keeps its login token when there is no system keyring. ([#142](https://github.com/talmolab/sleap-connect/pull/142))

## [0.1.0a1] - 2026-12-03

Pre-release update for SLEAP 3.0 (`sleap-nn` 0.4 and `sleap-app` 0.2).

### Added

- **`predict_options_v3` inference flags and worker capability:** `TrackJobSpec` and `CommandBuilder` support five `sleap-nn` 0.4 inference post-processing flags (`--bbox_vis_beta`, `--probpose_threshold`, `--chirality_view`, `--pose_nms_oks_threshold`, `--pose_nms_box_iou`) when running `sleap-nn predict`, and `worker.info` advertises `"predict_options_v3"`. ([#139](https://github.com/talmolab/sleap-connect/pull/139))
- **`bbox_inference` capability and `sleap-nn < 0.4.0a0` warnings:** `worker.info` advertises `"bbox_inference"` so clients can submit box-detector inference jobs via `sleap-nn predict`. `serve` and `doctor` warn with an update hint when the installed `sleap-nn` is older than `0.4.0a0` (needed for `bbox_detr`, pretrained backbones, and SLP 3.0). ([#138](https://github.com/talmolab/sleap-connect/pull/138))
- **`jobs cancel --force` and `--stale`:** end stuck jobs directly when the worker crashed or hung, terminating their processes and updating the job store without going through the worker. ([#137](https://github.com/talmolab/sleap-connect/pull/137))

### Fixed

- **Process-tree SIGKILL escalation on job cancel:** after the SIGTERM grace window, cancellation kills every surviving process in the job's process group (POSIX) or descendant tree (Windows) — even if the job wrapper already exited — while guarding against PID reuse so orphaned data-loader or DDP workers don't keep holding the GPU. ([#137](https://github.com/talmolab/sleap-connect/pull/137))

## [0.1.0a0] - 2026-12-01

Pre-release for SLEAP 3.0: sleap-nn 0.4, sleap-io 0.10 and sleap-app 0.2 ([release notes](https://github.com/talmolab/sleap-connect/releases/tag/v0.1.0a0)).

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

- **`sleap2` invite pairing:** `serve --pair sleap2...` (or `$SLEAP_CONNECT_PAIR`, `--pair-stdin`) pairs the worker with the app that made the invite, with nothing to copy back. The worker waits up to 2 min 30 s for you to click Approve in SLEAP, with a waiting line on stderr, including when `serve --pair` hands the invite to a worker that is already running. ([#125](https://github.com/talmolab/sleap-connect/pull/125), [#129](https://github.com/talmolab/sleap-connect/pull/129), [#132](https://github.com/talmolab/sleap-connect/pull/132))
- **sleap-nn 0.4 parity** for training and inference options, including centroid-only `sleap-nn predict`, tracking and pretrained backbones; the `nn` extra bundles `[backbones]`. ([#125](https://github.com/talmolab/sleap-connect/pull/125))
- **`labels_url` downloads:** the worker fetches `.slp` / `.pkg.slp` packages from SLEAP Share (`slp.sh`) and allowed HTTPS hosts itself, with a cache and progress logs. HTTPS only, with an allowlist (`--allow-labels-domain`), size and time limits, and checks on every redirect. ([#125](https://github.com/talmolab/sleap-connect/pull/125), [#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Lifecycle options:** `--until-jobs-done` (the default with `--background`), `--idle-timeout`, `--max-lifetime`, `--persistent`, `--allow-remote-stop`; `--reuse` / `--replace` when a worker is already running. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **`serve --managed`** for SLEAP Desktop: a foreground worker the app runs and stops (`--parent-pid`), sharing only its `--share` folders, with a ready file, a GPU hold while the app runs its own job, plain one-line errors, and `--json` output for `status`, `pair`, `clients` and `stop`. `--no-auto-share-cwd` turns off sharing the current folder. ([#133](https://github.com/talmolab/sleap-connect/pull/133), supersedes [#128](https://github.com/talmolab/sleap-connect/pull/128))
- **`sleap-connect stop`** as a top-level command, with `--all` and `--cancel-jobs`. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Clusters:** `serve --ephemeral` and `--worker-name` for multi-node jobs sharing one `$HOME`; `serve` reports when it detects SLURM, PBS, LSF, SGE, Run:ai or Kubernetes. ([#125](https://github.com/talmolab/sleap-connect/pull/125), [#126](https://github.com/talmolab/sleap-connect/pull/126))
- **Relay options:** `--relay-url`, and `SLEAP_CONNECT_DISABLE_RELAY=1` or `/etc/sleap-connect/policy.toml` for IT policy. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- **`serve --local-only`** for workers reached through an SSH tunnel or port forward ([#123](https://github.com/talmolab/sleap-connect/pull/123)); now the default.
- **`serve` prints a pairing code**, and `pair` warns when its code can't connect. ([#121](https://github.com/talmolab/sleap-connect/pull/121))

### Security

- Local CLI control (`jobs`, `stop`, invites) authenticates over loopback with a per-boot token instead of trusting the worker's own key over the network. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- WebSocket `Origin` allowlist, pre-auth frame and connection limits, and authenticated result downloads. ([#126](https://github.com/talmolab/sleap-connect/pull/126))
- Shared-folder jailing for frame previews, inference outputs and prediction paths; `~/.sleap-connect`, `~/.sleap-rtc`, `~/.ssh`, `~/.aws`, `~/.gnupg` and similar folders are never shared, matched by file identity (with a case-folded fallback when file identity is unavailable) so case-variant spellings can't bypass exclusions on case-insensitive volumes. ([#126](https://github.com/talmolab/sleap-connect/pull/126), [#131](https://github.com/talmolab/sleap-connect/pull/131))
- Training configs with `hydra:`, `defaults:`, `_target_` or `${...}` interpolation are rejected, and jobs run with a scrubbed environment (extended with proxy, CA bundle, HuggingFace/W&B, ROCm and Windows variables while blocking secret keys). ([#126](https://github.com/talmolab/sleap-connect/pull/126), [#136](https://github.com/talmolab/sleap-connect/pull/136))
- Pre-release alpha hardening: per-peer auth failure rate limiting (exempting loopback `auth.local`), a 15 s post-hello authentication deadline on remote connections, SQLite WAL mode with read-only `status --json` and JSON-safe error handling, prerelease version floors in `uvx` / `uv tool` hints, and `sleap-nn` 0.4 local-path checks in `JobPathPolicy`. ([#136](https://github.com/talmolab/sleap-connect/pull/136))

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
