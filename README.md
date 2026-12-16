# SLEAP Connect

Remote training and inference for [SLEAP](https://sleap.ai): run `sleap-nn` on a GPU machine
from [sleap-app](https://app.sleap.ai), with no account or server in between.

> **0.1 speaks connection protocol 2 only.** It works with sleap-app 0.2 and doesn't work with
> older sleap-app releases or with sleap-connect 0.0.8 and earlier, so upgrade the worker and the
> app together.

> Formerly `sleap-rtc` (PyPI `sleap-rtc` stops at 0.0.7). The `sleap-rtc` command still works as an
> alias.

> **Settings folder.** sleap-connect keeps the worker's identity, paired devices, shared folders
> and jobs in `~/.sleap/connect`, inside the per-user SLEAP folder it shares with sleap-nn's model
> cache and the SLEAP desktop app (`$SLEAP_HOME` moves `~/.sleap`, `$SLEAP_CONNECT_HOME` moves just
> this folder). An existing `~/.sleap-connect` (or `~/.sleap-rtc`) moves there the first time you
> run `sleap-connect`, and the old name is left as a link to it. If a worker started from the old
> folder is still running, the move waits until it stops. Nothing is moved while either variable is
> set, or if the old folder is itself a link: to keep using that one, make `~/.sleap/connect` a link
> to the same place. Legacy SLEAP's own `~/.sleap/<version>` folders are never touched.

## Quick start

**1. Open Connect in sleap-app.** In the Connect window, the **Add Worker** screen lets you pick
where the worker runs and copy the one-liner. It includes SLEAP's one-time `sleap-...` pairing
code (valid 60 minutes), so the worker pairs itself with the app and there's no code to copy back.
When SLEAP asks you to approve the worker, click **Approve**; the worker waits up to 2½ minutes
for it.

**2. Run it in your data folder on the GPU machine** (requires [uv](https://docs.astral.sh/uv/)).
On this computer, or on a machine you reach through an SSH tunnel:

```bash
cd /path/to/your/data
uvx --python 3.11 --from "sleap-connect[nn]>=0.1.0a0" --torch-backend auto sleap-connect serve --local-only --pair sleap-...
```

On a remote machine anywhere (SLEAP desktop app):

```bash
uvx --python 3.11 --from "sleap-connect[nn]>=0.1.0a0" --torch-backend auto sleap-connect serve --remote --pair sleap-...
```

Keep the `>=0.1.0a0`: without it, uv and pip install sleap-connect 0.0.8, which can't talk to
sleap-app 0.2.

`serve` runs in the foreground: press Ctrl-C to stop the worker. Training and inference jobs
already running on the GPU keep going, and running `serve` again picks them back up. It shares the
folder you start it in (and its subfolders) with paired devices for this session only.

- **Without `--pair`**, `serve` prints its own one-time `sleap-...` code (valid 5 minutes) to paste
  into **SLEAP ▸ Connect ▸ Add Worker**. In a terminal it also asks for a code from SLEAP: paste
  SLEAP's code there instead (the **Copy code only** button). Whichever pairs first wins. Every 5
  minutes a fresh code replaces the old one, which stops working, until a device pairs. With no
  terminal (a service or a batch job) it only prints the codes. `sleap-connect pair` prints another.
- **One code format, either side.** A code is always pasted on the other side from the one that
  made it; pasted on the wrong side, it says so. Older `sleap1...` and `sleap2...` codes are still
  accepted for this release.
- **Keep it running after you log out:** add `--background` (`-d`). A background worker stops by
  itself once its jobs are done (`--until-jobs-done`, the default); use `--idle-timeout 4h` or
  `--persistent` instead. `--max-lifetime 24h` adds a hard cap on top of any of these. Stop it with
  `sleap-connect stop`.
- **Other commands, same version:** with `uvx`, name the version every time, e.g.
  `uvx --from "sleap-connect>=0.1.0a0" sleap-connect status`. Or install it once (below) and run
  `sleap-connect status`, `sleap-connect stop`, `sleap-connect pair`.
- **SLURM and other clusters:** the foreground default is what a batch job needs. For several
  jobs sharing one NFS `$HOME`, add `--ephemeral` (a separate runtime folder per job, in
  `$SLURM_TMPDIR` when set, that keeps your paired devices) and optionally `--worker-name "Node 1"`.
  `serve` also reads SLEAP's code from `SLEAP_CONNECT_PAIR=sleap-...`, or from stdin with
  `--pair-stdin`, which keeps it out of `ps` and shell history.
- **Short codes:** `serve` and `pair` also print a short code like `7-guitarist-revenge` that you
  can type into SLEAP instead of the long one, and the prompt and `serve --pair` take SLEAP's short
  code. It works once; a wrong guess cancels it. The long `sleap-...` code always works, and is all
  you get (with one plain line) when the short-code service `https://codes.sleap.ai` can't be
  reached. `SLEAP_CODES_URL` points at another sleap-codes service
  (talmolab/sleap-connect-server); `SLEAP_CODES_URL=off` turns short codes off.
- **Optional terminal reminder:** `sleap-connect shell-hook install` adds a one-line notice to new
  terminals while a worker is running (`shell-hook uninstall` removes it).

The full guide (the Connect window, connection routes, troubleshooting) is in the
[sleap-app docs](https://app.sleap.ai/docs/main/guides/remote-compute/).

## Who can connect

`serve` takes at most one of these flags:

| Flag | Who can reach the worker |
|---|---|
| `--local-only` (default) | Only this machine: a WebSocket on `127.0.0.1:9631` and result downloads on `127.0.0.1:9632`. iroh is off. Use this for sleap-app on the same computer, or through an SSH tunnel. |
| `--lan` | Also devices on your network or VPN, over [iroh](https://iroh.computer) (QUIC, end-to-end encrypted), direct connections only, no relay. |
| `--remote` | Devices anywhere, over iroh: direct when possible, otherwise through SLEAP's relays (`us.relay.sleap.ai`, `eu.relay.sleap.ai`). Relays only see encrypted traffic. |

The WebSocket and result-download ports always listen on loopback only; `--lan` and `--remote` add
iroh, they don't open those ports to the network. To reach a `--local-only` worker on another
machine, forward both ports with the same numbers:

```bash
ssh -L 9631:127.0.0.1:9631 -L 9632:127.0.0.1:9632 <user>@<worker>
```

Change the ports with `--port` (result downloads use `--port` + 1 unless you set `--blob-port`).
`--relay-url` uses your own iroh relays instead of SLEAP's. IT admins can forbid relays on a machine
with `SLEAP_CONNECT_DISABLE_RELAY=1` or `disable_relay = true` in `/etc/sleap-connect/policy.toml`.

## Commands

| Command | What it does |
|---|---|
| `sleap-connect serve [FOLDERS]...` | Start the worker, sharing FOLDERS (default: the current folder) for this session. `--share PATH[:LABEL]` adds more, `--save-folders` keeps them shared. If a worker is already running on the data folder, it asks: `[r] Reuse / [f] Stop & run foreground / [s] Stop & exit`. Without a terminal, pass `--reuse` or `--replace`, or it exits with status 3 (`--pair` always reuses). |
| `sleap-connect stop` | Stop the worker; exits 1 if none was running. Running GPU jobs keep going unless you pass `--cancel-jobs`. `--all` stops every worker on this machine, skipping ones registered from another host. |
| `sleap-connect status` | Show whether the worker is running and what it's doing. |
| `sleap-connect pair` | Print a new one-time `sleap-...` pairing code (valid 5 minutes, `--ttl`). Warns if no worker is running to answer it. |
| `sleap-connect clients` | List paired devices (`--json`). `clients remove NAME` unpairs one (by name or ID prefix); `--all` unpairs every device and cancels unused codes. |
| `sleap-connect jobs` | List recent jobs (`--json`). `jobs queue`, `jobs show ID`, `jobs logs ID -f`, `jobs stop ID` (stop training early, keep the best model), `jobs cancel ID` (`--queued` for waiting jobs; `--force` or `--stale` if the worker crashed or hung). |
| `sleap-connect folders` | List the persistently shared folders. |
| `sleap-connect add-folder [FOLDER]` | Share a folder persistently (relative paths are fine). |
| `sleap-connect remove-folder FOLDER` | Stop sharing a folder (by path or label). |
| `sleap-connect doctor` | Check this machine is ready to run a worker: Python, dependencies, GPU, sleap-nn. |
| `sleap-connect shell-hook install` | Opt-in: a one-line new-terminal reminder while a worker runs (`uninstall`, `status`). |

Every command takes `--help`.

### For programs (SLEAP Desktop)

`serve --managed` is how SLEAP Desktop runs a worker for you:
`serve --foreground --managed --no-auto-share-cwd --ready-file PATH --parent-pid PID --local-only|--lan|--remote [--worker-name NAME] [--share FOLDER]...`.

- It shares only its `--share` folders, never the current folder or the persistently shared ones,
  and takes each value as a literal path: `/x/proj:v2` is a folder. It refuses a `--share` inside
  a folder that's never shared (its data folder, `~/.ssh` and similar), and `FOLDERS`, `--mount`,
  `--serve-folder`, `--ephemeral` and `--stop`.
- Bad arguments, including flags this version doesn't know, are also one plain `Error: ...` line
  (exit 2), with `{"error": ...}` on stdout for `--json` commands.
- It never asks anything and reports errors as one plain line on stderr. It refuses `--pair`,
  `--reuse`, `--save-folders` and the lifecycle flags (`--idle-timeout`, `--until-jobs-done`,
  `--max-lifetime`, `--persistent`, `--allow-remote-stop`).
- With `--parent-pid`, it stops within about 5 seconds of that process exiting. Running jobs keep
  going, as with `stop`. It refuses a pid that isn't running, its own, 0 or 1. A pid later reused
  by another process counts as the parent exiting.
- Its ready file includes `gpu_lock_path`. While that file holds `{"pid": ..., "kind":
  "training"|"inference", "started_at": ...}` for a live process (and that process started no
  later than `started_at`), the worker starts no queued jobs. Only a small regular file counts: a
  symlink, FIFO or device at that path means no hold.
  Those jobs report `queue_detail` "Waiting for a local job on this computer to finish".

| Command | Exit status |
|---|---|
| `serve --managed` | 0 when stopped (including when the parent exited), 1 on an error such as an occupied data folder or a port in use, 2 on a usage error. |
| `status --json` | 0, printing `{"managed_api": 1, "workers": [...]}` (each with `gpu_hold`, and `parent_pid`: the managed worker's `--parent-pid`, else `null`), even when no worker is running. |
| `pair --json` | 0 with the ticket; 1 with `{"error": "..."}`. |
| `stop --json` | 0 with `{"stopped": [...]}`, even when nothing was running (`--all` adds `"skipped"` for workers on another host); 1 if a worker failed to stop (listed under `"failed"`). |

## How it works

- **The worker is the server.** There's no signaling server, room or login: sleap-app connects to
  the worker itself, as described under [Who can connect](#who-can-connect).
- **Pairing decides who gets in.** A `sleap-...` code, made by the app or by the worker, is
  claimed once. After that the worker trusts that device's key and every connection
  proves it. Remove a device with `sleap-connect clients remove`.
- **Shared folders.** Paired devices can only browse the folders the worker shares: the ones
  `serve` started with, plus any added with `add-folder`. The worker's own settings folder
  (`~/.sleap/connect`), the SLEAP app's (`~/.sleap/app`) and credential folders such as `~/.ssh`
  and `~/.aws` are never shared.
- **Jobs live on the worker.** Jobs queue on the worker and keep running if the app disconnects;
  the app catches up on progress when it reconnects. If the worker stops, a job already running on
  the GPU keeps going, but queued jobs wait until a worker runs on that data folder again.

## Installation options

Install once to put `sleap-connect` on your `PATH`:

```bash
uv tool install --python 3.11 "sleap-connect[nn]>=0.1.0a0" --torch-backend auto
```

Or pick a PyTorch build instead of `--torch-backend auto`:

```bash
# CUDA GPU (here CUDA 12.8)
uv tool install --python 3.11 "sleap-connect[nn]>=0.1.0a0" --torch-backend cu128

# CPU only
uv tool install --python 3.11 "sleap-connect[nn]>=0.1.0a0" --torch-backend cpu
```

With pip, in an environment you manage (Python 3.11 or newer):

```bash
pip install "sleap-connect[nn]>=0.1.0a0"
```

The `nn` extra installs sleap-nn 0.4 and sleap-io 0.10 with the worker. Already have sleap-nn
installed on its own (`uv tool install sleap-nn`)? Install the worker without the extra,
`uv tool install "sleap-connect>=0.1.0a0"`, and it runs the `sleap-nn` on your PATH (this release is
built for sleap-nn 0.4: `bbox_detr`, pretrained backbones, and SLP 3.0 need `0.4.0a0` or newer,
and `serve` and `doctor` warn when it's older; newer inference post-processing options such as
`chirality_view` and pose NMS need `0.4.0a2` or newer; CenterNet and SSD box models work from
`0.3.5`). One installed with the worker is used first.

The development version of this release, from the `release/0.1` branch:

```bash
uv tool install --python 3.11 "sleap-connect[nn] @ git+https://github.com/talmolab/sleap-connect@release/0.1" \
  --torch-backend auto
```

To update, run the same command again with `--reinstall`. Upgrading from `sleap-rtc` 0.0.7 or
earlier? Remove it first (`uv tool uninstall sleap-rtc`): both install the same commands. Your paired
devices, shared folders and jobs are kept. On a fresh Linux container, sleap-nn may
also need system libraries: `apt-get install -y libegl1 libgl1 libfontconfig1` (`sleap-connect
doctor` names the one that's missing).

## Links

- [SLEAP](https://sleap.ai) — pose estimation framework
- [sleap-nn](https://nn.sleap.ai) — neural network backend
- [sleap-app](https://app.sleap.ai) — SLEAP in the browser and on the desktop
- [Remote compute guide](https://app.sleap.ai/docs/main/guides/remote-compute/) — pairing, connection routes, troubleshooting
- [Changelog](CHANGELOG.md) and [GitHub releases](https://github.com/talmolab/sleap-connect/releases)
