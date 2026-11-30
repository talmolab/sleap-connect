# SLEAP Connect

Remote training and inference for [SLEAP](https://sleap.ai): run `sleap-nn` on a GPU machine
from [sleap-app](https://app.sleap.ai), with no account or server in between.

> Formerly `sleap-rtc` (PyPI `sleap-rtc` stops at 0.0.7). The `sleap-rtc` command still works as an
> alias. An existing `~/.sleap-rtc`
> folder (paired devices, shared folders, jobs) moves to `~/.sleap-connect` the first time you run `sleap-connect`.

## Quick start

**1. Open Connect in sleap-app.** In [app.sleap.ai](https://app.sleap.ai) (same machine / SSH tunnel) or the SLEAP desktop app (remote GPU machines anywhere), open **Connect → Add a worker** and copy the one-liner.

**2. Run it in your data folder on the GPU machine** (requires [uv](https://docs.astral.sh/uv/)):

```bash
cd /path/to/your/data
uvx --python 3.11 --from "sleap-connect[nn]" --torch-backend auto sleap-connect serve --pair sleap2...
```

For the **SLP 3.0 / `sleap-nn 0.4` pre-release** (includes `sleap-nn[torch,backbones]>=0.4.0a0` and `sleap-io>=0.10.0a0`):

```bash
uvx --python 3.11 --from "sleap-connect[nn]>=0.1.0a0" --torch-backend auto sleap-connect serve --pair sleap2...
```

`serve` automatically shares the folder you run it in (and its subfolders) with paired devices — no interactive prompt — starts the worker, and pairs automatically back to SLEAP with zero copy-back.

- **Persistent install (optional):** `uv tool install --python 3.11 "sleap-connect[nn]" --torch-backend auto` puts `sleap-connect` directly on your `PATH`.
- **Check / stop:** `uvx sleap-connect status` and `uvx sleap-connect serve --stop` (or `sleap-connect status` / `sleap-connect serve --stop` if installed with `uv tool install`).
- **SLURM / non-interactive clusters:** `serve` detects `SLURM_JOB_ID`, `PBS_JOBID`, `LSB_JOBID`, `SGE_TASK_ID`, `RUNAI_JOB_NAME`, and `KUBERNETES_SERVICE_HOST` and stays in the foreground automatically (pass `--background` to override). For parallel multi-node jobs sharing an NFS `$HOME`, pass `--ephemeral` (and optionally `--worker-name "Node 1"`) or set `SLEAP_CONNECT_PAIR=sleap2...` via environment variable.
- **Manual pairing fallback:** Without `--pair`, `serve` prints a one-time `sleap1...` pairing code to paste into **Connect → Paste a code** (`sleap-connect pair` generates a fresh one).
- **Optional terminal reminder:** `sleap-connect shell-hook install` is strictly opt-in and adds a one-line notice in new terminals while a worker is running (`shell-hook uninstall` removes it).

The full guide (connection routes, the Connect window, troubleshooting) is in the
[sleap-app docs](https://app.sleap.ai/docs/main/guides/remote-compute/).

## Commands

| Command | What it does |
|---|---|
| `sleap-connect serve [FOLDER]` | Start the worker, automatically sharing FOLDER (default: the current folder). If one is already running on the data dir, it asks whether to reuse it, restart it or stop it; without a terminal, pass `--reuse` or `--replace` (otherwise it exits 3). Pass `--pair sleap2...` (or `$SLEAP_CONNECT_PAIR`) for automatic pairing, `--ephemeral` / `--worker-name` for multi-node SLURM jobs, `--stop` to stop it, `--foreground` / `--background` to control detachment, `--local-only` for SSH-tunneled / loopback-only access. |
| `sleap-connect status` | Show whether the worker is running: PID, uptime, address, shared folders, paired devices, jobs. |
| `sleap-connect pair` | Print a new one-time `sleap1...` pairing code. Warns if the code can't connect, e.g. no worker is running. |
| `sleap-connect folders` | List the folders shared with paired devices. |
| `sleap-connect add-folder [FOLDER]` | Share another folder (relative paths are fine). |
| `sleap-connect remove-folder FOLDER` | Stop sharing a folder (by path or label). |
| `sleap-connect clients` | List paired devices: name, app, when paired, last seen. |
| `sleap-connect clients remove NAME` | Unpair a device (by name or ID prefix). `--all` unpairs every device and cancels unused pairing codes. |
| `sleap-connect doctor` | Check this machine is ready to run a worker: Python, dependencies, GPU, sleap-nn. |
| `sleap-connect shell-hook install` | Opt-in: add a one-line new-terminal reminder while a worker runs (`uninstall` removes it). |
| `sleap-connect legacy …` | The older signaling-server workflow (accounts, rooms, `train`/`track`), being retired. The old top-level names still work. |

## How it works

- **The worker is the server.** `serve` listens for the app directly: a WebSocket on port 9631,
  result downloads on 9632, and an [iroh](https://iroh.computer) endpoint. There's no signaling
  server, room, or login.
- **Pairing decides who gets in.** A pairing code carries the worker's ID, its addresses and a
  one-time secret. The app claims it once; after that the worker trusts that device's key, and
  every connection proves it. Remove a device with `sleap-connect clients remove`.
- **Two ways to connect.** On the same network or over a VPN such as Tailscale, the app connects
  to `ws://<worker>:9631`. The desktop app can also connect over iroh, which goes through a relay
  first and then switches to a direct connection when it can, so it works across networks.
  Relays only see encrypted traffic.
- **Behind a tunnel (`serve --local-only`).** For a worker you reach through an SSH tunnel or a
  port forward (e.g. on Run:ai), `--local-only` listens on `127.0.0.1` instead of every network
  interface and turns iroh off, so nothing on the network can connect. Forward both ports with
  the same numbers (`ssh -L 9631:127.0.0.1:9631 -L 9632:127.0.0.1:9632 <you>@<worker>`); the
  pairing code then points at `ws://127.0.0.1:9631`, which the tunnel carries to the worker.
- **Shared folders.** Paired devices can only browse the folders the worker shares: the one
  `serve` started in, plus any added with `add-folder`. The worker's own settings folder
  (`~/.sleap-connect`) is never shared.
- **Jobs live on the worker.** Jobs queue and keep running if the app disconnects or the worker
  restarts; the app catches up on progress when it reconnects.

## Installation options

Pick a PyTorch build explicitly instead of `--torch-backend auto`:

```bash
# CUDA GPU (here CUDA 12.8)
uv tool install --python 3.11 "sleap-connect[nn]" --torch-backend cu128

# CPU only
uv tool install --python 3.11 "sleap-connect[nn]" --torch-backend cpu
```

Already have sleap-nn installed on its own (`uv tool install sleap-nn`)? Install the worker without the
extra, `uv tool install sleap-connect`, and it runs the `sleap-nn` on your PATH. One installed with the
worker is used first.

The latest development version, from `main`:

```bash
uv tool install --python 3.11 "sleap-connect[nn] @ git+https://github.com/talmolab/sleap-connect" \
  --torch-backend auto
```

To update, run the same command again with `--reinstall`. Upgrading from `sleap-rtc` 0.0.7 or
earlier? Remove it first (`uv tool uninstall sleap-rtc`): both install the same commands. Your paired
devices, shared folders and jobs are kept. On a fresh Linux container, sleap-nn may
also need system libraries: `apt-get install -y libegl1 libgl1 libfontconfig1` (`sleap-connect
doctor` names the one that's missing).

## Legacy: rooms, dashboard and SLEAP GUI

The older workflow connects through a signaling server with GitHub login and rooms, over WebRTC.
It's still used by the [dashboard](https://talmolab.github.io/sleap-rtc/dashboard/index.html), the
SLEAP GUI's Remote Training dialog, and the `sleap-connect legacy train` / `sleap-connect legacy track` commands. It
will be retired; sleap-app uses the pairing workflow above.

<details>
<summary>Legacy setup</summary>

**Dashboard**

1. **Login** — Go to the [dashboard](https://talmolab.github.io/sleap-rtc/dashboard/index.html) and log in with GitHub.
2. **Create a room** — Click **Rooms** → **Create Room**.
3. **Generate an account key** — Go to **Account Keys** and create one. Copy it for the worker.
4. **Deploy a worker** — On your GPU machine:

   ```bash
   sleap-connect legacy login
   sleap-connect legacy config add-mount /path/to/your/data
   sleap-connect legacy worker --room <room-id>
   ```

5. **Submit a job** — In the dashboard, click **Submit Job** on your room card, select the worker, upload a config, and submit.

**CLI**

```bash
sleap-connect legacy login                       # GitHub login (opens browser)
sleap-connect legacy config add-mount /path/to/your/data
sleap-connect legacy worker --room <room-id>     # on the GPU machine
sleap-connect legacy train --room <room-id> ...  # from your machine
sleap-connect legacy track --room <room-id> ...
```

**Docker**

```bash
docker run --gpus all \
  -e SLEAP_RTC_ACCOUNT_KEY=<your-account-key> \
  -v /path/to/data:/app/shared_data \
  ghcr.io/talmolab/sleap-rtc:latest \
  worker --room <room-id>
```

</details>

## Links

- [SLEAP](https://sleap.ai) — pose estimation framework
- [sleap-nn](https://nn.sleap.ai) — neural network backend
- [sleap-app](https://app.sleap.ai) — SLEAP in the browser and on the desktop
- [Remote compute guide](https://app.sleap.ai/docs/main/guides/remote-compute/) — pairing, connection routes, troubleshooting
- [Dashboard](https://talmolab.github.io/sleap-rtc/dashboard/index.html) — legacy rooms and jobs
