"""Which `sleap-nn` the worker runs its jobs with, and whether it can start.

Two ways to have one: installed together with the worker (`uv tool install
"sleap-connect[nn]"`), which puts it next to this Python but not on PATH
(uv only exposes the tool's own commands), or installed on its own (`uv tool
install sleap-nn`), which puts it on PATH. The bundled one wins: it's the
one installed for this worker.

`check_sleap_nn` goes further than finding the command: it imports
sleap-nn's training code in sleap-nn's own Python, which is what fails when,
say, a system library it needs (libEGL for skia) is missing — so `serve`
and `doctor` can say so before a job fails on it.
"""

import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

_EXE = "sleap-nn.exe" if sys.platform == "win32" else "sleap-nn"
_PYTHON = "python.exe" if sys.platform == "win32" else "python"

# First sleap-nn release where `sleap-nn predict` is reliable end-to-end
# (matches sleap-app's MIN_SLEAP_NN_PREDICT_VERSION).
MIN_PREDICT_VERSION = "0.3.2"

# First sleap-nn with `predict --tracker` (the MOT trackers), their options
# and `--link_tracklets` (matches sleap-app's MIN_SLEAP_NN_MOT_TRACKER_VERSION).
MIN_MOT_TRACKER_VERSION = "0.3.5"

# First sleap-nn with `--appearance_weight` / `--euclidean_scale` (matches
# sleap-app's MIN_SLEAP_NN_APPEARANCE_WEIGHT_VERSION).
MIN_APPEARANCE_WEIGHT_VERSION = "0.3.4"

# First sleap-nn with `predict --rescore_threshold` (and `--rescore`).
MIN_RESCORE_THRESHOLD_VERSION = "0.4.0a0"

# First sleap-nn with `predict --no-trim_instances` (matches sleap-app's
# MIN_SLEAP_NN_A3_VERSION).
MIN_TRIM_INSTANCES_VERSION = "0.4.0a3"

# The oldest sleap-nn this worker supports fully (bbox_detr, pretrained
# backbones, and SLP 3.0). Keep in step with the `nn` extra's floor in
# pyproject.toml; the app reads the version from `worker.info`.
MIN_SLEAP_NN_VERSION = "0.4.0a0"

# Importing the training code pulls in torch and friends: slow on a cold
# start (several seconds), so give it room.
CHECK_TIMEOUT_SECS = 120

_SUBPROCESS_KWARGS: dict = (
    {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
)

_PEP440_RE = re.compile(
    r"^v?(\d+(?:\.\d+)*)"
    r"(?:[._-]?(a|alpha|b|beta|rc|c)(\d*))?"
    r"(?:[._-]?post(\d*))?"
    r"(?:[._-]?dev(\d*))?"
    r"(?:\+[A-Za-z0-9._-]+)?$",
    re.IGNORECASE,
)

_CHECK_SCRIPT = """\
import importlib.metadata, importlib.util, json, sleap_nn, sleap_nn.train, torch
def _ver(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
def _has(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)
cuda = torch.cuda.is_available()
mps = getattr(torch.backends, "mps", None)
print(json.dumps({
    "version": getattr(sleap_nn, "__version__", None),
    "sleap_io_version": _ver("sleap-io"),
    "extras": {
        "backbones": _has("timm", "transformers"),
        "export": _has("onnx", "onnxruntime"),
        "tensorrt": _has("tensorrt"),
    },
    "torch": torch.__version__,
    "cuda": cuda,
    "gpu": torch.cuda.get_device_name(0) if cuda else None,
    "mps": bool(mps and mps.is_available()),
}))
"""

_FAST_META_SCRIPT = """\
import importlib.metadata, importlib.util, json
def _ver(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
def _has(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)
def _hf_logged_in():
    # Whether a Hugging Face token is set (HF_TOKEN or `hf auth login`), for
    # gated models. Only the yes/no leaves this process, never the token.
    if importlib.util.find_spec("huggingface_hub") is None:
        return None
    try:
        import huggingface_hub
        get_token = getattr(huggingface_hub, "get_token", None)
        if get_token is None:
            get_token = huggingface_hub.HfFolder.get_token
        return bool(get_token())
    except Exception:
        return None
print(json.dumps({
    "sleap_nn_version": _ver("sleap-nn"),
    "sleap_io_version": _ver("sleap-io"),
    "extras": {
        "backbones": _has("timm", "transformers"),
        "export": _has("onnx", "onnxruntime"),
        "tensorrt": _has("tensorrt"),
    },
    "hf_logged_in": _hf_logged_in(),
}))
"""

_cached_version_key: Optional[str] = None
_cached_version_val: Optional[str] = None


def parse_pep440(version: Optional[str]) -> Optional[Tuple]:
    """Parse a PEP 440 version into a comparable tuple, or None if unparsable."""
    if not version:
        return None
    m = _PEP440_RE.match(version.strip())
    if not m:
        return None
    release = tuple(int(n) for n in m.group(1).split("."))
    pre_tag = m.group(2).lower() if m.group(2) else None
    pre_num = int(m.group(3)) if m.group(3) else 0
    has_post = m.group(4) is not None
    post_num = int(m.group(4)) if m.group(4) else 0
    has_dev = m.group(5) is not None
    dev_num = int(m.group(5)) if m.group(5) else 0

    stage = 3  # final
    stage_num = 0
    if pre_tag:
        stage = (
            0 if pre_tag in ("a", "alpha") else (1 if pre_tag in ("b", "beta") else 2)
        )
        stage_num = pre_num
    elif has_post:
        stage = 4
        stage_num = post_num
    elif has_dev:
        stage = -1
        stage_num = dev_num

    # Trailing .devN on a pre/post release sorts before the non-dev release.
    dev_key = (0, dev_num) if (has_dev and stage != -1) else (1, 0)
    return (release, stage, stage_num, dev_key)


def compare_pep440(a: Optional[str], b: Optional[str]) -> Optional[int]:
    """Compare two PEP 440 version strings (-1, 0, 1), or None if unparsable."""
    pa, pb = parse_pep440(a), parse_pep440(b)
    if pa is None or pb is None:
        return None
    ra, rb = pa[0], pb[0]
    width = max(len(ra), len(rb))
    ra_pad = ra + (0,) * (width - len(ra))
    rb_pad = rb + (0,) * (width - len(rb))
    ka = (ra_pad, *pa[1:])
    kb = (rb_pad, *pb[1:])
    return -1 if ka < kb else (1 if ka > kb else 0)


def is_older_than(version: Optional[str], minimum: str) -> bool:
    """Whether `version` is older than `minimum`; False if either is unknown."""
    cmp = compare_pep440(version, minimum)
    return cmp is not None and cmp < 0


def is_prerelease_version(version: Optional[str]) -> bool:
    """Whether `version` is a PEP 440 prerelease (alpha, beta, rc, or dev)."""
    parsed = parse_pep440(version)
    if parsed is None:
        return False
    # stage: -1=dev, 0=a, 1=b, 2=rc, 3=final, 4=post; dev_key[0]==0 means .devN suffix.
    return parsed[1] < 3 or parsed[3][0] == 0


def sleap_connect_version() -> Optional[str]:
    """Return the installed `sleap-connect` (or `sleap-rtc`) version, or None."""
    for dist_name in ("sleap-connect", "sleap-rtc"):
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def sleap_connect_package_spec(
    extra: Optional[str] = None, *, version: Optional[str] = None
) -> str:
    """Package requirement for user-facing `uvx` / `uv tool install` hints.

    Includes `>=<version>` when running a prerelease (e.g. `0.1.0a0`) so `uv`
    resolves the prerelease line instead of an older stable PyPI version.
    """
    ver = sleap_connect_version() if version is None else version
    pkg = f"sleap-connect[{extra}]" if extra else "sleap-connect"
    if ver and is_prerelease_version(ver):
        public_ver = ver.strip().split("+", 1)[0]
        return f"{pkg}>={public_ver}"
    return pkg


def sleap_nn_supports_predict(version: Optional[str] = None) -> bool:
    """Whether `sleap-nn` supports the unified `predict` subcommand (>= 0.3.2).

    Returns True when the version is unknown/unparsable so newer installs are
    never held back on the legacy `track` pipeline (mirrors sleap-app's
    `isPredictSupported`).
    """
    ver = version if version is not None else detect_sleap_nn_version()
    if not ver:
        return True
    cmp = compare_pep440(ver, MIN_PREDICT_VERSION)
    return True if cmp is None else cmp >= 0


def sleap_nn_supports_mot_trackers(version: Optional[str]) -> bool:
    """Whether `sleap-nn` takes `--tracker` and the MOT options (>= 0.3.5).

    True when the version is unknown or unparsable, like
    `sleap_nn_supports_predict`: a job then reaches sleap-nn, which refuses
    flags it does not know with a usage error rather than ignoring them.
    """
    return not is_older_than(version, MIN_MOT_TRACKER_VERSION)


def probe_sleap_nn_metadata(timeout: float = 15.0) -> Dict[str, object]:
    """Fast metadata probe (versions + installed extras) without importing torch."""
    bundled = bundled_sleap_nn()
    found = str(bundled) if bundled is not None else shutil.which("sleap-nn")
    if found is None:
        return {}
    python = _python_for(Path(found))
    if python is None:
        return {}
    try:
        out = subprocess.run(
            [python, "-c", _FAST_META_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            **_SUBPROCESS_KWARGS,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if out.returncode != 0:
        return {}
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {}


def detect_sleap_nn_version() -> Optional[str]:
    """Installed `sleap-nn` version (cached per resolved executable), or None."""
    global _cached_version_key, _cached_version_val
    cmd = sleap_nn_command()
    if cmd == _cached_version_key and _cached_version_val is not None:
        return _cached_version_val
    meta = probe_sleap_nn_metadata()
    ver = meta.get("sleap_nn_version") if isinstance(meta, dict) else None
    if isinstance(ver, str) and ver:
        _cached_version_key = cmd
        _cached_version_val = ver
        return ver
    return None


def bundled_sleap_nn() -> Optional[Path]:
    """The sleap-nn installed in this worker's own environment, if any."""
    path = Path(sys.executable).parent / _EXE
    return path if path.is_file() else None


def sleap_nn_command() -> str:
    """What to run for `sleap-nn`: the bundled one, else plain "sleap-nn".

    Plain "sleap-nn" is looked up on PATH when the job starts.
    """
    bundled = bundled_sleap_nn()
    return str(bundled) if bundled is not None else "sleap-nn"


@dataclass
class SleapNNCheck:
    """What `check_sleap_nn` found.

    Attributes:
        path: The sleap-nn command jobs run, or None if there is none.
        bundled: Whether it's installed with the worker (the `nn` extra).
        version: Its version, if it could be read.
        error: Why it can't start (the import error's last line), or None
            if it's fine or couldn't be checked.
        torch: PyTorch's version in sleap-nn's environment.
        cuda: Whether PyTorch there sees a CUDA GPU.
        gpu: That GPU's name.
        mps: Whether PyTorch there can use Apple's GPU.
    """

    path: Optional[str]
    bundled: bool = False
    version: Optional[str] = None
    sleap_io_version: Optional[str] = None
    extras: Optional[Dict[str, bool]] = None
    error: Optional[str] = None
    torch: Optional[str] = None
    cuda: bool = False
    gpu: Optional[str] = None
    mps: bool = False

    @property
    def ok(self) -> bool:
        return self.path is not None and self.error is None

    @property
    def outdated(self) -> bool:
        """Whether it's older than `MIN_SLEAP_NN_VERSION` (False if unknown)."""
        return is_older_than(self.version, MIN_SLEAP_NN_VERSION)

    def update_hint(self) -> str:
        """How to update an outdated sleap-nn, in a sentence."""
        if self.bundled:
            spec = sleap_connect_package_spec("nn")
            return (
                f'Update it with the worker: uv tool install "{spec}" '
                "--torch-backend auto --reinstall"
            )
        if is_prerelease_version(MIN_SLEAP_NN_VERSION):
            return (
                "Update it: uv tool install --python 3.11 "
                f'"sleap-nn[torch,backbones]>={MIN_SLEAP_NN_VERSION},<0.5.0" '
                '--with "sleap-io>=0.10.0a0,<0.11.0" '
                "--torch-backend auto --reinstall"
            )
        return "Update it: uv tool upgrade sleap-nn"

    def hint(self) -> Optional[str]:
        """What to do about a problem, in a sentence."""
        if self.path is None:
            spec = sleap_connect_package_spec("nn")
            return (
                f'Install it with the worker: uv tool install "{spec}" '
                "--torch-backend auto --reinstall"
            )
        if self.error and "cannot open shared object file" in self.error:
            lib = re.search(r"(lib[\w.+-]+\.so[\w.]*)", self.error)
            missing = lib.group(1) if lib else "a system library"
            return (
                f"This machine is missing {missing}. On Debian/Ubuntu: "
                "apt-get install -y libegl1 libgl1 libfontconfig1"
            )
        if self.error:
            return "Reinstall it, or run 'sleap-nn system' to see what's wrong."
        return None


def _python_for(command: Path) -> Optional[str]:
    """The Python that runs `command` (a console script), if it can be found."""
    if command.parent == Path(sys.executable).parent:
        return sys.executable
    # uv tool installs link ~/.local/bin/sleap-nn to the tool's own bin/.
    candidate = command.resolve().parent / _PYTHON
    if candidate.is_file():
        return str(candidate)
    try:
        with open(command, "rb") as f:
            first = f.readline(512).decode("utf-8", "replace").strip()
            second = f.readline(512).decode("utf-8", "replace")
    except OSError:
        return None
    if first.startswith("#!/bin/sh"):
        # A long interpreter path: `'''exec' "/path/to/python" "$0" "$@"`.
        match = re.search(r"exec'\s+\"?([^\"]+?)\"?\s+\"\$0\"", second)
        return match.group(1) if match else None
    if first.startswith("#!"):
        interpreter = first[2:].strip()
        return interpreter if Path(interpreter).is_file() else None
    return None


def _last_error_line(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    # Skip noise (e.g. macOS objc duplicate-class warnings) after the error.
    for line in reversed(lines):
        if re.match(r"^[\w.]+(Error|Exception)\b", line):
            return line
    return lines[-1] if lines else "sleap-nn failed to start"


def check_sleap_nn(timeout: float = CHECK_TIMEOUT_SECS) -> SleapNNCheck:
    """Find the sleap-nn jobs run, and check its training code imports.

    Never raises. Slow (it imports torch): run it off the event loop.
    """
    bundled = bundled_sleap_nn()
    found = str(bundled) if bundled is not None else shutil.which("sleap-nn")
    if found is None:
        return SleapNNCheck(path=None)
    check = SleapNNCheck(path=found, bundled=bundled is not None)

    python = _python_for(Path(found))
    if python is None:
        # Can't find its Python (e.g. a Windows launcher): the version only.
        try:
            out = subprocess.run(
                [found, "--version"],
                capture_output=True,
                text=True,
                timeout=30,
                **_SUBPROCESS_KWARGS,
            )
            match = re.search(r"(\d+\.\d+[\w.+-]*)", out.stdout)
            check.version = match.group(1) if match else None
        except (OSError, subprocess.SubprocessError):
            pass
        return check

    try:
        out = subprocess.run(
            [python, "-c", _CHECK_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            **_SUBPROCESS_KWARGS,
        )
    except subprocess.TimeoutExpired:
        check.error = f"importing sleap-nn took longer than {timeout:.0f}s"
        return check
    except OSError as e:
        check.error = str(e)
        return check
    if out.returncode != 0:
        check.error = _last_error_line(out.stderr)
        return check
    try:
        info = json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return check
    check.version = info.get("version")
    check.sleap_io_version = info.get("sleap_io_version")
    extras = info.get("extras")
    check.extras = extras if isinstance(extras, dict) else None
    check.torch = info.get("torch")
    check.cuda = bool(info.get("cuda"))
    check.gpu = info.get("gpu")
    check.mps = bool(info.get("mps"))
    return check
