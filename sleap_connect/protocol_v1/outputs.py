"""Where a job's outputs go — laid out like SLEAP (folder access, stage 3).

SLEAP saves next to the labels file it trained on:

    <labels folder>/models/<run name>/          training_config.yaml, best.ckpt, …
    <labels folder>/predictions/<source>.<YYMMDD_HHMMSS>.predictions.slp
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from sleap_connect.jobs.spec import TrainJobSpec
from sleap_connect.path_containment import is_within
from sleap_connect.protocol_v1.blobs import chunk_hashes_commitment

OUTPUTS_RECORD = "outputs.json"

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_basename(raw: Optional[str], fallback: str = "predictions") -> str:
    """Turn an untrusted project/file name into a safe single path component.

    Strips directory components, path separators, traversal dots, null bytes,
    and unsafe characters so joining into an output directory can never escape.
    """
    if not isinstance(raw, str) or not raw.strip():
        return fallback
    # Take only the final segment across both POSIX and Windows separators.
    cleaned = raw.replace("\x00", "").replace("\\", "/").split("/")[-1]
    cleaned = _SAFE_NAME_RE.sub("_", cleaned).strip("._-")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:120]


def make_blob_ref(
    sha256: str,
    size: int,
    name: str,
    chunk_hashes: Optional[List[str]] = None,
) -> dict:
    """Build a `job.result` BlobRef dict, including optional `chunk_hashes_sha256`."""
    ref = {
        "sha256": sha256,
        "size": size,
        "name": name,
    }
    if chunk_hashes is not None:
        ref["chunk_hashes_sha256"] = chunk_hashes_commitment(chunk_hashes)
    return ref


def timestamp(now: Optional[datetime] = None) -> str:
    """SLEAP's run/prediction timestamp, `YYMMDD_HHMMSS`."""
    return (now or datetime.now()).strftime("%y%m%d_%H%M%S")


def train_output_root(
    spec: TrainJobSpec,
    original_labels_path: Optional[str] = None,
    may_write: Optional[Callable[[str], bool]] = None,
) -> Optional[Path]:
    """The folder a train job's `models/` (and predictions) go in."""
    is_snapshot = bool(spec.labels_content or spec.labels_url)
    if is_snapshot and not spec.output_dir and original_labels_path:
        folder = Path(original_labels_path).expanduser().resolve().parent
        if may_write is not None and not may_write(str(folder)):
            return None
    elif is_snapshot:
        if not spec.output_dir:
            return None
        folder = Path(spec.output_dir).expanduser().resolve()
        if may_write is not None and not may_write(str(folder)):
            return None
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
    elif spec.labels_path:
        folder = Path(spec.labels_path).expanduser().resolve().parent
    else:
        return None
    return folder if folder.is_dir() and os.access(folder, os.W_OK) else None


def _unquote(name: str) -> tuple:
    """(bare name, quote char or "") for a possibly Hydra-quoted run name."""
    name = name.strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in "'\"":
        return name[1:-1].replace("\\" + name[0], name[0]), name[0]
    return name, ""


def run_name_for(
    spec: TrainJobSpec, ckpt_dir: Path, now: Optional[datetime] = None
) -> str:
    """The run name to train under: the client's, else SLEAP's `<timestamp>.<model>`."""
    if spec.run_name:
        base, quote = _unquote(spec.run_name)
    else:
        model = spec.model_types[0] if spec.model_types else "model"
        base, quote = f"{timestamp(now)}.{model}", ""
    name, n = base, 2
    while (ckpt_dir / name).exists():
        name, n = f"{base}_{n}", n + 1
    if quote:
        return f"{quote}{name.replace(quote, chr(92) + quote)}{quote}"
    return name


def bare_run_name(run_name: str) -> str:
    """The folder name sleap-nn creates for `run_name` (quotes removed)."""
    return _unquote(run_name)[0]


def predictions_path(
    data_path: str,
    now: Optional[datetime] = None,
    output_dir: Optional[str] = None,
    name: Optional[str] = None,
) -> Path:
    """Where a track job's predictions go, as SLEAP names them.

    Sanitizes `name` to a safe single basename and verifies the resolved path
    remains strictly inside `output_dir` when `output_dir` is given.
    """
    data = Path(data_path).expanduser()
    if output_dir:
        out_root = Path(output_dir).expanduser().resolve()
        safe_fallback = sanitize_basename(data.name, fallback="predictions")
        stem = (
            sanitize_basename(name, fallback=safe_fallback) if name else safe_fallback
        )
        pred_dir = out_root / "predictions"
        candidate = (pred_dir / f"{stem}.{timestamp(now)}.predictions.slp").resolve()
        if not is_within(candidate, out_root):
            raise ValueError(
                f"Resolved predictions path {candidate} escapes output_dir {out_root}"
            )
        return candidate
    safe_data_name = sanitize_basename(data.name, fallback="predictions")
    filename = f"{safe_data_name}.{timestamp(now)}.predictions.slp"
    if data.suffix.lower() == ".slp":
        return data.parent / "predictions" / filename
    return data.parent / filename


def write_outputs_record(job_dir: Path, model_dir: Path) -> None:
    """Remember which folder this job's model trains into."""
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / OUTPUTS_RECORD).write_text(json.dumps({"model_dir": str(model_dir)}))


def read_model_dir(job_dir: Path) -> Optional[Path]:
    """The model folder `write_outputs_record` saved, if it finished training."""
    try:
        record = json.loads((job_dir / OUTPUTS_RECORD).read_text())
    except (OSError, ValueError):
        return None
    model_dir = Path(record.get("model_dir") or "")
    return model_dir if (model_dir / "training_config.yaml").exists() else None
