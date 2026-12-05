"""Job path jailing and strict training YAML validation (C2, H2, H4).

Security invariants:
- Paired devices' jobs may ONLY read/write inside shared folders or `runs_dir`.
- Hard-excludes `data_dir` (except `runs_dir`), `trust_store_dir` (even in
  `--ephemeral`), `url_cache`, and sensitive home dotdirs (`~/.sleap/connect`,
  `~/.sleap/app`, their old names `~/.sleap-connect`, `~/.sleap-rtc`,
  `~/.sleap-app`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.netrc`,
  `~/.git-credentials`, `~/.config/gcloud`; `~/.sleap/models` is not secret).
- Rejects `hydra:`, `defaults:`, `_target_` (and `_convert_`/`_partial_`/
  `_recursive_`), ANY `${...}` OmegaConf interpolation, and fails closed on
  `yaml.YAMLError` in `validate_training_yaml()`.
- Rejects `${...}` interpolation and traversal in `run_name_escapes()`.
- Checks `trainer_config.resume_ckpt_path` in `config_read_paths()`.
- Validates every `post_inference` entry's path overrides at `submit()` time.
"""

import os
import posixpath
import re
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import yaml

from sleap_connect.jobs.spec import TrackJobSpec, TrainJobSpec
from sleap_connect.path_containment import excluded_by_any, within_any
from sleap_connect.protocol_v1.errors import (
    JOB_PATH_NOT_SHARED,
    JOB_SPEC_INVALID,
    ProtocolError,
)
from sleap_connect.protocol_v1.security import sensitive_excluded_paths

_FORBIDDEN_YAML_KEYS = frozenset(
    {"hydra", "defaults", "_target_", "_convert_", "_partial_", "_recursive_"}
)
_INTERPOLATION_RE = re.compile(r"\$\{")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
# Standard HuggingFace `<owner>/<repo>` or single-segment timm model IDs.
_HF_HUB_ID_RE = re.compile(r"^(?:hf[-_]hub:)?[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")


def _resolve(path: Union[str, Path]) -> Path:
    return Path(os.path.expanduser(str(path))).resolve()


def _unquote(name: str) -> str:
    """Undo the Hydra quoting a client may send (`'my run'`)."""
    name = name.strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in "'\"":
        quote = name[0]
        name = name[1:-1].replace("\\" + quote, quote)
    return name


def run_name_escapes(name: str) -> bool:
    """Whether a run name would escape the checkpoint folder or inject Hydra syntax."""
    if not isinstance(name, str) or not name.strip():
        return True
    if "\x00" in name or "\n" in name or "\r" in name:
        return True
    if _INTERPOLATION_RE.search(name):
        return True
    base = "/ckpt"
    unquoted = _unquote(name).replace("\\", "/")
    if _INTERPOLATION_RE.search(unquoted):
        return True
    if re.match(r"^[A-Za-z]:", unquoted):
        return True
    joined = posixpath.normpath(posixpath.join(base, unquoted))
    return not joined.startswith(base + "/")


def _walk_yaml_validate(node: Any, path_prefix: str = "") -> None:
    """Recursively reject Hydra/OmegaConf execution/env-exfil directives."""
    if isinstance(node, dict):
        for k, v in node.items():
            key_str = str(k)
            if key_str in _FORBIDDEN_YAML_KEYS:
                raise ProtocolError(
                    JOB_SPEC_INVALID,
                    f"Forbidden Hydra/OmegaConf key {key_str!r} in training config",
                )
            if _INTERPOLATION_RE.search(key_str):
                raise ProtocolError(
                    JOB_SPEC_INVALID,
                    "OmegaConf interpolation (${...}) is not permitted in training config keys",
                )
            _walk_yaml_validate(
                v, f"{path_prefix}.{key_str}" if path_prefix else key_str
            )
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _walk_yaml_validate(item, f"{path_prefix}[{idx}]")
    elif isinstance(node, str):
        if _INTERPOLATION_RE.search(node):
            raise ProtocolError(
                JOB_SPEC_INVALID,
                f"OmegaConf interpolation (${{...}}) is not permitted in training config ({path_prefix or 'value'})",
            )


def validate_training_yaml(text: str) -> dict:
    """Parse and strictly validate a sleap-nn training YAML config.

    Fails closed on `yaml.YAMLError`, non-mapping roots, forbidden Hydra keys
    (`hydra`, `defaults`, `_target_`, ...), and any `${...}` OmegaConf interpolation.
    """
    if not isinstance(text, str):
        raise ProtocolError(JOB_SPEC_INVALID, "Training config must be a YAML string")
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ProtocolError(
            JOB_SPEC_INVALID, f"Invalid YAML in training config: {e}"
        ) from None
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ProtocolError(
            JOB_SPEC_INVALID, "Training config YAML root must be a mapping"
        )
    _walk_yaml_validate(parsed)
    return parsed


class JobPathPolicy:
    """Checks a job spec's paths against the folders it may use."""

    def __init__(
        self,
        shared_roots,
        runs_dir: Path,
        data_dir: Optional[Path] = None,
        extra_excluded_dirs: Sequence[Path] = (),
    ):
        self._shared_roots = shared_roots
        self._runs_dir = Path(runs_dir).resolve()
        self._data_dir = Path(data_dir).resolve() if data_dir else None
        self._extra_excluded_dirs = tuple(
            Path(d).resolve() for d in extra_excluded_dirs
        )

    def _excluded_dirs(self) -> List[Path]:
        excluded: List[Path] = list(self._extra_excluded_dirs)
        if self._data_dir is not None:
            excluded.append(self._data_dir)
        excluded.extend(sensitive_excluded_paths())
        return excluded

    def roots(self) -> List[Path]:
        return [_resolve(p) for p in self._shared_roots()] + [self._runs_dir]

    def check(self, spec) -> None:
        """Raise `job.path_not_shared` or `job.spec_invalid` for disallowed paths/YAML."""
        roots = self.roots()
        if isinstance(spec, TrainJobSpec):
            self._check_train(spec, roots)
        elif isinstance(spec, TrackJobSpec):
            self._check_track(spec, roots)

    def _check_train(self, spec: TrainJobSpec, roots: List[Path]) -> None:
        names = [spec.run_name, *(spec.model_types or [])]
        for name in names:
            if name and run_name_escapes(name):
                raise ProtocolError(
                    JOB_PATH_NOT_SHARED,
                    f'Run name "{name}" is invalid or would put the model outside its job folder.',
                    {"field": "run_name", "path": name},
                )

        uploads_labels = bool(spec.labels_content or spec.labels_url)
        if spec.output_dir and uploads_labels:
            self._require("output_dir", spec.output_dir, roots, write=True)

        reads = [
            ("labels_path", spec.labels_path),
            ("val_labels_path", spec.val_labels_path),
            ("resume_ckpt_path", spec.resume_ckpt_path),
            *(("config_path", p) for p in spec.config_paths or []),
        ]
        for field, path in reads:
            if path:
                self._require(field, path, roots)

        overrides_train = bool(spec.labels_path or uploads_labels)
        for text in self._config_texts(spec):
            # Strict fail-closed YAML validation (C2).
            validate_training_yaml(text)
            for field, path in config_read_paths(
                text,
                overrides_train=overrides_train,
                overrides_val=bool(spec.val_labels_path),
                overrides_resume=bool(spec.resume_ckpt_path),
            ):
                self._require(field, path, roots)

        # Validate post_inference entries at submit() time (H2).
        if spec.post_inference:
            for idx, entry in enumerate(spec.post_inference):
                if not isinstance(entry, dict):
                    raise ProtocolError(
                        JOB_SPEC_INVALID,
                        f"post_inference[{idx}] must be an object",
                    )
                for pfield in ("output_path", "output_dir"):
                    val = entry.get(pfield)
                    if val is not None:
                        if not isinstance(val, str) or not val:
                            raise ProtocolError(
                                JOB_SPEC_INVALID,
                                f"post_inference[{idx}].{pfield} must be a string",
                            )
                        self._require(
                            f"post_inference[{idx}].{pfield}", val, roots, write=True
                        )
                if entry.get("data_path"):
                    if not isinstance(entry["data_path"], str):
                        raise ProtocolError(
                            JOB_SPEC_INVALID,
                            f"post_inference[{idx}].data_path must be a string",
                        )
                    self._require(
                        f"post_inference[{idx}].data_path", entry["data_path"], roots
                    )
                if entry.get("model_paths"):
                    if not isinstance(entry["model_paths"], list):
                        raise ProtocolError(
                            JOB_SPEC_INVALID,
                            f"post_inference[{idx}].model_paths must be a list",
                        )
                    for mp in entry["model_paths"]:
                        if not isinstance(mp, str):
                            raise ProtocolError(
                                JOB_SPEC_INVALID,
                                f"post_inference[{idx}].model_paths entries must be strings",
                            )
                        self._require(f"post_inference[{idx}].model_paths", mp, roots)

    def _check_track(self, spec: TrackJobSpec, roots: List[Path]) -> None:
        self._require("data_path", spec.data_path, roots)
        for path in spec.model_paths or []:
            self._require("model_paths", path, roots)
        if spec.output_path:
            self._require("output_path", spec.output_path, roots, write=True)
        if spec.output_dir:
            self._require("output_dir", spec.output_dir, roots, write=True)

    @staticmethod
    def _config_texts(spec: TrainJobSpec) -> Iterable[str]:
        """Config YAML the job will run with: inline contents, then config files."""
        for content in spec.config_contents or []:
            for old, new in (spec.path_mappings or {}).items():
                content = content.replace(old, new)
            yield content
        if spec.config_content and not spec.config_contents:
            yield spec.config_content
        for path in spec.config_paths or []:
            try:
                yield Path(path).read_text(encoding="utf-8")
            except OSError:
                continue

    def allows(self, path: Union[str, Path]) -> bool:
        """Whether a job/media/blob access may use `path` (yes/no)."""
        try:
            self._require("path", str(path), self.roots())
            return True
        except ProtocolError:
            return False

    def _require(
        self, field: str, path: str, roots: List[Path], write: bool = False
    ) -> None:
        try:
            resolved = _resolve(path)
        except (OSError, ValueError):
            raise ProtocolError(
                JOB_PATH_NOT_SHARED,
                f"Invalid path for {field}: {path!r}",
                {"field": field, "path": path},
            ) from None

        # Check explicit extra exclusions (e.g. url_cache, trust_store_dir)
        # BEFORE the runs_dir allow check so nothing under url_cache or
        # trust_store_dir is ever allowed.
        # Containment is by file identity, so a case-/normalisation-variant
        # spelling of an excluded dir is still that dir (path_containment).
        in_extra_excluded = excluded_by_any(resolved, self._extra_excluded_dirs)
        if not in_extra_excluded and within_any(resolved, [self._runs_dir]):
            return

        if within_any(resolved, roots) and not excluded_by_any(
            resolved, self._excluded_dirs()
        ):
            return

        shared = [str(r) for r in roots if r != self._runs_dir]
        folder = resolved.parent if resolved.suffix else resolved
        where = ", ".join(shared) if shared else "none"
        verb = "write to" if write else "read"
        raise ProtocolError(
            JOB_PATH_NOT_SHARED,
            f"This job would {verb} {path} ({field}), which is outside the worker's "
            f"shared folders ({where}). To allow it, run on the worker: "
            f'sleap-connect add-folder "{folder}"',
            {"field": field, "path": path, "shared_folders": shared},
        )


def _as_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str) and v]
    return [value] if isinstance(value, str) and value else []


def _extract_local_model_path(value: str) -> Optional[str]:
    """Return a local path if `value` refers to local files rather than a Hub ID.

    Hub identifiers like `facebook/dinov3-vits16-pretrain-lvd1689m`,
    `facebook/dinov2-small`, `timm/vit_small_patch14_dinov2.lvd142m`,
    `hf-hub:timm/...`, and `vit_small_patch14_dinov2.lvd142m` return `None`.
    Absolute, home-relative, explicit relative (`./`, `../`), Windows,
    `local-dir:` / `file://`, multi-segment (3+ parts), or existing local paths
    return the filesystem path string to be checked against `JobPathPolicy`.
    """
    s = value.strip()
    if not s:
        return None
    if s.startswith("local-dir:"):
        return s[len("local-dir:") :] or "."
    if s.startswith("file://"):
        return s[len("file://") :] or "."
    if s.startswith(("hf-hub:", "hf_hub:")):
        rest = s.split(":", 1)[1]
        if "\\" in rest or ".." in rest.split("/") or rest.startswith(("/", "~")):
            return rest
        return None
    if (
        s.startswith(("/", "~", "./", "../"))
        or s in (".", "..")
        or "\\" in s
        or _WIN_DRIVE_RE.match(s)
        or s.endswith("/")
    ):
        return s
    parts = s.split("/")
    if len(parts) > 2 or any(p in (".", "..") for p in parts):
        return s
    try:
        if os.path.exists(os.path.expanduser(s)):
            return s
    except OSError:
        pass
    if not _HF_HUB_ID_RE.match(s):
        return s
    return None


def config_read_paths(
    text: str,
    *,
    overrides_train: bool,
    overrides_val: bool,
    overrides_resume: bool = False,
) -> List[Tuple[str, str]]:
    """`(field, path)` for every file a sleap-nn training config reads.

    Raises `ProtocolError(JOB_SPEC_INVALID)` on invalid YAML (fail-closed).
    """
    cfg = validate_training_yaml(text)
    data = cfg.get("data_config") or {}
    model = cfg.get("model_config") or {}
    trainer = cfg.get("trainer_config") or {}
    if not isinstance(data, dict):
        data = {}
    if not isinstance(model, dict):
        model = {}
    if not isinstance(trainer, dict):
        trainer = {}

    out: List[Tuple[str, str]] = []
    if not overrides_train:
        out += [
            ("train_labels_path", p) for p in _as_list(data.get("train_labels_path"))
        ]
    if not overrides_val:
        out += [("val_labels_path", p) for p in _as_list(data.get("val_labels_path"))]
    out += [("test_file_path", p) for p in _as_list(data.get("test_file_path"))]
    for key in ("pretrained_backbone_weights", "pretrained_head_weights"):
        out += [(key, p) for p in _as_list(model.get(key))]
    init_from = model.get("init_from")
    if isinstance(init_from, dict):
        out += [("init_from.path", p) for p in _as_list(init_from.get("path"))]
    backbone = model.get("backbone_config")
    if isinstance(backbone, dict):
        dinov2_windowed = backbone.get("dinov2_windowed")
        if isinstance(dinov2_windowed, dict):
            for raw in _as_list(dinov2_windowed.get("weights")):
                local_path = _extract_local_model_path(raw)
                if local_path is not None:
                    out.append(
                        (
                            "model_config.backbone_config.dinov2_windowed.weights",
                            local_path,
                        )
                    )
        pretrained = backbone.get("pretrained")
        if isinstance(pretrained, dict):
            for raw in _as_list(pretrained.get("model_name")):
                local_path = _extract_local_model_path(raw)
                if local_path is not None:
                    out.append(
                        (
                            "model_config.backbone_config.pretrained.model_name",
                            local_path,
                        )
                    )
    if not overrides_resume:
        out += [
            ("trainer_config.resume_ckpt_path", p)
            for p in _as_list(trainer.get("resume_ckpt_path"))
        ]
    distillation = trainer.get("distillation")
    if isinstance(distillation, dict):
        out += [
            ("distillation.teacher", p) for p in _as_list(distillation.get("teacher"))
        ]
    coordinate_losses = trainer.get("coordinate_losses")
    if isinstance(coordinate_losses, dict):
        out += [
            ("trainer_config.coordinate_losses.autoencoder", p)
            for p in _as_list(coordinate_losses.get("autoencoder"))
        ]
    gram_anchoring = trainer.get("gram_anchoring")
    if isinstance(gram_anchoring, dict):
        for raw in _as_list(gram_anchoring.get("teacher_model_name")):
            local_path = _extract_local_model_path(raw)
            if local_path is not None:
                out.append(
                    ("trainer_config.gram_anchoring.teacher_model_name", local_path)
                )
    return out


def config_sets_cache_dir(text: str) -> bool:
    """Whether a training config sets `data_config.cache_img_path` (writes images)."""
    try:
        cfg = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return False
    data = (cfg.get("data_config") or {}) if isinstance(cfg, dict) else {}
    return bool(isinstance(data, dict) and data.get("cache_img_path"))
