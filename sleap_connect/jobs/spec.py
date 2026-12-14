"""Job specification data types for structured job submission.

This module defines the data structures for training and inference jobs
that can be serialized, validated, and converted to sleap-nn commands.
"""

from dataclasses import dataclass, asdict, field
from typing import Any, ClassVar, Dict, Optional, List, Set, Union
import json
import math


def _check_opt_int(name: str, val: Any, *, min_val: Optional[int] = None) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")


def _check_opt_float(
    name: str,
    val: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    exclusive_min: bool = False,
) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val}")
    if min_val is not None:
        if exclusive_min and f <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {val}")
        if not exclusive_min and f < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")


def _check_opt_str(name: str, val: Any) -> None:
    if val is None:
        return
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a string, got {type(val).__name__}")
    if "\x00" in val:
        raise ValueError(f"{name} must not contain NUL bytes")


def _check_str_list(name: str, val: Any) -> None:
    if not isinstance(val, list) or not all(
        isinstance(x, str) and "\x00" not in x for x in val
    ):
        raise ValueError(f"{name} must be a list of strings")


def _check_bool(name: str, val: Any) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {type(val).__name__}")


# The classic (candidate-window) tracker's modes: `tracker` values that run
# sleap-nn's classic tracker (no `--tracker` flag).
CLASSIC_TRACKERS = ("simple", "flow", "kalman")
# sleap-nn's MOT trackers (`--tracker <name>`, sleap-nn >= 0.3.5).
MOT_TRACKERS = (
    "sort",
    "deepsort",
    "strongsort",
    "bytetrack",
    "botsort",
    "ocsort",
    "deepocsort",
)
# The MOT trackers that also associate by appearance: the only ones that
# read `appearance_threshold`.
APPEARANCE_MOT_TRACKERS = ("deepsort", "strongsort", "botsort", "deepocsort")
# A MOT tracker's geometric similarity: `similarity` -> `--scoring_method`.
MOT_SCORING_METHODS = {"oks": "oks", "iou": "iou", "euclidean_dist": "euclidean_dist"}
# Other `similarity` names a MOT tracker takes: "centroids" is the classic
# tracker's name for scoring by centroid distance.
MOT_SIMILARITY_ALIASES = {"centroids": "euclidean_dist"}
CANDIDATES_METHODS = ("fixed_window", "local_queues")

# MOT options in [0, 1].
MOT_THRESHOLD_OPTIONS = (
    "track_high_threshold",
    "track_low_threshold",
    "new_track_threshold",
    "min_match_similarity",
)
# MOT options passed to sleap-nn as `--<name> <value>`.
MOT_VALUE_OPTIONS = ("track_buffer", "min_hits", *MOT_THRESHOLD_OPTIONS)
# Fields only a MOT tracker reads (sleap-nn refuses them with the classic one).
MOT_ONLY_FIELDS = (*MOT_VALUE_OPTIONS, "appearance_threshold")


def is_mot_tracker(tracker: Optional[str]) -> bool:
    """Whether `tracker` names one of sleap-nn's MOT trackers."""
    return tracker in MOT_TRACKERS


def mot_scoring_method(similarity: Optional[str]) -> Optional[str]:
    """A MOT tracker's `--scoring_method` for `similarity`; None if unset/unknown."""
    if not similarity:
        return None
    return MOT_SCORING_METHODS.get(similarity, MOT_SIMILARITY_ALIASES.get(similarity))


@dataclass
class TrainJobSpec:
    """Specification for a training job.

    Attributes:
        config_path: Full path to config YAML file (for single model training)
        config_paths: List of config paths (for multi-model training like top-down)
        config_content: Serialized training config (YAML string) sent over datachannel
        config_contents: List of serialized configs (for multi-model pipeline training)
        model_types: Model type labels matching config_contents order
            (e.g. ["centroid", "centered_instance"])
        labels_path: Override for data_config.train_labels_path
        labels_content: Base64-encoded raw .slp bytes, sent inline when the
            client has no worker-resolvable path for the labels file (same
            "send the bytes, not a path" escape hatch config_contents already
            provides for configs). The worker materializes this to a temp
            file and uses it in place of labels_path — see
            `JobMethods._materialize_labels_content`.
        val_labels_path: Override for data_config.val_labels_path
        max_epochs: Maximum training epochs
        batch_size: Batch size for training and validation
        learning_rate: Learning rate for optimizer
        run_name: Name for the training run (used in checkpoint directory)
        resume_ckpt_path: Path to checkpoint for resuming training
        path_mappings: Maps original client-side paths to resolved worker-side paths
        post_inference: Partial TrackJobSpec dicts to chain as inference jobs
            once every job sharing this spec's `run` has completed.

    Note:
        Either config_path/config_paths, config_content, or config_contents
        must be provided. If config_content is provided, it is normalized to
        config_contents = [config_content]. For top-down training, provide
        both centroid and centered_instance configs in config_contents with
        matching model_types - they will be trained sequentially.
    """

    config_path: Optional[str] = None
    config_paths: List[str] = field(default_factory=list)
    config_content: Optional[str] = None
    config_contents: List[str] = field(default_factory=list)
    model_types: List[str] = field(default_factory=list)
    labels_path: Optional[str] = None
    labels_content: Optional[str] = None
    labels_url: Optional[str] = None
    labels_url_headers: Optional[Dict[str, str]] = None
    val_labels_path: Optional[str] = None
    max_epochs: Optional[int] = None
    batch_size: Optional[int] = None
    learning_rate: Optional[float] = None
    run_name: Optional[str] = None
    resume_ckpt_path: Optional[str] = None
    path_mappings: Dict[str, str] = field(default_factory=dict)
    # Set by the protocol v1 worker itself (overriding anything a client
    # sends) to a per-job folder, so it knows where sleap-nn put the model.
    ckpt_dir: Optional[str] = None
    # Identity of the project that submitted the job ({"name", "id"}), so a
    # client listing a worker's jobs can tell its own apart. Opaque here.
    project: Optional[Dict[str, str]] = None
    # Links jobs submitted together as one run (e.g. the centroid + centered
    # instance jobs of a top-down train), {"id": str, "index": int,
    # "count": int}. Opaque here; the client assigns and interprets it.
    # Set by the worker, never taken from a client: where sleap-nn may
    # cache images on disk (`data_config.cache_img_path`), inside the job folder.
    # Snapshot runs (uploaded labels): the shared folder to save models and
    # predictions in, chosen by the client. Ignored when the labels are a file
    # on the worker (outputs go next to it, like SLEAP).
    output_dir: Optional[str] = None
    cache_img_path: Optional[str] = None
    run: Optional[Dict[str, Any]] = None
    # Inference jobs to chain once every job in this spec's `run` has
    # completed (see `JobMethods._chain_post_inference`). Each entry is a
    # partial TrackJobSpec dict — everything a TrackJobSpec takes except
    # `type`, `data_path`, and `model_paths`, which the worker fills in
    # itself from the finished run's own labels/model output. Opaque here.
    post_inference: Optional[List[Dict[str, Any]]] = None

    def __post_init__(self):
        """Normalize config_path/config_paths and runtime-type-check all fields."""
        _check_opt_str("config_path", self.config_path)
        _check_str_list("config_paths", self.config_paths)
        _check_opt_str("config_content", self.config_content)
        _check_str_list("config_contents", self.config_contents)
        _check_str_list("model_types", self.model_types)
        _check_opt_str("labels_path", self.labels_path)
        _check_opt_str("labels_content", self.labels_content)
        _check_opt_str("labels_url", self.labels_url)
        _check_opt_str("val_labels_path", self.val_labels_path)
        _check_opt_int("max_epochs", self.max_epochs)
        _check_opt_int("batch_size", self.batch_size)
        _check_opt_float("learning_rate", self.learning_rate)
        _check_opt_str("run_name", self.run_name)
        _check_opt_str("resume_ckpt_path", self.resume_ckpt_path)
        _check_opt_str("ckpt_dir", self.ckpt_dir)
        _check_opt_str("output_dir", self.output_dir)
        _check_opt_str("cache_img_path", self.cache_img_path)
        if not isinstance(self.path_mappings, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in self.path_mappings.items()
        ):
            raise ValueError("path_mappings must be a dict of string -> string")
        if self.post_inference is not None and not isinstance(
            self.post_inference, list
        ):
            raise ValueError("post_inference must be a list of track spec objects")

        # If config_path is provided but config_paths is empty, use config_path
        if self.config_path and not self.config_paths:
            self.config_paths = [self.config_path]
        # Normalize single config_content into config_contents list
        if self.config_content and not self.config_contents:
            self.config_contents = [self.config_content]
        # Ensure we have at least one config source
        if (
            not self.config_paths
            and not self.config_path
            and not self.config_content
            and not self.config_contents
        ):
            raise ValueError(
                "Must provide either config_path, config_paths, "
                "config_content, or config_contents"
            )

    def to_json(self) -> str:
        """Serialize spec to JSON string."""
        data = {"type": "train", **asdict(self)}
        # Remove None values, empty lists, and empty dicts for cleaner JSON
        data = {k: v for k, v in data.items() if v is not None and v != [] and v != {}}
        return json.dumps(data)

    @classmethod
    def from_json(cls, data: str) -> "TrainJobSpec":
        """Deserialize spec from JSON string."""
        parsed = json.loads(data)
        parsed.pop("type", None)
        # Handle backward compatibility: config_path -> config_paths
        # Keep both fields for compatibility when coming from old format
        if "config_path" in parsed and "config_paths" not in parsed:
            parsed["config_paths"] = [parsed["config_path"]]
        # Filter to only known fields for forward compatibility
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        parsed = {k: v for k, v in parsed.items() if k in known_fields}
        return cls(**parsed)

    def to_dict(self) -> dict:
        """Convert spec to dictionary with type field."""
        data = {"type": "train", **asdict(self)}
        return {k: v for k, v in data.items() if v is not None and v != [] and v != {}}

    @classmethod
    def from_dict(cls, data: dict) -> "TrainJobSpec":
        """Create spec from dictionary."""
        data = dict(data)  # Make a copy
        data.pop("type", None)
        # Filter to only known fields for forward compatibility
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        data = {k: v for k, v in data.items() if k in known_fields}
        return cls(**data)


@dataclass
class TrackJobSpec:
    """Specification for an inference/tracking job.

    Attributes:
        data_path: Path to .slp file or video for inference (required)
        model_paths: Paths to model directories (required, can be multiple)
        output_path: Path for output predictions file
        batch_size: Batch size for inference
        peak_threshold: Peak detection threshold (0.0-1.0)
        only_suggested_frames: Deprecated; use frame_filter="suggested" instead.
            Kept for backward compatibility — when True and frame_filter is None,
            it auto-migrates to frame_filter="suggested" in __post_init__.
        frames: Frame range string (e.g., "0-100,200-300")
        frame_filter: Which subset of frames to run inference on. One of
            "suggested", "user", "predicted", "random", or None (all frames).
        video_index: Restrict inference to a single video by index. None = all
            videos in the labels file.
    """

    data_path: str
    model_paths: List[str] = field(default_factory=list)
    output_path: Optional[str] = None
    batch_size: Optional[int] = None
    peak_threshold: Optional[float] = None
    max_instances: Optional[int] = None
    integral_refinement: Optional[str] = None
    integral_patch_size: Optional[int] = None
    precision: Optional[str] = None
    upload_batches: bool = False
    flip_test: bool = False
    rescore: bool = False
    # `--rescore_threshold` (sleap-nn >= 0.4.0a0); sent only with `rescore`.
    rescore_threshold: Optional[float] = None
    bbox_nms_iou: Optional[float] = None
    # A box detector's input size (`--max_height` / `--max_width`).
    max_height: Optional[int] = None
    max_width: Optional[int] = None
    # False = `--no-trim_instances` (sleap-nn >= 0.4.0a3); unset = sleap-nn's
    # default (trim unused instance slots).
    trim_instances: Optional[bool] = None
    bbox_vis_beta: Optional[float] = None
    probpose_threshold: Optional[float] = None
    chirality_view: Optional[str] = None
    pose_nms_oks_threshold: Optional[float] = None
    pose_nms_box_iou: Optional[float] = None
    slp_version: Optional[str] = None
    centroid_only: bool = False
    centroid_output: Optional[str] = None
    n_points: Optional[int] = None
    max_edge_length_ratio: Optional[float] = None
    dist_penalty_weight: Optional[float] = None
    min_line_scores: Optional[float] = None
    device: Optional[str] = None
    runtime: Optional[str] = None
    only_suggested_frames: bool = False
    exclude_user_labeled: bool = False
    frames: Optional[str] = None
    frame_filter: Optional[str] = None
    video_index: Optional[int] = None
    path_mappings: Dict[str, str] = field(default_factory=dict)
    # Tracking parameters
    # The classic tracker ("simple", "flow", "kalman") or a MOT tracker
    # (`MOT_TRACKERS`, sleap-nn >= 0.3.5).
    tracker: Optional[str] = None
    # Classic: "oks", "iou", "centroids", "euclidean_dist", ... A MOT tracker:
    # its geometric similarity ("oks", "iou", "euclidean_dist"); unset = the
    # tracker's preset.
    similarity: Optional[str] = None
    match: Optional[str] = None  # "hungarian" or "greedy"
    track_window: Optional[int] = None
    robust: Optional[float] = None
    max_tracks: Optional[int] = None
    connect_single_breaks: bool = False
    min_match_points: Optional[int] = None
    min_new_track_points: Optional[int] = None
    scoring_reduction: Optional[str] = None
    tracking_target_instance_count: Optional[int] = None
    tracking_pre_cull_to_target: bool = False
    tracking_pre_cull_iou_threshold: Optional[float] = None
    tracking_clean_instance_count: Optional[int] = None
    tracking_clean_iou_threshold: Optional[float] = None
    of_img_scale: Optional[float] = None
    of_window_size: Optional[int] = None
    of_max_levels: Optional[int] = None
    use_kalman: bool = False
    kf_track_features: Optional[str] = None
    kf_init_frame_count: Optional[int] = None
    kf_node_indices: Optional[str] = None
    kf_reset_gap_size: Optional[int] = None
    # MOT tracker options (named like sleap-nn's flags; unset = the tracker's
    # preset). Ignored by the classic tracker.
    track_buffer: Optional[int] = None
    min_hits: Optional[int] = None
    track_high_threshold: Optional[float] = None
    track_low_threshold: Optional[float] = None
    new_track_threshold: Optional[float] = None
    min_match_similarity: Optional[float] = None
    # A cosine in [-1, 1] or "auto"; only the appearance MOT trackers read it.
    appearance_threshold: Optional[Union[float, str]] = None
    # Identity linking after tracking (either tracker family).
    link_tracklets: bool = False
    # Classic tracker only: "fixed_window" or "local_queues".
    candidates_method: Optional[str] = None
    # OKS keypoint spread (either family; read only when scoring by OKS).
    oks_stddev: Optional[float] = None
    # Classic tracker only: blend of appearance into the association score.
    appearance_weight: Optional[float] = None
    euclidean_scale: Optional[float] = None
    # Post-processing filters
    filter_overlapping: bool = False
    filter_overlapping_method: Optional[str] = None
    filter_overlapping_threshold: Optional[float] = None
    filter_min_visible_nodes: Optional[int] = None
    filter_min_visible_node_fraction: Optional[float] = None
    filter_min_mean_node_score: Optional[float] = None
    filter_min_instance_score: Optional[float] = None
    filter_min_centroid_distance: Optional[float] = None
    # Preprocessing
    ensure_channels: Optional[str] = None  # "rgb" or "grayscale"
    # Identity of the project that submitted the job ({"name", "id"}), so a
    # client listing a worker's jobs can tell its own apart. Opaque here.
    project: Optional[Dict[str, str]] = None
    # Links jobs submitted together as one run (e.g. the centroid + centered
    # instance jobs of a top-down train), {"id": str, "index": int,
    # "count": int}. Opaque here; the client assigns and interprets it.
    # Where to put predictions when `output_path` isn't set: `<output_dir>/predictions/`.
    output_dir: Optional[str] = None
    run: Optional[Dict[str, Any]] = None

    _VALID_FRAME_FILTERS: ClassVar[Set[Optional[str]]] = {
        None,
        "suggested",
        "user",
        "predicted",
        "random",
    }
    # Optional booleans whose False is a choice, not the default (unset).
    _KEEP_FALSE: ClassVar[Set[str]] = {"trim_instances"}
    _VALID_CHIRALITY_VIEWS: ClassVar[Set[Optional[str]]] = {
        None,
        "auto",
        "positive",
        "negative",
    }

    def __post_init__(self):
        """Migrate deprecated only_suggested_frames flag and validate field types."""
        if (
            not isinstance(self.data_path, str)
            or not self.data_path
            or "\x00" in self.data_path
        ):
            raise ValueError("data_path must be a non-empty string")
        _check_str_list("model_paths", self.model_paths)
        _check_opt_str("output_path", self.output_path)
        _check_opt_str("output_dir", self.output_dir)
        _check_opt_int("batch_size", self.batch_size)
        _check_opt_float("peak_threshold", self.peak_threshold)
        _check_opt_int("max_instances", self.max_instances, min_val=1)
        _check_opt_str("integral_refinement", self.integral_refinement)
        _check_opt_int("integral_patch_size", self.integral_patch_size, min_val=1)
        _check_opt_str("precision", self.precision)
        _check_bool("upload_batches", self.upload_batches)
        _check_bool("flip_test", self.flip_test)
        _check_bool("rescore", self.rescore)
        _check_opt_float(
            "rescore_threshold", self.rescore_threshold, min_val=0.0, max_val=1.0
        )
        _check_opt_float("bbox_nms_iou", self.bbox_nms_iou, min_val=0.0, max_val=1.0)
        _check_opt_int("max_height", self.max_height, min_val=1)
        _check_opt_int("max_width", self.max_width, min_val=1)
        if self.trim_instances is not None:
            _check_bool("trim_instances", self.trim_instances)
        _check_opt_float("bbox_vis_beta", self.bbox_vis_beta, min_val=0.0)
        _check_opt_float(
            "probpose_threshold", self.probpose_threshold, min_val=0.0, max_val=1.0
        )
        _check_opt_str("chirality_view", self.chirality_view)
        if self.chirality_view is not None:
            normalized_chirality = self.chirality_view.lower()
            if normalized_chirality not in self._VALID_CHIRALITY_VIEWS:
                valid = sorted(v for v in self._VALID_CHIRALITY_VIEWS if v is not None)
                raise ValueError(
                    f"chirality_view must be one of {valid} or None; "
                    f"got {self.chirality_view!r}"
                )
            self.chirality_view = normalized_chirality
        _check_opt_float(
            "pose_nms_oks_threshold",
            self.pose_nms_oks_threshold,
            min_val=0.0,
            max_val=1.0,
        )
        _check_opt_float(
            "pose_nms_box_iou", self.pose_nms_box_iou, min_val=0.0, max_val=1.0
        )
        _check_opt_str("slp_version", self.slp_version)
        _check_bool("centroid_only", self.centroid_only)
        _check_opt_str("centroid_output", self.centroid_output)
        _check_opt_int("n_points", self.n_points, min_val=1)
        _check_opt_float(
            "max_edge_length_ratio", self.max_edge_length_ratio, min_val=0.0
        )
        _check_opt_float("dist_penalty_weight", self.dist_penalty_weight, min_val=0.0)
        _check_opt_float("min_line_scores", self.min_line_scores)
        _check_opt_str("device", self.device)
        _check_opt_str("runtime", self.runtime)
        _check_bool("only_suggested_frames", self.only_suggested_frames)
        _check_bool("exclude_user_labeled", self.exclude_user_labeled)
        _check_opt_str("frames", self.frames)
        _check_opt_str("frame_filter", self.frame_filter)
        _check_opt_int("video_index", self.video_index, min_val=0)
        _check_opt_str("tracker", self.tracker)
        if self.tracker == "":
            self.tracker = None  # Empty means unset, as it always has.
        if self.tracker is not None and self.tracker not in (
            *CLASSIC_TRACKERS,
            *MOT_TRACKERS,
        ):
            raise ValueError(
                f"tracker must be one of {list(CLASSIC_TRACKERS)} (the classic "
                f"tracker) or {list(MOT_TRACKERS)} (MOT trackers); "
                f"got {self.tracker!r}"
            )
        _check_opt_str("similarity", self.similarity)
        if (
            is_mot_tracker(self.tracker)
            and self.similarity
            and mot_scoring_method(self.similarity) is None
        ):
            raise ValueError(
                f"similarity for the {self.tracker} tracker must be one of "
                f"{list(MOT_SCORING_METHODS)} or unset (the tracker's preset); "
                f"got {self.similarity!r}"
            )
        _check_opt_str("match", self.match)
        _check_opt_int("track_window", self.track_window, min_val=1)
        _check_opt_float("robust", self.robust, min_val=0.0, max_val=1.0)
        _check_opt_int("max_tracks", self.max_tracks, min_val=1)
        _check_bool("connect_single_breaks", self.connect_single_breaks)
        _check_opt_int("min_match_points", self.min_match_points, min_val=0)
        _check_opt_int("min_new_track_points", self.min_new_track_points, min_val=0)
        _check_opt_str("scoring_reduction", self.scoring_reduction)
        _check_opt_int(
            "tracking_target_instance_count",
            self.tracking_target_instance_count,
            min_val=1,
        )
        _check_bool("tracking_pre_cull_to_target", self.tracking_pre_cull_to_target)
        _check_opt_float(
            "tracking_pre_cull_iou_threshold",
            self.tracking_pre_cull_iou_threshold,
            min_val=0.0,
            max_val=1.0,
        )
        _check_opt_int(
            "tracking_clean_instance_count",
            self.tracking_clean_instance_count,
            min_val=1,
        )
        _check_opt_float(
            "tracking_clean_iou_threshold",
            self.tracking_clean_iou_threshold,
            min_val=0.0,
            max_val=1.0,
        )
        _check_opt_float(
            "of_img_scale", self.of_img_scale, min_val=0.0, exclusive_min=True
        )
        _check_opt_int("of_window_size", self.of_window_size, min_val=1)
        _check_opt_int("of_max_levels", self.of_max_levels, min_val=0)
        _check_bool("use_kalman", self.use_kalman)
        _check_opt_str("kf_track_features", self.kf_track_features)
        _check_opt_int("kf_init_frame_count", self.kf_init_frame_count, min_val=1)
        _check_opt_str("kf_node_indices", self.kf_node_indices)
        _check_opt_int("kf_reset_gap_size", self.kf_reset_gap_size, min_val=0)
        _check_opt_int("track_buffer", self.track_buffer, min_val=0)
        _check_opt_int("min_hits", self.min_hits, min_val=1)
        for name in MOT_THRESHOLD_OPTIONS:
            _check_opt_float(name, getattr(self, name), min_val=0.0, max_val=1.0)
        if isinstance(self.appearance_threshold, str):
            if self.appearance_threshold != "auto":
                raise ValueError(
                    "appearance_threshold must be 'auto' or a number in [-1, 1]; "
                    f"got {self.appearance_threshold!r}"
                )
        else:
            _check_opt_float(
                "appearance_threshold",
                self.appearance_threshold,
                min_val=-1.0,
                max_val=1.0,
            )
        _check_bool("link_tracklets", self.link_tracklets)
        _check_opt_str("candidates_method", self.candidates_method)
        if (
            self.candidates_method is not None
            and self.candidates_method not in CANDIDATES_METHODS
        ):
            raise ValueError(
                f"candidates_method must be one of {list(CANDIDATES_METHODS)} or "
                f"unset; got {self.candidates_method!r}"
            )
        _check_opt_float("oks_stddev", self.oks_stddev, min_val=0.0, exclusive_min=True)
        _check_opt_float(
            "appearance_weight", self.appearance_weight, min_val=0.0, max_val=1.0
        )
        _check_opt_float(
            "euclidean_scale", self.euclidean_scale, min_val=0.0, exclusive_min=True
        )
        self._check_tracker_options()
        _check_bool("filter_overlapping", self.filter_overlapping)
        _check_opt_str("filter_overlapping_method", self.filter_overlapping_method)
        _check_opt_float(
            "filter_overlapping_threshold",
            self.filter_overlapping_threshold,
            min_val=0.0,
            max_val=1.0,
        )
        _check_opt_int(
            "filter_min_visible_nodes", self.filter_min_visible_nodes, min_val=0
        )
        _check_opt_float(
            "filter_min_visible_node_fraction",
            self.filter_min_visible_node_fraction,
            min_val=0.0,
            max_val=1.0,
        )
        _check_opt_float(
            "filter_min_mean_node_score", self.filter_min_mean_node_score, min_val=0.0
        )
        _check_opt_float(
            "filter_min_instance_score", self.filter_min_instance_score, min_val=0.0
        )
        _check_opt_float(
            "filter_min_centroid_distance",
            self.filter_min_centroid_distance,
            min_val=0.0,
        )
        _check_opt_str("ensure_channels", self.ensure_channels)

        # Backward-compat migration: only_suggested_frames=True -> frame_filter="suggested"
        if self.only_suggested_frames and self.frame_filter is None:
            self.frame_filter = "suggested"
        if self.frame_filter not in self._VALID_FRAME_FILTERS:
            valid = sorted(v for v in self._VALID_FRAME_FILTERS if v is not None)
            raise ValueError(
                f"frame_filter must be one of {valid} or None; "
                f"got {self.frame_filter!r}"
            )

    def _check_tracker_options(self) -> None:
        """Refuse tracker options the chosen tracker can't take.

        sleap-nn refuses each of these with a usage error, so they are refused
        here, when the job is submitted. The classic tracker's original
        options next to a MOT tracker are not refused: they are not sent.
        """
        if is_mot_tracker(self.tracker):
            problems = [
                f"{name} is an option of the classic tracker"
                for name in ("candidates_method", "euclidean_scale")
                if getattr(self, name) is not None
            ]
            if self.appearance_weight:
                problems.append("appearance_weight is an option of the classic tracker")
            if (
                self.appearance_threshold is not None
                and self.tracker not in APPEARANCE_MOT_TRACKERS
            ):
                problems.append(
                    "appearance_threshold only applies to the appearance "
                    f"trackers ({', '.join(APPEARANCE_MOT_TRACKERS)})"
                )
            if self.oks_stddev is not None and self.similarity != "oks":
                problems.append(
                    "oks_stddev only applies with similarity 'oks' "
                    "(a tracker's preset never scores by OKS)"
                )
            if problems:
                raise ValueError(
                    f"with tracker {self.tracker!r}: {'; '.join(problems)}"
                )
            return
        mot_only = [name for name in MOT_ONLY_FIELDS if getattr(self, name) is not None]
        if mot_only:
            raise ValueError(
                f"{', '.join(mot_only)} only appl"
                f"{'ies' if len(mot_only) == 1 else 'y'} to the MOT trackers "
                f"({', '.join(MOT_TRACKERS)}), not the classic tracker"
            )
        motion = "kalman" if self.use_kalman else self.tracker
        if self.appearance_weight and motion in ("flow", "kalman"):
            raise ValueError(
                f"appearance_weight can't be used with the {motion} tracker; "
                "use the simple tracker, or set appearance_weight to 0"
            )

    def to_json(self) -> str:
        """Serialize spec to JSON string."""
        data = {"type": "track", **asdict(self)}
        # Remove None values and False booleans for cleaner JSON
        data = {
            k: v
            for k, v in data.items()
            if v is not None and (v is not False or k in self._KEEP_FALSE) and v != []
        }
        # Always include model_paths even if empty (it's required)
        if "model_paths" not in data:
            data["model_paths"] = self.model_paths
        return json.dumps(data)

    @classmethod
    def from_json(cls, data: str) -> "TrackJobSpec":
        """Deserialize spec from JSON string."""
        parsed = json.loads(data)
        parsed.pop("type", None)
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        parsed = {k: v for k, v in parsed.items() if k in known_fields}
        return cls(**parsed)

    def to_dict(self) -> dict:
        """Convert spec to dictionary with type field."""
        data = {"type": "track", **asdict(self)}
        return {
            k: v
            for k, v in data.items()
            if v is not None and (v is not False or k in self._KEEP_FALSE) and v != []
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrackJobSpec":
        """Create spec from dictionary."""
        data = dict(data)  # Make a copy
        data.pop("type", None)
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        data = {k: v for k, v in data.items() if k in known_fields}
        return cls(**data)


def parse_job_spec(json_str: str) -> Union[TrainJobSpec, TrackJobSpec]:
    """Parse a JSON string into the appropriate job spec type.

    Args:
        json_str: JSON string with "type" field indicating spec type

    Returns:
        TrainJobSpec or TrackJobSpec depending on type field

    Raises:
        ValueError: If type field is missing or unknown
    """
    parsed = json.loads(json_str)
    job_type = parsed.get("type")

    if job_type == "train":
        return TrainJobSpec.from_json(json_str)
    elif job_type == "track":
        return TrackJobSpec.from_json(json_str)
    else:
        raise ValueError(f"Unknown job type: {job_type}")
