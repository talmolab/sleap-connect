"""Command building from validated job specifications.

This module converts job specifications into sleap-nn CLI commands,
handling config path splitting, Hydra overrides, and optional flags.
"""

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from sleap_connect.jobs.sleap_nn import (
    MIN_APPEARANCE_WEIGHT_VERSION,
    MIN_MOT_TRACKER_VERSION,
    MIN_PREDICT_VERSION,
    MIN_RESCORE_THRESHOLD_VERSION,
    MIN_TRIM_INSTANCES_VERSION,
    detect_sleap_nn_version,
    is_older_than,
    sleap_nn_command,
    sleap_nn_supports_predict,
)
from sleap_connect.jobs.spec import (
    CLASSIC_TRACKERS,
    MOT_VALUE_OPTIONS,
    TrainJobSpec,
    TrackJobSpec,
    is_mot_tracker,
    mot_scoring_method,
)

# Default ZMQ ports for progress reporting
DEFAULT_ZMQ_PORTS = {
    "controller": 9000,
    "publish": 9001,
}

# Map TrackJobSpec.frame_filter values to actual sleap-nn track CLI flags.
# Verified against `sleap-nn track --help`. sleap-nn uses underscored names
# (e.g. --only_suggested_frames, not --frames-only-suggested). There is
# currently no "random frames" flag in sleap-nn, so frame_filter="random"
# is rejected at command-build time with NotImplementedError.
_FRAME_FILTER_FLAGS = {
    "suggested": "--only_suggested_frames",
    "user": "--only_labeled_frames",
    "predicted": "--only_predicted_frames",
}


class UnsupportedJobError(ValueError):
    """The worker's sleap-nn can't run a job as asked (it is too old)."""


class _Need(NamedTuple):
    """A job option that needs a newer sleap-nn than some workers have."""

    what: str
    minimum: str
    instead: str  # What to change in the job instead of updating sleap-nn.


def _sleap_nn_needs(spec: TrackJobSpec) -> List[_Need]:
    """The options in `spec` that need more than sleap-nn's oldest `track`."""
    needs = []
    if is_mot_tracker(spec.tracker):
        needs.append(
            _Need(
                f"The {spec.tracker} tracker",
                MIN_MOT_TRACKER_VERSION,
                f"choose the classic tracker ({' / '.join(CLASSIC_TRACKERS)})",
            )
        )
    else:
        # The spec already refused MOT-only fields and a blend with a motion
        # model, so these are classic options that would be sent.
        if spec.appearance_weight:
            needs.append(
                _Need(
                    "Appearance weight",
                    MIN_APPEARANCE_WEIGHT_VERSION,
                    "set appearance_weight to 0",
                )
            )
        for name in ("candidates_method", "oks_stddev"):
            if getattr(spec, name) is not None:
                needs.append(
                    _Need(
                        f"{name} (sleap-nn predict)",
                        MIN_PREDICT_VERSION,
                        f"leave {name} unset",
                    )
                )
    if spec.link_tracklets:
        needs.append(
            _Need(
                "Identity linking (link_tracklets)",
                MIN_MOT_TRACKER_VERSION,
                "turn off link_tracklets",
            )
        )
    if spec.rescore and spec.rescore_threshold is not None:
        needs.append(
            _Need(
                "Rescore keypoint threshold (rescore_threshold)",
                MIN_RESCORE_THRESHOLD_VERSION,
                "leave rescore_threshold unset",
            )
        )
    if spec.trim_instances is False:
        needs.append(
            _Need(
                "Keeping unused instance slots (trim_instances: false)",
                MIN_TRIM_INSTANCES_VERSION,
                "leave trim_instances unset",
            )
        )
    return needs


def _mot_tracking_args(spec: TrackJobSpec) -> List[str]:
    """`--tracking --tracker <name>` and the options a MOT tracker takes.

    sleap-nn refuses every classic-only flag given with a MOT tracker, even at
    its default value, so none is emitted here, whatever else the spec holds
    (`match`, `track_window`, `robust`, flow / Kalman, cull / clean, ...).
    The spec refuses the combinations a client would set on purpose
    (`TrackJobSpec._check_tracker_options`).
    """
    args = ["--tracking", "--tracker", spec.tracker]
    scoring = mot_scoring_method(spec.similarity)
    if scoring:
        args.extend(["--scoring_method", scoring])
    if spec.max_tracks is not None:
        args.extend(["--max_tracks", str(spec.max_tracks)])
    for name in MOT_VALUE_OPTIONS:
        value = getattr(spec, name)
        if value is not None:
            args.extend([f"--{name}", str(value)])
    if spec.appearance_threshold is not None:
        args.extend(["--appearance_threshold", str(spec.appearance_threshold)])
    if spec.oks_stddev is not None:
        args.extend(["--oks_stddev", str(spec.oks_stddev)])
    if spec.link_tracklets:
        args.append("--link_tracklets")
    return args


class CommandBuilder:
    """Builds sleap-nn commands from validated job specifications.

    This class converts TrainJobSpec and TrackJobSpec into command lists
    that can be executed via subprocess. Commands are built as lists of
    strings (not shell strings) for secure execution.
    """

    def __init__(self, sleap_nn_version: Optional[str] = None):
        """Initialize the builder.

        Args:
            sleap_nn_version: Explicit `sleap-nn` version string used to pick
                between `predict` (>= 0.3.2) and legacy `track` (< 0.3.2).
                When omitted, auto-detected from the installed `sleap-nn`.
        """
        self._sleap_nn_version = sleap_nn_version

    def build_train_command(
        self,
        spec: TrainJobSpec,
        zmq_ports: Optional[Dict[str, int]] = None,
        config_index: int = 0,
        run_name_override: Optional[str] = None,
    ) -> List[str]:
        """Build sleap-nn train command from job spec.

        Args:
            spec: Validated TrainJobSpec
            zmq_ports: Optional dict with 'controller' and 'publish' ports
                      for ZMQ progress reporting
            config_index: Index of config to use when spec has multiple configs

        Returns:
            Command as list of strings

        Example:
            >>> builder = CommandBuilder()
            >>> spec = TrainJobSpec(config_paths=["/vast/project/centroid.yaml"])
            >>> cmd = builder.build_train_command(spec)
            >>> # ['sleap-nn', 'train', '--config-name', 'centroid.yaml', ...]
        """
        cmd = [sleap_nn_command(), "train"]

        # Config path - split into name and directory
        config_path = Path(spec.config_paths[config_index])
        cmd.extend(["--config-name", config_path.name])
        cmd.extend(["--config-dir", config_path.parent.as_posix()])

        # Data path overrides (Hydra syntax)
        # sleap-nn expects train_labels_path as a list
        if spec.labels_path:
            cmd.append(f"data_config.train_labels_path=[{spec.labels_path}]")

        if spec.val_labels_path:
            cmd.append(f"data_config.val_labels_path={spec.val_labels_path}")

        # Training hyperparameter overrides
        if spec.max_epochs is not None:
            cmd.append(f"trainer_config.max_epochs={spec.max_epochs}")

        if spec.batch_size is not None:
            # Apply to both train and val data loaders
            cmd.append(f"trainer_config.train_data_loader.batch_size={spec.batch_size}")
            cmd.append(f"trainer_config.val_data_loader.batch_size={spec.batch_size}")

        if spec.learning_rate is not None:
            cmd.append(f"trainer_config.optimizer.lr={spec.learning_rate}")

        # Determine run_name: caller-supplied override takes top priority (used
        # by the worker pipeline to inject a timestamped name), then
        # spec.run_name, then the per-model model_types entry as a last resort.
        effective_run_name = (
            run_name_override
            or spec.run_name
            or (
                spec.model_types[config_index]
                if spec.model_types and config_index < len(spec.model_types)
                else None
            )
        )
        if effective_run_name:
            cmd.append(f"trainer_config.run_name={effective_run_name}")

        if spec.ckpt_dir:
            cmd.append(f"trainer_config.ckpt_dir={spec.ckpt_dir}")

        if getattr(spec, "cache_img_path", None):
            cmd.append(f"data_config.cache_img_path={spec.cache_img_path}")

        if spec.resume_ckpt_path:
            cmd.append(f"trainer_config.resume_ckpt_path={spec.resume_ckpt_path}")

        # ZMQ ports for progress reporting
        # Use ++ prefix to add or override (config may already contain zmq keys)
        ports = zmq_ports or DEFAULT_ZMQ_PORTS
        cmd.append(
            f"++trainer_config.zmq.controller_port={ports.get('controller', 9000)}"
        )
        cmd.append(f"++trainer_config.zmq.publish_port={ports.get('publish', 9001)}")

        return cmd

    def build_train_commands(
        self,
        spec: TrainJobSpec,
        zmq_ports: Optional[Dict[str, int]] = None,
    ) -> List[List[str]]:
        """Build sleap-nn train commands for all configs in spec.

        For multi-model training (e.g., top-down with centroid + centered_instance),
        this returns a list of commands to be executed sequentially.

        Args:
            spec: Validated TrainJobSpec with one or more configs
            zmq_ports: Optional dict with 'controller' and 'publish' ports

        Returns:
            List of commands, each as a list of strings
        """
        commands = []
        for i in range(len(spec.config_paths)):
            commands.append(self.build_train_command(spec, zmq_ports, config_index=i))
        return commands

    def build_track_command(self, spec: TrackJobSpec) -> List[str]:
        """Build sleap-nn inference command (`predict` >= 0.3.2, else `track`).

        Args:
            spec: Validated TrackJobSpec

        Returns:
            Command as list of strings

        Example:
            >>> builder = CommandBuilder()
            >>> spec = TrackJobSpec(
            ...     data_path="/vast/data.slp",
            ...     model_paths=["/vast/models/centroid"],
            ... )
            >>> cmd = builder.build_track_command(spec)
            >>> # ['sleap-nn', 'predict', '--data_path', '/vast/data.slp', ...]
        """
        self.check_supported(spec)
        use_predict = sleap_nn_supports_predict(self._sleap_nn_version)
        subcommand = "predict" if use_predict else "track"
        cmd = [sleap_nn_command(), subcommand]

        # Required arguments
        cmd.extend(["--data_path", spec.data_path])

        # Model paths (can be multiple)
        for model_path in spec.model_paths:
            cmd.extend(["--model_paths", model_path])

        # Optional arguments
        if spec.output_path:
            cmd.extend(["-o", spec.output_path])

        if spec.batch_size is not None:
            cmd.extend(["--batch_size", str(spec.batch_size)])

        if spec.device and spec.device != "auto":
            cmd.extend(["--device", spec.device])

        if use_predict and spec.runtime and spec.runtime != "auto":
            cmd.extend(["--runtime", spec.runtime])

        if use_predict and spec.centroid_only:
            cmd.append("--centroid_only")
            if spec.centroid_output == "centroid":
                cmd.extend(["--centroid-output", "centroid"])

        if spec.max_instances is not None:
            cmd.extend(["--max_instances", str(spec.max_instances)])

        if spec.peak_threshold is not None:
            cmd.extend(["--peak_threshold", str(spec.peak_threshold)])

        # Peak refinement: `predict` (>= 0.4) defaults to `auto` (DARK for
        # top-down, integral otherwise), so omit when `"auto"` or unset;
        # legacy `track` only understands `"integral"` or `"none"`.
        if spec.integral_refinement is not None:
            refinement = spec.integral_refinement
            if not use_predict:
                if refinement == "none":
                    cmd.extend(["--integral_refinement", "none"])
                else:
                    cmd.extend(["--integral_refinement", "integral"])
                    if spec.integral_patch_size is not None:
                        cmd.extend(
                            ["--integral_patch_size", str(spec.integral_patch_size)]
                        )
            else:
                if refinement != "auto":
                    cmd.extend(["--integral_refinement", refinement])
                if spec.integral_patch_size is not None and (
                    refinement == "integral"
                    or (refinement == "auto" and spec.integral_patch_size != 5)
                ):
                    cmd.extend(["--integral_patch_size", str(spec.integral_patch_size)])
        elif spec.integral_patch_size is not None:
            cmd.extend(["--integral_patch_size", str(spec.integral_patch_size)])

        # sleap-nn 0.4 predict options (emitted only when non-default so 0.3.x
        # workers never see unknown flags when defaults are kept).
        if use_predict:
            if spec.precision and spec.precision != "32":
                cmd.extend(["--precision", spec.precision])
            if spec.upload_batches:
                cmd.append("--upload_batches")
            if spec.flip_test:
                cmd.append("--flip_test")
            if spec.rescore:
                cmd.append("--rescore")
                # sleap-nn ignores it (with a warning) without --rescore.
                if spec.rescore_threshold is not None:
                    cmd.extend(["--rescore_threshold", str(spec.rescore_threshold)])
            if spec.trim_instances is False:
                cmd.append("--no-trim_instances")
            if spec.bbox_nms_iou is not None:
                cmd.extend(["--bbox_nms_iou", str(spec.bbox_nms_iou)])
            if spec.bbox_vis_beta is not None:
                cmd.extend(["--bbox_vis_beta", str(spec.bbox_vis_beta)])
            if spec.probpose_threshold is not None:
                cmd.extend(["--probpose_threshold", str(spec.probpose_threshold)])
            if spec.chirality_view is not None:
                cmd.extend(["--chirality_view", spec.chirality_view])
            if spec.pose_nms_oks_threshold is not None:
                cmd.extend(
                    ["--pose_nms_oks_threshold", str(spec.pose_nms_oks_threshold)]
                )
            if spec.pose_nms_box_iou is not None:
                cmd.extend(["--pose_nms_box_iou", str(spec.pose_nms_box_iou)])

        # A box detector's input size; `track` takes these flags too.
        if spec.max_height is not None:
            cmd.extend(["--max_height", str(spec.max_height)])
        if spec.max_width is not None:
            cmd.extend(["--max_width", str(spec.max_width)])

        if spec.slp_version and spec.slp_version != "auto":
            cmd.extend(["--slp_version", spec.slp_version])

        # Bottom-up grouping options
        if spec.n_points is not None:
            cmd.extend(["--n_points", str(spec.n_points)])
        if spec.max_edge_length_ratio is not None:
            cmd.extend(["--max_edge_length_ratio", str(spec.max_edge_length_ratio)])
        if spec.dist_penalty_weight is not None:
            cmd.extend(["--dist_penalty_weight", str(spec.dist_penalty_weight)])
        if spec.min_line_scores is not None:
            cmd.extend(["--min_line_scores", str(spec.min_line_scores)])

        # Frame-filter selection: read exclusively from spec.frame_filter.
        # TrackJobSpec.__post_init__ migrates legacy only_suggested_frames=True
        # to frame_filter="suggested", so checking only frame_filter avoids
        # double-emitting --only_suggested_frames when both fields are set.
        if spec.frame_filter is not None:
            if spec.frame_filter == "random":
                # sleap-nn does not currently expose a CLI flag for random
                # frame sampling. Surface this clearly rather than silently
                # producing a command that runs on all frames.
                raise NotImplementedError(
                    "frame_filter='random' is not yet supported by sleap-nn "
                    "track; no corresponding CLI flag exists."
                )
            flag = _FRAME_FILTER_FLAGS.get(spec.frame_filter)
            if flag is not None:
                cmd.append(flag)

        if spec.exclude_user_labeled:
            cmd.append("--exclude_user_labeled")

        if spec.video_index is not None:
            cmd.extend(["--video_index", str(spec.video_index)])

        if spec.frames:
            cmd.extend(["--frames", spec.frames])

        # Tracking parameters
        if is_mot_tracker(spec.tracker):
            cmd.extend(_mot_tracking_args(spec))
        else:
            cmd.extend(self._classic_tracking_args(spec))

        self._add_filter_args(cmd, spec, use_predict)
        return cmd

    def _sleap_nn_version_for_gating(self) -> Optional[str]:
        if self._sleap_nn_version is not None:
            return self._sleap_nn_version
        return detect_sleap_nn_version()

    def check_supported(self, spec) -> None:
        """Refuse a job its worker's sleap-nn can't run as asked.

        Checked when the job is submitted and again when its command is
        built, so it fails with this message instead of a sleap-nn usage
        error. An unknown version is not refused. Reads the sleap-nn version
        (a subprocess, once) only when the job uses such an option.

        Raises:
            UnsupportedJobError: Naming each option, the sleap-nn it needs,
                and what to change instead.
        """
        if not isinstance(spec, TrackJobSpec):
            return
        needs = _sleap_nn_needs(spec)
        if not needs:
            return
        version = self._sleap_nn_version_for_gating()
        blocked = [n for n in needs if is_older_than(version, n.minimum)]
        if blocked:
            raise UnsupportedJobError(
                f"This worker has sleap-nn {version}. "
                + " ".join(
                    f"{n.what} needs sleap-nn >= {n.minimum} (or {n.instead})."
                    for n in blocked
                )
                + " Update sleap-nn on the worker to use "
                + ("it." if len(blocked) == 1 else "them.")
            )

    def _classic_tracking_args(self, spec: TrackJobSpec) -> List[str]:
        """The classic tracker's flags (no `--tracker`)."""
        cmd: List[str] = []
        use_kalman = spec.use_kalman or spec.tracker == "kalman"
        # 0 is sleap-nn's default, "no blend". The spec refuses a blend with
        # flow / Kalman.
        blend_appearance = bool(spec.appearance_weight)
        tracking_enabled = bool(
            spec.tracker
            or spec.similarity
            or spec.match
            or spec.track_window is not None
            or use_kalman
            or spec.min_match_points is not None
            or spec.min_new_track_points is not None
            or spec.scoring_reduction
            or spec.tracking_target_instance_count is not None
            or spec.tracking_pre_cull_to_target
            or spec.tracking_clean_instance_count is not None
            or spec.link_tracklets
            or spec.candidates_method is not None
            or blend_appearance
        )
        if tracking_enabled:
            cmd.append("--tracking")
        if spec.tracker == "flow":
            cmd.append("--use_flow")
            if spec.of_img_scale is not None:
                cmd.extend(["--of_img_scale", str(spec.of_img_scale)])
            if spec.of_window_size is not None:
                cmd.extend(["--of_window_size", str(spec.of_window_size)])
            if spec.of_max_levels is not None:
                cmd.extend(["--of_max_levels", str(spec.of_max_levels)])
        elif use_kalman:
            cmd.append("--use_kalman")
            if spec.kf_track_features:
                cmd.extend(["--kf_track_features", spec.kf_track_features])
            if spec.kf_init_frame_count is not None:
                cmd.extend(["--kf_init_frame_count", str(spec.kf_init_frame_count)])
            if spec.kf_reset_gap_size is not None:
                cmd.extend(["--kf_reset_gap_size", str(spec.kf_reset_gap_size)])
            if spec.kf_node_indices:
                cmd.extend(["--kf_node_indices", spec.kf_node_indices])
        if spec.similarity:
            if spec.similarity == "centroids":
                cmd.extend(["--features", "centroids"])
                cmd.extend(["--scoring_method", "euclidean_dist"])
            elif spec.similarity == "iou":
                cmd.extend(["--features", "bboxes"])
                cmd.extend(["--scoring_method", "iou"])
            elif spec.similarity != "oks":
                cmd.extend(["--scoring_method", spec.similarity])
        if spec.match:
            cmd.extend(["--track_matching_method", spec.match])
        if spec.track_window is not None:
            cmd.extend(["--tracking_window_size", str(spec.track_window)])
        if spec.robust is not None:
            cmd.extend(["--robust_best_instance", str(spec.robust)])
        if spec.max_tracks is not None:
            cmd.extend(["--max_tracks", str(spec.max_tracks)])
        if spec.connect_single_breaks:
            cmd.append("--post_connect_single_breaks")
        if spec.min_match_points is not None:
            cmd.extend(["--min_match_points", str(spec.min_match_points)])
        if spec.min_new_track_points is not None:
            cmd.extend(["--min_new_track_points", str(spec.min_new_track_points)])
        if spec.scoring_reduction:
            cmd.extend(["--scoring_reduction", spec.scoring_reduction])
        if spec.tracking_target_instance_count is not None:
            cmd.extend(
                [
                    "--tracking_target_instance_count",
                    str(spec.tracking_target_instance_count),
                ]
            )
        if spec.tracking_pre_cull_to_target:
            cmd.extend(["--tracking_pre_cull_to_target", "1"])
            if spec.tracking_pre_cull_iou_threshold is not None:
                cmd.extend(
                    [
                        "--tracking_pre_cull_iou_threshold",
                        str(spec.tracking_pre_cull_iou_threshold),
                    ]
                )
        if spec.tracking_clean_instance_count is not None:
            cmd.extend(
                [
                    "--tracking_clean_instance_count",
                    str(spec.tracking_clean_instance_count),
                ]
            )
            if spec.tracking_clean_iou_threshold is not None:
                cmd.extend(
                    [
                        "--tracking_clean_iou_threshold",
                        str(spec.tracking_clean_iou_threshold),
                    ]
                )

        # Each sent only when set; `check_supported` keeps them from the
        # legacy `track` command.
        if spec.candidates_method is not None:
            cmd.extend(["--candidates_method", spec.candidates_method])
        # Only OKS scoring reads it (and OKS is the classic default); sleap-nn
        # ignores it with another score.
        if (
            tracking_enabled
            and spec.oks_stddev is not None
            and spec.similarity in (None, "oks")
        ):
            cmd.extend(["--oks_stddev", str(spec.oks_stddev)])
        if blend_appearance:
            cmd.extend(["--appearance_weight", str(spec.appearance_weight)])
            # sleap-nn ignores it without a blend.
            if spec.euclidean_scale is not None:
                cmd.extend(["--euclidean_scale", str(spec.euclidean_scale)])
        if spec.link_tracklets:
            cmd.append("--link_tracklets")
        return cmd

    def _add_filter_args(
        self, cmd: List[str], spec: TrackJobSpec, use_predict: bool
    ) -> None:
        """Post-processing filters and preprocessing, appended to `cmd`."""
        # Post-processing filters
        if spec.filter_overlapping:
            cmd.append("--filter_overlapping")
            if spec.filter_overlapping_method:
                cmd.extend(
                    ["--filter_overlapping_method", spec.filter_overlapping_method]
                )
            if spec.filter_overlapping_threshold is not None:
                cmd.extend(
                    [
                        "--filter_overlapping_threshold",
                        str(spec.filter_overlapping_threshold),
                    ]
                )
        if spec.filter_min_visible_nodes is not None:
            cmd.extend(
                ["--filter_min_visible_nodes", str(spec.filter_min_visible_nodes)]
            )
        if spec.filter_min_visible_node_fraction is not None:
            cmd.extend(
                [
                    "--filter_min_visible_node_fraction",
                    str(spec.filter_min_visible_node_fraction),
                ]
            )
        if spec.filter_min_mean_node_score is not None:
            cmd.extend(
                ["--filter_min_mean_node_score", str(spec.filter_min_mean_node_score)]
            )
        if spec.filter_min_instance_score is not None:
            cmd.extend(
                ["--filter_min_instance_score", str(spec.filter_min_instance_score)]
            )
        if use_predict and spec.filter_min_centroid_distance is not None:
            cmd.extend(
                [
                    "--filter_min_centroid_distance",
                    str(spec.filter_min_centroid_distance),
                ]
            )

        # Preprocessing
        if spec.ensure_channels == "rgb":
            cmd.append("--ensure_rgb")
        elif spec.ensure_channels == "grayscale":
            cmd.append("--ensure_grayscale")

    def build_command(
        self,
        spec,
        zmq_ports: Optional[Dict[str, int]] = None,
    ) -> List[str]:
        """Build command from any job spec type.

        Args:
            spec: TrainJobSpec or TrackJobSpec
            zmq_ports: Optional ZMQ ports (only used for train)

        Returns:
            Command as list of strings

        Raises:
            TypeError: If spec is not a recognized job spec type
        """
        if isinstance(spec, TrainJobSpec):
            return self.build_train_command(spec, zmq_ports)
        elif isinstance(spec, TrackJobSpec):
            return self.build_track_command(spec)
        else:
            raise TypeError(f"Unknown job spec type: {type(spec).__name__}")
