"""Tests for command building from job specifications."""

import pytest
import yaml

from sleap_connect.jobs.spec import TrainJobSpec, TrackJobSpec
from sleap_connect.jobs.builder import (
    DEFAULT_ZMQ_PORTS,
    CommandBuilder,
    UnsupportedJobError,
)


class TestBuildTrainCommand:
    """Tests for building train commands."""

    def test_minimal_spec(self):
        """Test command with only required config_path."""
        builder = CommandBuilder()
        spec = TrainJobSpec(config_path="/vast/project/centroid.yaml")

        cmd = builder.build_train_command(spec)

        assert cmd[0] == "sleap-nn"
        assert cmd[1] == "train"
        assert "--config-name" in cmd
        assert "centroid.yaml" in cmd
        assert "--config-dir" in cmd
        assert "/vast/project" in cmd

    def test_config_path_splitting(self):
        """Test config path is correctly split into name and directory."""
        builder = CommandBuilder()
        spec = TrainJobSpec(config_path="/vast/project/configs/centroid.yaml")

        cmd = builder.build_train_command(spec)

        name_idx = cmd.index("--config-name")
        assert cmd[name_idx + 1] == "centroid.yaml"

        dir_idx = cmd.index("--config-dir")
        assert cmd[dir_idx + 1] == "/vast/project/configs"

    def test_labels_path_override(self):
        """Test labels_path creates Hydra override as list."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            labels_path="/vast/data/labels.slp",
        )

        cmd = builder.build_train_command(spec)

        # sleap-nn expects train_labels_path as a list
        assert "data_config.train_labels_path=[/vast/data/labels.slp]" in cmd

    def test_val_labels_path_override(self):
        """Test val_labels_path creates Hydra override."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            val_labels_path="/vast/data/val_labels.slp",
        )

        cmd = builder.build_train_command(spec)

        assert "data_config.val_labels_path=/vast/data/val_labels.slp" in cmd

    def test_max_epochs_override(self):
        """Test max_epochs creates Hydra override."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            max_epochs=100,
        )

        cmd = builder.build_train_command(spec)

        assert "trainer_config.max_epochs=100" in cmd

    def test_batch_size_applies_to_both_loaders(self):
        """Test batch_size applies to both train and val data loaders."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            batch_size=8,
        )

        cmd = builder.build_train_command(spec)

        assert "trainer_config.train_data_loader.batch_size=8" in cmd
        assert "trainer_config.val_data_loader.batch_size=8" in cmd

    def test_learning_rate_override(self):
        """Test learning_rate creates optimizer lr override."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            learning_rate=0.0001,
        )

        cmd = builder.build_train_command(spec)

        assert "trainer_config.optimizer.lr=0.0001" in cmd

    def test_run_name_override(self):
        """Test run_name creates Hydra override."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            run_name="experiment-1",
        )

        cmd = builder.build_train_command(spec)

        assert "trainer_config.run_name=experiment-1" in cmd

    def test_resume_checkpoint_override(self):
        """Test resume_ckpt_path creates Hydra override."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/config.yaml",
            resume_ckpt_path="/vast/models/checkpoint.ckpt",
        )

        cmd = builder.build_train_command(spec)

        assert "trainer_config.resume_ckpt_path=/vast/models/checkpoint.ckpt" in cmd

    def test_zmq_ports_default(self):
        """Test default ZMQ ports are included."""
        builder = CommandBuilder()
        spec = TrainJobSpec(config_path="/vast/config.yaml")

        cmd = builder.build_train_command(spec)

        # + prefix is required for Hydra to append keys not in schema
        assert (
            f"++trainer_config.zmq.controller_port={DEFAULT_ZMQ_PORTS['controller']}"
            in cmd
        )
        assert (
            f"++trainer_config.zmq.publish_port={DEFAULT_ZMQ_PORTS['publish']}" in cmd
        )

    def test_zmq_ports_custom(self):
        """Test custom ZMQ ports are used."""
        builder = CommandBuilder()
        spec = TrainJobSpec(config_path="/vast/config.yaml")

        cmd = builder.build_train_command(
            spec, zmq_ports={"controller": 8000, "publish": 8001}
        )

        # + prefix is required for Hydra to append keys not in schema
        assert "++trainer_config.zmq.controller_port=8000" in cmd
        assert "++trainer_config.zmq.publish_port=8001" in cmd

    def test_all_overrides(self):
        """Test command with all overrides."""
        builder = CommandBuilder()
        spec = TrainJobSpec(
            config_path="/vast/project/centroid.yaml",
            labels_path="/vast/data/labels.slp",
            val_labels_path="/vast/data/val.slp",
            max_epochs=100,
            batch_size=8,
            learning_rate=0.0001,
            run_name="exp1",
            resume_ckpt_path="/vast/models/ckpt.ckpt",
        )

        cmd = builder.build_train_command(spec)

        # Check all expected elements
        assert "sleap-nn" in cmd
        assert "train" in cmd
        assert "--config-name" in cmd
        assert "--config-dir" in cmd
        assert "data_config.train_labels_path=[/vast/data/labels.slp]" in cmd
        assert "data_config.val_labels_path=/vast/data/val.slp" in cmd
        assert "trainer_config.max_epochs=100" in cmd
        assert "trainer_config.train_data_loader.batch_size=8" in cmd
        assert "trainer_config.val_data_loader.batch_size=8" in cmd
        assert "trainer_config.optimizer.lr=0.0001" in cmd
        assert "trainer_config.run_name=exp1" in cmd
        assert "trainer_config.resume_ckpt_path=/vast/models/ckpt.ckpt" in cmd


class TestBuildTrackCommand:
    """Tests for building track commands."""

    def test_minimal_spec(self):
        """Test command with required fields only."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/centroid"],
        )

        cmd = builder.build_track_command(spec)

        assert cmd[0] == "sleap-nn"
        assert cmd[1] == "predict"
        assert "--data_path" in cmd
        assert "/vast/data.slp" in cmd
        assert "--model_paths" in cmd
        assert "/vast/models/centroid" in cmd

    def test_multiple_model_paths(self):
        """Test command with multiple model paths."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=[
                "/vast/models/centroid",
                "/vast/models/instance",
            ],
        )

        cmd = builder.build_track_command(spec)

        # Count occurrences of --model_paths
        model_path_count = cmd.count("--model_paths")
        assert model_path_count == 2
        assert "/vast/models/centroid" in cmd
        assert "/vast/models/instance" in cmd

    def test_output_path(self):
        """Test output path flag."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            output_path="/vast/predictions.slp",
        )

        cmd = builder.build_track_command(spec)

        assert "-o" in cmd
        o_idx = cmd.index("-o")
        assert cmd[o_idx + 1] == "/vast/predictions.slp"

    def test_batch_size(self):
        """Test batch_size flag."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            batch_size=16,
        )

        cmd = builder.build_track_command(spec)

        assert "--batch_size" in cmd
        bs_idx = cmd.index("--batch_size")
        assert cmd[bs_idx + 1] == "16"

    def test_peak_threshold(self):
        """Test peak_threshold flag."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            peak_threshold=0.3,
        )

        cmd = builder.build_track_command(spec)

        assert "--peak_threshold" in cmd
        pt_idx = cmd.index("--peak_threshold")
        assert cmd[pt_idx + 1] == "0.3"

    def test_only_suggested_frames(self):
        """Test only_suggested_frames boolean flag."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            only_suggested_frames=True,
        )

        cmd = builder.build_track_command(spec)

        assert "--only_suggested_frames" in cmd

    def test_only_suggested_frames_false(self):
        """Test only_suggested_frames=False is not included."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            only_suggested_frames=False,
        )

        cmd = builder.build_track_command(spec)

        assert "--only_suggested_frames" not in cmd

    def test_frames_range(self):
        """Test frames range string."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            frames="0-100,200-300",
        )

        cmd = builder.build_track_command(spec)

        assert "--frames" in cmd
        frames_idx = cmd.index("--frames")
        assert cmd[frames_idx + 1] == "0-100,200-300"

    def test_all_options(self):
        """Test command with all options."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/centroid", "/vast/models/instance"],
            output_path="/vast/output.slp",
            batch_size=8,
            peak_threshold=0.3,
            only_suggested_frames=True,
            frames="0-100",
        )

        cmd = builder.build_track_command(spec)

        assert "sleap-nn" in cmd
        assert "predict" in cmd
        assert "--data_path" in cmd
        assert "/vast/data.slp" in cmd
        assert cmd.count("--model_paths") == 2
        assert "-o" in cmd
        assert "--batch_size" in cmd
        assert "--peak_threshold" in cmd
        assert "--only_suggested_frames" in cmd
        assert "--frames" in cmd


class TestBuildTrackCommandFrameFilter:
    """Tests for frame_filter and video_index -> CLI flag translation."""

    def _spec(self, **overrides):
        defaults = dict(
            data_path="data.slp",
            model_paths=["m1"],
            output_path="out.slp",
        )
        defaults.update(overrides)
        return TrackJobSpec(**defaults)

    def test_frame_filter_suggested_emits_flag(self):
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(frame_filter="suggested"))
        assert "--only_suggested_frames" in cmd

    def test_frame_filter_user_emits_labeled_flag(self):
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(frame_filter="user"))
        assert "--only_labeled_frames" in cmd

    def test_frame_filter_predicted_emits_predicted_flag(self):
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(frame_filter="predicted"))
        assert "--only_predicted_frames" in cmd

    def test_frame_filter_random_raises_not_implemented(self):
        """sleap-nn track does not currently expose a 'random frames' flag.

        Document the gap by raising NotImplementedError when frame_filter='random'
        is requested. If/when sleap-nn adds support, swap to flag emission.
        """
        builder = CommandBuilder()
        with pytest.raises(NotImplementedError, match="random"):
            builder.build_track_command(self._spec(frame_filter="random"))

    def test_video_index_emits_flag_with_value(self):
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(video_index=3))
        assert "--video_index" in cmd
        idx = cmd.index("--video_index")
        assert cmd[idx + 1] == "3"

    def test_video_index_zero_emits_flag(self):
        """Regression: video_index=0 is a valid index and must still emit."""
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(video_index=0))
        assert "--video_index" in cmd
        idx = cmd.index("--video_index")
        assert cmd[idx + 1] == "0"

    def test_no_flags_when_fields_are_default(self):
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec())
        # No frame-filter flags should be present
        assert "--only_suggested_frames" not in cmd
        assert "--only_labeled_frames" not in cmd
        assert "--only_predicted_frames" not in cmd
        assert "--video_index" not in cmd

    def test_only_suggested_frames_true_does_not_double_emit(self):
        """Task 1's __post_init__ migration sets frame_filter='suggested'
        when only_suggested_frames=True. The builder must emit the suggested
        flag exactly once, not twice.
        """
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(only_suggested_frames=True))
        suggested_flag_count = sum(1 for f in cmd if f == "--only_suggested_frames")
        assert (
            suggested_flag_count == 1
        ), f"Expected exactly 1 'suggested' flag; got {suggested_flag_count} in {cmd!r}"

    def test_explicit_frame_filter_overrides_only_suggested_frames(self):
        """When both fields are set, frame_filter wins (per __post_init__ docs)."""
        builder = CommandBuilder()
        cmd = builder.build_track_command(
            self._spec(only_suggested_frames=True, frame_filter="user")
        )
        # frame_filter='user' was explicit, so it wins; suggested flag must NOT appear
        assert "--only_labeled_frames" in cmd
        assert "--only_suggested_frames" not in cmd

    def test_existing_frames_list_still_works(self):
        """Regression: explicit frames range still emits."""
        builder = CommandBuilder()
        cmd = builder.build_track_command(self._spec(frames="1-5"))
        assert "--frames" in cmd
        idx = cmd.index("--frames")
        assert cmd[idx + 1] == "1-5"


class TestBuildCommandGeneric:
    """Tests for generic build_command method."""

    def test_build_train_command(self):
        """Test generic build_command with TrainJobSpec."""
        builder = CommandBuilder()
        spec = TrainJobSpec(config_path="/vast/config.yaml")

        cmd = builder.build_command(spec)

        assert cmd[0] == "sleap-nn"
        assert cmd[1] == "train"

    def test_build_track_command(self):
        """Test generic build_command with TrackJobSpec."""
        builder = CommandBuilder()
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
        )

        cmd = builder.build_command(spec)

        assert cmd[0] == "sleap-nn"
        assert cmd[1] == "predict"

    def test_build_command_with_zmq_ports(self):
        """Test generic build_command passes zmq_ports to train."""
        builder = CommandBuilder()
        spec = TrainJobSpec(config_path="/vast/config.yaml")

        cmd = builder.build_command(
            spec, zmq_ports={"controller": 5000, "publish": 5001}
        )

        # + prefix is required for Hydra to append keys not in schema
        assert "++trainer_config.zmq.controller_port=5000" in cmd
        assert "++trainer_config.zmq.publish_port=5001" in cmd

    def test_build_command_unknown_type(self):
        """Test generic build_command raises for unknown type."""
        builder = CommandBuilder()

        with pytest.raises(TypeError, match="Unknown job spec type"):
            builder.build_command("not a spec")


class TestDefaultZmqPorts:
    """Tests for default ZMQ port constants."""

    def test_default_ports_exist(self):
        """Test default ports are defined."""
        assert "controller" in DEFAULT_ZMQ_PORTS
        assert "publish" in DEFAULT_ZMQ_PORTS

    def test_default_ports_values(self):
        """Test default port values."""
        assert DEFAULT_ZMQ_PORTS["controller"] == 9000
        assert DEFAULT_ZMQ_PORTS["publish"] == 9001


class TestTrackOptionsV2AndVersionGating:
    """Tests for sleap-nn predict vs track gating and track_options_v2 flags."""

    def test_uses_track_only_for_sleap_nn_below_0_3_2(self):
        spec = TrackJobSpec(data_path="/d/a.slp", model_paths=["/m/1"])
        assert (
            CommandBuilder(sleap_nn_version="0.3.1").build_track_command(spec)[1]
            == "track"
        )
        assert (
            CommandBuilder(sleap_nn_version="0.3.2").build_track_command(spec)[1]
            == "predict"
        )
        assert (
            CommandBuilder(sleap_nn_version="0.4.0a0").build_track_command(spec)[1]
            == "predict"
        )

    def test_emits_0_4_and_track_options_v2_flags(self):
        builder = CommandBuilder(sleap_nn_version="0.4.0a0")
        spec = TrackJobSpec(
            data_path="/d/a.slp",
            model_paths=["/m/bbox", "/m/ci"],
            max_instances=4,
            integral_refinement="dark",
            integral_patch_size=7,
            precision="bf16",
            upload_batches=True,
            flip_test=True,
            rescore=True,
            bbox_nms_iou=0.45,
            slp_version="v3",
            centroid_only=True,
            centroid_output="centroid",
            device="cuda",
            runtime="onnx",
            n_points=12,
            max_edge_length_ratio=1.5,
            dist_penalty_weight=0.8,
            min_line_scores=0.25,
            tracker="kalman",
            similarity="iou",
            use_kalman=True,
            kf_track_features="keypoints",
            kf_init_frame_count=3,
            kf_node_indices="0,2",
            kf_reset_gap_size=5,
            filter_overlapping=True,
            filter_overlapping_method="oks",
            filter_overlapping_threshold=0.7,
            filter_min_visible_nodes=2,
            filter_min_visible_node_fraction=0.5,
            filter_min_mean_node_score=0.4,
            filter_min_instance_score=0.6,
            filter_min_centroid_distance=10.5,
        )
        cmd = builder.build_track_command(spec)
        assert cmd[:2] == ["sleap-nn", "predict"]
        pairs = [
            ("--max_instances", "4"),
            ("--integral_refinement", "dark"),
            ("--precision", "bf16"),
            ("--bbox_nms_iou", "0.45"),
            ("--slp_version", "v3"),
            ("--centroid-output", "centroid"),
            ("--device", "cuda"),
            ("--runtime", "onnx"),
            ("--n_points", "12"),
            ("--max_edge_length_ratio", "1.5"),
            ("--dist_penalty_weight", "0.8"),
            ("--min_line_scores", "0.25"),
            ("--features", "bboxes"),
            ("--scoring_method", "iou"),
            ("--kf_track_features", "keypoints"),
            ("--kf_init_frame_count", "3"),
            ("--kf_node_indices", "0,2"),
            ("--kf_reset_gap_size", "5"),
            ("--filter_overlapping_method", "oks"),
            ("--filter_overlapping_threshold", "0.7"),
            ("--filter_min_visible_nodes", "2"),
            ("--filter_min_visible_node_fraction", "0.5"),
            ("--filter_min_mean_node_score", "0.4"),
            ("--filter_min_instance_score", "0.6"),
            ("--filter_min_centroid_distance", "10.5"),
        ]
        for flag, expected in pairs:
            assert flag in cmd, f"missing {flag} in {cmd}"
            assert cmd[cmd.index(flag) + 1] == expected
        for flag in (
            "--upload_batches",
            "--flip_test",
            "--rescore",
            "--centroid_only",
            "--use_kalman",
            "--filter_overlapping",
        ):
            assert flag in cmd, f"missing {flag} in {cmd}"

    def test_omits_auto_integral_refinement_and_default_slp_version(self):
        builder = CommandBuilder(sleap_nn_version="0.4.0a0")
        spec = TrackJobSpec(
            data_path="/d/a.slp",
            model_paths=["/m/1"],
            integral_refinement="auto",
            precision="32",
            slp_version="auto",
            similarity="oks",
            tracker="simple",
        )
        cmd = builder.build_track_command(spec)
        assert "--integral_refinement" not in cmd
        assert "--precision" not in cmd
        assert "--slp_version" not in cmd
        assert "--similarity" not in cmd
        assert "--scoring_method" not in cmd
        assert "--features" not in cmd

    def test_emits_integral_patch_size_for_integral_refinement(self):
        builder = CommandBuilder(sleap_nn_version="0.4.0a0")
        spec = TrackJobSpec(
            data_path="/d/a.slp",
            model_paths=["/m/1"],
            integral_refinement="integral",
            integral_patch_size=7,
        )
        cmd = builder.build_track_command(spec)
        assert cmd[cmd.index("--integral_refinement") + 1] == "integral"
        assert cmd[cmd.index("--integral_patch_size") + 1] == "7"


def _model_dir(tmp_path, name, head):
    """A trained-model folder whose training_config.yaml has one live head."""
    heads = {
        "centroid": None,
        "centered_instance": None,
        "bbox_centernet": None,
        "bbox_ssd": None,
        "bbox_detr": None,
    }
    heads[head] = {"confmaps": {"sigma": 2.5}}
    d = tmp_path / name
    d.mkdir()
    (d / "training_config.yaml").write_text(
        yaml.safe_dump({"model_config": {"head_configs": heads}})
    )
    return str(d)


class TestBuildTrackCommandBoxModels:
    """Box detectors run with `sleap-nn predict`."""

    @pytest.mark.parametrize("head", ["bbox_centernet", "bbox_ssd", "bbox_detr"])
    def test_box_detector_alone_uses_predict(self, tmp_path, head):
        spec = TrackJobSpec(
            data_path="/d/labels.slp",
            model_paths=[_model_dir(tmp_path, "det", head)],
            frame_filter="suggested",
            batch_size=4,
        )
        cmd = CommandBuilder(sleap_nn_version="0.4.0a0").build_track_command(spec)
        assert cmd[1] == "predict"
        assert "--only_suggested_frames" in cmd
        assert cmd[cmd.index("--batch_size") + 1] == "4"

    @pytest.mark.parametrize("head", ["bbox_centernet", "bbox_ssd", "bbox_detr"])
    def test_top_down_with_boxes_uses_predict(self, tmp_path, head):
        spec = TrackJobSpec(
            data_path="/d/labels.slp",
            model_paths=[
                _model_dir(tmp_path, "det", head),
                _model_dir(tmp_path, "ci", "centered_instance"),
            ],
        )
        cmd = CommandBuilder(sleap_nn_version="0.4.0a0").build_track_command(spec)
        assert cmd[1] == "predict"


class TestPredictOptionsV3Flags:
    """Tests for predict_options_v3 CLI flag emission and predict gating."""

    _V3_FLAGS = (
        "--bbox_vis_beta",
        "--probpose_threshold",
        "--chirality_view",
        "--pose_nms_oks_threshold",
        "--pose_nms_box_iou",
    )

    def test_emits_all_five_canonical_flags_when_use_predict_true(self):
        builder = CommandBuilder(sleap_nn_version="0.4.0a2")
        spec = TrackJobSpec(
            data_path="/d/a.slp",
            model_paths=["/m/det", "/m/pose"],
            bbox_vis_beta=0.5,
            probpose_threshold=0.25,
            chirality_view="POSITIVE",
            pose_nms_oks_threshold=0.65,
            pose_nms_box_iou=0.6,
        )
        cmd = builder.build_track_command(spec)
        assert cmd[:2] == ["sleap-nn", "predict"]
        expected_pairs = [
            ("--bbox_vis_beta", "0.5"),
            ("--probpose_threshold", "0.25"),
            ("--chirality_view", "positive"),
            ("--pose_nms_oks_threshold", "0.65"),
            ("--pose_nms_box_iou", "0.6"),
        ]
        for flag, expected in expected_pairs:
            assert flag in cmd, f"missing {flag} in {cmd}"
            assert cmd[cmd.index(flag) + 1] == expected

    def test_emits_zero_and_auto_values_when_explicitly_set(self):
        builder = CommandBuilder(sleap_nn_version="0.4.0a2")
        spec = TrackJobSpec(
            data_path="/d/a.slp",
            model_paths=["/m/pose"],
            bbox_vis_beta=0.0,
            probpose_threshold=0.0,
            chirality_view="auto",
            pose_nms_oks_threshold=0.0,
            pose_nms_box_iou=0.0,
        )
        cmd = builder.build_track_command(spec)
        assert cmd[cmd.index("--bbox_vis_beta") + 1] == "0.0"
        assert cmd[cmd.index("--probpose_threshold") + 1] == "0.0"
        assert cmd[cmd.index("--chirality_view") + 1] == "auto"
        assert cmd[cmd.index("--pose_nms_oks_threshold") + 1] == "0.0"
        assert cmd[cmd.index("--pose_nms_box_iou") + 1] == "0.0"

    @pytest.mark.parametrize("version", ["0.4.0a2", "0.3.3"])
    def test_omits_all_five_flags_when_none(self, version):
        builder = CommandBuilder(sleap_nn_version=version)
        spec = TrackJobSpec(data_path="/d/a.slp", model_paths=["/m/pose"])
        cmd = builder.build_track_command(spec)
        assert cmd[:2] == ["sleap-nn", "predict"]
        for flag in self._V3_FLAGS:
            assert flag not in cmd

    def test_omits_all_five_flags_when_use_predict_false(self):
        # sleap-nn < 0.3.2 falls back to legacy `sleap-nn track` (use_predict=False).
        builder = CommandBuilder(sleap_nn_version="0.3.1")
        spec = TrackJobSpec(
            data_path="/d/a.slp",
            model_paths=["/m/det", "/m/pose"],
            bbox_vis_beta=0.5,
            probpose_threshold=0.25,
            chirality_view="negative",
            pose_nms_oks_threshold=0.65,
            pose_nms_box_iou=0.6,
        )
        cmd = builder.build_track_command(spec)
        assert cmd[:2] == ["sleap-nn", "track"]
        for flag in self._V3_FLAGS:
            assert flag not in cmd


# Every classic-only flag sleap-nn refuses with a MOT tracker (sleap-nn's
# CLASSIC_ONLY_OPTIONS as CLI flags, plus --candidates_method), and the
# classic-only --features.
_CLASSIC_ONLY_FLAGS = (
    "--candidates_method",
    "--tracking_window_size",
    "--min_new_track_points",
    "--min_match_points",
    "--scoring_reduction",
    "--robust_best_instance",
    "--appearance_weight",
    "--euclidean_scale",
    "--track_matching_method",
    "--use_flow",
    "--of_img_scale",
    "--of_window_size",
    "--of_max_levels",
    "--use_kalman",
    "--kf_track_features",
    "--kf_init_frame_count",
    "--kf_node_indices",
    "--kf_reset_gap_size",
    "--tracking_target_instance_count",
    "--tracking_pre_cull_to_target",
    "--tracking_pre_cull_iou_threshold",
    "--tracking_clean_instance_count",
    "--tracking_clean_iou_threshold",
    "--post_connect_single_breaks",
    "--features",
)

# The classic tracker's original options. The spec accepts them next to a MOT
# tracker (a client may keep them from the classic tracker's settings), and
# the builder leaves them out of the command.
_ORIGINAL_CLASSIC_FIELDS = dict(
    match="greedy",
    track_window=7,
    robust=0.9,
    connect_single_breaks=True,
    min_match_points=2,
    min_new_track_points=1,
    scoring_reduction="max",
    tracking_target_instance_count=2,
    tracking_pre_cull_to_target=True,
    tracking_pre_cull_iou_threshold=0.5,
    tracking_clean_instance_count=2,
    tracking_clean_iou_threshold=0.3,
    of_img_scale=0.5,
    of_window_size=11,
    of_max_levels=2,
    use_kalman=True,
    kf_track_features="keypoints",
    kf_init_frame_count=4,
    kf_node_indices="0,1",
    kf_reset_gap_size=3,
)


def _track_cmd(version="0.4.0a2", **fields):
    spec = TrackJobSpec(data_path="/d/a.slp", model_paths=["/m/1"], **fields)
    return CommandBuilder(sleap_nn_version=version).build_track_command(spec)


def _tracking_tail(cmd):
    """The argv from `--tracking` on."""
    return cmd[cmd.index("--tracking") :]


class TestTrackOptionsV3:
    """MOT trackers, their options, identity linking and the newer classic options."""

    def test_default_command_is_unchanged(self):
        assert _track_cmd(peak_threshold=0.2) == [
            "sleap-nn",
            "predict",
            "--data_path",
            "/d/a.slp",
            "--model_paths",
            "/m/1",
            "--peak_threshold",
            "0.2",
        ]

    def test_classic_command_is_unchanged(self):
        assert _tracking_tail(
            _track_cmd(tracker="simple", similarity="iou", max_tracks=2, robust=0.9)
        ) == [
            "--tracking",
            "--features",
            "bboxes",
            "--scoring_method",
            "iou",
            "--robust_best_instance",
            "0.9",
            "--max_tracks",
            "2",
        ]

    def test_empty_tracker_does_not_track(self):
        assert "--tracking" not in _track_cmd(tracker="")

    def test_mot_tracker_with_every_option(self):
        cmd = _track_cmd(
            tracker="botsort",
            similarity="oks",
            max_tracks=3,
            track_buffer=40,
            min_hits=2,
            track_high_threshold=0.6,
            track_low_threshold=0.1,
            new_track_threshold=0.7,
            min_match_similarity=0.2,
            appearance_threshold="auto",
            oks_stddev=0.05,
            link_tracklets=True,
            filter_min_instance_score=0.2,
        )
        assert _tracking_tail(cmd) == [
            "--tracking",
            "--tracker",
            "botsort",
            "--scoring_method",
            "oks",
            "--max_tracks",
            "3",
            "--track_buffer",
            "40",
            "--min_hits",
            "2",
            "--track_high_threshold",
            "0.6",
            "--track_low_threshold",
            "0.1",
            "--new_track_threshold",
            "0.7",
            "--min_match_similarity",
            "0.2",
            "--appearance_threshold",
            "auto",
            "--oks_stddev",
            "0.05",
            "--link_tracklets",
            "--filter_min_instance_score",
            "0.2",
        ]

    def test_mot_tracker_alone_uses_its_preset(self):
        assert _tracking_tail(_track_cmd(tracker="bytetrack")) == [
            "--tracking",
            "--tracker",
            "bytetrack",
        ]

    @pytest.mark.parametrize("tracker", ["sort", "bytetrack", "deepocsort"])
    def test_mot_tracker_never_gets_classic_only_flags(self, tracker):
        cmd = _track_cmd(
            tracker=tracker,
            similarity="iou",
            appearance_weight=0.0,
            **_ORIGINAL_CLASSIC_FIELDS,
        )
        for flag in _CLASSIC_ONLY_FLAGS:
            assert flag not in cmd, f"{flag} sent with --tracker {tracker}: {cmd}"
        assert cmd[cmd.index("--scoring_method") + 1] == "iou"

    @pytest.mark.parametrize(
        "similarity,scoring",
        [("centroids", "euclidean_dist"), ("euclidean_dist", "euclidean_dist")],
    )
    def test_mot_distance_similarity(self, similarity, scoring):
        cmd = _track_cmd(tracker="sort", similarity=similarity)
        assert cmd[cmd.index("--scoring_method") + 1] == scoring
        assert "--features" not in cmd

    def test_mot_appearance_threshold(self):
        cmd = _track_cmd(tracker="deepsort", appearance_threshold=0.4)
        assert cmd[cmd.index("--appearance_threshold") + 1] == "0.4"

    def test_classic_new_options(self):
        cmd = _track_cmd(
            tracker="simple",
            candidates_method="local_queues",
            oks_stddev=0.05,
            appearance_weight=0.25,
            euclidean_scale=12.0,
            link_tracklets=True,
        )
        assert _tracking_tail(cmd) == [
            "--tracking",
            "--candidates_method",
            "local_queues",
            "--oks_stddev",
            "0.05",
            "--appearance_weight",
            "0.25",
            "--euclidean_scale",
            "12.0",
            "--link_tracklets",
        ]

    def test_classic_euclidean_scale_only_with_a_blend(self):
        cmd = _track_cmd(tracker="simple", appearance_weight=0.0, euclidean_scale=5.0)
        assert "--appearance_weight" not in cmd
        assert "--euclidean_scale" not in cmd

    def test_classic_oks_stddev_only_when_scoring_by_oks(self):
        cmd = _track_cmd(tracker="simple", similarity="oks", oks_stddev=0.05)
        assert cmd[cmd.index("--oks_stddev") + 1] == "0.05"
        assert "--oks_stddev" not in _track_cmd(
            tracker="simple", similarity="iou", oks_stddev=0.05
        )

    @pytest.mark.parametrize(
        "fields",
        [
            dict(link_tracklets=True),
            dict(candidates_method="fixed_window"),
            dict(appearance_weight=0.2),
        ],
    )
    def test_new_classic_options_turn_tracking_on(self, fields):
        assert "--tracking" in _track_cmd(**fields)

    def test_classic_modifiers_alone_do_not_turn_tracking_on(self):
        cmd = _track_cmd(oks_stddev=0.05, euclidean_scale=3.0)
        assert "--tracking" not in cmd
        assert "--oks_stddev" not in cmd


class TestCheckSupported:
    """A job its worker's sleap-nn can't run is refused, naming what to change."""

    @pytest.mark.parametrize(
        "version,fields,message",
        [
            (
                "0.3.4",
                dict(tracker="bytetrack"),
                r"The bytetrack tracker needs sleap-nn >= 0\.3\.5 "
                r"\(or choose the classic tracker",
            ),
            (
                "0.3.1",
                dict(tracker="sort"),
                r"The sort tracker needs sleap-nn >= 0\.3\.5",
            ),
            (
                "0.3.4",
                dict(tracker="simple", link_tracklets=True),
                r"Identity linking \(link_tracklets\) needs sleap-nn >= 0\.3\.5 "
                r"\(or turn off link_tracklets\)",
            ),
            (
                "0.3.3",
                dict(tracker="simple", appearance_weight=0.2),
                r"Appearance weight needs sleap-nn >= 0\.3\.4 "
                r"\(or set appearance_weight to 0\)",
            ),
            (
                "0.3.1",
                dict(candidates_method="local_queues"),
                r"candidates_method \(sleap-nn predict\) needs sleap-nn >= 0\.3\.2",
            ),
            (
                "0.3.1",
                dict(tracker="simple", oks_stddev=0.05),
                r"oks_stddev \(sleap-nn predict\) needs sleap-nn >= 0\.3\.2",
            ),
        ],
    )
    def test_too_old_sleap_nn_is_refused(self, version, fields, message):
        spec = TrackJobSpec(data_path="/d/a.slp", **fields)
        builder = CommandBuilder(sleap_nn_version=version)
        with pytest.raises(UnsupportedJobError, match=message) as err:
            builder.check_supported(spec)
        assert f"This worker has sleap-nn {version}." in str(err.value)
        with pytest.raises(UnsupportedJobError):
            builder.build_track_command(spec)

    def test_lists_every_blocked_option(self):
        spec = TrackJobSpec(data_path="/d/a.slp", tracker="sort", link_tracklets=True)
        with pytest.raises(UnsupportedJobError) as err:
            CommandBuilder(sleap_nn_version="0.3.4").check_supported(spec)
        assert "The sort tracker" in str(err.value)
        assert "Identity linking" in str(err.value)
        assert str(err.value).endswith("to use them.")

    def test_minimum_versions_are_accepted(self):
        assert "--tracker" in _track_cmd(version="0.3.5", tracker="ocsort")
        assert "--appearance_weight" in _track_cmd(
            version="0.3.4", tracker="simple", appearance_weight=0.2
        )
        assert "--candidates_method" in _track_cmd(
            version="0.3.2", candidates_method="local_queues"
        )

    def test_unknown_version_is_not_refused(self, monkeypatch):
        from sleap_connect.jobs import builder

        monkeypatch.setattr(builder, "detect_sleap_nn_version", lambda: None)
        monkeypatch.setattr(builder, "sleap_nn_supports_predict", lambda v: True)
        spec = TrackJobSpec(data_path="/d/a.slp", tracker="sort", link_tracklets=True)
        cmd = CommandBuilder().build_track_command(spec)
        assert "--tracker" in cmd and "--link_tracklets" in cmd

    def test_reads_no_version_without_new_options(self, monkeypatch):
        from sleap_connect.jobs import builder

        def boom():
            raise AssertionError("version read for a job without new options")

        monkeypatch.setattr(builder, "detect_sleap_nn_version", boom)
        spec = TrackJobSpec(data_path="/d/a.slp", tracker="flow", track_window=5)
        CommandBuilder().check_supported(spec)
        CommandBuilder().check_supported(TrainJobSpec(config_path="/c.yaml"))
