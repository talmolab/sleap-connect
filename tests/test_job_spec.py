"""Tests for job specification data types."""

import json
import pytest

from sleap_connect.jobs.spec import TrainJobSpec, TrackJobSpec, parse_job_spec


class TestTrainJobSpec:
    """Tests for TrainJobSpec dataclass."""

    def test_create_with_required_fields(self):
        """Test creating spec with only required config_path."""
        spec = TrainJobSpec(config_path="/vast/project/centroid.yaml")

        assert spec.config_path == "/vast/project/centroid.yaml"
        assert spec.labels_path is None
        assert spec.val_labels_path is None
        assert spec.max_epochs is None
        assert spec.batch_size is None
        assert spec.learning_rate is None
        assert spec.run_name is None
        assert spec.resume_ckpt_path is None

    def test_create_with_all_fields(self):
        """Test creating spec with all fields populated."""
        spec = TrainJobSpec(
            config_path="/vast/project/centroid.yaml",
            labels_path="/vast/data/labels.slp",
            val_labels_path="/vast/data/val_labels.slp",
            max_epochs=100,
            batch_size=8,
            learning_rate=0.0001,
            run_name="experiment-1",
            resume_ckpt_path="/vast/models/checkpoint.ckpt",
        )

        assert spec.config_path == "/vast/project/centroid.yaml"
        assert spec.labels_path == "/vast/data/labels.slp"
        assert spec.val_labels_path == "/vast/data/val_labels.slp"
        assert spec.max_epochs == 100
        assert spec.batch_size == 8
        assert spec.learning_rate == 0.0001
        assert spec.run_name == "experiment-1"
        assert spec.resume_ckpt_path == "/vast/models/checkpoint.ckpt"

    def test_to_json_minimal(self):
        """Test JSON serialization with minimal fields."""
        spec = TrainJobSpec(config_path="/vast/project/centroid.yaml")
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert parsed["type"] == "train"
        assert parsed["config_path"] == "/vast/project/centroid.yaml"
        # None values should be omitted
        assert "labels_path" not in parsed
        assert "max_epochs" not in parsed

    def test_to_json_full(self):
        """Test JSON serialization with all fields."""
        spec = TrainJobSpec(
            config_path="/vast/project/centroid.yaml",
            labels_path="/vast/data/labels.slp",
            max_epochs=100,
            batch_size=8,
            learning_rate=0.0001,
            run_name="exp1",
        )
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert parsed["type"] == "train"
        assert parsed["config_path"] == "/vast/project/centroid.yaml"
        assert parsed["labels_path"] == "/vast/data/labels.slp"
        assert parsed["max_epochs"] == 100
        assert parsed["batch_size"] == 8
        assert parsed["learning_rate"] == 0.0001
        assert parsed["run_name"] == "exp1"

    def test_from_json(self):
        """Test JSON deserialization."""
        json_str = json.dumps(
            {
                "type": "train",
                "config_path": "/vast/project/centroid.yaml",
                "labels_path": "/vast/data/labels.slp",
                "max_epochs": 100,
            }
        )
        spec = TrainJobSpec.from_json(json_str)

        assert spec.config_path == "/vast/project/centroid.yaml"
        assert spec.labels_path == "/vast/data/labels.slp"
        assert spec.max_epochs == 100
        assert spec.batch_size is None

    def test_roundtrip(self):
        """Test JSON serialization roundtrip."""
        original = TrainJobSpec(
            config_path="/vast/project/centroid.yaml",
            labels_path="/vast/data/labels.slp",
            max_epochs=100,
            batch_size=8,
        )
        json_str = original.to_json()
        restored = TrainJobSpec.from_json(json_str)

        assert restored.config_path == original.config_path
        assert restored.labels_path == original.labels_path
        assert restored.max_epochs == original.max_epochs
        assert restored.batch_size == original.batch_size

    def test_to_dict(self):
        """Test dictionary conversion."""
        spec = TrainJobSpec(config_path="/vast/config.yaml", max_epochs=50)
        d = spec.to_dict()

        assert d["type"] == "train"
        assert d["config_path"] == "/vast/config.yaml"
        assert d["max_epochs"] == 50
        assert "labels_path" not in d  # None values omitted

    def test_from_dict(self):
        """Test creating spec from dictionary."""
        d = {
            "type": "train",
            "config_path": "/vast/config.yaml",
            "max_epochs": 50,
        }
        spec = TrainJobSpec.from_dict(d)

        assert spec.config_path == "/vast/config.yaml"
        assert spec.max_epochs == 50


class TestTrainJobSpecConfigContent:
    """Tests for TrainJobSpec config_content and path_mappings fields."""

    def test_create_with_config_content(self):
        """Test creating spec with config_content instead of config_path."""
        spec = TrainJobSpec(
            config_content="model_config:\n  backbone: unet\n",
            labels_path="/mnt/data/labels.slp",
        )

        assert spec.config_content == "model_config:\n  backbone: unet\n"
        assert spec.labels_path == "/mnt/data/labels.slp"
        assert spec.config_paths == []
        assert spec.config_path is None

    def test_create_with_no_config_raises(self):
        """Test that creating spec with no config source raises ValueError."""
        with pytest.raises(
            ValueError, match="config_path.*config_paths.*config_content"
        ):
            TrainJobSpec(labels_path="/mnt/data/labels.slp")

    def test_create_with_path_mappings(self):
        """Test creating spec with path_mappings."""
        mappings = {
            "C:/Users/data/video.mp4": "/mnt/shared/video.mp4",
            "C:/Users/data/video2.mp4": "/mnt/shared/video2.mp4",
        }
        spec = TrainJobSpec(
            config_content="model_config:\n  backbone: unet\n",
            labels_path="/mnt/data/labels.slp",
            path_mappings=mappings,
        )

        assert spec.path_mappings == mappings

    def test_default_path_mappings_is_empty(self):
        """Test that path_mappings defaults to empty dict."""
        spec = TrainJobSpec(config_path="/vast/config.yaml")
        assert spec.path_mappings == {}

    def test_to_json_with_config_content(self):
        """Test JSON serialization includes config_content."""
        spec = TrainJobSpec(
            config_content="model_config:\n  backbone: unet\n",
            labels_path="/mnt/data/labels.slp",
        )
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert parsed["type"] == "train"
        assert parsed["config_content"] == "model_config:\n  backbone: unet\n"
        assert parsed["labels_path"] == "/mnt/data/labels.slp"
        assert "config_paths" not in parsed  # empty list omitted
        assert "config_path" not in parsed  # None omitted

    def test_to_json_with_path_mappings(self):
        """Test JSON serialization includes path_mappings."""
        mappings = {"C:/data/vid.mp4": "/mnt/data/vid.mp4"}
        spec = TrainJobSpec(
            config_content="backbone: unet\n",
            path_mappings=mappings,
        )
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert parsed["path_mappings"] == mappings

    def test_to_json_omits_empty_path_mappings(self):
        """Test JSON serialization omits empty path_mappings."""
        spec = TrainJobSpec(config_path="/vast/config.yaml")
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert "path_mappings" not in parsed

    def test_from_json_with_config_content(self):
        """Test JSON deserialization with config_content."""
        json_str = json.dumps(
            {
                "type": "train",
                "config_content": "backbone: unet\n",
                "labels_path": "/mnt/data/labels.slp",
            }
        )
        spec = TrainJobSpec.from_json(json_str)

        assert spec.config_content == "backbone: unet\n"
        assert spec.labels_path == "/mnt/data/labels.slp"
        assert spec.config_paths == []

    def test_from_json_with_path_mappings(self):
        """Test JSON deserialization with path_mappings."""
        mappings = {"C:/data/vid.mp4": "/mnt/data/vid.mp4"}
        json_str = json.dumps(
            {
                "type": "train",
                "config_content": "backbone: unet\n",
                "path_mappings": mappings,
            }
        )
        spec = TrainJobSpec.from_json(json_str)

        assert spec.path_mappings == mappings

    def test_roundtrip_config_content(self):
        """Test JSON roundtrip with config_content and path_mappings."""
        mappings = {"C:/data/vid.mp4": "/mnt/data/vid.mp4"}
        original = TrainJobSpec(
            config_content="model_config:\n  backbone: unet\n",
            labels_path="/mnt/data/labels.slp",
            path_mappings=mappings,
            max_epochs=100,
        )
        json_str = original.to_json()
        restored = TrainJobSpec.from_json(json_str)

        assert restored.config_content == original.config_content
        assert restored.labels_path == original.labels_path
        assert restored.path_mappings == original.path_mappings
        assert restored.max_epochs == original.max_epochs
        assert restored.config_paths == []

    def test_to_dict_with_config_content(self):
        """Test dict conversion with config_content."""
        spec = TrainJobSpec(
            config_content="backbone: unet\n",
            labels_path="/mnt/data/labels.slp",
        )
        d = spec.to_dict()

        assert d["type"] == "train"
        assert d["config_content"] == "backbone: unet\n"
        assert "config_paths" not in d
        assert "path_mappings" not in d  # empty dict omitted

    def test_from_dict_with_config_content(self):
        """Test creating spec from dict with config_content."""
        d = {
            "type": "train",
            "config_content": "backbone: unet\n",
            "path_mappings": {"a": "b"},
        }
        spec = TrainJobSpec.from_dict(d)

        assert spec.config_content == "backbone: unet\n"
        assert spec.path_mappings == {"a": "b"}

    def test_parse_job_spec_with_config_content(self):
        """Test parse_job_spec handles config_content."""
        json_str = json.dumps(
            {
                "type": "train",
                "config_content": "backbone: unet\n",
                "labels_path": "/mnt/data/labels.slp",
            }
        )
        spec = parse_job_spec(json_str)

        assert isinstance(spec, TrainJobSpec)
        assert spec.config_content == "backbone: unet\n"

    def test_from_json_ignores_unknown_fields(self):
        """Test that from_json ignores unknown fields for forward compatibility."""
        json_str = json.dumps(
            {
                "type": "train",
                "config_path": "/vast/config.yaml",
                "unknown_future_field": "some_value",
            }
        )
        spec = TrainJobSpec.from_json(json_str)

        assert spec.config_path == "/vast/config.yaml"
        assert not hasattr(spec, "unknown_future_field")


class TestTrackJobSpec:
    """Tests for TrackJobSpec dataclass."""

    def test_create_with_required_fields(self):
        """Test creating spec with required fields."""
        spec = TrackJobSpec(
            data_path="/vast/data/labels.slp",
            model_paths=["/vast/models/centroid"],
        )

        assert spec.data_path == "/vast/data/labels.slp"
        assert spec.model_paths == ["/vast/models/centroid"]
        assert spec.output_path is None
        assert spec.batch_size is None
        assert spec.peak_threshold is None
        assert spec.only_suggested_frames is False
        assert spec.frames is None

    def test_create_with_all_fields(self):
        """Test creating spec with all fields."""
        spec = TrackJobSpec(
            data_path="/vast/data/labels.slp",
            model_paths=["/vast/models/centroid", "/vast/models/instance"],
            output_path="/vast/predictions.slp",
            batch_size=8,
            peak_threshold=0.3,
            only_suggested_frames=True,
            frames="0-100,200-300",
        )

        assert spec.data_path == "/vast/data/labels.slp"
        assert len(spec.model_paths) == 2
        assert spec.output_path == "/vast/predictions.slp"
        assert spec.batch_size == 8
        assert spec.peak_threshold == 0.3
        assert spec.only_suggested_frames is True
        assert spec.frames == "0-100,200-300"

    def test_to_json_minimal(self):
        """Test JSON serialization with minimal fields."""
        spec = TrackJobSpec(
            data_path="/vast/data/labels.slp",
            model_paths=["/vast/models/centroid"],
        )
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert parsed["type"] == "track"
        assert parsed["data_path"] == "/vast/data/labels.slp"
        assert parsed["model_paths"] == ["/vast/models/centroid"]
        # False/None values should be omitted
        assert "only_suggested_frames" not in parsed
        assert "output_path" not in parsed

    def test_to_json_full(self):
        """Test JSON serialization with all fields."""
        spec = TrackJobSpec(
            data_path="/vast/data/labels.slp",
            model_paths=["/vast/models/centroid", "/vast/models/instance"],
            output_path="/vast/predictions.slp",
            batch_size=8,
            peak_threshold=0.3,
            only_suggested_frames=True,
            frames="0-100",
        )
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert parsed["type"] == "track"
        assert parsed["data_path"] == "/vast/data/labels.slp"
        assert parsed["model_paths"] == [
            "/vast/models/centroid",
            "/vast/models/instance",
        ]
        assert parsed["output_path"] == "/vast/predictions.slp"
        assert parsed["batch_size"] == 8
        assert parsed["peak_threshold"] == 0.3
        assert parsed["only_suggested_frames"] is True
        assert parsed["frames"] == "0-100"

    def test_from_json(self):
        """Test JSON deserialization."""
        json_str = json.dumps(
            {
                "type": "track",
                "data_path": "/vast/data/labels.slp",
                "model_paths": ["/vast/models/centroid"],
                "batch_size": 16,
            }
        )
        spec = TrackJobSpec.from_json(json_str)

        assert spec.data_path == "/vast/data/labels.slp"
        assert spec.model_paths == ["/vast/models/centroid"]
        assert spec.batch_size == 16
        assert spec.only_suggested_frames is False

    def test_roundtrip(self):
        """Test JSON serialization roundtrip."""
        original = TrackJobSpec(
            data_path="/vast/data/labels.slp",
            model_paths=["/vast/models/centroid", "/vast/models/instance"],
            batch_size=8,
            only_suggested_frames=True,
        )
        json_str = original.to_json()
        restored = TrackJobSpec.from_json(json_str)

        assert restored.data_path == original.data_path
        assert restored.model_paths == original.model_paths
        assert restored.batch_size == original.batch_size
        assert restored.only_suggested_frames == original.only_suggested_frames

    def test_multiple_model_paths(self):
        """Test spec with multiple model paths."""
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=[
                "/vast/models/centroid",
                "/vast/models/centered_instance",
                "/vast/models/topdown",
            ],
        )
        json_str = spec.to_json()
        parsed = json.loads(json_str)

        assert len(parsed["model_paths"]) == 3
        assert "/vast/models/centroid" in parsed["model_paths"]
        assert "/vast/models/centered_instance" in parsed["model_paths"]
        assert "/vast/models/topdown" in parsed["model_paths"]

    def test_to_dict(self):
        """Test dictionary conversion."""
        spec = TrackJobSpec(
            data_path="/vast/data.slp",
            model_paths=["/vast/models/model"],
            batch_size=16,
        )
        d = spec.to_dict()

        assert d["type"] == "track"
        assert d["data_path"] == "/vast/data.slp"
        assert d["model_paths"] == ["/vast/models/model"]
        assert d["batch_size"] == 16
        assert "only_suggested_frames" not in d  # False value omitted

    def test_from_dict(self):
        """Test creating spec from dictionary."""
        d = {
            "type": "track",
            "data_path": "/vast/data.slp",
            "model_paths": ["/vast/models/model"],
        }
        spec = TrackJobSpec.from_dict(d)

        assert spec.data_path == "/vast/data.slp"
        assert spec.model_paths == ["/vast/models/model"]


class TestTrackJobSpecFrameFilter:
    """Tests for the new frame_filter and video_index fields."""

    def _base_spec_kwargs(self):
        return dict(
            data_path="/path/to/data.slp",
            model_paths=["/path/to/model"],
            output_path="/path/to/out.predictions.slp",
        )

    def test_frame_filter_defaults_to_none(self):
        spec = TrackJobSpec(**self._base_spec_kwargs())
        assert spec.frame_filter is None

    def test_video_index_defaults_to_none(self):
        spec = TrackJobSpec(**self._base_spec_kwargs())
        assert spec.video_index is None

    @pytest.mark.parametrize(
        "value", ["suggested", "user", "predicted", "random", None]
    )
    def test_frame_filter_accepts_valid_values(self, value):
        spec = TrackJobSpec(**self._base_spec_kwargs(), frame_filter=value)
        assert spec.frame_filter == value

    def test_frame_filter_rejects_invalid_value(self):
        with pytest.raises(ValueError, match="frame_filter"):
            TrackJobSpec(**self._base_spec_kwargs(), frame_filter="not-a-real-filter")

    def test_only_suggested_frames_true_migrates_to_frame_filter(self):
        """Backward compat: only_suggested_frames=True (deprecated) maps to frame_filter='suggested'."""
        spec = TrackJobSpec(**self._base_spec_kwargs(), only_suggested_frames=True)
        assert spec.frame_filter == "suggested"

    def test_only_suggested_frames_does_not_overwrite_explicit_frame_filter(self):
        """If both set, explicit frame_filter wins (forward-compatible)."""
        spec = TrackJobSpec(
            **self._base_spec_kwargs(),
            only_suggested_frames=True,
            frame_filter="user",
        )
        assert spec.frame_filter == "user"

    def test_video_index_accepts_int(self):
        spec = TrackJobSpec(**self._base_spec_kwargs(), video_index=2)
        assert spec.video_index == 2


class TestTrackJobSpecPredictOptionsV3:
    """Tests for predict_options_v3 fields on TrackJobSpec."""

    _V3_FIELDS = (
        "bbox_vis_beta",
        "probpose_threshold",
        "chirality_view",
        "pose_nms_oks_threshold",
        "pose_nms_box_iou",
    )

    def _base_spec_kwargs(self):
        return dict(
            data_path="/path/to/data.slp",
            model_paths=["/path/to/model"],
        )

    def test_defaults_are_none_and_omitted_from_serialization(self):
        spec = TrackJobSpec(**self._base_spec_kwargs())
        for name in self._V3_FIELDS:
            assert getattr(spec, name) is None

        as_dict = spec.to_dict()
        as_json = json.loads(spec.to_json())
        for name in self._V3_FIELDS:
            assert name not in as_dict
            assert name not in as_json

    def test_accepts_valid_values_and_round_trips(self):
        original = TrackJobSpec(
            **self._base_spec_kwargs(),
            bbox_vis_beta=0.5,
            probpose_threshold=0.25,
            chirality_view="positive",
            pose_nms_oks_threshold=0.65,
            pose_nms_box_iou=0.6,
        )
        assert original.bbox_vis_beta == 0.5
        assert original.probpose_threshold == 0.25
        assert original.chirality_view == "positive"
        assert original.pose_nms_oks_threshold == 0.65
        assert original.pose_nms_box_iou == 0.6

        from_json = TrackJobSpec.from_json(original.to_json())
        from_dict = TrackJobSpec.from_dict(original.to_dict())
        from_parse = parse_job_spec(original.to_json())
        for restored in (from_json, from_dict, from_parse):
            assert isinstance(restored, TrackJobSpec)
            assert restored.bbox_vis_beta == 0.5
            assert restored.probpose_threshold == 0.25
            assert restored.chirality_view == "positive"
            assert restored.pose_nms_oks_threshold == 0.65
            assert restored.pose_nms_box_iou == 0.6

    def test_zero_and_boundary_values_round_trip(self):
        """Explicit 0.0 and 1.0 boundary values must serialize and round-trip."""
        zeros = TrackJobSpec(
            **self._base_spec_kwargs(),
            bbox_vis_beta=0.0,
            probpose_threshold=0.0,
            chirality_view="auto",
            pose_nms_oks_threshold=0.0,
            pose_nms_box_iou=0.0,
        )
        d = zeros.to_dict()
        j = json.loads(zeros.to_json())
        for name in (
            "bbox_vis_beta",
            "probpose_threshold",
            "pose_nms_oks_threshold",
            "pose_nms_box_iou",
        ):
            assert d[name] == 0.0
            assert j[name] == 0.0
        assert d["chirality_view"] == "auto"
        assert j["chirality_view"] == "auto"

        restored_zeros = TrackJobSpec.from_json(zeros.to_json())
        assert restored_zeros.bbox_vis_beta == 0.0
        assert restored_zeros.probpose_threshold == 0.0
        assert restored_zeros.chirality_view == "auto"
        assert restored_zeros.pose_nms_oks_threshold == 0.0
        assert restored_zeros.pose_nms_box_iou == 0.0

        ones = TrackJobSpec(
            **self._base_spec_kwargs(),
            bbox_vis_beta=3.0,
            probpose_threshold=1.0,
            chirality_view="negative",
            pose_nms_oks_threshold=1.0,
            pose_nms_box_iou=1.0,
        )
        restored_ones = TrackJobSpec.from_dict(ones.to_dict())
        assert restored_ones.bbox_vis_beta == 3.0
        assert restored_ones.probpose_threshold == 1.0
        assert restored_ones.chirality_view == "negative"
        assert restored_ones.pose_nms_oks_threshold == 1.0
        assert restored_ones.pose_nms_box_iou == 1.0

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("auto", "auto"),
            ("AUTO", "auto"),
            ("Auto", "auto"),
            ("positive", "positive"),
            ("POSITIVE", "positive"),
            ("negative", "negative"),
            ("Negative", "negative"),
        ],
    )
    def test_chirality_view_normalizes_case_insensitively(self, raw, expected):
        spec = TrackJobSpec(**self._base_spec_kwargs(), chirality_view=raw)
        assert spec.chirality_view == expected
        assert spec.to_dict()["chirality_view"] == expected

    @pytest.mark.parametrize(
        "bad_value",
        ["", "left", "right", "pos", "auto ", "auto\x00", 1, True],
    )
    def test_chirality_view_rejects_invalid_values(self, bad_value):
        with pytest.raises(ValueError, match="chirality_view"):
            TrackJobSpec(**self._base_spec_kwargs(), chirality_view=bad_value)

    @pytest.mark.parametrize(
        "bad_value",
        [-0.01, -1.0, float("nan"), float("inf"), float("-inf"), True, "0.5"],
    )
    def test_bbox_vis_beta_rejects_invalid_values(self, bad_value):
        with pytest.raises(ValueError, match="bbox_vis_beta"):
            TrackJobSpec(**self._base_spec_kwargs(), bbox_vis_beta=bad_value)

    @pytest.mark.parametrize(
        "field_name",
        ["probpose_threshold", "pose_nms_oks_threshold", "pose_nms_box_iou"],
    )
    @pytest.mark.parametrize(
        "bad_value",
        [
            -0.01,
            1.01,
            -1.0,
            2.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            False,
            "0.5",
        ],
    )
    def test_unit_interval_fields_reject_invalid_values(self, field_name, bad_value):
        with pytest.raises(ValueError, match=field_name):
            TrackJobSpec(**self._base_spec_kwargs(), **{field_name: bad_value})


class TestParseJobSpec:
    """Tests for parse_job_spec utility function."""

    def test_parse_train_spec(self):
        """Test parsing a train job spec."""
        json_str = json.dumps(
            {
                "type": "train",
                "config_path": "/vast/config.yaml",
                "max_epochs": 100,
            }
        )
        spec = parse_job_spec(json_str)

        assert isinstance(spec, TrainJobSpec)
        assert spec.config_path == "/vast/config.yaml"
        assert spec.max_epochs == 100

    def test_parse_track_spec(self):
        """Test parsing a track job spec."""
        json_str = json.dumps(
            {
                "type": "track",
                "data_path": "/vast/data.slp",
                "model_paths": ["/vast/models/model"],
            }
        )
        spec = parse_job_spec(json_str)

        assert isinstance(spec, TrackJobSpec)
        assert spec.data_path == "/vast/data.slp"
        assert spec.model_paths == ["/vast/models/model"]

    def test_parse_unknown_type(self):
        """Test parsing with unknown type raises error."""
        json_str = json.dumps({"type": "unknown", "some_field": "value"})

        with pytest.raises(ValueError, match="Unknown job type"):
            parse_job_spec(json_str)

    def test_parse_missing_type(self):
        """Test parsing without type raises error."""
        json_str = json.dumps({"config_path": "/vast/config.yaml"})

        with pytest.raises(ValueError, match="Unknown job type"):
            parse_job_spec(json_str)


class TestProjectTag:
    """Specs carry the submitting project's identity, for clients' job lists."""

    @pytest.mark.parametrize(
        "base",
        [
            {"type": "train", "config_path": "/c.yaml"},
            {"type": "track", "data_path": "/d.slp", "model_paths": ["/m"]},
        ],
    )
    def test_round_trips(self, base):
        project = {"name": "flies.slp", "id": "abc123"}
        spec = parse_job_spec(json.dumps({**base, "project": project}))
        assert spec.project == project
        assert parse_job_spec(spec.to_json()).project == project

    def test_absent_is_none_and_not_serialized(self):
        spec = parse_job_spec(json.dumps({"type": "train", "config_path": "/c.yaml"}))
        assert spec.project is None
        assert "project" not in spec.to_dict()


class TestRunTag:
    """Specs carry a run id linking jobs submitted together (e.g. top-down)."""

    @pytest.mark.parametrize(
        "base",
        [
            {"type": "train", "config_path": "/c.yaml"},
            {"type": "track", "data_path": "/d.slp", "model_paths": ["/m"]},
        ],
    )
    def test_round_trips(self, base):
        run = {"id": "run-abc123", "index": 0, "count": 2}
        spec = parse_job_spec(json.dumps({**base, "run": run}))
        assert spec.run == run
        assert parse_job_spec(spec.to_json()).run == run

    def test_absent_is_none_and_not_serialized(self):
        spec = parse_job_spec(json.dumps({"type": "train", "config_path": "/c.yaml"}))
        assert spec.run is None


class TestPostInference:
    """TrainJobSpec carries inference jobs to chain once its run completes."""

    def test_round_trips(self):
        post_inference = [{"frame_filter": "suggested", "tracker": "simple"}]
        spec = parse_job_spec(
            json.dumps(
                {
                    "type": "train",
                    "config_path": "/c.yaml",
                    "post_inference": post_inference,
                }
            )
        )
        assert spec.post_inference == post_inference
        assert parse_job_spec(spec.to_json()).post_inference == post_inference

    def test_absent_is_none_and_not_serialized(self):
        spec = parse_job_spec(json.dumps({"type": "train", "config_path": "/c.yaml"}))
        assert spec.post_inference is None
        assert "post_inference" not in spec.to_dict()

    def test_not_a_field_on_track_job_spec(self):
        """Only a train job's completion can trigger chaining."""
        spec = parse_job_spec(
            json.dumps({"type": "track", "data_path": "/d.slp", "model_paths": ["/m"]})
        )
        assert not hasattr(spec, "post_inference")
        assert "run" not in spec.to_dict()


class TestTrackJobSpecTrackOptionsV3:
    """MOT trackers, their options, identity linking and the newer classic options."""

    _BASE = {"type": "track", "data_path": "/d.slp", "model_paths": ["/m"]}

    def _parse(self, **fields):
        return parse_job_spec(json.dumps({**self._BASE, **fields}))

    @pytest.mark.parametrize(
        "tracker",
        [
            "simple",
            "flow",
            "kalman",
            "sort",
            "deepsort",
            "strongsort",
            "bytetrack",
            "botsort",
            "ocsort",
            "deepocsort",
        ],
    )
    def test_accepts_every_tracker_name(self, tracker):
        assert self._parse(tracker=tracker).tracker == tracker

    @pytest.mark.parametrize("tracker", ["classic", "ByteTrack", "none", "simplemax"])
    def test_rejects_unknown_tracker(self, tracker):
        with pytest.raises(ValueError, match="tracker must be one of"):
            self._parse(tracker=tracker)

    def test_empty_tracker_means_unset(self):
        assert self._parse(tracker="").tracker is None

    def test_round_trips_mot_fields(self):
        fields = {
            "tracker": "botsort",
            "similarity": "oks",
            "track_buffer": 0,
            "min_hits": 1,
            "track_high_threshold": 0.6,
            "track_low_threshold": 0.1,
            "new_track_threshold": 0.7,
            "min_match_similarity": 0.2,
            "appearance_threshold": "auto",
            "link_tracklets": True,
            "oks_stddev": 0.05,
        }
        spec = self._parse(**fields)
        assert {k: spec.to_dict()[k] for k in fields} == fields
        assert parse_job_spec(spec.to_json()).to_dict() == spec.to_dict()

    def test_round_trips_classic_fields(self):
        fields = {
            "tracker": "simple",
            "link_tracklets": True,
            "candidates_method": "local_queues",
            "oks_stddev": 0.05,
            "appearance_weight": 0.3,
            "euclidean_scale": 12.5,
        }
        spec = self._parse(**fields)
        assert {k: spec.to_dict()[k] for k in fields} == fields
        assert parse_job_spec(spec.to_json()).to_dict() == spec.to_dict()

    def test_new_fields_absent_by_default_and_not_serialized(self):
        data = self._parse(tracker="simple").to_dict()
        for name in (
            "track_buffer",
            "min_hits",
            "track_high_threshold",
            "track_low_threshold",
            "new_track_threshold",
            "min_match_similarity",
            "appearance_threshold",
            "link_tracklets",
            "candidates_method",
            "oks_stddev",
            "appearance_weight",
            "euclidean_scale",
        ):
            assert name not in data

    @pytest.mark.parametrize("value", [-0.5, 1, "auto"])
    def test_appearance_threshold_accepts_cosine_or_auto(self, value):
        spec = self._parse(tracker="deepsort", appearance_threshold=value)
        assert spec.appearance_threshold == value

    @pytest.mark.parametrize("value", [1.5, -1.01, "AUTO", "0.5", True])
    def test_appearance_threshold_rejects_other_values(self, value):
        with pytest.raises(ValueError, match="appearance_threshold"):
            self._parse(tracker="deepsort", appearance_threshold=value)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("track_buffer", -1),
            ("track_buffer", 2.5),
            ("min_hits", 0),
            ("track_high_threshold", 1.1),
            ("track_low_threshold", -0.1),
            ("new_track_threshold", "0.5"),
            ("min_match_similarity", 2),
            ("link_tracklets", "yes"),
            ("oks_stddev", 0),
        ],
    )
    def test_mot_rejects_out_of_range_or_wrong_type(self, field, value):
        with pytest.raises(ValueError, match=field):
            self._parse(tracker="sort", similarity="oks", **{field: value})

    @pytest.mark.parametrize(
        "field,value",
        [
            ("candidates_method", "sliding"),
            ("oks_stddev", -1.0),
            ("appearance_weight", 1.5),
            ("euclidean_scale", 0),
        ],
    )
    def test_classic_rejects_out_of_range_or_wrong_type(self, field, value):
        with pytest.raises(ValueError, match=field):
            self._parse(tracker="simple", **{field: value})

    @pytest.mark.parametrize(
        "similarity", ["oks", "iou", "euclidean_dist", "centroids"]
    )
    def test_mot_similarity_accepts_scoring_methods(self, similarity):
        spec = self._parse(tracker="sort", similarity=similarity)
        assert spec.similarity == similarity

    def test_mot_similarity_rejects_classic_only_scores(self):
        with pytest.raises(ValueError, match="similarity for the bytetrack tracker"):
            self._parse(tracker="bytetrack", similarity="cosine_sim")

    def test_mot_empty_similarity_means_preset(self):
        assert self._parse(tracker="sort", similarity="").similarity == ""

    def test_classic_similarity_is_unchanged(self):
        spec = self._parse(tracker="simple", similarity="cosine_sim")
        assert spec.similarity == "cosine_sim"

    @pytest.mark.parametrize("tracker", [None, "simple", "flow", "kalman"])
    @pytest.mark.parametrize(
        "field,value",
        [
            ("track_buffer", 5),
            ("min_hits", 2),
            ("track_high_threshold", 0.6),
            ("track_low_threshold", 0.1),
            ("new_track_threshold", 0.6),
            ("min_match_similarity", 0.2),
            ("appearance_threshold", "auto"),
        ],
    )
    def test_classic_rejects_mot_only_fields(self, tracker, field, value):
        fields = {field: value}
        if tracker is not None:
            fields["tracker"] = tracker
        with pytest.raises(ValueError, match=f"{field} only applies to the MOT"):
            self._parse(**fields)

    @pytest.mark.parametrize("tracker", ["sort", "bytetrack", "ocsort"])
    def test_geometry_mot_tracker_rejects_appearance_threshold(self, tracker):
        with pytest.raises(ValueError, match="appearance_threshold only applies"):
            self._parse(tracker=tracker, appearance_threshold=0.3)

    @pytest.mark.parametrize("similarity", [None, "iou", "euclidean_dist", "centroids"])
    def test_mot_rejects_oks_stddev_unless_scoring_by_oks(self, similarity):
        fields = {"tracker": "sort", "oks_stddev": 0.05}
        if similarity:
            fields["similarity"] = similarity
        with pytest.raises(ValueError, match="oks_stddev only applies"):
            self._parse(**fields)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("candidates_method", "fixed_window"),
            ("appearance_weight", 0.2),
            ("euclidean_scale", 5.0),
        ],
    )
    def test_mot_rejects_classic_new_options(self, field, value):
        with pytest.raises(ValueError, match=f"{field} is an option of the classic"):
            self._parse(tracker="bytetrack", **{field: value})

    def test_mot_accepts_zero_appearance_weight(self):
        spec = self._parse(tracker="sort", appearance_weight=0.0)
        assert spec.appearance_weight == 0

    def test_mot_lists_every_problem(self):
        with pytest.raises(ValueError) as err:
            self._parse(
                tracker="sort", candidates_method="local_queues", oks_stddev=1.0
            )
        assert "candidates_method" in str(err.value)
        assert "oks_stddev" in str(err.value)

    def test_mot_lets_original_classic_fields_through(self):
        """They are left out of the command, not refused."""
        spec = self._parse(
            tracker="bytetrack", match="greedy", track_window=5, use_kalman=True
        )
        assert spec.track_window == 5

    @pytest.mark.parametrize(
        "fields",
        [
            {"tracker": "flow"},
            {"tracker": "kalman"},
            {"use_kalman": True},
            {"tracker": "simple", "use_kalman": True},
        ],
    )
    def test_appearance_weight_rejected_with_motion_model(self, fields):
        with pytest.raises(ValueError, match="appearance_weight can't be used"):
            self._parse(appearance_weight=0.3, **fields)
