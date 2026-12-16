"""Box inference options (`predict_options_v4`): spec, command and gating."""

import json
import os
import subprocess
import sys

import pytest

from sleap_connect.jobs.builder import CommandBuilder, UnsupportedJobError
from sleap_connect.jobs.sleap_nn import _FAST_META_SCRIPT
from sleap_connect.jobs.spec import TrackJobSpec

_V4_FIELDS = ("rescore_threshold", "max_height", "max_width", "trim_instances")


def _spec(**kw):
    return TrackJobSpec(data_path="/d/a.slp", model_paths=["/m/box"], **kw)


class TestSpec:
    def test_defaults_unset_and_left_out_of_serialization(self):
        spec = _spec()
        for name in _V4_FIELDS:
            assert getattr(spec, name) is None
            assert name not in spec.to_dict()

    def test_round_trips(self):
        spec = _spec(
            rescore=True,
            rescore_threshold=0.3,
            max_height=640,
            max_width=480,
            trim_instances=False,
        )
        back = TrackJobSpec.from_dict(json.loads(spec.to_json()))
        assert back.rescore_threshold == 0.3
        assert (back.max_height, back.max_width) == (640, 480)
        assert back.trim_instances is False

    @pytest.mark.parametrize(
        "kw",
        [
            {"rescore_threshold": 1.5},
            {"rescore_threshold": -0.1},
            {"rescore_threshold": "0.2"},
            {"max_height": 0},
            {"max_width": 1.5},
            {"max_height": True},
            {"trim_instances": "no"},
            {"trim_instances": 0},
        ],
    )
    def test_rejects_bad_values(self, kw):
        with pytest.raises(ValueError):
            _spec(**kw)

    def test_from_dict_of_an_old_client_still_works(self):
        spec = TrackJobSpec.from_dict({"data_path": "/d/a.slp", "model_paths": ["/m"]})
        assert spec.trim_instances is None


class TestCommand:
    def test_emits_the_flags_on_predict(self):
        cmd = CommandBuilder(sleap_nn_version="0.4.0a5").build_track_command(
            _spec(
                rescore=True,
                rescore_threshold=0.3,
                max_height=640,
                max_width=480,
                trim_instances=False,
            )
        )
        assert cmd[:2] == ["sleap-nn", "predict"]
        assert cmd[cmd.index("--rescore_threshold") + 1] == "0.3"
        assert cmd[cmd.index("--max_height") + 1] == "640"
        assert cmd[cmd.index("--max_width") + 1] == "480"
        assert "--no-trim_instances" in cmd

    def test_omits_them_when_unset(self):
        cmd = CommandBuilder(sleap_nn_version="0.4.0a5").build_track_command(_spec())
        for flag in (
            "--rescore_threshold",
            "--max_height",
            "--max_width",
            "--no-trim_instances",
            "--trim_instances",
        ):
            assert flag not in cmd

    def test_rescore_threshold_needs_rescore(self):
        cmd = CommandBuilder(sleap_nn_version="0.4.0a5").build_track_command(
            _spec(rescore_threshold=0.3)
        )
        assert "--rescore_threshold" not in cmd

    def test_trim_instances_true_is_sleap_nns_default(self):
        cmd = CommandBuilder(sleap_nn_version="0.4.0a5").build_track_command(
            _spec(trim_instances=True)
        )
        assert "--no-trim_instances" not in cmd
        assert "--trim_instances" not in cmd

    def test_input_size_on_legacy_track_too(self):
        cmd = CommandBuilder(sleap_nn_version="0.3.1").build_track_command(
            _spec(max_height=320)
        )
        assert cmd[:2] == ["sleap-nn", "track"]
        assert cmd[cmd.index("--max_height") + 1] == "320"


class TestGating:
    def test_trim_off_refused_below_0_4_0a3(self):
        builder = CommandBuilder(sleap_nn_version="0.4.0a2")
        with pytest.raises(UnsupportedJobError, match=r"trim_instances.*0\.4\.0a3"):
            builder.check_supported(_spec(trim_instances=False))

    def test_rescore_threshold_refused_below_0_4(self):
        builder = CommandBuilder(sleap_nn_version="0.3.5")
        with pytest.raises(UnsupportedJobError, match=r"rescore_threshold.*0\.4\.0a0"):
            builder.check_supported(_spec(rescore=True, rescore_threshold=0.3))

    @pytest.mark.parametrize("version", ["0.4.0a3", "0.4.0a5", None])
    def test_allowed_on_new_or_unknown_sleap_nn(self, version, monkeypatch):
        monkeypatch.setattr(
            "sleap_connect.jobs.builder.detect_sleap_nn_version", lambda: None
        )
        builder = CommandBuilder(sleap_nn_version=version)
        builder.check_supported(
            _spec(rescore=True, rescore_threshold=0.3, trim_instances=False)
        )

    def test_input_size_is_never_refused(self):
        CommandBuilder(sleap_nn_version="0.3.5").check_supported(
            _spec(max_height=640, max_width=640)
        )


def _run_probe(tmp_path, hub_source):
    """Run the fast metadata probe with a fake `huggingface_hub` on its path."""
    if hub_source is not None:
        pkg = tmp_path / "huggingface_hub"
        pkg.mkdir()
        (pkg / "__init__.py").write_text(hub_source)
    out = subprocess.run(
        [sys.executable, "-S", "-c", _FAST_META_SCRIPT],
        capture_output=True,
        text=True,
        # Keep the rest of the environment: Windows Python needs SYSTEMROOT.
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


class TestHfProbe:
    def test_logged_in(self, tmp_path):
        meta = _run_probe(tmp_path, "def get_token():\n    return 'hf_secret'\n")
        assert meta["hf_logged_in"] is True
        assert "hf_secret" not in json.dumps(meta)

    def test_not_logged_in(self, tmp_path):
        meta = _run_probe(tmp_path, "def get_token():\n    return None\n")
        assert meta["hf_logged_in"] is False

    def test_old_hub_without_get_token(self, tmp_path):
        meta = _run_probe(
            tmp_path,
            "class HfFolder:\n    @staticmethod\n    def get_token():\n"
            "        return 'x'\n",
        )
        assert meta["hf_logged_in"] is True

    def test_hub_that_raises_is_unknown(self, tmp_path):
        meta = _run_probe(
            tmp_path, "def get_token():\n    raise RuntimeError('boom')\n"
        )
        assert meta["hf_logged_in"] is None

    def test_no_hub_installed_is_unknown(self, tmp_path):
        meta = _run_probe(tmp_path, None)
        assert meta["hf_logged_in"] is None
