"""
Unit tests for cli.jarvis_code._load_role_models -- builds config["role_models"]
(see cli.squad.ROLE_NAMES/_role_model) from --model-config (a JSON file giving
any squad role its own model) and the --coder-model/--coder-model-context
shortcut. Per the user's explicit request: the model-to-agent association is
now a general configuration of jarvis, not just a coder-vs-everyone-else split.

Run with: python -m pytest tests/test_jarvis_code_role_models.py -v
"""
import argparse
import json
import sys

sys.path.insert(0, ".")

from cli import jarvis_code


def _args(**overrides):
    base = dict(model="qwen/qwen3.5-9b", model_config=None, coder_model=None, coder_model_context=16384)
    base.update(overrides)
    return argparse.Namespace(**base)


class TestLoadRoleModels:
    def test_no_flags_returns_empty_dict(self):
        assert jarvis_code._load_role_models(_args()) == {}

    def test_coder_model_shortcut_populates_just_the_coder_role(self):
        role_models = jarvis_code._load_role_models(
            _args(coder_model="ornith-ai/Ornith-1.0-9B-GGUF", coder_model_context=16384))
        assert role_models == {"coder": {"model": "ornith-ai/Ornith-1.0-9B-GGUF", "context": 16384}}

    def test_model_config_file_sets_multiple_roles(self, tmp_path):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({
            "gatherer": {"model": "model-a"},
            "tester": {"model": "model-b", "context": 32000},
        }))
        role_models = jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
        assert role_models == {
            "gatherer": {"model": "model-a", "context": None, "base_url": None, "start_command": None, "download_url": None, "health_check_url": None, "generation_params": None, "native_alpha": None, "interactive_play": None},
            "tester": {"model": "model-b", "context": 32000, "base_url": None, "start_command": None, "download_url": None, "health_check_url": None, "generation_params": None, "native_alpha": None, "interactive_play": None},
        }

    def test_generation_params_and_native_alpha_are_read_from_the_file(self, tmp_path):
        """Regression this directly fixes: these two fields were added to
        --model-config's documented schema (see cli.squad._role_
        generation_params/_role_native_alpha) but this loader's per-role
        dict construction wasn't updated to read them -- they would have
        been silently dropped before ever reaching config["role_models"],
        even though the JSON file correctly specified them."""
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({
            "artist": {
                "model": "qwen-image-2.1-turbo",
                "generation_params": {"custom_sigmas": [1.0, 0.5, 0.0], "guidance": {"txt_cfg": 1.0}},
                "native_alpha": True,
            },
        }))
        role_models = jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
        assert role_models["artist"]["generation_params"] == {
            "custom_sigmas": [1.0, 0.5, 0.0], "guidance": {"txt_cfg": 1.0},
        }
        assert role_models["artist"]["native_alpha"] is True

    def test_interactive_play_is_read_from_the_file(self, tmp_path):
        """Same category of bug as generation_params/native_alpha above --
        confirms interactive_play (cli.squad._role_interactive_play)
        isn't silently dropped by this loader either."""
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({
            "user": {"model": "ui-tars-7b-dpo", "interactive_play": True},
        }))
        role_models = jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
        assert role_models["user"]["interactive_play"] is True

    def test_coder_model_shortcut_overrides_the_file_for_coder_specifically(self, tmp_path):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({"coder": {"model": "from-file-model"}}))
        role_models = jarvis_code._load_role_models(
            _args(model_config=str(cfg_path), coder_model="from-cli-model", coder_model_context=9000))
        assert role_models["coder"] == {"model": "from-cli-model", "context": 9000}

    def test_file_and_cli_shortcut_coexist_for_different_roles(self, tmp_path):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({"architect": {"model": "arch-model"}}))
        role_models = jarvis_code._load_role_models(
            _args(model_config=str(cfg_path), coder_model="coder-model", coder_model_context=16384))
        assert role_models == {
            "architect": {"model": "arch-model", "context": None, "base_url": None, "start_command": None, "download_url": None, "health_check_url": None, "generation_params": None, "native_alpha": None, "interactive_play": None},
            "coder": {"model": "coder-model", "context": 16384},
        }

    def test_unknown_role_in_file_is_ignored_not_fatal(self, tmp_path, capsys):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({"not_a_real_role": {"model": "x"}}))
        role_models = jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
        assert role_models == {}

    def test_entry_without_a_model_key_is_ignored_not_fatal(self, tmp_path):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps({"coder": {"context": 16384}}))
        role_models = jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
        assert role_models == {}

    def test_malformed_json_exits_cleanly(self, tmp_path):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text("{not valid json")
        try:
            jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
            assert False, "expected SystemExit"
        except SystemExit:
            pass

    def test_non_object_json_exits_cleanly(self, tmp_path):
        cfg_path = tmp_path / "models.json"
        cfg_path.write_text(json.dumps(["not", "an", "object"]))
        try:
            jarvis_code._load_role_models(_args(model_config=str(cfg_path)))
            assert False, "expected SystemExit"
        except SystemExit:
            pass
