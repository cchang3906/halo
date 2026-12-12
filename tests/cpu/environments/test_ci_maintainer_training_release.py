import json
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from ci_maintainer.gptoss import train


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    rounds = {}
    for name, (recipe, _, step) in train.ROUNDS.items():
        folder = snapshot / name
        folder.mkdir(parents=True)
        (folder / "dataset_dict.json").write_bytes(b'{"splits":["train","test"]}')
        rounds[name] = (recipe, train.dataset_digest(folder), step)
    monkeypatch.setattr(train, "ROUNDS", rounds)
    return snapshot


def test_dataset_digest_matches_the_measured_tree_format(tmp_path):
    (tmp_path / "test").mkdir()
    (tmp_path / "test/state.json").write_bytes(b"test state")
    (tmp_path / "dataset_dict.json").write_bytes(b"dataset")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache/state.json").write_bytes(b"Hub cache metadata")
    signature = (
        f"dataset_dict.json {sha256(b'dataset').hexdigest()}\ntest/state.json {sha256(b'test state').hexdigest()}\n"
    )
    assert train.dataset_digest(tmp_path) == sha256(signature.encode()).hexdigest()


@pytest.mark.parametrize("stage, expected", [("both", ("round1", "round2")), ("round2", ("round2",))])
def test_training_uses_measured_recipes_and_exports_inference(stage, expected, snapshot, tmp_path, monkeypatch):
    configs = []
    output_dir = tmp_path / "outside checkout"

    def download(repo_id, **kwargs):
        assert repo_id == "cchang3906/ci-agent-training"
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["token"] is False
        assert kwargs["revision"] == "dataset-revision"
        assert kwargs["allow_patterns"] == [f"{name}/*" for name in expected]
        return str(snapshot)

    def launch(command, *, check, env):
        assert check
        assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert command[:3] == ["halo", "launch", "sft"]
        config = yaml.safe_load(Path(command[3]).read_bytes())
        configs.append(config)
        name = expected[len(configs) - 1]
        assert config["dataset"] == [str(snapshot / name)]
        assert Path(config["chat_template"]) == train.REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony-train.jinja"
        assert config["seed"] == 42
        assert config["num_train_epochs"] == 1.0
        assert config["train_on_last_assistant_only"]
        assert config["test_size"] is None
        assert config["merge_expert_lora_on_save"]
        assert config["force_chat_template"]
        checkpoint_dir = output_dir / name / "checkpoints"
        assert command[4:] == ["--num_train_epochs=1", f"--output_dir={checkpoint_dir}"]
        step = 529 if name == "round1" else 152
        checkpoint = checkpoint_dir / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        for filename in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "trainer_state.json",
            "model.safetensors.index.json",
        ):
            (checkpoint / filename).write_bytes(b"{}")
        for part in (1, 2):
            (checkpoint / f"model-0000{part}-of-00002.safetensors").write_bytes(b"weights")
        (checkpoint / "tokenizer_config.json").write_bytes(
            b'{"chat_template":"training template", "model_max_length":42}'
        )
        (checkpoint / "chat_template.jinja").write_bytes(b"training template")

    monkeypatch.setattr(train, "snapshot_download", download)
    monkeypatch.setattr(train.subprocess, "run", launch)
    train.train(output_dir, stage, "dataset-revision")

    for name in expected:
        exported = output_dir / name / "merged"
        assert (exported / "chat_template.jinja").read_bytes() == train.INFERENCE_TEMPLATE.read_bytes()
        assert json.loads((exported / "tokenizer_config.json").read_bytes()) == {"model_max_length": 42}
        assert (exported / "tokenizer.json").is_file()
        assert (exported / "model-00001-of-00002.safetensors").read_bytes() == b"weights"
        assert (exported / "model-00002-of-00002.safetensors").read_bytes() == b"weights"
        assert (exported / "model.safetensors.index.json").is_file()
        assert not (exported / "trainer_state.json").exists()

    round2 = configs[-1]
    assert round2["max_length"] == 65536
    assert round2["learning_rate"] == 5e-5
    assert (round2["save_strategy"], round2["save_steps"], round2["eval_steps"]) == ("steps", 76, 10)
    if stage == "both":
        round1 = configs[0]
        assert round1["model_name_or_path"] == "openai/gpt-oss-20b"
        assert round1["model_revision"] == "6cee5e81ee83917806bbde320786a8fb61efebee"
        assert round1["max_length"] == 32768
        assert round1["learning_rate"] == 1e-4
        assert (round1["save_strategy"], round1["eval_steps"]) == ("epoch", 25)
        assert round2["model_name_or_path"] == str(output_dir / "round1/checkpoints/checkpoint-529")
        assert "model_revision" not in round2
    else:
        assert round2["model_name_or_path"] == "cchang3906/gptoss-20b-ci-maintainer-stage3"
        assert round2["model_revision"] == "6167cf8b637e5228b35c7690224f4ea43a1024a8"


def test_both_datasets_must_match_before_training(snapshot, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "snapshot_download", lambda *args, **kwargs: str(snapshot))
    (snapshot / "round2/dataset_dict.json").write_bytes(b"changed dataset")
    output_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="round2 dataset .* differs"):
        train.train(output_dir, "both", None)
    assert not output_dir.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
