import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES = REPO_ROOT / "examples/sft/gptoss"
INFERENCE_TEMPLATE = REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
DATASET_REPO = "cchang3906/ci-agent-training"
ROUNDS = {
    "round1": (
        "gptoss-20b-ci-maintainer-lora.yaml",
        "cd77a63655dec0e76e8cfbd543828acfe5373beaf539d041bc02b003a2b7c699",
        529,
    ),
    "round2": (
        "gptoss-20b-ci-maintainer-lora-round2.yaml",
        "73bb385fd5e769e7889bab9ec94d72e5ad4196a498a0516f1da0d004cc9f125c",
        152,
    ),
}


def dataset_digest(folder: Path) -> str:
    signature = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        signature.update(f"{relative.as_posix()} {sha256}\n".encode())
    return signature.hexdigest()


def export_checkpoint(checkpoint: Path, destination: Path) -> None:
    weights = sorted(checkpoint.glob("model*.safetensors"))
    if not weights or (checkpoint / "adapter_config.json").exists():
        raise ValueError(f"Expected a merged gpt-oss checkpoint at {checkpoint}")
    tokenizer_config = json.loads((checkpoint / "tokenizer_config.json").read_bytes())
    tokenizer_config.pop("chat_template", None)

    destination.mkdir()
    for path in weights:
        (destination / path.name).hardlink_to(path)
    metadata = ["config.json", "generation_config.json", "tokenizer.json"]
    if len(weights) > 1:
        metadata.append("model.safetensors.index.json")
    for name in metadata:
        shutil.copyfile(checkpoint / name, destination / name)
    (destination / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(INFERENCE_TEMPLATE, destination / "chat_template.jinja")


def train(output_dir: Path, stage: str, dataset_revision: str | None) -> None:
    stages = tuple(ROUNDS) if stage == "both" else (stage,)
    snapshot = Path(
        snapshot_download(
            DATASET_REPO,
            repo_type="dataset",
            revision=dataset_revision,
            allow_patterns=[f"{name}/*" for name in stages],
            ignore_patterns=["*/.*", "*/.*/**"],
            token=False,
        )
    ).resolve()
    for name in stages:
        if dataset_digest(snapshot / name) != ROUNDS[name][1]:
            raise ValueError(f"The {name} dataset in {snapshot} differs from the measured training data")

    output_dir = output_dir.resolve()
    model1_checkpoint = None
    env = {
        **os.environ,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    }
    for name in stages:
        recipe, _, step = ROUNDS[name]
        config = yaml.safe_load((RECIPES / recipe).read_bytes())
        config["dataset"] = [str(snapshot / name)]
        config["chat_template"] = str(REPO_ROOT / config["chat_template"])
        if model1_checkpoint is not None:
            config["model_name_or_path"] = str(model1_checkpoint)
            del config["model_revision"]

        round_dir = output_dir / name
        round_dir.mkdir(parents=True)
        config_path = round_dir / "recipe.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        checkpoint_dir = round_dir / "checkpoints"
        subprocess.run(
            ["halo", "launch", "sft", str(config_path), "--num_train_epochs=1", f"--output_dir={checkpoint_dir}"],
            check=True,
            env=env,
        )
        checkpoint = checkpoint_dir / f"checkpoint-{step}"
        export_checkpoint(checkpoint, round_dir / "merged")
        model1_checkpoint = checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the two gpt-oss CI maintainer training stages on one B200."
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("both", *ROUNDS), default="both")
    parser.add_argument("--dataset-revision")
    args = parser.parse_args()
    train(args.output_dir, args.stage, args.dataset_revision)


if __name__ == "__main__":
    main()
