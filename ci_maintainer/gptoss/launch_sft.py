import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import modal
import yaml
from huggingface_hub import HfApi

plan = json.loads((Path(__file__).parent / "plan.json").read_bytes()) if modal.is_local() else None
name = plan["name"] if plan else os.environ["STAGE3_NAME"]
minutes = int(os.environ.get("STAGE3_TRAIN_MINUTES") or plan["compute"]["train_sft"]) if plan else int(os.environ["STAGE3_TRAIN_MINUTES"])
round_name = os.environ.get("STAGE3_ROUND", "fix")
app = modal.App("ci-maintainer-gptoss20b-stage3", tags={"experiment": "sft-gptoss20b-stage3"})
volume = modal.Volume.from_name(f"halo-ci-maintainer-gptoss-{name}", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "HALO_IN_CONTAINER": "1",
        "PYTHONPATH": "/workspace",
        "PYTHONUNBUFFERED": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HALO_DATA_ROOT": "/tasks",
        "HF_HOME": "/tasks/hf",
        "HF_DATASETS_CACHE": "/tasks/hf/datasets",
        "TMPDIR": "/tasks/tmp",
        "STAGE3_NAME": name,
        "STAGE3_TRAIN_MINUTES": str(minutes),
        "STAGE3_ROUND": round_name,
    })
)
root = Path("/tasks")
dataset = root / f"sft-harmony-{round_name}"
recipe = root / f"recipes-{round_name}/gptoss-20b-ci-maintainer-lora.yaml"
template = root / f"recipes-{round_name}/gpt-oss-harmony-train.jinja"
label_checks = root / f"runs/stage3-{round_name}/label-checks"
output = root / f"checkpoints/gptoss-20b-ci-maintainer-stage3-{round_name}"
run = root / f"runs/stage3-{round_name}/sft-pass1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def tree_sha256(folder):
    signature = "".join(
        p.relative_to(folder).as_posix() + " " + hashlib.sha256(p.read_bytes()).hexdigest() + "\n"
        for p in sorted(folder.rglob("*")) if p.is_file()
    )
    return hashlib.sha256(signature.encode()).hexdigest()


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={"/tasks": volume},
    timeout=3600,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def convert_rows(rows: str):
    os.chdir("/workspace")
    source = root / rows
    if dataset.exists():
        raise FileExistsError(f"{dataset} already exists")
    label_checks.parent.mkdir(parents=True, exist_ok=True)
    report = label_checks.parent / "conversion-report.json"
    subprocess.run(["python", str(recipe.parent / "to_harmony_rows.py"), str(source), str(dataset),
                    str(recipe.parent / "server-tools.json"), str(recipe.parent / "server-prompt.json"),
                    str(report)], check=True)
    record = {"source": str(source), "source_sha256": tree_sha256(source), "dataset_sha256": tree_sha256(dataset),
              "conversion": json.loads(report.read_text())}
    with (label_checks.parent / "convert.json").open("x") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    volume.commit()
    return record


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={"/tasks": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def check_labels():
    os.chdir("/workspace")
    label_checks.mkdir(parents=True, exist_ok=True)
    converted = json.loads((label_checks.parent / "convert.json").read_text())
    max_over = sum(split["rows_written"] for split in converted["conversion"].values()) // 50
    settings = yaml.safe_load(recipe.read_text())
    revision = ["--revision", settings["model_revision"]] if "model_revision" in settings else []
    command = ["python", str(recipe.parent / "label_check.py"), "--tokenizer", settings["model_name_or_path"],
               *revision, "--rows", str(dataset), "--recipe", str(recipe),
               "--max_over", str(max_over)]
    with (label_checks / "coverage.json").open("wb") as report:
        subprocess.run([*command, "--coverage"], stdout=report)
    with (label_checks / "strict.json").open("wb") as report:
        subprocess.run(command, stdout=report)
    reports = {name: json.loads((label_checks / f"{name}.json").read_text()) for name in ("coverage", "strict")}
    summary = {"dataset_sha256": tree_sha256(dataset), "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
               "passed": all(r["passed"] for r in reports.values()),
               **{name: {k: r[k] for k in ("passed", "rows", "tokens_total", "failed", "over_max_length", "trained_share")}
                  for name, r in reports.items()}}
    (label_checks / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    return summary


@app.function(
    image=image,
    gpu="B200",
    cpu=(4, 16),
    memory=(16384, 90112),
    volumes={"/tasks": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * minutes,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def train_sft(extra: str = ""):
    os.chdir("/workspace")
    run.mkdir(parents=True, exist_ok=False)
    receipt = {"started_utc": utc_now(), "output_dir": str(output)}
    (run / "start.json").write_text(json.dumps(receipt) + "\n")
    volume.commit()
    try:
        summary = json.loads((label_checks / "summary.json").read_text())
        converted = json.loads((label_checks.parent / "convert.json").read_text())
        receipt["label_check"] = summary
        if not summary["passed"]:
            raise ValueError(f"The label checks in {label_checks} did not pass")
        for path in (root / "hf/datasets", root / "tmp", output.parent):
            path.mkdir(parents=True, exist_ok=True)
        receipt["dataset_sha256"] = tree_sha256(dataset)
        receipt["recipe_sha256"] = hashlib.sha256(recipe.read_bytes()).hexdigest()
        if not receipt["dataset_sha256"] == summary["dataset_sha256"] == converted["dataset_sha256"]:
            raise ValueError("The dataset files differ from the converted and checked rows")
        if receipt["recipe_sha256"] != summary["recipe_sha256"]:
            raise ValueError("The recipe differs from the file the label checks ran on")
        probe = (
            "import json; from datasets import load_from_disk; "
            f"d=load_from_disk('{dataset}'); "
            "assert str(d['train'].features)==str(d['test'].features); "
            "print(json.dumps({s:len(v) for s,v in d.items()}))"
        )
        counts = json.loads(subprocess.check_output(["python", "-c", probe], text=True))
        receipt["input_rows"] = counts
        print("Input rows:", counts, flush=True)
        command = [
            "halo", "launch", "sft", str(recipe), "--num_train_epochs=1", f"--output_dir={output}", *extra.split(),
        ]
        receipt["command"] = command
        receipt["trainer_started_utc"] = utc_now()
        (run / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
        volume.commit()
        with (run / "trainer.log").open("xb", buffering=0) as log, (run / "gpu.csv").open("xb", buffering=0) as gpu_log:
            gpu = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,name,memory.used,memory.total", "--format=csv,noheader,nounits", "--loop=1"],
                stdout=gpu_log,
            )
            try:
                trainer = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                last_commit = time.monotonic()
                saved = []
                while trainer.poll() is None:
                    try:
                        trainer.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                    checkpoints = sorted(p.parent.name for p in output.glob("checkpoint-*/trainer_state.json"))
                    if checkpoints != saved or time.monotonic() - last_commit >= 60:
                        volume.commit()
                        if checkpoints != saved:
                            print("Checkpoint state saved:", checkpoints, flush=True)
                        saved = checkpoints
                        last_commit = time.monotonic()
                receipt["trainer_exit"] = trainer.returncode
                receipt["attention_and_sinks"] = [
                    line for line in (run / "trainer.log").read_text(errors="replace").splitlines()
                    if "Attention:" in line or "attention sinks" in line
                ]
                if trainer.returncode:
                    raise RuntimeError(f"Halo exited {trainer.returncode}. See {run}/trainer.log")
            finally:
                gpu.terminate()
                gpu.wait()
        return receipt
    except BaseException as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        receipt["finished_utc"] = utc_now()
        (run / "end.json").write_text(json.dumps(receipt, indent=2) + "\n")
        volume.commit()


@app.function(
    image=image,
    cpu=(2, 4),
    memory=(16384, 32768),
    volumes={"/tasks": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
    retries=0,
    max_containers=1,
    single_use_containers=True,
)
def export_merged(step: int = 0):
    source = max(
        (p.parent for p in output.glob(f"checkpoint-{step or '*'}/resume_adapter.json") if (p.parent / "trainer_state.json").is_file()),
        key=lambda p: int(p.name.rsplit("-", 1)[1]),
    )
    names = sorted(
        p.name for p in source.iterdir()
        if p.is_file() and not p.name.startswith(("optimizer", "rng_state", "scheduler", "trainer_state", "training_args", "resume_adapter"))
    )
    missing = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"} - set(names)
    if missing or "adapter_config.json" in names or not any(n.endswith(".safetensors") for n in names):
        raise ValueError(f"{source} is not a servable merged checkpoint: missing {sorted(missing)}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = api.whoami()["name"] + f"/gptoss-20b-ci-maintainer-{name}-{round_name}"
    api.create_repo(repo, private=True, repo_type="model", exist_ok=True)
    assert api.model_info(repo).private
    revision = api.upload_folder(repo_id=repo, folder_path=source, allow_patterns=names,
                                 commit_message="Stage 3: merged gpt-oss-20b SFT checkpoint").oid
    card = api.model_info(repo, revision=revision, files_metadata=True)
    sizes = {f.rfilename: f.size for f in card.siblings}
    assert card.private and all(sizes.get(n) == (source / n).stat().st_size for n in names)
    receipt = {"repo": repo, "revision": revision, "private": card.private, "source": str(source),
               "files": {n: sizes[n] for n in names}}
    (run / f"merged-receipt-{source.name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    volume.commit()
    return receipt
