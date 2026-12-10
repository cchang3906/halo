import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ci_maintainer.collection.hosts import MODAL_IMAGE
from ci_maintainer.collection.protocol import MOUNT, OUTPUT, RECIPE, TEMPLATE

PRIVATE_RELEASE = "/root/ci-final-release"
SOURCE = "/root/ci-final-code"


def require_private_mount(release):
    if not release.resolve().is_relative_to(Path("/root")) or Path("/frozen").exists():
        raise RuntimeError("the final release must have a single private mount under /root")
    probe = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
                            "test", "-x", str(release)], check=False)
    if probe.returncode != 1:
        raise RuntimeError("the sandbox user can enter the final release, or its permission check failed")


def score(model, base_url, seed):
    from ci_maintainer.collection.prepare import prepare_visible
    from ci_maintainer.collection.protocol import digest
    from ci_maintainer.sweep_admission import verify_dataset, verify_evaluation_roster

    Path("/root").chmod(0o700)
    release = Path(PRIVATE_RELEASE)
    require_private_mount(release)
    private = Path(tempfile.mkdtemp(prefix="final-", dir="/root"))
    data = private / "final-tasks.jsonl"
    shutil.copyfile(release / data.name, data)
    data.chmod(0o600)
    manifest = data.with_suffix(".sweep.json")
    shutil.copyfile(release / manifest.name, manifest)
    ids = verify_dataset(data, {"final"}, runner_kind="modal-cpu", network="monitored")
    index = json.loads((release / "packets/index.json").read_bytes())
    verify_evaluation_roster(json.loads(manifest.read_bytes()), (index[k]["category"] for k in ids))
    for key in ids:
        if digest(release / "packets/tasks" / (key + ".tgz")) != index[key]["archive"]:
            raise ValueError("final packet differs from the release index")
    MOUNT.mkdir(parents=True)
    OUTPUT.mkdir()
    (MOUNT / "tasks").symlink_to(release / "packets/tasks", target_is_directory=True)
    tasks = prepare_visible({"tasks": [{"id": key} for key in sorted(ids)]}, Path(SOURCE))
    output = Path(tempfile.mkdtemp(prefix=f"seed-{seed}-", dir=release))
    with (output / "eval.log").open("x") as result:
        subprocess.run([sys.executable, "-P", "-m", "ci_maintainer.eval", "score", "--dataset", str(data),
                        "--tasks-root", str(tasks), "--receipts-dir", str(output / "receipts"),
                        "--base_url", base_url, "--model", model, "--seed", str(seed)],
                       cwd=SOURCE, check=True, stdout=result)
    report = json.loads((output / "eval.log").read_bytes().splitlines()[-1])
    (output / "score.json").write_text(json.dumps(report) + "\n")
    return {key: report[key] for key in ("sessions", "headline", "complete")}


def main():
    import modal

    parser = argparse.ArgumentParser()
    parser.add_argument("--volume", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--endpoint-secret")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    image = modal.Image.from_id(MODAL_IMAGE)
    for name in ("halo", "ci_maintainer", "scripts"):
        image = image.add_local_dir(root / name, f"{SOURCE}/{name}", ignore=["**/__pycache__/**", "**/*.pyc"])
    for name in (RECIPE, TEMPLATE):
        image = image.add_local_file(root / name, f"{SOURCE}/{name}")
    app = modal.App("ci-maintainer-final-eval")
    volume = modal.Volume.from_name(args.volume, create_if_missing=False)
    worker = app.function(image=image, serialized=True, volumes={PRIVATE_RELEASE: volume},
                          env={"PYTHONPATH": SOURCE + ":/workspace", "TZ": "UTC"},
                          secrets=[modal.Secret.from_name(args.endpoint_secret)] if args.endpoint_secret else [],
                          cpu=(16, 16), memory=(24576, 32768), timeout=7200, retries=0,
                          max_containers=1, scaledown_window=2)(score)
    with app.run():
        print(json.dumps(worker.remote(args.model, args.base_url, args.seed)))


if __name__ == "__main__":
    main()
