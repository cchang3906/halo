import argparse
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from ci_maintainer.collection.practice import practice_groups
from ci_maintainer.collection.protocol import digest, read_rows, write_json
from ci_maintainer.sweep_admission import verify_dataset


def build(release, lane, output):
    repo = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "rev-parse", "refs/heads/work"], text=True).strip() != commit:
        raise ValueError("build the exam release at the tip of work")
    source = release / "grpo-monitored-tasks.jsonl"
    members = verify_dataset(source, {"grpo"}, runner_kind="hf-job", network="monitored")
    admission = json.loads(source.with_suffix(".sweep.json").read_bytes())
    frozen = json.loads(subprocess.check_output([*git, "show", f"{commit}:ci_maintainer/tasks/training-release.json"]))
    if frozen["groups"]["grpo"]["dataset_sha256"] != digest(source):
        raise ValueError("the exam parent differs from the frozen training release")
    subprocess.run([*git, "merge-base", "--is-ancestor", admission["commit"], commit], check=True)
    keys = practice_groups(members)["exam"]
    exam_ids = set(keys)
    lines = {r["id"]: line for r, line in zip(read_rows(source), source.read_bytes().splitlines(), strict=True)}
    exam_data = b"".join(lines[key] + b"\n" for key in keys)
    exam = lane / "stage4-grpo/split/exam-tasks.jsonl"
    if exam.read_bytes() != exam_data:
        raise ValueError("exam membership, order or task contents differ from the lane's split")
    labels_blob = subprocess.check_output([*git, "show", f"{commit}:ci_maintainer/tasks/choice-split.jsonl"])
    labels = {row["id"]: row for row in map(json.loads, labels_blob.splitlines()) if row["id"] in members}
    packets = release / "packets"
    index = json.loads((packets / "index.json").read_bytes())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "exam"
        for folder in ("release", "packets/controls", "packets/tasks", "lane"):
            (stage / folder).mkdir(parents=True)
        for key in keys:
            item = index[key]
            control = packets / "controls" / (key + ".json")
            task = packets / "tasks" / (key + ".tgz")
            data = json.loads(control.read_bytes())
            label = labels[key]
            if (label["group"] != "grpo" or item["stage"] != "grpo" or data["stage"] != "grpo"
                    or label["category"] != item["category"] or label["category"] != data["category"]
                    or data["row"] != json.loads(lines[key]) or digest(task) != item["archive"]):
                raise ValueError(f"exam packet differs from the admitted control: {key}")
            shutil.copyfile(control, stage / "packets/controls" / control.name)
            shutil.copyfile(task, stage / "packets/tasks" / task.name)
        write_json(stage / "packets/index.json", {key: index[key] for key in keys})
        (stage / "choice-split.jsonl").write_bytes(b"".join(
            line + b"\n" for line in labels_blob.splitlines() if json.loads(line)["id"] in exam_ids))
        manifest = stage / "release" / source.name
        manifest.write_bytes(exam_data)
        write_json(manifest.with_suffix(".sweep.json"), dict(admission, commit=commit, ids=keys,
                   dataset_sha256=digest(manifest), admission_commit=admission["commit"],
                   admission_dataset_sha256=admission["dataset_sha256"]))
        verify_dataset(manifest, {"grpo"}, runner_kind="hf-job", network="monitored")
        for name in ("launch.py", "behavior.py", "prepare.py", "serve.py", "protocol.py"):
            shutil.copyfile(lane / "stage3" / name, stage / "lane" / name)
        plan = json.loads((lane / "stage3/plan.json").read_bytes())
        write_json(stage / "lane/plan.json", dict(plan, commit=commit))
        bundle = stage / "repo.bundle"
        subprocess.run([*git, "bundle", "create", str(bundle), "refs/heads/work"], check=True)
        refs = subprocess.check_output([*git, "bundle", "list-heads", str(bundle)], text=True).split()
        if refs != [commit, "refs/heads/work"]:
            raise ValueError("exam bundle does not point at the requested commit")
        stage.rename(output)
    return {"commit": commit, "prs": len(keys), "raw_kinds": Counter(labels[k]["category"] for k in keys),
            "dataset_sha256": digest(output / "release" / source.name), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("release", "lane", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.release.resolve(), args.lane.resolve(), args.output.resolve())))
