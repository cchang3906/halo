import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from ci_maintainer.collection.practice import practice_groups
from ci_maintainer.collection.protocol import digest, encoded, read_rows
from ci_maintainer.sweep_admission import verify_dataset, verify_evaluation_roster

DATA = "test-tasks.jsonl"
DATA_SHA256 = "3261ed8b416716a8fb6f5c8a9aa87efeae45b270185741bcd8dfbeffdb493001"
TASKS_SHA256 = "fe622692bfef471b86f73fc7b538770e8a3e20f8048757234add4cfcc57f5c4a"


def verify_release(folder, labels):
    path = folder / DATA
    if digest(path) != DATA_SHA256:
        raise ValueError("The evaluation rows differ from the frozen release")
    dataset = read_rows(path)
    selected = {row["id"]: labels[row["id"]] for row in dataset}
    fingerprints = {
        key: [label["category"], digest(folder / "tasks" / (key + ".tgz"))] for key, label in selected.items()
    }
    if (
        len(selected) != len(dataset)
        or not all(label["verified_for_assigned_category"] for label in selected.values())
        or hashlib.sha256(encoded(fingerprints)).hexdigest() != TASKS_SHA256
    ):
        raise ValueError("The evaluation packets or labels differ from the frozen release")
    return dataset, selected, DATA_SHA256


def pack(source, destination):
    labels = {row["id"]: row for row in read_rows(Path(__file__).with_name("tasks") / "choice-split.jsonl")}
    dataset = []
    for stage, name in (("final", "final-tasks.jsonl"), ("grpo", "grpo-monitored-tasks.jsonl")):
        path = source / name
        ids = verify_dataset(path, {stage}, network="monitored")
        verify_evaluation_roster(
            json.loads(path.with_suffix(".sweep.json").read_bytes()), (labels[key]["category"] for key in ids)
        )
        selected = set(practice_groups(ids)["exam"]) if stage == "grpo" else ids
        dataset.extend(row for row in read_rows(path) if row["id"] in selected)
    destination.mkdir(mode=0o700, parents=True)
    (destination / "tasks").mkdir()
    with (destination / DATA).open("xb") as stream:
        os.chmod(stream.name, 0o600)
        stream.writelines(map(encoded, dataset))
    for row in dataset:
        archive = Path("tasks") / (row["id"] + ".tgz")
        shutil.copyfile(source / "packets" / archive, destination / archive)
    verify_release(destination, labels)
    sys.stdout.write(f"Verified {len(dataset)} evaluation rows and archives\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.source, args.destination)
