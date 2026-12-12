import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path

from ci_maintainer.collection.practice import practice_groups
from ci_maintainer.collection.protocol import digest, encoded, read_rows
from ci_maintainer.sweep_admission import verify_dataset, verify_evaluation_roster

DATA = "test-tasks.jsonl"
DATA_SHA256 = "3261ed8b416716a8fb6f5c8a9aa87efeae45b270185741bcd8dfbeffdb493001"
TASKS_SHA256 = "6a795a82aa456a7d5b90bf4d020438146f4702872b13c76dd33aae5c355d7294"
REDACTIONS = {
    ".stats.yml": "46a983b1f48e49fa6dd8740ce09a6c7ce8759abdcf5bca8aa31626ca13bdc164",
    "ci.yaml": "71a1aae39eac5e1df56bccddb05fab5358cde8446e39c667038f82daf22b1c29",
    "codecov.yml": "3e2d0bf3712bcc2fa9811ad38429382e63ec4187f351156b9ad0a16cbb88fb2a",
}


def copy_packet(source, destination):
    with io.BytesIO(gzip.decompress(source.read_bytes())) as data:
        changed = False
        with tarfile.open(fileobj=data, mode="r:") as archive:
            for member in archive:
                expected = REDACTIONS.get(Path(member.name).name)
                if not expected or not member.isfile():
                    continue
                content = archive.extractfile(member).read()
                for match in re.finditer(rb"[A-Za-z0-9._/+:\-]{12,65}", content):
                    if hashlib.sha256(match.group()).hexdigest() == expected:
                        start = member.offset_data + match.start()
                        size = len(match.group())
                        data.getbuffer()[start : start + size] = b"REDACTED".ljust(size, b"_")
                        changed = True
        if changed:
            with (
                destination.open("xb") as file,
                gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0, compresslevel=9) as stream,
            ):
                stream.write(data.getbuffer())
        else:
            shutil.copyfile(source, destination)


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
        copy_packet(source / "packets" / archive, destination / archive)
    verify_release(destination, labels)
    sys.stdout.write(f"Verified {len(dataset)} evaluation rows and archives\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.source, args.destination)
