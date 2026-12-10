import argparse
import hashlib
import json
import os
import re
import tarfile
from contextlib import ExitStack
from pathlib import Path

from . import rebench_cases as rc
from .choice_report import paid
from .choice_split import by_id, repository_key
from .collection import hosts, receipts
from .collection.protocol import digest, encoded, read_rows, request_bound
from .deepseek_collection import REPO, attach_bundle, read, runtime_commit, session, worker_plan
from .sweep_admission import verify_dataset

STAGE = "kept-farm"
HOST = "hf-job"
MAX_FIXED_FAILURES = 5
PORTABLE = ("B", "activate", "base-outcomes.json", "lock.txt", "task.json", ".python-version")


def measured(row):
    futures = json.loads(row["answer"])
    if len(futures) != 1 or futures[0].get("kept_tests") is not True or futures[0].get("caught_by_suite") is not True:
        return False
    proof = futures[0].get("kept_test_measurements", {})
    fields = {"fixed_green_twice", "p_fails_visible", "base_outcomes", "bank_size", "misses", "unknown", "faults",
              "replay_commit", "verifier_sha256"}
    if not fields <= proof.keys() or not isinstance(proof["faults"], list):
        return False
    outcomes = proof["base_outcomes"]
    if not isinstance(outcomes, dict):
        return False
    failures = sum(value not in ("passed", "skipped") for value in outcomes.values())
    if failures > MAX_FIXED_FAILURES or proof["fixed_green_twice"] is not (failures == 0):
        return False
    statuses = [fault["status"] for fault in proof["faults"]]
    witnesses = futures[0].get("suite_catches")
    return (proof["p_fails_visible"] is True and isinstance(witnesses, list) and bool(witnesses)
            and all(outcomes.get(node) == "passed" for node in witnesses)
            and set(statuses) <= {"caught", "missed", "inconclusive"}
            and proof["bank_size"] == len(statuses) and proof["misses"] == statuses.count("missed")
            and proof["unknown"] == statuses.count("inconclusive"))


def wave_cases(rows, packets, attempt, first=()):
    eligible = ({entry["id"] for entry in first if entry["scored"] and not paid("covered", entry["grade"])}
                if attempt == 1 else rows.keys())
    return [session(key, "covered", attempt, {"archive": packets[key]}) for key in rows if key in eligible]


def selected_ids(ranked, ids):
    keys = {row["id"] for row in ranked}
    chosen = set(ids)
    if not chosen or len(chosen) != len(ids) or not chosen <= keys:
        raise ValueError("selected IDs must be unique members of the ranked training pool")
    return [row for row in ranked if row["id"] in chosen]


def pack_archived_release(batch, keys, task_dir):
    receipt = read(batch / "archive-sha256.json")
    source = batch / receipt["file"]
    if source.parent != batch or digest(source) != receipt["sha256"]:
        raise ValueError("rebuilt farm release differs from its archive receipt")
    roots = {key: set() for key in keys}
    metadata = set()
    outputs = {}
    with tarfile.open(source, "r|gz") as archive, ExitStack() as stack:
        for member in archive:
            if member.name in ("train-tasks.jsonl", "labels.jsonl"):
                if member.name in metadata or not member.isfile() or archive.extractfile(member).read() != (batch / member.name).read_bytes():
                    raise ValueError("farm release metadata differs from its archive")
                metadata.add(member.name)
            prefix, _, path = member.name.partition("/")
            key, _, name = path.partition("/")
            if prefix != "tasks" or key not in roots or not name:
                continue
            top, slash, _ = name.partition("/")
            if top not in PORTABLE or (slash and top != "B"):
                continue
            if not slash:
                if top in roots[key] or (not member.isdir() if top == "B" else not member.isfile()):
                    raise ValueError(f"{key}: invalid packet entry {top}")
                roots[key].add(top)
            if key not in outputs:
                outputs[key] = stack.enter_context(tarfile.open(task_dir / (key + ".tgz"), "x:gz"))
            data = archive.extractfile(member) if member.isfile() else None
            member.name = name
            member.pax_headers.pop("path", None)
            if member.islnk():
                target = f"tasks/{key}/"
                if not member.linkname.startswith(target):
                    raise ValueError(f"{key}: hard link outside task")
                member.linkname = member.linkname.removeprefix(target)
                member.pax_headers.pop("linkpath", None)
            outputs[key].addfile(member, data)
    if len(metadata) != 2 or any(v != set(PORTABLE) for v in roots.values()):
        raise ValueError("missing portable entry in rebuilt farm archive")


def freeze(state, batch, ranked, budgets, additional=()):
    rows, labels, folders, selected = {}, {}, {}, []
    for release, entries in [(batch, ranked), *additional]:
        batch_rows = by_id(read_rows(release / "train-tasks.jsonl"))
        batch_labels = by_id(read_rows(release / "labels.jsonl"))
        for entry in entries:
            key = entry["id"]
            if key in folders:
                raise ValueError(f"{key}: duplicate PR across farm inputs")
            if key not in batch_rows or key not in batch_labels:
                raise ValueError(f"{key}: missing farm measurement or label")
            rows[key], labels[key] = batch_rows[key], batch_labels[key]
            folders[key] = release / "tasks" / key
            selected.append(entry)
    members = {}
    for pool_row in selected:
        key = pool_row["id"]
        if key not in rows or not measured(rows[key]):
            raise ValueError(f"{key}: kept-tests admission requires matching fixed runs, at most {MAX_FIXED_FAILURES} failures and a passing historical witness")
        (future,) = json.loads(rows[key]["answer"])
        proof = future["kept_test_measurements"]
        if not all(isinstance(proof[field], str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", proof[field])
                   for field, length in (("verifier_sha256", 64), ("replay_commit", 40))):
            raise ValueError(f"{key}: malformed kept-tests replay provenance")
        pin = runtime_commit(REPO, proof["replay_commit"])
        label = labels[key]
        if (label.get("kept_tests") is not True or label.get("held_out") is not False
                or label.get("kind") != "covered" or repository_key(label["repo"]) != repository_key(pool_row["repo"])):
            raise ValueError(f"{key}: invalid farm label")
        members[key] = dict(label, group="sft", category="covered", verified_for_assigned_category=True,
                            replay_commit=proof["replay_commit"], verifier_sha256=proof["verifier_sha256"])
    if not members:
        raise ValueError("no selected kept-tests measurements")
    state.mkdir(mode=0o700, parents=True)
    manifest = state / "farm.jsonl"
    manifest.write_bytes(b"".join(encoded(rows[key]) for key in members))
    labels_path = state / "labels.jsonl"
    labels_path.write_bytes(b"".join(encoded(label) for label in members.values()))
    doc = dict(commit=pin, commits=[pin], stage=STAGE, runner_kind=HOST, network="monitored",
               ids=list(members), dataset_sha256=digest(manifest))
    manifest.with_suffix(".sweep.json").write_bytes(encoded(doc))
    task_dir = state / "tasks"
    task_dir.mkdir()
    for release, entries in [(batch, ranked), *additional]:
        if (release / "archive-sha256.json").is_file():
            pack_archived_release(release, [r["id"] for r in entries], task_dir)
    packet_hashes = {}
    for key in members:
        folder = folders[key]
        packet = task_dir / (key + ".tgz")
        if packet.exists():
            packet_hashes[key] = digest(packet)
            continue
        with tarfile.open(packet, "x:gz", dereference=False) as archive:
            for name in PORTABLE:
                entry = folder / name
                if entry.is_symlink() or (not entry.is_dir() if name == "B" else not entry.is_file()):
                    raise ValueError(f"{key}: invalid packet entry {name}")
                archive.add(entry, arcname=name, recursive=name == "B")
        packet_hashes[key] = digest(packet)
    (state / "farm-receipt.json").write_bytes(encoded(dict(budgets=budgets, packets=packet_hashes, labels=digest(labels_path),
                                                            manifest=doc["dataset_sha256"], sweep=digest(manifest.with_suffix(".sweep.json")))))
    return list(members)


def load_farm(state):
    manifest, label_path = state / "farm.jsonl", state / "labels.jsonl"
    keys = verify_dataset(manifest, {STAGE}, runner_kind=HOST, network="monitored")
    receipt = read(state / "farm-receipt.json")
    sweep = read(manifest.with_suffix(".sweep.json"))
    rows, labels = by_id(read_rows(manifest)), by_id(read_rows(label_path))
    if (keys != rows.keys() or keys != labels.keys() or keys != receipt["packets"].keys()
            or receipt["labels"] != digest(label_path) or receipt["manifest"] != digest(manifest)
            or receipt["sweep"] != digest(manifest.with_suffix(".sweep.json"))
            or not all(measured(row) for row in rows.values())):
        raise ValueError("farm receipt differs from its frozen inputs")
    for key, sha in receipt["packets"].items():
        if rc.folder_id(key) != key or sha != digest(state / "tasks" / (key + ".tgz")):
            raise ValueError(f"{key}: farm packet digest differs")
    return rows, labels, sweep, receipt


def wave(state, sweep, budget, attempt, cases):
    folder = state / f"round-{attempt + 1}"
    plan = read(folder / "plan.json")
    task_bytes = b"".join(encoded(row) for row in cases.values())
    expected = {f"tasks/{item['id']}.tgz": item["archive_sha256"] for item in plan["tasks"]}
    expected["tasks.jsonl"] = hashlib.sha256(task_bytes).hexdigest()
    if (plan["phase"] != f"farm-{attempt + 1}" or plan["sweep"] != sweep or plan["runner_kind"] != HOST
            or plan["admission_commit"] != sweep["commit"] or any(plan[k] != v for k, v in budget.items())
            or any(plan["files"].get(k) != v for k, v in expected.items())):
        raise ValueError("farm wave differs from its frozen receipt")
    return folder


def load_farm_sessions(state):
    rows, labels, sweep, receipt = load_farm(state)
    sessions, first = [], []
    for attempt, budget in enumerate(receipt["budgets"]):
        folder = state / f"round-{attempt + 1}"
        if not (folder / "plan.json").is_file():
            if attempt == 0 and (state / "round-2" / "plan.json").exists():
                raise ValueError("farm retry has no first attempt")
            break
        cases = wave_cases(rows, receipt["packets"], attempt, first)
        selected = {case["id"]: rows[case["id"]] for case in cases}
        folder = wave(state, sweep, budget, attempt, selected)
        records = list(receipts.archives(folder, cases, include_unscored=True))
        if attempt == 0:
            first = records
        sessions.extend(dict(entry, kept_tests=True) for entry in records if entry["scored"])
    labels = {key: dict(label, admission_commit=sweep["commit"]) for key, label in labels.items()}
    return rows, labels, sessions


def budget(usd, minutes):
    cap = receipts.nano(usd)
    if cap < request_bound(8192) or minutes < 1:
        raise ValueError("each collection wave must cover one request reservation and one host minute")
    return {"nebius_cap_nusd": cap, "compute_cap_nusd": minutes * hosts.HF_MINUTE_NUSD, "timeout_seconds": minutes * 60}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--rank-pool", type=Path)
    parser.add_argument("--split-index", type=Path)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--additional-release", type=Path, nargs=2, metavar=("BATCH", "RANK_POOL"))
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--nebius-usd", nargs=2)
    parser.add_argument("--cpu-minutes", nargs=2, type=int)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--bucket", default=os.environ.get("CI_MAINTAINER_BUCKET"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--pull", action="store_true")
    action.add_argument("--sessions", type=Path)
    args = parser.parse_args()
    state = args.state.resolve()
    attempt = args.round - 1
    if args.pull:
        hosts.pull(state / f"round-{args.round}", REPO, args.bucket)
        return
    if args.sessions:
        _, _, sessions = load_farm_sessions(state)
        with args.sessions.open("xb") as stream:
            for entry in sessions:
                stream.write(encoded(entry))
        print(json.dumps({"exported": len(sessions), "output": str(args.sessions)}))
        return
    if args.launch:
        if args.root is None:
            parser.error("--launch requires --root")
        rows, _, sweep, receipt = load_farm(state)
        first = []
        if attempt:
            first_folder = state / "round-1"
            if not (first_folder / "meter.json").is_file() and not (first_folder / "results/completed.json").is_file():
                raise ValueError("pull round one before scheduling retries")
            first_cases = wave_cases(rows, receipt["packets"], 0)
            wave(state, sweep, receipt["budgets"][0], 0, rows)
            first = list(receipts.archives(first_folder, first_cases, include_unscored=True))
        cases = wave_cases(rows, receipt["packets"], attempt, first)
        if not cases:
            raise ValueError("no eligible sessions for this round")
        plan, files = worker_plan(args.root, REPO, "sft", f"farm-{args.round}", cases, rows, sweep,
                                  receipt["budgets"][attempt], packet_root=state)
        folder = state / f"round-{args.round}"
        folder.mkdir(exist_ok=True)
        attach_bundle(args.root, REPO, folder, plan, files)
        hosts.launch(folder, REPO, args.bucket, plan, files)
        return
    if not all((args.rank_pool, args.split_index, args.limit, args.nebius_usd, args.cpu_minutes)) or args.limit < 1:
        parser.error("planning requires --rank-pool, --split-index, --limit, --nebius-usd, and --cpu-minutes")
    ordered = rc.ranked_training_pool(args.rank_pool, args.split_index)[:args.limit]
    if args.ids is not None:
        ordered = selected_ids(ordered, args.ids.read_text(encoding="utf-8").splitlines())
    additional = []
    if args.additional_release:
        release, pool = args.additional_release
        second = selected_ids(rc.ranked_training_pool(pool, args.split_index),
                              (release / "eligible-ids.txt").read_text(encoding="utf-8").splitlines())
        additional.append((release, second))
    budgets = [budget(usd, minutes) for usd, minutes in zip(args.nebius_usd, args.cpu_minutes, strict=True)]
    keys = [item["id"] for entries in [ordered, *(rows for _, rows in additional)] for item in entries]
    if len(keys) != len(set(keys)):
        parser.error("duplicate PR across farm inputs")
    if args.prepare:
        if args.batch is None or args.ids is None:
            parser.error("--prepare requires --batch and --ids")
        keys = freeze(state, args.batch, ordered, budgets, additional)
    print(json.dumps({"ranked_ids": keys, "first_attempts": len(keys), "max_retries": len(keys), "budgets": budgets}))


if __name__ == "__main__":
    main()
