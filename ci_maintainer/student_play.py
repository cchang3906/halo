import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from ci_maintainer import deepseek_collection as collection
from ci_maintainer.collection.baseline import repaired_archives, replace_once
from ci_maintainer.collection.corrections import correction_inputs, replay_prefix, roster_subset
from ci_maintainer.collection.protocol import digest, encoded, write_json


COMPUTE = {"gpu": ["h200", 55, 5], "cpu": ["cpu-xl", 60, 1]}
SCRIPTS = ("launch.py", "protocol.py", "behavior.py", "prepare.py", "serve.py", "plan.json")


def roster(root, ids=None):
    repaired = repaired_archives(root / "release/packets/tasks")
    tasks, rows, sweeps, trial = collection.schedule(root, "full", repaired=repaired)
    collection.verify_release(root, collection.REPO, sweeps, tasks, trial, "full")
    tasks["sft"] = [*trial, *tasks["sft"]]
    if ids:
        tasks = roster_subset(tasks, ids)
    cases = {c["id"]: c for group in ("sft", "reassigned") for c in tasks[group]}
    return tasks, cases, rows, repaired


def validate(root, ids=None):
    _, cases, _, _ = roster(root, ids)
    return dict(prs=len(cases), kinds=dict(Counter(collection.choice_kind(c["kind"]) for c in cases.values())),
                estimated_minutes=math.ceil(371.193 / 60 * len(cases) / 60), estimated_usd=round(371.193 / 3600 * len(cases) / 60 * 6, 2),
                compute=COMPUTE, ceiling_usd=math.ceil(sum(m * rate / 60 for _, m, rate in COMPUTE.values()) * 100) / 100,
                sessions_per_pr=1, max_active=16, retries=0, remote_calls=0)


def copy_workers(lane, dest):
    dest.mkdir()
    for name in SCRIPTS:
        shutil.copyfile(lane / name, dest / name)
    behavior = dest / "behavior.py"
    text = replace_once(behavior.read_text(), "baseline,capture_token_ids=True", "baseline,max_retries=0,capture_token_ids=True")
    text = replace_once(text, "baseline.episode_timeout == 2700", "baseline.episode_timeout == 1500")
    text = replace_once(text, "            archive=clean_trajectory", """            for msg, raw in zip(traj.messages, serialized["messages"], strict=True):
                if msg.role == "assistant":
                    raw["truncated"] = msg.truncated
            archive=clean_trajectory""")
    behavior.write_text(text, encoding="utf-8")
    serve = dest / "serve.py"
    text = replace_once(serve.read_text(), '"--revision", plan["revision"],', '*revision_args,')
    text = replace_once(text, "    server = subprocess.Popen", """    revision_args = ["--revision", plan["revision"]]
    if plan.get("local_files"):
        for name, expected in plan["local_files"].items():
            if digest(MOUNT / "model" / name) != expected:
                raise ValueError("local model export differs from its pin")
        revision_args = []
    server = subprocess.Popen""")
    serve.write_text(text, encoding="utf-8")


def checkpoint(receipt, local):
    if local:
        names = sorted(p for p in local.iterdir() if p.is_file() and not p.name.startswith(
            ("optimizer", "rng_state", "scheduler", "trainer_state", "training_args", "resume_adapter")))
        files = {p.name: digest(p) for p in names}
        if "adapter_config.json" in files or not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys() or not any(
                name.endswith(".safetensors") for name in files) or json.loads((local / "config.json").read_bytes()).get("model_type") != "gpt_oss":
            raise ValueError("expected a merged gpt-oss export")
        return "/root/trial/input/model", hashlib.sha256(encoded(files)).hexdigest()[:40], files
    pin = collection.read(receipt)
    if pin["private"] is not True or not re.fullmatch("[0-9a-f]{40}", pin["revision"]) or not pin["repo"] or pin["repo"] == "openai/gpt-oss-20b":
        raise ValueError("expected the round-one merged student receipt")
    return pin["repo"], pin["revision"], {}


def build(args):
    if not (args.receipt or args.local_model):
        raise ValueError("supply the merged round-one checkpoint for build")
    model, revision, local_files = checkpoint(args.receipt, args.local_model)
    tasks, cases, rows, repaired = roster(args.root, args.ids)
    state = args.state
    state.mkdir(parents=True, exist_ok=False)
    inputs = state / "input"
    packets = inputs / "tasks"
    packets.mkdir(parents=True)
    copy_workers(args.lane, state / "lane")
    from_lane = load_lane(state)
    commit = collection.runtime_commit(collection.REPO, collection.read(args.root / "release/sft-tasks.sweep.json")["commit"])
    if from_lane.git(collection.REPO, "rev-parse", "work").decode().strip() != commit:
        raise ValueError("build at the tip of work")
    subprocess.run(["git", "-C", str(collection.REPO), "bundle", "create", str(inputs / "repo.bundle"), "refs/heads/work"], check=True)
    records = []
    keys = from_lane.ordered_cases({kind: [k for k, c in cases.items() if collection.choice_kind(c["kind"]) == kind]
                                    for kind in ("covered", "needs_test")})
    for i, key in enumerate(keys):
        target = packets / (key + ".tgz")
        if key in repaired:
            target.write_bytes(repaired[key])
        else:
            shutil.copyfile(args.root / "release/packets/tasks" / target.name, target)
        if digest(target) != cases[key]["archive_sha256"]:
            raise ValueError(f"visible archive differs for {key}")
        records.append(dict(id=key, kind=collection.choice_kind(cases[key]["kind"]), seeds=[from_lane.pr_seed(key, 0)],
                            batch=i // 16, archive_sha256=digest(target)))
    (inputs / "tasks.jsonl").write_bytes(b"".join(encoded(rows[k]) for k in keys))
    for name in SCRIPTS:
        if name not in ("launch.py", "plan.json"):
            shutil.copyfile(state / "lane" / name, inputs / name)
    (inputs / "gpt-oss-harmony.jinja").write_bytes(from_lane.source(collection.REPO, commit, from_lane.TEMPLATE))
    files = {p.relative_to(inputs).as_posix(): digest(p) for p in inputs.rglob("*") if p.is_file()}
    group = f"ci-gptoss-student-{commit[:10]}-{revision[:10]}{args.tag}"
    plan = dict(commit=commit, arm="sft", model=model, revision=revision, local_files=local_files, tasks=records, seeds=1,
                max_active=16, level="low", stop_token_ids=[200012], reasoning_end_token_id=None, bucket=args.bucket,
                compute=COMPUTE, group=group, prefix="student-play/" + group, files=files)
    write_json(state / "plan.json", plan)
    if local_files:
        write_json(state / "local-source.json", str(args.local_model.resolve()))
    return dict(prs=len(records), commit=commit, revision=revision, state=str(state))


def load_lane(state):
    path = state / "lane/launch.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("student_lane", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(root, state, output, ids=None):
    tasks, cases, _, _ = roster(root, ids)
    plan = collection.read(state / "plan.json")
    if {rec["id"]: rec["archive_sha256"] for rec in plan["tasks"]} != {k: c["archive_sha256"] for k, c in cases.items()}:
        raise ValueError("student plan differs from correction roster")
    rows = []
    for case in plan["tasks"]:
        stem = state / "results" / ("sft__s0__" + case["id"])
        summary = collection.read(Path(str(stem) + ".json"))
        archive = json.loads(gzip.decompress(Path(str(stem) + ".json.gz").read_bytes()))
        if (summary["id"] != case["id"] or archive["id"] != case["id"] or not summary["network_trace_ok"]
                or summary.get("network_use") or summary["seed"] != case["seeds"][0]):
            raise ValueError(f"unverified student trajectory for {case['id']}")
        messages = archive["messages"]
        prefix = replay_prefix(messages)
        if "[REDACTED]" in json.dumps(prefix) or any(not c["id"] or c["function"]["arguments"] is None for turn in prefix for c in turn):
            raise ValueError(f"unavailable tool call in {case['id']}")
        rows.append(dict(id=case["id"], archive_sha256=case["archive_sha256"], model=plan["model"],
                         revision=plan["revision"], messages=messages))
    with output.open("xb") as stream:
        for row in rows:
            stream.write(encoded(row))
    correction_inputs(tasks, output)
    return dict(exported=len(rows), output=str(output))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("validate", "build", "stage", "submit", "status", "pull", "export"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--state", type=Path)
    p.add_argument("--lane", type=Path)
    model = p.add_mutually_exclusive_group()
    model.add_argument("--receipt", type=Path)
    model.add_argument("--local-model", type=Path)
    p.add_argument("--role", choices=("cpu", "gpu"))
    p.add_argument("--output", type=Path)
    p.add_argument("--ids", type=Path)
    p.add_argument("--bucket", default=os.environ.get("CI_MAINTAINER_BUCKET"))
    args = p.parse_args()
    if args.action not in ("validate", "export") and not args.bucket:
        p.error("--bucket or CI_MAINTAINER_BUCKET is required")
    args.root = args.root.resolve()
    args.tag = f"-{collection.require_key(args.ids.stem)}" if args.ids else ""
    args.state = (args.state or args.root / f"student-round2{args.tag}").resolve()
    args.lane = args.lane or args.root.parent / "gptoss-lane-dec08/stage3"
    args.repo = collection.REPO
    args.arm = "sft"
    state = args.state
    if args.action == "validate":
        print(json.dumps(validate(args.root, args.ids)))
    elif args.action == "build":
        print(json.dumps(build(args)))
    elif args.action == "export":
        print(json.dumps(export(args.root, state, args.output or state / "student-sessions.jsonl", args.ids)))
    else:
        lane = load_lane(state)
        plan = collection.read(state / "plan.json")
        if plan["compute"] != COMPUTE or plan["bucket"] != args.bucket:
            raise ValueError("unexpected host or limits")
        if args.action == "stage":
            _, api = lane.load_api(args)
            if any(state.glob("*.submission.json")) or list(api.list_bucket_tree(args.bucket, plan["prefix"])):
                raise ValueError("student launch prefix is already in use")
            inputs = state / "input"
            uploads = []
            for name, expected in plan["files"].items():
                if digest(inputs / name) != expected:
                    raise ValueError(f"{name} changed after build")
                uploads.append((inputs / name, name))
            if plan["local_files"]:
                local = Path(collection.read(state / "local-source.json"))
                for name, expected in plan["local_files"].items():
                    if digest(local / name) != expected:
                        raise ValueError("local model changed after build")
                    uploads.append((local / name, "model/" + name))
            uploads.append((encoded(plan), "plan.json"))
            api.batch_bucket_files(args.bucket, add=[(data, f'{plan["prefix"]}/input/{name}') for data, name in uploads])
            write_json(state / "staged.json", digest(state / "plan.json"))
        elif args.action == "submit":
            if not args.role or collection.read(state / "staged.json") != digest(state / "plan.json"):
                raise ValueError("stage the frozen plan and name a role")
            _, api = lane.load_api(args)
            flavor, _, hourly = COMPUTE[args.role]
            price = next(p for p in api.list_jobs_hardware() if p.name == flavor)
            if price.unit_label != "minute" or not 0 < price.unit_cost_micro_usd <= math.ceil(hourly * 1000000 / 60):
                raise ValueError("host price exceeds the student budget")
            lane.submit(args, state)
        else:
            lane.observe(args, state)


if __name__ == "__main__":
    main()
