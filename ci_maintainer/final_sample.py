import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path

from ci_maintainer.choice_split import CATEGORIES, rank
from ci_maintainer.collection.hosts import MODAL_IMAGE
from ci_maintainer.collection.prepare import prepare_visible
from ci_maintainer.collection.protocol import MOUNT, OUTPUT, digest
from ci_maintainer.modal_final import require_private_mount
from ci_maintainer.sweep_admission import verify_evaluation_roster

SAMPLE_COUNTS = {"needs_test": 6, "speed": 2, "covered": 2}
SAMPLE_SIZE = sum(SAMPLE_COUNTS.values())
REMOTE = "/root/trial"


def sample(release, *, verify_data=False):
    manifest = json.loads((release / "final-tasks.sweep.json").read_bytes())
    ids = manifest["ids"]
    if (
        (manifest["stage"], manifest["runner_kind"], manifest["network"]) != ("final", "modal-cpu", "monitored")
        or len(ids) < SAMPLE_SIZE
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected a frozen watched Modal final roster with ten distinct PRs available")
    index = json.loads((release / "packets/index.json").read_bytes())
    if any(
        key not in index or index[key]["stage"] != "final" or index[key]["category"] not in CATEGORIES for key in ids
    ):
        raise ValueError("Sample packet metadata differs from the final group")
    verify_evaluation_roster(manifest, (index[key]["category"] for key in ids))
    if verify_data and digest(release / "final-tasks.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Final dataset differs from the versioned release")
    ordered = sorted(ids, key=rank)
    selected = []
    for kind, count in SAMPLE_COUNTS.items():
        selected.extend([key for key in ordered if index[key]["category"] == kind][:count])
    if len(selected) != SAMPLE_SIZE:
        raise ValueError("The frozen final group does not cover the scripted sample quotas")
    return [(key, index[key]["category"], index[key]["archive"]) for key in selected]


def scripted_counts(inputs, tasks, check_control):
    def one(item):
        attempts = []
        for _ in range(2):
            try:
                passed = check_control(item, tasks, 600, network="monitored")["passed"]
                status = "passed" if passed else "failed_check"
            except (TimeoutError, subprocess.TimeoutExpired):
                status = "timed_out"
            except Exception:
                status = "check_error"
            attempts.append(status)
            if status == "passed":
                break
        return item["category"], attempts

    outcomes = Counter()
    with ThreadPoolExecutor(max_workers=len(inputs)) as workers:
        for kind, attempts in workers.map(one, inputs):
            outcomes[kind, attempts[-1]] += 1
            outcomes[kind, "failed_attempts"] += len(attempts) - attempts.count("passed")
            outcomes[kind, "timeout_attempts"] += attempts.count("timed_out")
    return {
        kind: {
            status: outcomes[kind, status]
            for status in ("passed", "failed_check", "check_error", "timed_out", "failed_attempts", "timeout_attempts")
        }
        for kind in CATEGORIES
    }


def measure(selected):
    source = Path(REMOTE) / "source"
    result = {
        "selected": len(selected),
        "built": 0,
        "build_errors": 0,
        "build_timeouts": 0,
        "checked": 0,
        "host_errors": 0,
    }
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        try:
            Path(REMOTE).parent.chmod(0o700)
            require_private_mount(MOUNT)
            checks = import_module("ci_maintainer.known_answers")
            if not all(Path(module.__file__).is_relative_to(source) for module in (checks, import_module("halo"))):
                raise RuntimeError("Scripted checks did not load the staged checkout")
            inputs = []
            for key, kind, expected in selected:
                if digest(MOUNT / "tasks" / (key + ".tgz")) != expected:
                    raise ValueError("Frozen sample archive differs")
                control = json.loads((MOUNT / "controls" / (key + ".json")).read_bytes())
                if (control["row"]["id"], control["category"], control["stage"]) != (key, kind, "final"):
                    raise ValueError("Frozen control identity differs")
                inputs.append(control)
            OUTPUT.mkdir(parents=True, exist_ok=True)
            import_module("ci_maintainer.network").install_strace()
            import_module("repair_snapshot").install()
            tasks = prepare_visible({"tasks": [item["row"] for item in inputs]}, source, require_all=False)
            setup = json.loads((OUTPUT / "setup.json").read_bytes())
            failed = setup["failed"]
            ready = [item for item in inputs if item["row"]["id"] not in failed]
            result.update(
                built=setup["built"],
                build_errors=len(failed),
                build_timeouts=sum(why == "TimeoutExpired" for why in failed.values()),
            )
            if ready:
                result["by_kind"] = scripted_counts(ready, tasks, checks.check_control)
                result["checked"] = len(ready)
        except Exception:
            result["host_errors"] = 1
    return result


def run(release, selected):
    modal = import_module("modal")
    kit = release.parent
    source = Path(__file__).resolve().parent
    image = modal.Image.from_id(MODAL_IMAGE)
    image = image.add_local_dir(
        source.parent / "halo", f"{REMOTE}/source/halo", ignore=["**/__pycache__/**", "**/*.pyc"]
    )
    for path in [*sorted(source.glob("*.py")), *sorted((source / "collection").glob("*.py"))]:
        image = image.add_local_file(path, f"{REMOTE}/source/ci_maintainer/{path.relative_to(source).as_posix()}")
    image = image.add_local_file(kit / "repair_snapshot.py", f"{REMOTE}/kit/repair_snapshot.py")
    for key, _, _ in selected:
        for name in (f"tasks/{key}.tgz", f"controls/{key}.json"):
            image = image.add_local_file(release / "packets" / name, f"{REMOTE}/input/{name}")
    app = modal.App("ci-maintainer-final-scripted-sample")
    worker = app.function(
        image=image,
        env={"PYTHONPATH": f"{REMOTE}/source:{REMOTE}/kit:/workspace"},
        cpu=(16, 16),
        memory=(24576, 32768),
        timeout=3600,
        retries=0,
        max_containers=1,
        serialized=True,
    )(import_module("ci_maintainer.final_sample").measure)
    with app.run():
        try:
            return worker.remote(selected)
        except modal.exception.FunctionTimeoutError:
            return {"selected": len(selected), "returned": 0, "host_timeouts": 1}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--release", required=True, type=Path)
    args = parser.parse_args(argv)
    selected = sample(args.release, verify_data=args.action == "run")
    if args.action == "prepare":
        sys.stdout.write(
            json.dumps({"selected": len(selected), "by_kind": dict(Counter(kind for _, kind, _ in selected))}) + "\n"
        )
        return 0
    try:
        result = run(args.release, selected)
    except Exception:
        result = {"selected": len(selected), "returned": 0, "host_errors": 1}
    sys.stdout.write(json.dumps(result) + "\n")
    return int(sum(counts["passed"] for counts in result.get("by_kind", {}).values()) != SAMPLE_SIZE)


if __name__ == "__main__":
    raise SystemExit(main())
