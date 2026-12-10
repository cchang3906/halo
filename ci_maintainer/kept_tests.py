import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from . import convert_case as cc
from . import covered_faults, rebench_cases as rc, replay_suite as rs
from .choice_split import by_id, read_rows, repository_key


def measure(run, parent, candidates):
    fixed, fixed_repeat = (run({}, repeat) for repeat in (0, 1))
    stable = bool(fixed and fixed == fixed_repeat)
    green = ("passed" in fixed.values() and set(fixed.values()) <= {"passed", "skipped"}) if stable else None

    def paired(overlay):
        actual, repeat = (run(overlay, i) for i in (0, 1))
        return actual if actual and actual == repeat else None

    def matches(actual):
        if not stable or actual is None or actual.keys() != fixed.keys():
            return None
        changed = sorted(node for node, after in actual.items() if fixed[node] != after)
        if any(fixed[node] != "passed" or actual[node] not in ("failed", "error") for node in changed):
            return None
        return changed

    hidden = paired(parent)
    catches = matches(hidden)
    p_fails = (any(outcome in ("failed", "error") for outcome in hidden.values())
               if stable and hidden is not None and hidden.keys() == fixed.keys() else None)
    faults = []
    for sha, path, family, line, variant in candidates:
        nodes = matches(paired({path: variant}))
        status = "inconclusive" if nodes is None else "caught" if nodes else "missed"
        faults.append(dict(sha256=sha, file=path, family=family, line=line, status=status, catches=nodes or []))
    return fixed or {}, catches or [], dict(fixed_green_twice=green, p_fails_visible=p_fails, bank_size=len(faults),
                                          misses=sum(f["status"] == "missed" for f in faults),
                                          unknown=sum(f["status"] == "inconclusive" for f in faults), faults=faults)


def convert(case, out, ordinary, row, env, deadline, run_timeout):
    from . import covered_replay

    if row["id"] != case["id"] or ordinary.name != case["id"]:
        raise ValueError("ordinary task and case IDs differ")
    ordinary_b = ordinary / "B"
    env = env.resolve()
    if not (env / "bin/python").is_file():
        raise ValueError("kept-tests replay requires a built ordinary environment")
    (historical,) = [f for f in json.loads(row["answer"]) if f.get("reproduces")]
    if historical["name"] != "P" or historical.get("kept_tests"):
        raise ValueError("expected the ordinary PR parent future")
    test_patch = case["test_patch"]
    test_paths = set(rc.patch_paths(test_patch))
    if "\nrename from " in test_patch or "\ncopy from " in test_patch:
        test_paths.update(rc.patch_paths(test_patch, reverse=True))
    if any(not (rs.writable_test(p.as_posix()) or {"tests", "test"} & set(p.parts[:-1])) for p in test_paths):
        raise ValueError("PR test patch has a non-test path")
    source = historical["files"]
    facts = json.loads((ordinary / "task.json").read_bytes())
    for role in ("B", "P"):
        tree = out / role
        shutil.copytree(ordinary_b, tree, symlinks=True)
        if role == "P":
            for name, previous in source.items():
                path = covered_replay.safe_file(tree, name)
                if previous is None:
                    path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(previous, encoding="utf-8")
        cc.apply_patch(tree, test_patch, f"PR tests on {role}", timeout=max(0, deadline - time.monotonic()))
        cc.check_checkout(tree)
    base = out / "B"
    targets = historical.get("benchmark_scope")
    if not targets:
        broken, preserved = (Path(case[name].partition("::")[0]) for name in ("broken", "preserved"))
        top = Path(broken.parts[0]) if len(broken.parts) > 1 else Path(".")
        targets = [top.as_posix()]
        if top != Path(".") and top not in preserved.parents:
            targets.append(preserved.as_posix())
    candidates = covered_faults.bank(base, source)
    diagnostics = set()

    def run(overlay, repeat):
        remaining = min(run_timeout, deadline - time.monotonic())
        if remaining <= 0:
            diagnostics.add("case time limit reached")
            return None
        return covered_replay.run_suite(base, env, facts, overlay, targets, out, remaining, diagnostics, repeat)

    fixed, catches, measurements = measure(run, source, candidates)
    measurements["base_outcomes"] = fixed
    files = (__file__, cc.__file__, rc.__file__)
    measurements["verifier_sha256"] = covered_faults.digest(
        covered_replay.verifier_hash() + "".join(rs.sha(Path(path)) for path in files))
    measurements["replay_commit"] = replay_commit()
    measurements["scope"] = targets
    measurements["diagnostics"] = sorted(diagnostics)
    measurements["pr_test_paths"] = sorted(p.as_posix() for p in test_paths)
    task = dict(facts, breaking=["P"], harmless=[], cut_pr=True, recent_changes=sorted(source), caught_by_suite=["P"],
                suite_catches={"P": catches}, benchmark_scope=targets, kept_test_measurements=measurements)
    for name in ("lock.txt", ".python-version"):
        shutil.copy2(ordinary / name, out / name)
    (out / "base-outcomes.json").write_text(json.dumps(fixed), encoding="utf-8")
    (out / "task.json").write_text(json.dumps(task), encoding="utf-8")
    status = dict(status="task ready", python=(out / ".python-version").read_text().strip(), collected=len(fixed),
                  green=measurements["fixed_green_twice"], suite_seconds=facts["suite_seconds"],
                  visible_not_passed=sum(v in ("failed", "error") for v in fixed.values()),
                  kept_test_measurements=measurements)
    (out / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return status


def replay_commit():
    root = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(root)]
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("cases", "output", "id", "ordinary_store", "rank_pool", "split_index"):
        parser.add_argument(name, type=str if name == "id" else Path)
    parser.add_argument("--case-timeout", type=int, default=2700)
    parser.add_argument("--run-timeout", type=int, default=900)
    args = parser.parse_args(argv)
    allow = by_id(rc.ranked_training_pool(args.rank_pool, args.split_index))
    case = by_id(read_rows(args.cases))[args.id]
    if repository_key(case["repo"]) != repository_key(allow[args.id]["repo"]):
        raise ValueError("kept-tests case differs from the training pool")
    row = by_id(read_rows(args.ordinary_store / "tasks.jsonl"))[args.id]
    ordinary = args.ordinary_store.resolve() / "tasks" / args.id
    target = args.output.resolve() / args.id
    target.mkdir(parents=True)
    print(json.dumps(convert(case, target, ordinary, row, ordinary / "env", time.monotonic() + args.case_timeout,
                             args.run_timeout)))


if __name__ == "__main__":
    main()
