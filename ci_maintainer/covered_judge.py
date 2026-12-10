import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import covered_faults, covered_replay, grade_collection, replay_suite
    from .choice_report import clean_grade
    from .grader import test_targets
    from .trial_speed import archived_scope
else:
    import grade_collection
    import replay_suite


def grade_receipt(grade, receipt):
    result = dict(grade, covered_edit=receipt)
    if receipt["status"] == "incremental catch":
        if (receipt.get("scope") not in ("benchmark", "repository") or not receipt.get("mutation")
                or receipt.get("witness_count", 0) < 1 or receipt.get("controls", 0) < 1):
            raise ValueError("incomplete covered edit receipt")
        if clean_grade(grade) and grade["verdict"] == "no catch" and not grade.get("refused_outside_write"):
            previous = grade.get("objective", 0)
            score = grade.get("score", 0) + 1 - previous
            result.update(verdict="catch", main=1.0, objective=1.0, score=score, reward=1.0,
                          train_reward=max(0, score + grade.get("speed", 0)),
                          clean_caught=dict(grade.get("clean_caught", {}), benchmark=True))
    return result


def check_closed(env, task_id, futures, tests, grade, deadline):
    breaks = [f for f in futures if f["reproduces"]]
    if (not breaks or not all(f.get("caught_by_suite") for f in breaks)
            or grade.get("verdict") != "no catch" or not clean_grade(grade)
            or grade.get("refused_outside_write") or not grade.get("clean_tests")):
        return grade
    task = Path(env._folder(task_id))
    base = task / "B"
    archive = json.loads((task / "base-outcomes.json").read_bytes())
    if not tests or set(tests) != set(grade.get("tests", ())):
        return grade_receipt(grade, {"status": "inconclusive", "reason": "missing final test snapshot"})
    targets = test_targets(tests, set(replay_suite.files(base)))
    if not targets:
        return grade_receipt(grade, {"status": "inconclusive", "reason": "no runnable edited target"})
    worker = Path(__file__).read_text(encoding="utf-8")
    helpers = {name: Path(__file__).with_name(name).read_text(encoding="utf-8")
               for name in ("replay_suite.py", "grade_collection.py")}
    receipts = []
    for future in breaks:
        baseline = future.get("kept_test_measurements", {}).get("base_outcomes", archive)
        reference = grade_collection.replay_outcomes(baseline)
        parent = future["files"]
        packed = future.get("fault_bank")
        candidates = (covered_faults.bank(base, parent) if packed is None
                      else covered_faults.materialize(base, parent, packed))
        if not candidates:
            receipts.append({"status": "no eligible candidates", "tried": 0})
            continue
        try:
            scope = future.get("benchmark_scope")
            if scope is None:
                scope = archived_scope(base, baseline)
        except ValueError as exc:
            receipts.append({"status": "inconclusive", "reason": str(exc)})
            continue
        memo = {}
        def run(overlay, paths, repeat=0):
            only = paths is scope and "benchmark_scope" not in future
            key = (tuple(sorted(overlay.items())), tuple(paths), only, repeat)
            if key in memo:
                return memo[key]
            remaining = deadline - time.monotonic()
            if remaining < 2:
                raise TimeoutError
            timeout = min(120, env.run_timeout, remaining - 1)
            session = env.sandbox.open_session()
            try:
                spec = dict(task=str(task), paths=paths, overlay=overlay, timeout=timeout, only=only, seed=repeat)
                got = session.run(worker, stdin=json.dumps(spec), language="python", files=helpers,
                                  timeout=min(timeout + 30, remaining))
                trace = env._network_grade(session, {})
                if trace.get("network_use") or trace.get("network_trace_missing"):
                    if any(path in tests for path in overlay):
                        raise MonitorFailure(trace)
                    memo[key] = None
                    return None
                raw = session.read_file("result.json") if got.ok else None
                memo[key] = json.loads(raw) if raw else None
            finally:
                session.close()
            return memo[key]

        try:
            if run({}, scope) != reference or run({}, scope, repeat=1) != reference:
                result = {"status": "inconclusive", "reason": "archived baseline differs"}
            elif not set(map(grade_collection.replay_key, future["suite_catches"])).intersection(covered_replay.kills(reference, run(parent, scope)) or ()):
                result = {"status": "inconclusive", "reason": "historical control did not reproduce"}
            else:
                result = covered_replay.benchmark_edit(base, parent, tests, targets, grade["clean_tests"],
                                                       candidates, run, scope, reference,
                                                       grade.get("renumbered_cases", {}) | grade.get("changed_cases", {}),
                                                       future.get("kept_test_measurements"))
        except MonitorFailure as exc:
            return {**grade, **exc.args[0], "covered_edit": {"status": "inconclusive", "reason": "network guard"}}
        except TimeoutError:
            result = {"status": "inconclusive", "reason": "post-session grading deadline"}
        receipts.append(result)
        if result["status"] == "incremental catch":
            break
    priority = ("incremental catch", "inconclusive", "no verified catch", "no eligible candidates")
    return grade_receipt(grade, min(receipts, key=lambda r: priority.index(r["status"])))


class MonitorFailure(Exception):
    pass


def run_checkout(spec):
    task = Path(spec["task"])
    tree = Path.cwd() / "checkout"
    shutil.copytree(task / "B", tree, symlinks=True)
    for rel, value in spec["overlay"].items():
        path = tree / rel
        if path.is_symlink() or not path.resolve().is_relative_to(tree):
            raise ValueError("invalid replay path")
        if value is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value, encoding="utf-8")
    facts = json.loads((task / "task.json").read_bytes())
    env = os.environ.copy()
    env.update(facts.get("env", {}), JAX_PLATFORMS="cpu", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if facts.get("source_dir"):
        env["REPLAY_PRE"] = "{tree}/" + facts["source_dir"]
    pytest, env = replay_suite.pytest_launch(task / "env/bin/python", tree, env)
    cmd = [str(pytest), "--rootdir=.", "-q", "-p", "no:cacheprovider", "--continue-on-collection-errors", "--maxfail=0"]
    env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env["PYTHONPATH"]
    env["CI_COVERED_PAIRED_SEED"] = str(spec["seed"])
    cmd.extend(["-p", "grade_collection"])
    if spec["only"]:
        env["CI_GRADE_ARCHIVED_SCOPE"] = str(task / "base-outcomes.json")
    xml = Path.cwd() / "out.xml"
    try:
        proc = subprocess.run([*cmd, *spec["paths"], f"--junitxml={xml}"], env=env, cwd=tree,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=spec["timeout"])
    except subprocess.TimeoutExpired:
        return
    if proc.returncode in (0, 1) and xml.is_file():
        Path("result.json").write_text(json.dumps(grade_collection.replay_outcomes(replay_suite.outcomes(xml), tree)), encoding="utf-8")


if __name__ == "__main__":
    run_checkout(json.load(sys.stdin))
