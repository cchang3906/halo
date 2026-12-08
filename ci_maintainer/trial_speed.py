import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from xml.etree.ElementTree import ParseError

from . import replay_suite as replay
from .environment import UnprivilegedSandbox
from .network import ISOLATED_ENV

GRADER_FILES = ("grader.py", "guards.py", "replay_suite.py")
PAIRED_ORDER = ("original", "edited", "edited", "original", "original", "edited")
MIN_SECONDS = 2
MIN_SHARE = 0.20
MIN_WITNESSES = 5
SECONDARY_SEED = "-replication-1"
ARCHIVED_DOCUMENTS = {".md", ".rst", ".txt", ".yaml", ".yml"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_futures(source, case_id):
    text = source.decode("utf-8")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("hidden data must contain PR rows or a list of futures")
    if any("answer" in row for row in rows):
        matches = [row["answer"] for row in rows if row.get("id") == case_id and "answer" in row]
        if len(matches) != 1:
            raise ValueError(f"expected one hidden PR row for {case_id}")
        rows = json.loads(matches[0]) if isinstance(matches[0], str) else matches[0]
    if (
        not isinstance(rows, list)
        or not rows
        or not all(
            isinstance(row, dict) and row.keys() >= {"name", "files", "reproduces"} and isinstance(row["files"], dict)
            for row in rows
        )
        or not any(row["reproduces"] for row in rows)
    ):
        raise ValueError("hidden data must contain at least one real regression overlay")
    for row in rows:
        for name in row["files"]:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError(f"hidden overlay path leaves the checkout: {name}")
    return rows


def archived_scope(base, outcomes):
    exact, suffixes = defaultdict(set), defaultdict(set)
    for rel in replay.files(base):
        if rel.suffix not in ARCHIVED_DOCUMENTS | {".py"}:
            continue
        module = rel.with_suffix("") if rel.suffix == ".py" else rel
        parts = module.parts
        exact[".".join(parts)].add(rel.as_posix())
        for offset in range(1, len(parts)):
            suffixes[".".join(parts[offset:])].add(rel.as_posix())

    paths = set()
    for node in outcomes:
        owner = node.removeprefix("::").partition("::")[0].replace("/", ".").split(".")
        for depth in range(len(owner), 0, -1):
            key = ".".join(owner[:depth])
            matches = exact.get(key) or suffixes.get(key)
            if matches:
                if len(matches) != 1:
                    raise ValueError(f"ambiguous archived test owner for {node}; supply --suite-scope")
                paths.update(matches)
                break
        else:
            raise ValueError(f"cannot find the archived test owner for {node}; supply --suite-scope")
    return sorted(paths)


def same_test_witnesses(trials, guards):
    by_side = {"original": defaultdict(set), "edited": defaultdict(set)}
    for row in trials:
        by_side[row["side"]][row["target"], row["fault"]].update(row["failed"])
    matches = defaultdict(set)
    for item in guards:
        for fault in item["caught_before"]:
            key = item["target"], fault
            matches[fault].update(by_side["original"][key] & by_side["edited"][key])
    return {fault: sorted(tests) for fault, tests in sorted(matches.items()) if tests}


def grade_rejection(grade):
    if grade.get("speed", 0) <= 0 or grade.get("verdict") not in ("catch", "no catch"):
        return "a clean production grade with positive speed is required"
    for name in (
        "lost_catches",
        "lost_targets",
        "base_tests_missing",
        "red_at_base",
        "new_skips",
        "source_changed",
        "tests_deleted",
        "added",
        "unfinished",
        "inherited_lost",
        "comment_unfinished",
        "comment_failures",
        "refused_outside_write",
    ):
        if grade.get(name):
            return f"production grader reported {name}"
    if any(any(grade.get(name, {}).values()) for name in ("control_failures", "false_alarms")):
        return "a real negative control failed"
    if not grade.get("guards") or any(item["reason"] is not None or item["lost"] for item in grade["guards"]):
        return "production mutation guards were inconclusive or lost catches"
    return None


@contextmanager
def pinned_grader(repo, commit, work):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("the grader commit must be a full lowercase Git SHA")
    verified = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--verify", f"{commit}^{{commit}}"], text=True
    ).strip()
    if verified != commit:
        raise ValueError("the grader SHA does not identify a commit directly")
    folder = work / "pinned"
    folder.mkdir()
    digests = {}
    collector = subprocess.check_output(["git", "-C", repo, "ls-tree", "--name-only", commit, "ci_maintainer/grade_collection.py"])
    files = (*GRADER_FILES, "grade_collection.py") if collector else GRADER_FILES
    for name in files:
        source = subprocess.check_output(["git", "-C", repo, "cat-file", "blob", f"{commit}:ci_maintainer/{name}"])
        (folder / name).write_bytes(source)
        digests[name] = hashlib.sha256(source).hexdigest()

    name = "_ci_speed_" + work.name.replace("-", "_")
    package = ModuleType(name)
    package.__path__ = [str(folder)]
    sys.modules[name] = package
    try:
        yield importlib.import_module(f"{name}.grader"), digests
    finally:
        for module in (*[f"{name}.{Path(file).stem}" for file in files], name):
            sys.modules.pop(module, None)


@contextmanager
def observe_faults(guards):
    trials = []

    def observe(frame, event, measurement):
        if event != "return" or frame.f_code is not guards.measure.__code__:
            return
        measure = frame.f_locals
        if Path(measure["xml"]).name != "fault.xml":
            return
        trial = frame.f_back.f_locals
        outcomes = measurement[0] if measurement is not None else {}
        trials.append(
            {
                "side": Path(measure["tree"]).name.removeprefix("guard-"),
                "target": next(iter(measure["paths"]), "."),
                "fault": trial["fault"]["name"],
                "finished": measurement is not None,
                "failed": sorted(node for node in trial["passed"] if outcomes.get(node) in guards.BAD),
            }
        )

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        yield trials
    finally:
        sys.setprofile(previous)


@contextmanager
def process_environment(env, tree):
    previous_env, previous_cwd = dict(os.environ), Path.cwd()
    os.environ.clear()
    os.environ.update(env)
    try:
        os.chdir(tree)
        yield
    finally:
        os.chdir(previous_cwd)
        os.environ.clear()
        os.environ.update(previous_env)


def verify_test_patch(base, edited, source):
    subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"], cwd=edited, input=source, capture_output=True, check=True
    )
    before, after = set(replay.files(base)), set(replay.files(edited))
    changed = sorted(rel.as_posix() for rel in before & after if replay.sha(base / rel) != replay.sha(edited / rel))
    if before != after or not changed or not all(replay.writable_test(name) for name in changed):
        raise ValueError("the reference patch must only modify existing test files")
    return changed, before


def run_pytest(plan, tree, paths, label, timeout):
    xml = plan["out"] / f"{label}.xml"
    pytest, env = replay.pytest_launch(plan["python"], tree, plan["env"])
    command = [
        pytest,
        "--rootdir=.",
        "-q",
        "-p",
        "no:cacheprovider",
        "--continue-on-collection-errors",
        *(path for path in paths if path != "."),
        f"--junitxml={xml}",
    ]
    tick = time.monotonic()
    with (plan["out"] / f"{label}.log").open("w", encoding="utf-8") as log:
        run = subprocess.run(command, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    elapsed = time.monotonic() - tick
    if run.returncode not in (0, 1) or not xml.is_file():
        raise ValueError(f"{label} exited {run.returncode} without a complete test report")
    outcomes = replay.outcomes(xml)
    if not outcomes:
        raise ValueError(f"{label} reported no test outcomes")
    return {
        "label": label,
        "seconds": elapsed,
        "exit": run.returncode,
        "xml": xml.name,
        "xml_sha256": replay.sha(xml),
        "counts": dict(Counter(outcomes.values())),
    }, outcomes


def package_origin(python, tree, env, package):
    _, env = replay.pytest_launch(python, tree, env)
    script = (
        "import importlib.util, json, sys\n"
        "spec = importlib.util.find_spec(sys.argv[1])\n"
        "print(json.dumps(([spec.origin] if spec.origin else list(spec.submodule_search_locations)) if spec else []))"
    )
    raw = subprocess.check_output([python, "-B", "-c", script, package], cwd=tree, env=env, text=True, timeout=30)
    origins = [Path(value).resolve() for value in json.loads(raw)]
    if not origins or not all(path.is_relative_to(tree.resolve()) for path in origins):
        raise ValueError(f"{package} did not import from the {tree.name} replay checkout")
    return sorted(path.relative_to(tree.resolve()).as_posix() for path in origins)


def independent_witnesses(grader, plan, trees, grade, work):
    if not plan["package"]:
        raise ValueError("an archived package name is required for independent-seed import verification")
    imports = {
        side: package_origin(plan["python"], tree, plan["env"], plan["package"]) for side, tree in trees.items()
    }
    if imports["original"] != imports["edited"]:
        raise ValueError("original and edited checkout package origins differ")
    guards = grader.guards
    replay_reports = []
    pytest, env = replay.pytest_launch(plan["python"], None, plan["env"])
    fingerprint = guards.fingerprint
    with (
        patch.object(guards, "fingerprint", lambda tree, files: fingerprint(tree, files) + SECONDARY_SEED),
        observe_faults(guards) as trials,
    ):
        for index, item in enumerate(grade["guards"]):
            target_work = work / f"secondary-{index}"
            target_work.mkdir()
            replay_reports.append(
                guards.check(
                    [pytest, "--rootdir=.", "-q", "-p", "no:cacheprovider"],
                    env,
                    target_work,
                    trees["original"],
                    trees["edited"],
                    item["target"],
                    limit=24,
                    enough=MIN_WITNESSES,
                    budget=grader.GUARD_BUDGET,
                )
            )
    names = same_test_witnesses(trials, replay_reports)
    if any(item["reason"] is not None or item["lost"] for item in replay_reports) or set(names) != {
        fault for item in replay_reports for fault in item["caught_before"]
    }:
        raise ValueError("the independent mutation guard lost a named witness or was inconclusive")
    return {
        "seed_suffix": SECONDARY_SEED,
        "imported_from": imports,
        "guards": replay_reports,
        "same_test_faults": names,
    }, trials


def resolve_suite_scope(base, expected, scope):
    if scope is None:
        return archived_scope(base, expected)
    paths = read_json(scope)
    if not isinstance(paths, list) or not paths:
        raise ValueError("suite scope must be a nonempty JSON list of paths")
    for item in paths:
        if not isinstance(item, str) or not item or item.startswith("-"):
            raise ValueError("suite scope must contain paths, not pytest options")
        rel = Path(item.partition("::")[0])
        if rel.is_absolute() or not (base / rel).exists() or not (base / rel).resolve().is_relative_to(base):
            raise ValueError(f"suite scope path leaves or is missing from the checkout: {item}")
    return paths


def qualify(args, work, grader, result):
    task = work / "task"
    base = task / "B"
    edited = work / "edited"
    shutil.copytree(args.task / "B", base, symlinks=True, ignore=grader.SKIP)
    environment = args.env or args.task / "env"
    (task / "env").symlink_to(environment.resolve(), target_is_directory=True)
    for name in ("base-outcomes.json", "task.json"):
        shutil.copy2(args.task / name, task / name)
    expected = read_json(task / "base-outcomes.json")
    if not expected:
        raise ValueError("the archived outcome map is empty")
    facts = read_json(task / "task.json")
    replay.check_runtime(environment, facts)
    hidden = args.hidden.read_bytes()
    futures = read_futures(hidden, args.task.name)
    source = args.patch.read_bytes()
    (args.out / "reference.patch").write_bytes(source)
    result.update(
        task_sha256=replay.sha(task / "task.json"),
        archive_outcomes_sha256=replay.sha(task / "base-outcomes.json"),
        hidden_sha256=hashlib.sha256(hidden).hexdigest(),
        reference_patch_sha256=hashlib.sha256(source).hexdigest(),
    )
    for name in ("lock.txt", ".python-version"):
        if (args.task / name).is_file():
            result[name + "_sha256"] = replay.sha(args.task / name)
    shutil.copytree(base, edited, symlinks=True, ignore=grader.SKIP)
    changed, base_files = verify_test_patch(base, edited, source)
    targets = grader.test_targets(changed, base_files)
    if not targets:
        raise ValueError("the production grader found no test targets")
    scope = resolve_suite_scope(base, expected, args.suite_scope)
    result.update(edited_files=changed, target_scope=targets, suite_scope=scope, target_replays=[], full_replays=[])
    housing = work / "home"
    housing.mkdir()
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(housing),
        "LANG": "C.UTF-8",
        **facts.get("env", {}),
        **ISOLATED_ENV,
        "JAX_PLATFORMS": "cpu",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NUMBA_CACHE_DIR": str(work / "numba"),
    }
    if facts.get("source_dir"):
        env["REPLAY_PRE"] = "{tree}/" + facts["source_dir"]
    plan = {"out": args.out, "python": task / "env" / "bin" / "python", "env": env, "package": facts.get("package")}
    trees = {"original": base, "edited": edited}
    if plan["package"]:
        origins = {side: package_origin(plan["python"], tree, env, plan["package"]) for side, tree in trees.items()}
        if origins["original"] != origins["edited"]:
            raise ValueError("original and edited checkout package origins differ")
        result["imported_from"] = origins

    def replay_copy(side, paths, label, timeout):
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            tree = Path(scratch) / "checkout"
            shutil.copytree(trees[side], tree, symlinks=True, ignore=grader.SKIP)
            row, values = run_pytest(plan, tree, paths, label, timeout)
        return dict(row, side=side), values

    prior = None
    for index, side in enumerate(PAIRED_ORDER, 1):
        row, values = replay_copy(side, targets, f"target-{index}-{side}", args.target_timeout)
        match = prior is None or values == prior
        result["target_replays"].append(dict(row, matches_original=match))
        if not match:
            raise ValueError("target test outcomes changed between paired timing runs")
        prior = values

    medians = {
        side: statistics.median(row["seconds"] for row in result["target_replays"] if row["side"] == side)
        for side in trees
    }
    result["medians"] = medians
    saving = medians["original"] - medians["edited"]
    if saving < max(MIN_SECONDS, MIN_SHARE * medians["original"]):
        raise ValueError("paired target saving is below 2 seconds or 20 percent")

    repeats = 2 if args.fixture_scope else 1
    for index in range(1, repeats + 1):
        for side in trees:
            row, values = replay_copy(side, scope, f"suite-{index}-{side}", args.suite_timeout)
            diff = {
                key: [expected.get(key), values.get(key)]
                for key in sorted(expected.keys() | values.keys())
                if expected.get(key) != values.get(key)
            }
            result["full_replays"].append(dict(row, matches_archive=not diff, differences=diff))
    if any(not row["matches_archive"] for row in result["full_replays"]):
        raise ValueError("a full-suite outcome map differs from the archive")
    if args.fixture_scope and any(row["exit"] != 0 for row in result["full_replays"]):
        raise ValueError("fixture scoping requires two green full-suite runs per side")

    with process_environment(env, edited), observe_faults(grader.guards) as trials:
        grade = grader.grade({"task_dir": str(task), "futures": futures, "run_timeout": args.grade_timeout})
    write_json(args.out / "grade.json", grade)
    write_json(args.out / "production-faults.json", trials)
    result["production"] = grade
    if reason := grade_rejection(grade):
        raise ValueError(reason)
    primary = same_test_witnesses(trials, grade["guards"])
    result["same_test_faults"] = primary
    if args.fixture_scope and any(
        set(item["caught_before"]) != same_test_witnesses(trials, [item]).keys() for item in grade["guards"]
    ):
        raise ValueError("fixture scoping requires same-test retention of every primary seeded fault")
    union = set(primary)
    if len(union) < MIN_WITNESSES and args.independent_seed:
        secondary_base, secondary_edit = work / "original", work / "secondary" / "edited"
        shutil.copytree(base, secondary_base, symlinks=True, ignore=grader.SKIP)
        shutil.copytree(base, secondary_edit, symlinks=True, ignore=grader.SKIP)
        verify_test_patch(secondary_base, secondary_edit, source)
        secondary, trials = independent_witnesses(
            grader, plan, {"original": secondary_base, "edited": secondary_edit}, grade, work
        )
        write_json(args.out / "secondary-faults.json", trials)
        write_json(args.out / "secondary-guard.json", secondary)
        result["secondary"] = secondary
        union.update(secondary["same_test_faults"])
    result["witness_union"] = sorted(union)
    if len(union) < MIN_WITNESSES:
        raise ValueError("fewer than five distinct same-test mutation witnesses")
    result["accepted"] = True


def arguments(argv):
    parser = argparse.ArgumentParser(description="Verify a test-only speed patch against a packed CI-maintainer task.")
    for name in ("task", "hidden", "patch", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--grader-commit", required=True, help="Full SHA of the production grader checkout.")
    parser.add_argument("--grader-repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--env", type=Path, help="Built task environment. Defaults to TASK/env.")
    parser.add_argument("--suite-scope", type=Path, help="Explicit archived pytest paths as a JSON list.")
    parser.add_argument(
        "--independent-seed", action="store_true", help="Allow a fixed independent witness replication."
    )
    parser.add_argument(
        "--fixture-scope", action="store_true", help="Require two green suites per side and every primary witness."
    )
    parser.add_argument("--target-timeout", type=int, default=360)
    parser.add_argument("--suite-timeout", type=int, default=480)
    parser.add_argument("--grade-timeout", type=int, default=400)
    args = parser.parse_args(argv)
    for name in ("task", "hidden", "patch", "out", "grader_repo", "env", "suite_scope"):
        if (path := getattr(args, name)) is not None:
            setattr(args, name, path.resolve())
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = arguments(argv)
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        command = [sys.executable, "-B", "-m", "ci_maintainer.trial_speed", *argv]
        return subprocess.run(UnprivilegedSandbox()._wrap_command(command, str(Path.cwd()))).returncode

    args.out.mkdir(parents=True)
    result = {
        "id": args.task.name,
        "accepted": False,
        "grader_commit": args.grader_commit,
        "verifier_sha256": replay.sha(Path(__file__)),
        "loopback_only": True,
        "fixture_scope": args.fixture_scope,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="ci-speed-") as scratch:
            work = Path(scratch)
            with pinned_grader(args.grader_repo, args.grader_commit, work) as (grader, digests):
                result["grader_files"] = digests
                qualify(args, work, grader, result)
    except (OSError, ParseError, ValueError, subprocess.SubprocessError) as error:
        result["reason"] = str(error)
    write_json(args.out / "receipt.json", result)
    sys.stdout.write(json.dumps({key: result.get(key) for key in ("id", "accepted", "reason")}) + "\n")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
