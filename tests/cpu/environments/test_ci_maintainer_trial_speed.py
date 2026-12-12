import difflib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ci_maintainer import trial_speed
from ci_maintainer.environment import UnprivilegedSandbox
from tests.common.sample_tree import spelled


@pytest.mark.cpu
def test_archived_scope_resolves_class_suffix_and_doctest(tmp_path):
    paths = ["src/sample/tests/test_units.py", "docs/introduction.rst"]
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    outcomes = {
        "sample.tests.test_units.TestCurrency::test_change": "passed",
        "docs.introduction.rst::introduction.rst": "skipped",
    }
    assert trial_speed.archived_scope(tmp_path, outcomes) == sorted(paths)
    with pytest.raises(ValueError, match="test_missing"):
        trial_speed.archived_scope(tmp_path, {spelled("$tests.test_missing::test_x"): "passed"})


@pytest.mark.cpu
def test_same_test_witnesses_require_matching_target_and_mutation():
    def row(side, target, fault, *failed):
        return {"side": side, "target": target, "fault": fault, "failed": list(failed)}

    trials = [
        row("original", spelled("$tests/a.py"), "M1", "shared", "original-only"),
        row("edited", spelled("$tests/a.py"), "M1", "shared", "edited-only"),
        row("original", spelled("$tests/a.py"), "M2", "mispaired"),
        row("edited", spelled("$tests/b.py"), "M2", "mispaired"),
        row("original", spelled("$tests/a.py"), "M3", "old-case"),
        row("edited", spelled("$tests/a.py"), "M3", "new-case"),
    ]
    guard_rows = [{"target": spelled("$tests/a.py"), "caught_before": ["M1", "M2", "M3"]}]
    assert trial_speed.same_test_witnesses(trials, guard_rows) == {"M1": ["shared"]}


@pytest.mark.cpu
def test_same_test_witnesses_cannot_override_guard_losses():
    grade = {"speed": 1, "verdict": "no catch", "guards": [{"reason": None, "lost": []}]}
    assert trial_speed.grade_rejection(grade) is None
    assert trial_speed.grade_rejection(grade | {"lost_catches": {"P": ["regression"]}})
    assert trial_speed.grade_rejection(grade | {"guards": [{"reason": None, "lost": ["changed"]}]})
    assert trial_speed.grade_rejection(grade | {"unfinished": ["P"]})
    assert trial_speed.grade_rejection(grade | {"control_failures": {"C": ["regression"]}})
    assert trial_speed.grade_rejection(grade | {"speed": 0})


@pytest.mark.cpu
def test_cli_replays_a_real_pinned_grader_and_packed_fixture(tmp_path):
    repo = Path(trial_speed.__file__).resolve().parents[1]
    namespace = UnprivilegedSandbox()._wrap_command(["true"], str(repo))
    if subprocess.run(namespace, capture_output=True).returncode:
        pytest.skip("loopback-only user namespaces are unavailable")

    task = tmp_path / "fixture"
    base = task / "B"
    (base / "pkg").mkdir(parents=True)
    (base / "tests").mkdir()
    (base / "pkg" / "__init__.py").touch()
    production = (
        "def price(count, unit):\n    if count > 10:\n        return count * unit - 5\n    return count * unit\n"
    )
    (base / "pkg" / "core.py").write_text(production, encoding="utf-8")
    target = base / "tests" / "test_orders.py"
    original = (
        "import time\n\nfrom pkg.core import price\n\n\n"
        "def test_orders():\n    assert price(10, 2) == 20\n"
        "    assert price(11, 2) == 17\n    time.sleep(2.3)\n"
    )
    target.write_text(original, encoding="utf-8")
    expected = {spelled("$tests.test_orders::test_orders"): "passed"}
    (task / "base-outcomes.json").write_text(json.dumps(expected), encoding="utf-8")
    (task / "task.json").write_text(json.dumps({"package": "pkg", "suite_seconds": 3}), encoding="utf-8")
    hidden = tmp_path / "tasks.jsonl"
    future = {
        "name": "P",
        "files": {"pkg/core.py": production.replace("- 5", "- 6")},
        "reproduces": "defect",
        "caught_by_suite": True,
        "suite_catches": list(expected),
    }
    hidden.write_text(json.dumps({"id": task.name, "answer": json.dumps([future])}) + "\n", encoding="utf-8")
    patch = tmp_path / "reference.patch"
    patch.write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                original.replace("    time.sleep(2.3)\n", "").splitlines(True),
                "a/tests/test_orders.py",
                "b/tests/test_orders.py",
            )
        ),
        encoding="utf-8",
    )
    pin = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    out = tmp_path / "receipts"
    command = [
        sys.executable,
        "-B",
        "-m",
        "ci_maintainer.trial_speed",
        "--task",
        str(task),
        "--env",
        sys.prefix,
        "--hidden",
        str(hidden),
        "--patch",
        str(patch),
        "--grader-commit",
        pin,
        "--out",
        str(out),
        "--fixture-scope",
    ]
    run = subprocess.run(command, cwd=repo, capture_output=True, text=True, timeout=160)
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads((out / "receipt.json").read_text())
    assert result["accepted"] and result["grader_commit"] == pin
    assert result["medians"]["original"] - result["medians"]["edited"] >= 2.0
    assert result["target_scope"] == [spelled("$tests/test_orders.py")]
    assert result["production"]["speed"] > 0 and len(result["same_test_faults"]) == 5
    assert len(result["target_replays"]) == 6 and len(result["full_replays"]) == 4
    assert all(row["exit"] == 0 for row in result["full_replays"])
    assert all(row["matches_archive"] for row in result["full_replays"])
    for name in ("grader.py", "guards.py", "replay_suite.py"):
        committed = subprocess.check_output(["git", "-C", repo, "show", f"{pin}:ci_maintainer/{name}"])
        assert result["grader_files"][name] == hashlib.sha256(committed).hexdigest()
    assert target.read_text() == original
    assert json.loads((task / "base-outcomes.json").read_text()) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
