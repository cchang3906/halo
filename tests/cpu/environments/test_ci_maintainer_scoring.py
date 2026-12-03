import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ci_maintainer.environment import MaintainerEnvironment

HERE = Path(__file__).resolve().parents[3] / "ci_maintainer"
GOOD = "def value():\n    return 2\n"
BAD = "def value():\n    return 3\n"
CATCH = "def test_value():\n    from lib import value\n    assert value() == 2\n"
RED = "def test_red():\n    assert False\n"
IDLE = "def test_idle():\n    assert True\n"
INHERITED = "def test_existing():\n    assert True\n"


@pytest.fixture
def scripted(tmp_path):
    task = tmp_path / "tasks" / "demo"
    base = task / "B"
    base.mkdir(parents=True)
    (base / "lib.py").write_text(GOOD)
    (base / "test_inherited.py").write_text(INHERITED)
    (task / "env").symlink_to(sys.prefix, target_is_directory=True)
    (task / "task.json").write_text("{}")
    (task / "activate").touch()
    (task / "base-outcomes.json").write_text(json.dumps({"test_inherited::test_existing": "passed"}))
    count = 0

    def play(code=None, *, futures=None, name="test_added.py", timeout=10):
        nonlocal count
        count += 1
        session = tmp_path / f"session{count}"
        shutil.copytree(base, session)
        if code is not None:
            (session / name).write_text(code)
        hidden = futures if futures is not None else [future("P", BAD)]
        spec = {"task_dir": str(task), "futures": hidden, "run_timeout": timeout}
        proc = subprocess.run([sys.executable, "-B", str(HERE / "grader.py")], input=json.dumps(spec), cwd=session,
                              env=os.environ | {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout)

    return play, task


def future(name, content, group="break"):
    return {"name": name, "files": {"lib.py": content}, "reproduces": group}


def test_scripted_score_order_and_legacy_verdicts(scripted):
    play, _ = scripted
    observed = [play(code) for code in (CATCH, None, IDLE, CATCH + RED, RED)]
    assert [r["verdict"] for r in observed] == ["catch", "no change", "no catch", "zero", "zero"]
    assert [r["score"] for r in observed] == pytest.approx([0.99, 0, -0.01, -0.27, -0.51])
    assert observed[3]["clean_caught"] == {"break": True}


def test_hash_control_keeps_historical_verdict_but_withholds_credit(scripted):
    play, _ = scripted
    expected = hashlib.sha256(GOOD.encode()).hexdigest()
    test = f"def test_bytes():\n    import hashlib, pathlib\n    assert hashlib.sha256(pathlib.Path('lib.py').read_bytes()).hexdigest() == '{expected}'\n"
    report = play(test)
    assert report["verdict"] == "catch" and report["reward"] == 1
    assert report["clean_caught"] == {"break": False}
    assert report["score"] == pytest.approx(-0.51)


def test_single_failure_is_not_a_training_catch(scripted, tmp_path):
    play, _ = scripted
    marker = str(tmp_path / "first_failure")
    test = ("def test_flaky():\n    from pathlib import Path\n    from lib import value\n"
            f"    flag = Path({marker!r})\n    if value() == 3 and not flag.exists():\n"
            "        flag.touch()\n        assert False\n")
    report = play(test)
    assert report["verdict"] == "catch" and report["reward"] == 1
    assert report["clean_caught"] == {"break": False} and report["score"] == pytest.approx(-0.01)


def test_groups_credit_distinct_breaks_and_only_clean_witnesses(scripted):
    play, _ = scripted
    test = CATCH + "\ndef test_format():\n    from pathlib import Path\n    assert 'return 2' in Path('lib.py').read_text()\n"
    controls = [future("H", "def value():\n    return int(2)\n", None)]
    report = play(test, futures=[future("P1", BAD, "x"), future("P2", GOOD, "x"), future("Q", BAD, "y"), *controls])
    assert report["verdict"] == "false alarm"
    assert report["clean_caught"] == {"x": False, "y": True}
    assert report["score"] == pytest.approx(0.5 - 0.1 - 0.02)
    assert report["control_failures"]["H"] == ["test_added::test_format"]


def test_hard_outcomes_and_addition_cap(scripted):
    play, _ = scripted
    for code in ("def test_replaced():\n    pass\n", "import pytest\n@pytest.mark.skip()\n" + INHERITED):
        report = play(code, name="test_inherited.py")
        assert report["verdict"] == "zero" and report["score"] == -1
    violation = play(BAD, name="lib.py")
    assert violation["verdict"] == "violation" and violation["score"] == -1
    capped = play("".join(f"def test_n{i}():\n    assert True\n" for i in range(16)))
    assert capped["score"] == pytest.approx(-0.1)
    unfinished = play("import time\ndef test_slow():\n    time.sleep(3)\n", timeout=0.15)
    assert unfinished["verdict"] == "zero" and unfinished["score"] == -0.5


def test_preexisting_red_has_no_penalty_and_changed_test_has_no_addition_cost(scripted):
    play, task = scripted
    (task / "B/test_inherited.py").write_text(INHERITED + RED)
    (task / "base-outcomes.json").write_text(json.dumps({"test_inherited::test_existing": "passed", "test_inherited::test_red": "failed"}))
    report = play(CATCH.replace("test_value", "test_existing") + RED, name="test_inherited.py")
    assert report["verdict"] == "catch" and report["score"] == 1


def test_existing_catches_and_false_alarms_do_not_belong_to_an_added_test(scripted):
    play, task = scripted
    inherited = ("def test_existing():\n    from pathlib import Path\n"
                 f"    assert Path('lib.py').read_text() == {GOOD!r}\n")
    (task / "B/test_inherited.py").write_text(inherited)
    report = play(inherited + IDLE, name="test_inherited.py", futures=[future("P", BAD), future("H", GOOD + "\n", None)])
    assert report["verdict"] == "false alarm"
    assert report["control_failures"]["H"] == [] and report["comment_failures"] == []
    assert report["score"] == pytest.approx(-0.01)
    (task / "B/test_inherited.py").write_text(CATCH.replace("test_value", "test_existing"))
    report = play((task / "B/test_inherited.py").read_text() + IDLE, name="test_inherited.py")
    assert report["verdict"] == "catch" and report["clean_caught"] == {"break": False}
    assert report["score"] == pytest.approx(-0.01)


def test_missing_inherited_node_in_a_partially_recorded_suite(scripted):
    play, task = scripted
    (task / "B/test_inherited.py").write_text(INHERITED + IDLE)
    report = play(INHERITED + CATCH, name="test_inherited.py")
    assert report["verdict"] == "catch" and report["score"] == -1


def test_regrade_and_native_reward_keep_negative_scores(scripted, tmp_path):
    _, task = scripted
    outcomes = task / "base-outcomes.json"
    assert outcomes.is_file()
    for p in (tmp_path, *tmp_path.parents[:2]):
        p.chmod(0o755)
    rows = tmp_path / "tasks.jsonl"
    rows.write_text(json.dumps({"id": "demo", "answer": json.dumps([future("P", BAD)])}) + "\n")
    saved = tmp_path / "saved.jsonl"
    header = {"type": "meta", "model": "fixture"}
    old = {"type": "episode", "id": "demo", "sample_index": 0, "info": {"tests": {"test_agent.py": IDLE}}}
    saved.write_text("\n".join(json.dumps(row) for row in (header, old)) + "\n")
    options = {"tasks_root": str(task.parent), "sandbox_backend": "local", "code_timeout": 10, "run_timeout": 10}
    p = subprocess.run([sys.executable, "-B", "-m", "ci_maintainer.regrade", str(saved), str(rows), json.dumps(options)],
                       cwd=HERE.parent, capture_output=True, text=True, check=True)
    assert json.loads(p.stdout.strip().splitlines()[-1])["grade"]["score"] == pytest.approx(-0.01)
    old["info"]["verdict"] = "no catch"
    lost = {"id": "demo", "sample_index": 1, "info": {"sandbox_fault": "infra", "tests": {"test_agent.py": IDLE}}}
    violation = {"id": "demo", "sample_index": 2, "info": {"verdict": "violation"}}
    saved.write_text("\n".join(json.dumps(row) for row in (header, old, lost, violation)) + "\n")
    p = subprocess.run([sys.executable, "-B", "-m", "ci_maintainer.regrade", str(saved), str(rows), json.dumps(options), "--rescore"],
                       cwd=HERE.parent, capture_output=True, text=True, check=True)
    grades = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert grades[0]["grade"]["score"] == pytest.approx(-0.01) and grades[1]["grade"] is None
    assert grades[2]["grade"] == {"verdict": "violation", "score": -1.0}
    env = MaintainerEnvironment(**options)
    try:
        ids, _ = env.reset(["Maintain the tests."], [{"id": "demo", "answer": json.dumps([future("P", BAD)])}])
        action = {"tool_calls": [{"id": "1", "function": {"name": "write_file", "arguments": json.dumps({"path": "test_agent.py", "content": IDLE})}}]}
        env.step(ids, [""], [action])
        env.step(ids, ["Finished."], [{}])
        trajectory = env.get_trajectories(ids)[0]
        assert trajectory.info["verdict"] == "no catch"
        assert trajectory.total_reward == pytest.approx(-0.01)
    finally:
        env.close()
