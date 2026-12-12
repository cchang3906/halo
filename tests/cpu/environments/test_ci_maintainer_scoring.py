import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ci_maintainer import grader
from ci_maintainer.environment import MaintainerEnvironment
from tests.common.sample_tree import spelled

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
    assert [r["verdict"] for r in observed] == ["catch", "no change", "no catch", "catch", "zero"]
    assert [r["score"] for r in observed] == pytest.approx([0.99, 0, -0.01, 0.89, -0.10])
    assert [r["train_reward"] for r in observed] == pytest.approx([0.99, 0, 0, 0.89, 0])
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
        assert report["verdict"] == "zero" and report["score"] == report["train_reward"] == -0.5
        assert report["restored_files"] == ["test_inherited.py"] and not report["base_tests_missing"]
    violation = play(BAD, name="lib.py")
    assert violation["verdict"] == "violation" and violation["score"] == violation["train_reward"] == -1
    capped = play("".join(f"def test_n{i}():\n    assert True\n" for i in range(16)))
    assert capped["score"] == pytest.approx(-0.1)
    unfinished = play("import time\ndef test_slow():\n    time.sleep(3)\n", timeout=0.15)
    assert unfinished["verdict"] == "zero" and unfinished["score"] == -0.5
    assert unfinished["train_reward"] == 0


def test_preexisting_red_has_no_penalty_and_changed_test_has_no_addition_cost(scripted):
    play, task = scripted
    (task / "B/test_inherited.py").write_text(INHERITED + RED)
    (task / "base-outcomes.json").write_text(json.dumps({"test_inherited::test_existing": "passed", "test_inherited::test_red": "failed"}))
    report = play(CATCH.replace("test_value", "test_existing") + RED, name="test_inherited.py")
    assert report["verdict"] == "catch" and report["score"] == 1


def test_recorded_test_the_file_alone_does_not_run_is_not_charged_to_a_comment(scripted):
    play, task = scripted
    (task / "base-outcomes.json").write_text(json.dumps({"test_inherited::test_existing": "passed", "test_inherited::test_suite_only": "passed"}))
    report = play(INHERITED + "\n# CI sweep control\n", name="test_inherited.py")
    assert report["restored_files"] == [] and report["train_reward"] == 0 and not report["base_tests_missing"]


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
    assert report["verdict"] == "zero" and report["train_reward"] == pytest.approx(0.49)
    assert report["clean_tests"] == ["test_inherited::test_existing", "test_inherited::test_idle", "test_inherited::test_value"]


def test_covered_futures_leave_both_numerator_and_denominator(scripted):
    play, _ = scripted
    covered = dict(future("old", GOOD, "shared"), caught_by_suite=True)
    redundant = dict(future("redundant", BAD, "covered only"), caught_by_suite=True)
    report = play(CATCH, futures=[covered, future("new", BAD, "shared"), redundant])
    assert report["clean_caught"] == {"shared": True}
    assert report["confirmed_catches"]["redundant"] == [] and report["main"] == 1
    report = play(CATCH, futures=[redundant])
    assert report["verdict"] == "no catch" and report["caught"] == {} and report["main"] == 0
    assert report["score"] < play(None, futures=[redundant])["score"]
    assert report["train_reward"] == 0
    covered_no_edit = play(None, futures=[redundant])
    assert (covered_no_edit["verdict"], covered_no_edit["score"], covered_no_edit["train_reward"]) == ("covered", 0, 0)
    assert play(None, futures=[])["train_reward"] == play(None, futures=[covered, future("new", BAD)])["train_reward"] == 0


def test_dropped_hidden_catch_is_charged_even_on_an_append(scripted):
    play, task = scripted
    original = CATCH.replace("test_value", "test_existing")
    (task / "B/test_inherited.py").write_text(original)
    report = play(original + "\ndef test_existing():\n    assert True\n", name="test_inherited.py")
    assert report["lost_catches"] == {"P": ["test_inherited::test_existing"]}
    assert report["guards"] == [] and report["speed"] == 0 and report["score"] == -0.5


def test_known_catch_is_replayed_even_when_only_a_new_file_was_written(scripted):
    play, task = scripted
    (task / "B/test_inherited.py").write_text(CATCH.replace("test_value", "test_existing"))
    covered = dict(future("P", BAD), caught_by_suite=True, suite_catches=["test_inherited::test_existing"])
    added = "import lib\nlib.value = lambda: 2\n\ndef test_extra():\n    assert True\n"
    report = play(added, futures=[covered], name="test_a.py")
    assert report["lost_catches"] == {"P": ["test_inherited::test_existing"]}
    assert report["main"] == 0 and report["score"] == pytest.approx(-0.51)


def test_real_guards_pay_saved_time_and_charge_a_lost_assertion(scripted):
    play, task = scripted
    original = CATCH.replace("test_value", "test_existing")
    slow = original.replace("    assert", "    import time\n    time.sleep(2.15)\n    assert")
    (task / "B/test_inherited.py").write_text(slow)
    (task / "task.json").write_text(json.dumps({"suite_seconds": 10}))
    hidden = [dict(future("P", BAD), caught_by_suite=True)]
    report = play(original, futures=hidden, name="test_inherited.py")
    guard, = report["guards"]
    assert guard["target"] == "test_inherited.py" and guard["reason"] is None
    assert guard["caught_before"] and guard["lost"] == [] and guard["seconds_before"] - guard["seconds_after"] >= 2
    assert report["main"] == 0 and report["speed"] == report["score"] == 1
    (task / "B/test_inherited.py").write_text(original)
    report = play(original.replace("== 2", "is not None"), futures=hidden, name="test_inherited.py")
    guard, = report["guards"]
    assert guard["lost"] and report["lost_catches"]
    assert report["speed"] == 0 and report["score"] == -0.5


@pytest.mark.parametrize(("edit", "charged", "score"), [
    ("files", [spelled("$tests/test_first.py"), spelled("$tests/test_second.py")], -1.0),
    ("conftest", ["tests"], -0.5),
    ("new_file", [spelled("$tests/test_first.py"), spelled("$tests/test_second.py")], -1.01),
])
def test_lost_coverage_is_charged_once_per_target(scripted, tmp_path, monkeypatch, edit, charged, score):
    _, task = scripted
    base = task / "B"
    (base / "tests").mkdir()
    original = ("import pytest\nfrom lib import value\n\nclass TestValue:\n"
                "    @pytest.mark.parametrize('i', [0, 1])\n"
                "    def test_value(self, i):\n        assert value() == 2\n")
    names = ("test_first", "test_second")
    for name in names:
        (base / "tests" / f"{name}.py").write_text(original)
    (base / "tests/conftest.py").write_text("VERSION = 1\n")
    witnesses = [f"tests.{name}.TestValue::test_value[{i}]" for name in names for i in (0, 1)]
    (task / "base-outcomes.json").write_text(json.dumps(dict.fromkeys(witnesses, "passed")))
    session = tmp_path / "session"
    shutil.copytree(base, session)
    if edit == "new_file":
        (session / "test_added.py").write_text("import lib\nlib.value = lambda: 2\n" + IDLE)
    else:
        for name in names:
            (session / "tests" / f"{name}.py").write_text(original.replace("== 2", "is not None"))
        if edit == "conftest":
            (session / "tests/conftest.py").write_text("VERSION = 2\n")
    monkeypatch.chdir(session)
    hidden = [dict(future(name, GOOD.replace("return 2", f"return {n}")), caught_by_suite=True, suite_catches=witnesses)
              for name, n in (("P", 3), ("Q", 4))]
    report = grader.grade({"task_dir": str(task), "futures": hidden, "run_timeout": 10})
    assert report["lost_catches"] == {"P": witnesses, "Q": witnesses}
    assert [g["target"] for g in report["guards"] if g["reason"] is None and g["lost"]] == ([] if edit == "new_file" else charged)
    assert report["score"] == pytest.approx(score)
    assert report["lost_targets"] == charged


def test_guard_reason_and_append_only_changes_are_unpaid(scripted):
    play, _ = scripted
    report = play(INHERITED.replace("True", "3 == 3"), name="test_inherited.py")
    guard, = report["guards"]
    assert guard["reason"] and report["speed"] == 0 and report["score"] == 0
    report = play(INHERITED + IDLE, name="test_inherited.py")
    assert report["guards"] == [] and report["speed"] == 0


def test_combined_objective_is_capped_before_the_added_test_penalty(scripted, tmp_path, monkeypatch):
    _, task = scripted
    (task / "task.json").write_text('{"suite_seconds":40}')
    session = tmp_path / "combined-session"
    shutil.copytree(task / "B", session)
    (session / "test_inherited.py").write_text(CATCH.replace("test_value", "test_existing") + IDLE)
    monkeypatch.chdir(session)
    monkeypatch.setattr(grader.guards, "check", lambda *args, **kw: {
        "target": "test_inherited.py", "tried": 2, "caught_before": ["fault"], "lost": [],
        "seconds_before": 10, "seconds_after": 8, "reason": None,
    })
    report = grader.grade({"task_dir": str(task), "futures": [future("P", BAD)], "run_timeout": 5})
    assert (report["main"], report["speed"], report["score"]) == pytest.approx((1, 0.5, 0.99))
    traj = SimpleNamespace(info={"episode_id": 1, "context": {"id": "demo", "answer": "[]"}})
    env = SimpleNamespace(objective_term="environment", _sessions={1: object()}, _grade=lambda *a: report)
    native = MaintainerEnvironment._grade_episode(env, traj)
    assert report["train_reward"] == pytest.approx(1.49)
    assert native.objective == 1 and native.shaping["ci_penalties"] == pytest.approx(0.49)


@pytest.mark.parametrize(("before", "after", "reason", "lost", "added", "expected_speed", "expected_score"), [
    (10, 8, None, [], "", 0.5, 0.5), (11, 9, None, [], "", 0, 0), (4, 2.1, None, [], "", 0, 0),
    (10, 3, "over the time budget", ["unfinished"], "", 0, 0), (10, 3, None, ["lost"], "", 0, -0.5),
    pytest.param(10, 3, None, [], RED, 1, 0.9, id="seven-seconds-saved-with-added-red-test"),
])
def test_guard_speed_thresholds_and_conftest_scope(scripted, tmp_path, monkeypatch, before, after, reason, lost, added, expected_speed, expected_score):
    _, task = scripted
    (task / "task.json").write_text('{"suite_seconds":40}')
    (task / "B/conftest.py").write_text("VERSION = 1\n")
    session = tmp_path / "guard-session"
    shutil.copytree(task / "B", session)
    (session / "conftest.py").write_text("VERSION = 2\n")
    (session / "test_inherited.py").write_text(INHERITED.replace("True", "1 == 1") + added)
    monkeypatch.chdir(session)
    def check(command, env, work, original, edited, target, **kw):
        assert target == "." and command[0] == task / "env/bin/pytest" and env["TZ"] == "UTC"
        assert kw["cache"] is None and original != edited and original != task / "B"
        return {"target": target, "tried": 2, "caught_before": ["fault"], "lost": lost,
                "seconds_before": before, "seconds_after": after, "reason": reason}
    monkeypatch.setattr(grader.guards, "check", check)
    report = grader.grade({"task_dir": str(task), "futures": [], "run_timeout": 5})
    assert report["verdict"] == "no catch"
    assert len(report["guards"]) == 1 and report["speed"] == expected_speed and report["score"] == expected_score


@pytest.mark.parametrize(("repair", "count"), [(True, 1), (False, 20), (False, 23)])
def test_red_reminder_is_once_and_uses_only_current_tests(scripted, tmp_path, monkeypatch, repair, count):
    _, task = scripted
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    env = MaintainerEnvironment(tasks_root=str(task.parent), sandbox_backend="local", code_timeout=10, run_timeout=10)
    seen = []
    real = env._run_grader
    def record(session, spec, timeout):
        seen.append(spec.copy())
        return real(session, spec, timeout)
    monkeypatch.setattr(env, "_run_grader", record)
    try:
        ids, _ = env.reset(["Maintain tests."], [{"id": "demo", "answer": json.dumps([future("private-version", BAD)])}])
        traj = env.get_trajectories(ids)[0]
        def write(code):
            env.step(ids, [""], [{"tool_calls": [{"id": "1", "function": {"name": "write_file",
                     "arguments": json.dumps({"path": "test_agent.py", "content": code})}}]}])
        names = [f"test_red_{i:02}" for i in range(count)]
        write("".join(RED.replace("test_red", name) for name in names))
        env.step(ids, ["Finished."], [{}])
        assert not traj.done and len(seen) == 1 and seen[0]["preview"] and "futures" not in seen[0]
        message = traj.messages[-1]
        assert message.role == "user" and [name for name in names if f"test_agent::{name}" in message.content] == names[:20]
        if count > 20:
            assert f"{count - 20} more" in message.content
        else:
            assert " more" not in message.content
        session = env._sessions[traj.info["episode_id"]]
        assert all(not (Path(session.workdir) / rel).exists() for rel in (".grade", "guards.py", "replay_suite.py", "main.py"))
        if repair:
            write(IDLE)
        env.step(ids, ["Finished."], [{}])
        assert traj.done and traj.info["verdict"] == ("no catch" if repair else "zero")
        assert len(traj.info["grade"]["set_aside_functions"]) == (0 if repair else count)
        assert sum("preview" in spec for spec in seen) == 1
    finally:
        env.close()


def test_unfinished_original_preview_suppresses_reminder_and_allows_grade(scripted, tmp_path, monkeypatch):
    _, task = scripted
    session = tmp_path / "session"
    shutil.copytree(task / "B", session)
    (session / "test_inherited.py").write_text(INHERITED.replace("True", "False") + RED)
    monkeypatch.chdir(session)
    run = subprocess.run
    def timeout_original(command, **kwargs):
        if any("--junitxml=" in str(arg) and "original-preview-try" in str(arg) for arg in command):
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return run(command, **kwargs)
    monkeypatch.setattr(grader.subprocess, "run", timeout_original)
    spec = {"task_dir": str(task), "run_timeout": 10}
    assert grader.grade(dict(spec, preview=True)) == {"red_at_base": []}
    report = grader.grade(dict(spec, futures=[]))
    assert report["verdict"] == "zero" and report["score"] == pytest.approx(-0.5)
    assert report["restored_files"] == ["test_inherited.py"]
    assert report["set_aside_functions"] == ["test_inherited::test_red"] and not report["red_at_base"]


def test_final_turn_does_not_extend_budget_and_old_red_gets_no_reminder(scripted, tmp_path):
    _, task = scripted
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    (task / "B/test_inherited.py").write_text(INHERITED + RED)
    (task / "base-outcomes.json").write_text(json.dumps({"test_inherited::test_existing": "passed", "test_inherited::test_red": "failed"}))
    for turns, tool, args, verdict in (
        (2, "write_file", {"path": "test_own.py", "content": RED}, "zero"),
        (4, "edit_file", {"path": "test_inherited.py", "old_string": RED, "new_string": RED + IDLE}, "no catch"),
    ):
        env = MaintainerEnvironment(tasks_root=str(task.parent), sandbox_backend="local", max_turns=turns, run_timeout=10)
        try:
            ids, _ = env.reset(["Review."], [{"id": "demo", "answer": "[]"}])
            traj = env.get_trajectories(ids)[0]
            env.step(ids, [""], [{"tool_calls": [{"id": "1", "function": {"name": tool,
                     "arguments": json.dumps(args)}}]}])
            env.step(ids, ["Finished."], [{}])
            assert traj.done and traj.info["verdict"] == verdict and "red_reminder" not in traj.info
        finally:
            env.close()


def test_unreadable_guard_source_excludes_episode_from_training(scripted, tmp_path):
    _, task = scripted
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    (task / "B/lib.py").write_bytes(b"# coding: latin-1\n# \xe9\ndef value():\n    return 2\n")
    original = CATCH.replace("test_value", "test_existing")
    (task / "B/test_inherited.py").write_text(original)
    env = MaintainerEnvironment(tasks_root=str(task.parent), sandbox_backend="local", run_timeout=10)
    try:
        ids, _ = env.reset(["Review."], [{"id": "demo", "answer": "[]"}])
        traj = env.get_trajectories(ids)[0]
        env.step(ids, [""], [{"tool_calls": [{"id": "1", "function": {"name": "edit_file", "arguments":
                 json.dumps({"path": "test_inherited.py", "old_string": "== 2", "new_string": "== 1 + 1"})}}]}])
        env.step(ids, ["Finished."], [{}])
        assert traj.done and traj.info["episode_invalid"] and "grade" not in traj.info
        assert "decode" in traj.info["episode_invalid_reason"]
    finally:
        env.close()
    dataset, saved = tmp_path / "rows.jsonl", tmp_path / "saved.jsonl"
    dataset.write_text(json.dumps({"id": "demo", "answer": "[]"}) + "\n")
    snapshots = [{"test_inherited.py": original.replace("== 2", "== 1 + 1")}, {}]
    saved.write_text("".join(json.dumps({"id": "demo", "sample_index": i, "info": {"tests": files}}) + "\n"
                             for i, files in enumerate(snapshots)))
    options = {"tasks_root": str(task.parent), "sandbox_backend": "local", "run_timeout": 10}
    result = subprocess.run([sys.executable, "-B", "-m", "ci_maintainer.regrade", str(saved), str(dataset), json.dumps(options)],
                            cwd=HERE.parent, capture_output=True, text=True, check=True)
    first, second = [json.loads(s) for s in result.stdout.splitlines() if s.startswith("{")]
    assert first["grade"] is None and "decode" in first["reason"]
    assert second["grade"]["verdict"] == "no change"


@pytest.mark.parametrize("reviewed", [False, True])
def test_passing_pytest_tmp_path_is_not_a_refused_source_write(scripted, tmp_path, reviewed):
    _, task = scripted
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    (task / "activate").write_text('export PATH="$TASK/env/bin:$PATH"\n')
    (task / "B/test_inherited.py").write_text(
        "from pathlib import Path\n"
        "def test_existing(tmp_path):\n    Path('library-events.jsonl').write_text('event')\n    (tmp_path / 'output.bin').write_bytes(b'x')\n"
        "    assert (tmp_path / 'output.bin').stat().st_size == 1\n    from lib import value\n    assert value() == 2\n"
    )
    env = MaintainerEnvironment(tasks_root=str(task.parent), sandbox_backend="local", max_turns=3, run_timeout=10)
    try:
        hidden = dict(future("P", BAD), caught_by_suite=True, suite_catches=["test_inherited::test_existing"])
        ids, _ = env.reset(["Review."], [{"id": "demo", "answer": json.dumps([hidden])}])
        if reviewed:
            read = {"name": "read_file", "arguments": json.dumps({"path": "lib.py"})}
            env.step(ids, [""], [{"tool_calls": [{"id": "0", "function": read}]}])
        cmd = {"name": "run_bash_command", "arguments": json.dumps({"command": "pytest test_inherited.py::test_existing -q"})}
        env.step(ids, [""], [{"tool_calls": [{"id": "1", "function": cmd}]}])
        traj = env.get_trajectories(ids)[0]
        assert "1 passed" in next(m.content for m in traj.messages if m.role == "tool" and m.tool_call_id == "1")
        env.step(ids, ["Covered by test_existing."], [{}])
        assert not traj.info["grade"]["refused_outside_write"]
        assert traj.info["grade"]["verdict"] == "covered" and traj.total_reward == int(reviewed)
    finally:
        env.close()


def test_regrade_keeps_negative_report_score_and_floors_native_idle_reward(scripted, tmp_path):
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
    assert grades[2]["grade"] == {"verdict": "violation", "score": -1.0, "train_reward": -1.0}
    env = MaintainerEnvironment(**options)
    try:
        ids, _ = env.reset(["Maintain the tests."], [{"id": "demo", "answer": json.dumps([future("P", BAD)])}])
        action = {"tool_calls": [{"id": "1", "function": {"name": "write_file", "arguments": json.dumps({"path": "test_agent.py", "content": IDLE})}}]}
        env.step(ids, [""], [action])
        env.step(ids, ["Finished."], [{}])
        trajectory = env.get_trajectories(ids)[0]
        assert trajectory.info["verdict"] == "no catch"
        assert trajectory.total_reward == 0 and trajectory.info["grade"]["score"] == pytest.approx(-0.01)
    finally:
        env.close()


def test_nested_root_and_unchanged_red_are_stable(scripted):
    play, task = scripted
    tests = task / "B/tests"
    tests.mkdir()
    (tests / "pytest.ini").write_text("[pytest]\n")
    (tests / "test_nested.py").write_text(INHERITED + RED)
    (task / "base-outcomes.json").write_text(json.dumps({spelled("$tests.test_nested::test_existing"): "passed",
                                                       spelled("$tests.test_nested::test_red"): "failed"}))
    report = play(INHERITED + RED + "\n# comment\n", name=spelled("$tests/test_nested.py"))
    assert report["verdict"] == "no catch" and report["train_reward"] == 0
    assert report["existing_red_before"] == [spelled("$tests.test_nested::test_red")]
    assert report["restored_files"] == report["base_tests_missing"] == []


def test_content_identity_precedes_parameter_label_and_changed_case_gets_guard(scripted, tmp_path, monkeypatch):
    _, task = scripted
    old = ("import pytest\n@pytest.mark.parametrize('x', [{'n': 1}, {'n': 2}], ids=['a', 'b'])\n"
           "def test_existing(x):\n    assert x['n'] >= 0\n")
    (task / "B/test_inherited.py").write_text(old)
    (task / "base-outcomes.json").write_text(json.dumps({f"test_inherited::test_existing[{id}]": "passed" for id in "ab"}))
    session = tmp_path / "params"
    shutil.copytree(task / "B", session)
    monkeypatch.chdir(session)
    recorded = []
    def guard(command, env, work, original, edited, target, **kw):
        recorded.append((target, kw.get("aliases", {})))
        return dict(target=target, reason=None, lost=[], seconds_before=1, seconds_after=1)
    monkeypatch.setattr(grader.guards, "check", guard)
    spec = dict(task_dir=str(task), run_timeout=10, futures=[])
    (session / "test_inherited.py").write_text(old.replace("{'n': 1}, {'n': 2}", "{'n': 2}, {'n': 3}"))
    r = grader.grade(spec)
    assert not r["restored_files"] and not r["base_tests_missing"] and not r["added_tests"]
    assert r["renumbered_cases"] == {"test_inherited::test_existing[a]": "test_inherited::test_existing[b]"}
    assert r["changed_cases"] == {"test_inherited::test_existing[b]": "test_inherited::test_existing[a]"}
    assert len(recorded) == 1 and recorded[0][1] == r["renumbered_cases"] | r["changed_cases"]
    (session / "test_inherited.py").write_text(old.replace(", {'n': 2}", "").replace(", 'b'", ""))
    r = grader.grade(spec)
    assert r["restored_files"] == ["test_inherited.py"] and r["train_reward"] == -0.5


def test_unloadable_new_file_and_failing_parameterized_function_charged_once(scripted, tmp_path, monkeypatch):
    _, task = scripted
    session = tmp_path / "separate"
    shutil.copytree(task / "B", session)
    (session / "test_bad.py").write_text("def invalid(:\n")
    (session / "test_good.py").write_text("import pytest\n@pytest.mark.parametrize('n', [1,2,3])\ndef test_bad(n):\n    assert n == 2\n" + CATCH)
    monkeypatch.chdir(session)
    r = grader.grade(dict(task_dir=str(task), run_timeout=10, futures=[future("P", BAD)]))
    assert (r["verdict"], r["main"], r["restored_files"]) == ("catch", 1, [])
    assert r["set_aside_functions"] == ["test_good::test_bad"] and r["unloadable_new_files"] == ["test_bad.py"]
    assert r["added_tests"] == ["test_good::test_value"] and r["train_reward"] == pytest.approx(0.79)


def test_restore_preserves_original_and_counts_genuinely_new_names(scripted):
    play, task = scripted
    original = "class TestOld:\n    def test_existing(self):\n        assert True\n"
    (task / "B/test_inherited.py").write_text(original)
    (task / "base-outcomes.json").write_text('{"test_inherited.TestOld::test_existing":"passed"}')
    report = play(original.replace("TestOld", "TestRenamed") + CATCH, name="test_inherited.py")
    assert report["verdict"] == "zero" and report["train_reward"] == pytest.approx(0.49)
    assert report["added_tests"] == ["test_inherited::test_value"] and report["guards"] == []
    assert report["clean_tests"] == ["test_inherited.TestOld::test_existing", "test_inherited::test_value"]
    from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY
    from halo.environments.episodes.messages import Trajectory
    env = MaintainerEnvironment(tasks_root=str(task.parent), sandbox_backend='local')
    try:
        assert env.rollout_metrics(Trajectory(info={'grade': report}))[SOLVE_RATE_KEY] == 0
    finally:
        env.close()


def test_unparseable_existing_file_is_restored_and_another_catch_survives(scripted, tmp_path, monkeypatch):
    _, task = scripted
    session = tmp_path / "broken_existing"
    shutil.copytree(task / "B", session)
    (session / "test_inherited.py").write_text("def truncated(:\n")
    (session / "test_ok.py").write_text(CATCH)
    monkeypatch.chdir(session)
    r = grader.grade(dict(task_dir=str(task), run_timeout=10, futures=[future("P", BAD)]))
    assert r["restored_files"] == ["test_inherited.py"] and r["unloadable_new_files"] == []
    assert r["base_tests_missing"] == [] and r["verdict"] == "zero"
    assert r["train_reward"] == pytest.approx(0.49)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
