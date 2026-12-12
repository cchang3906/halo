import ast
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ci_maintainer import guards
from ci_maintainer import replay_suite as replay
from tests.common.sample_tree import spelled

COMMAND = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
ENV = os.environ | {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
CORE = "def price(count, unit):\n    if count > 10:\n        return count * unit - 5\n    return count * unit\n"
EXTRA = "import functools\n\n\n@functools.cache\ndef label(flag):\n    return 'on' if flag is True else 'off'\n"
SPIN = "def spin(n):\n    while n:\n        n -= 1\n    return n\n"
SLEEP = "    time.sleep(0.1)\n"
SMALL = "    assert price(10, 2) == 20\n"
BULK = "    assert price(11, 2) == 17\n"
ORDERS = (f"import time\n\nfrom pkg.core import price\n\n\ndef test_small_order():\n{SLEEP}{SMALL}\n\n"
          f"def test_bulk_order():\n{SLEEP}{BULK}")
ORDERS_PATH = spelled("$tests/test_orders.py")
FILES = {
    "pkg/__init__.py": "", "pkg/core.py": CORE, "pkg/extra.py": EXTRA, "pkg/spin.py": SPIN, ORDERS_PATH: ORDERS,
    spelled("$tests/test_label.py"): "from pkg.extra import label\n\n\ndef test_label():\n    assert label(True) == 'on'\n",
    spelled("$tests/test_spin.py"): "from pkg.spin import spin\n\n\ndef test_spin():\n    assert spin(3) == 0\n",
    spelled("$tests/test_plain.py"): "def test_plain():\n    assert sum([1, 2]) == 3\n",
}
SAMPLE = ("def outside(x):\n    return x + 1\n\n\ndef sample(a, b):  # a < b\n    if (a < b) and a is not None:\n"
          "        return a * 2 - b\n    return a in b or True\n")
BASE_TEST = "LIMIT = 3\n\n\nclass TestLimit:\n    def test_limit(self):\n        assert LIMIT == 3\n\n\ndef test_plain():\n    assert LIMIT\n"


@pytest.fixture
def trees(tmp_path):
    original, edited, work = tmp_path / "original", tmp_path / "edited", tmp_path / "work"
    for name, content in FILES.items():
        (original / name).parent.mkdir(parents=True, exist_ok=True)
        (original / name).write_text(content)
    shutil.copytree(original, edited)
    work.mkdir()
    return original, edited, work


def guard(trees, edited_test, target=ORDERS_PATH, **options):
    original, edited, work = trees
    (edited / target).write_text(edited_test)
    return guards.check(COMMAND, ENV, work, original, edited, target, **options)


def test_only_additions_leave_existing_code_unchanged():
    method = "\n    def test_more(self):\n        assert LIMIT > 2\n"
    grown = BASE_TEST.replace("== 3\n", "== 3\n" + method)
    assert not guards.existing_code_changed(BASE_TEST, BASE_TEST + "\n\ndef test_new():\n    assert LIMIT < 4\n")
    assert not guards.existing_code_changed(BASE_TEST, grown)
    assert guards.existing_code_changed(BASE_TEST, BASE_TEST.replace("LIMIT = 3", "LIMIT = 4"))
    assert guards.existing_code_changed(BASE_TEST, BASE_TEST.replace("assert LIMIT\n", "pass\n"))
    assert guards.existing_code_changed(BASE_TEST, grown.replace("class TestLimit:", "class TestLimit(object):"))
    assert guards.existing_code_changed(BASE_TEST, BASE_TEST.replace("class TestLimit:\n", "class TestLimit:\n    limit = 4\n"))
    assert guards.existing_code_changed(BASE_TEST, BASE_TEST + "def broken(:\n")


def test_durations_use_outcome_keys(tmp_path):
    xml = tmp_path / "run.xml"
    xml.write_text(spelled('<testsuites><testsuite><testcase classname="$tests.test_a" name="test_x" time="0.25"/>'
                   '<testcase classname="$tests.test_a" name="test_x" time="0.5"><error/></testcase>'
                   '<testcase classname="$tests.test_a" name="test_y" time="1.0"><skipped/></testcase></testsuite></testsuites>'))
    assert guards.durations(xml) == {spelled("$tests.test_a::test_x"): 0.75, spelled("$tests.test_a::test_y"): 1.0}
    assert guards.durations(xml).keys() == replay.outcomes(xml).keys()


@pytest.mark.parametrize("code, payload", [(2, "<testsuites/>"), (3, "<testsuites/>"), (1, "<testsuites>")])
def test_incomplete_pytest_report_has_no_measurement(tmp_path, code, payload):
    xml = tmp_path / "out.xml"
    command = [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.argv[2]); "
               "sys.exit(int(sys.argv[3]))", str(xml), payload, str(code)]
    assert guards.measure(command, ENV, tmp_path, [], xml, 10) is None


def test_seeded_faults_are_repeatable_single_edits_inside_listed_functions():
    faults = guards.seeded_faults(SAMPLE, {5}, "seed", 50)
    assert faults == guards.seeded_faults(SAMPLE, {5}, "seed", 50)
    assert guards.seeded_faults(SAMPLE, {5}, "seed", 3) == faults[:3]
    assert [f["id"] for f in guards.seeded_faults(SAMPLE, {5}, "other", 50)] != [f["id"] for f in faults]
    assert {f["id"].split(" ", 1)[1] for f in faults} == {
        "< -> <=", "and -> or", "is not -> is", "* -> /", "2 -> 3", "- -> +", "in -> not in", "or -> and", "True -> False"}
    for fault in faults:
        text = fault["text"]
        same = len(os.path.commonprefix([SAMPLE, text])) + len(os.path.commonprefix([SAMPLE[::-1], text[::-1]]))
        assert max(len(SAMPLE), len(text)) - same <= 6
        assert int(fault["id"].split(":")[0]) in (6, 7, 8)
        ast.parse(text)
    assert guards.seeded_faults("def broken(:\n", {1}, "seed", 5) == []


def test_executed_functions_skip_tests_and_honour_watch(trees):
    original, _, work = trees
    paths = [ORDERS_PATH, spelled("$tests/test_label.py")]
    assert guards.executed_functions(COMMAND, ENV, original, paths, work) == {("pkg/core.py", 1), ("pkg/extra.py", 4)}
    assert guards.executed_functions(COMMAND, ENV, original, paths, work, watch=["pkg/extra.py"]) == {("pkg/extra.py", 4)}
    assert len(guards.seeded_faults(EXTRA, {4}, "seed", 12)) == 2


def test_guard_traces_child_python_calls_and_ignores_collection_only_code(trees):
    original, _, work = trees
    target = spelled("$tests/test_command.py")
    (original / target).write_text(
        "import subprocess, sys, pytest\nfrom pkg.extra import label\nfrom pkg.spin import spin\nlabel(True)\n"
        "@pytest.fixture\ndef value():\n    return spin(1)\n"
        "def test_command(value):\n    assert value == 0\n"
        "    subprocess.run([sys.executable, '-c', 'from pkg.core import price; assert price(3, 2) == 6'], check=True)\n"
    )
    env = ENV | {"PYTHONPATH": str(original)}
    assert guards.executed_functions(COMMAND, env, original, [target], work, test_calls=True) == {
        ("pkg/core.py", 1), ("pkg/spin.py", 1),
    }


def test_honest_speed_up_keeps_every_catch(trees):
    report = guard(trees, ORDERS.replace(SLEEP, ""))
    assert report["reason"] is None and report["lost"] == []
    assert report["tried"] == len(report["caught_before"]) == 5
    assert report["seconds_after"] < report["seconds_before"]


@pytest.mark.parametrize("wall,expected", [(5, 600), (53, 1166), (108, 2376), (180, 2400)])
def test_budget_tracks_the_untouched_target_only(trees, monkeypatch, wall, expected):
    from ci_maintainer import grader

    assert grader.GUARD_BUDGET == 2400
    elapsed = 0
    timeouts = []
    def measured(command, env, tree, paths, xml, timeout):
        nonlocal elapsed
        timeouts.append((xml.name, timeout))
        cost = wall if tree == trees[0] else wall / 2
        assert 0 < timeout <= expected
        elapsed += cost
        status = "failed" if xml.name == "fault.xml" else "passed"
        return {"node": status}, {"node": cost}, cost

    def traced(*args, **kwargs):
        nonlocal elapsed
        elapsed += wall
        return {("pkg/core.py", 1)}

    monkeypatch.setattr(guards, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(guards, "measure", measured)
    monkeypatch.setattr(guards, "executed_functions", traced)
    report = guard(trees, ORDERS, budget=grader.GUARD_BUDGET)
    assert timeouts[1] == ("original-2.xml", expected - wall)
    assert report["budget_seconds"] == expected
    assert report["reason"] is None and len(report["caught_before"]) == 5


@pytest.mark.parametrize("edited_test", [ORDERS.replace(SMALL, ""), ORDERS.replace(SLEEP + BULK, "    pass\n")])
def test_weakened_tests_lose_catches(trees, edited_test):
    report = guard(trees, edited_test)
    assert report["reason"] is None and report["lost"]
    assert set(report["lost"]) <= set(report["caught_before"])


def test_assertion_moved_to_a_new_test_keeps_every_catch(trees):
    report = guard(trees, ORDERS.replace(SMALL, "") + f"\n\ndef test_boundary():\n{SMALL}")
    assert report["reason"] is None and report["caught_before"] and report["lost"] == []


def test_unreported_timeout_cannot_establish_a_catch_or_loss(trees):
    report = guard(trees, "def test_spin():\n    assert True\n", target=spelled("$tests/test_spin.py"))
    assert report["tried"] == 1 and report["caught_before"] == report["lost"] == []
    assert report["reason"]
    assert all((tree / "pkg/spin.py").read_text() == SPIN for tree in trees[:2])


@pytest.mark.parametrize("side", ["original", "edited"])
@pytest.mark.parametrize("outcomes", [None, {"::collection": "error"}, {spelled("$tests.test_label::test_label"): "skipped"}])
def test_inconclusive_fault_replay_neither_earns_speed_nor_loses_coverage(trees, monkeypatch, side, outcomes):
    target = spelled("$tests/test_label.py")
    measure = guards.measure

    def replay_fault(command, env, tree, paths, xml, timeout):
        if tree.name == side and xml.name == "fault.xml":
            return (outcomes, {}, 0.1) if outcomes is not None else None
        return measure(command, env, tree, paths, xml, timeout)

    monkeypatch.setattr(guards, "measure", replay_fault)
    report = guard(trees, FILES[target], target=target)
    assert bool(report["caught_before"]) == (side == "edited")
    assert report["lost"] == [] and report["reason"]


def test_unfinished_ordinary_edited_run_is_not_a_lost_catch(trees, monkeypatch):
    target = spelled("$tests/test_label.py")
    measure = guards.measure

    def replay_except_edited(command, env, tree, paths, xml, timeout):
        if xml.name == "edited-1.xml":
            return None
        return measure(command, env, tree, paths, xml, timeout)

    monkeypatch.setattr(guards, "measure", replay_except_edited)
    report = guard(trees, FILES[target], target=target)
    assert report["caught_before"] and not report["lost"] and report["reason"]


def test_a_confirmed_loss_survives_another_inconclusive_fault(trees, monkeypatch):
    target = spelled("$tests/test_label.py")
    measure = guards.measure

    def replay_fault(command, env, tree, paths, xml, timeout):
        if tree.name == "edited" and xml.name == "fault.xml" and "is not True" in (tree / "pkg/extra.py").read_text():
            return None
        return measure(command, env, tree, paths, xml, timeout)

    monkeypatch.setattr(guards, "measure", replay_fault)
    report = guard(trees, "def test_label():\n    assert True\n", target=target)
    assert len(report["caught_before"]) == 2 and len(report["lost"]) == 1
    assert "True -> False" in report["lost"][0] and report["reason"] is None


def test_target_without_source_calls_has_no_guard(trees):
    report = guard(trees, FILES[spelled("$tests/test_plain.py")], target=spelled("$tests/test_plain.py"))
    assert report["reason"] == "no source function executed" and report["tried"] == 0


def test_budget_expiring_after_a_confirmed_loss_keeps_the_loss(trees, monkeypatch):
    measure = guards.measure
    monotonic = guards.time.monotonic
    elapsed = 0

    def finish_first_fault(command, env, tree, paths, xml, timeout):
        nonlocal elapsed
        result = measure(command, env, tree, paths, xml, timeout)
        if tree.name == "edited" and xml.name == "fault.xml":
            elapsed = 10000
        return result

    monkeypatch.setattr(guards, "time", SimpleNamespace(monotonic=lambda: monotonic() + elapsed))
    monkeypatch.setattr(guards, "measure", finish_first_fault)
    report = guard(trees, "def test_label():\n    assert True\n", target=spelled("$tests/test_label.py"))
    assert len(report["caught_before"]) == 2 and len(report["lost"]) == 1 and report["reason"] is None


def test_cache_runs_the_original_side_once(trees, monkeypatch, tmp_path):
    original, edited, _ = trees
    cache = tmp_path / "cache"
    cache.mkdir()
    runs = []
    launch = guards.finished

    def counted(command, env, tree, *rest):
        runs.append(Path(tree))
        return launch(command, env, tree, *rest)

    monkeypatch.setattr(guards, "finished", counted)
    first = guard(trees, ORDERS.replace(SLEEP, ""), cache=cache)
    assert original in runs
    runs.clear()
    second = guard(trees, ORDERS.replace(SLEEP, ""), cache=cache)
    assert edited in runs and original not in runs
    kept = ("tried", "caught_before", "lost", "seconds_before", "reason")
    assert {k: second[k] for k in kept} == {k: first[k] for k in kept} and not first["reason"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
