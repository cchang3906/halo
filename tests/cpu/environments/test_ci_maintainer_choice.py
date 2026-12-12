import json
import sys

import pytest

from ci_maintainer import choice_report as choice
from tests.common.sample_tree import spelled

OLD = """import functools


def alpha(x):
    return x + 1


def beta(x):
    return x * 2


class Box:
    def get(self):
        return 1

    def put(self, value):
        self.value = value

    @property
    def size(self):
        return 1

    @size.setter
    def size(self, value):
        self.value = value

    def shared(self):
        return 0
"""
NEW = """import functools


def beta(x):
    return x * 2


def alpha(x):
    return x + 2


def gamma():
    return 0


class Box:
    def get(self):
        return 2

    def put(self, value):
        self.value = value

    @property
    def size(self):
        return 2

    @size.setter
    def size(self, value):
        self.value = value


def shared(self):
    return 0
"""
NOTHING = {"verdict": "covered", "score": 0.0, "reviewed_cover": True}
CATCH = {"verdict": "catch", "score": 0.9, "clean_caught": {"g": True}}
MISS = {"verdict": "no catch", "score": -0.01, "clean_caught": {"g": False}}
VIOLATION = {"verdict": "violation", "score": -1.0}
FASTER = {"verdict": "no catch", "score": 0.4, "clean_caught": {}, "speed": 0.5, "guards": [
    {"target": spelled("$tests/test_a.py"), "lost": [], "reason": None, "seconds_before": 10.0, "seconds_after": 4.0},
    {"target": spelled("$tests/test_b.py"), "lost": [], "reason": "no seeded fault caught",
     "seconds_before": 3.0, "seconds_after": 1.0},
]}
LOST = {"verdict": "no catch", "score": -0.5, "clean_caught": {}, "speed": 0, "guards": [
    {"target": spelled("$tests/test_c.py"), "lost": ["f1", "f2"], "reason": None, "seconds_before": 5.0, "seconds_after": 1.0},
]}
LABELS = [
    {"id": "t1", "repo": "a/one", "held_out": True, "kind": "coverage", "suite_seconds": 10.0},
    {"id": "t2", "repo": "b/two", "held_out": False, "kind": "strengthen", "suite_seconds": 20.0},
    {"id": "t3", "repo": "c/three", "held_out": False, "kind": "covered", "suite_seconds": 30.0},
    {"id": "t4", "repo": "a/one", "held_out": True, "kind": "covered", "suite_seconds": 40.0},
]


def line(name, source=NEW):
    return source.splitlines().index(name) + 1


def sessions(*grades):
    return [{"id": task, "sample_index": index, "grade": grade} for index, (task, grade) in enumerate(grades)]


SESSIONS = sessions(("t1", CATCH), ("t1", MISS), ("t1", NOTHING), ("t1", None), ("t2", CATCH), ("t2", VIOLATION),
                    ("t3", NOTHING), ("t3", FASTER), ("t3", LOST), ("t4", NOTHING))


def shares(per_kind, mean):
    return dict(per_kind, mean=None if mean is None else pytest.approx(mean))


def test_changed_functions_reports_changed_new_and_qualified_methods_only():
    changed = choice.changed_functions(NEW, OLD)
    assert changed == {line("def alpha(x):"), line("def gamma():"), line("    def get(self):"), line("    @property"),
                       line("def shared(self):")}
    assert choice.changed_functions(OLD, OLD) == set()


def test_changed_functions_reports_nested_and_async_functions():
    old = "def outer():\n    def inner():\n        return 1\n    return inner\n\n\nasync def run():\n    return 1\n"
    new = "def outer():\n    def inner():\n        return 2\n    return inner\n\n\nasync def run():\n    return 2\n"
    assert choice.changed_functions(new, old) == {1, 2, 7}


def test_changed_function_lines_are_the_first_lines_a_tracer_records():
    code = compile(NEW, "lib.py", "exec")
    box = next(c for c in code.co_consts if getattr(c, "co_name", None) == "Box")
    getters = [c.co_firstlineno for c in box.co_consts if getattr(c, "co_name", None) == "size"]
    assert min(getters) in choice.changed_functions(NEW, OLD)


@pytest.mark.parametrize(("new", "old"), [("def broken(:\n", OLD), (NEW, "def broken(:\n"), ("x = '\0'\n", OLD)])
def test_changed_functions_gives_nothing_for_bad_source(new, old):
    assert choice.changed_functions(new, old) == set()


@pytest.mark.parametrize(("caught", "executed", "changed", "expected"), [
    (True, {("lib.py", 3)}, {("lib.py", 3)}, "covered"),
    (True, set(), set(), "covered"),
    (False, {("lib.py", 3), ("lib.py", 9)}, {("lib.py", 3)}, "strengthen"),
    (False, {("lib.py", 3)}, {("other.py", 3)}, "coverage"),
    (False, set(), {("lib.py", 3)}, "coverage"),
])
def test_kind(caught, executed, changed, expected):
    assert choice.kind(caught, executed, changed) == expected


@pytest.mark.parametrize(("grade", "expected"), [
    (None, "unscored"), (VIOLATION, "violation"), (NOTHING, "no edit"), (FASTER, "changed existing tests"),
    (CATCH, "added tests"), (dict(MISS, guards=[]), "added tests"),
])
def test_action(grade, expected):
    assert choice.action(grade) == expected


@pytest.mark.parametrize(("kind", "grade", "expected"), [
    ("coverage", CATCH, True), ("coverage", MISS, False), ("coverage", NOTHING, False), ("coverage", VIOLATION, False),
    ("strengthen", {"verdict": "catch", "score": 0.4, "clean_caught": {"a": False, "b": True}}, True),
    ("strengthen", MISS, False),
    ("covered", NOTHING, True), ("covered", CATCH, False), ("covered", FASTER, False), ("covered", VIOLATION, False),
    ("coverage", FASTER, False), ("strengthen", FASTER, False),
])
def test_paid(kind, grade, expected):
    assert choice.paid(kind, grade) is expected


def test_report_over_all_sessions():
    found = choice.report(SESSIONS, LABELS)["all"]
    table = found["table"]
    assert table["needs_test"]["added tests"] == {"count": 3, "mean_score": pytest.approx(1.79 / 3)}
    assert table["needs_test"]["no edit"] == {"count": 1, "mean_score": 0.0}
    assert table["needs_test"]["unscored"] == {"count": 1, "mean_score": None}
    assert table["needs_test"]["violation"] == {"count": 1, "mean_score": -1.0}
    assert table["covered"]["no edit"] == {"count": 2, "mean_score": 0.0}
    assert table["covered"]["changed existing tests"] == {"count": 2, "mean_score": pytest.approx(-0.05)}
    assert sum(cell["count"] for row in table.values() for cell in row.values()) == len(SESSIONS)
    assert found["paid"] == shares({"needs_test": 0.4, "covered": 0.5}, 0.45)
    assert found["edit_rate"] == {"needs_test": pytest.approx(0.8), "covered": 0.5, "gap": pytest.approx(0.3)}
    assert found["reference"] == {
        "never edit": shares({"needs_test": 0.0, "covered": 0.0}, 0.0),
        "always add a test that catches nothing": shares({"needs_test": 0.0, "covered": 0.0}, 0.0),
    }


def test_report_splits_held_out_tasks_from_the_rest():
    found = choice.report(SESSIONS, LABELS)
    held, rest = found["held_out"], found["rest"]
    assert held["table"]["covered"]["no edit"]["count"] == 1
    assert held["table"]["needs_test"]["added tests"]["count"] == 2
    assert held["paid"] == shares({"needs_test": pytest.approx(1 / 3), "covered": 1.0}, 2 / 3)
    assert held["edit_rate"] == {"needs_test": pytest.approx(2 / 3), "covered": 0.0,
                                 "gap": pytest.approx(2 / 3)}
    assert held["reference"]["never edit"] == shares({"needs_test": 0.0, "covered": 0.0}, 0.0)
    assert rest["paid"] == shares({"needs_test": 0.5, "covered": pytest.approx(1 / 3)}, 5 / 12)
    assert rest["edit_rate"] == {"needs_test": 1.0, "covered": pytest.approx(2 / 3),
                                 "gap": pytest.approx(1 / 3)}


def test_edit_rate_gap_is_absent_without_covered_sessions():
    found = choice.report(sessions(("t1", CATCH), ("t3", None)), LABELS)["all"]
    assert found["edit_rate"] == {"needs_test": 1.0, "covered": None, "gap": None}
    assert found["paid"] == shares({"needs_test": 1.0, "covered": None}, None)
    assert found["reference"]["never edit"] == shares({"needs_test": 0.0, "covered": None}, None)


def test_unscored_sessions_are_left_out():
    found = choice.report(SESSIONS, LABELS)
    widened = choice.report(SESSIONS + sessions(*[(task, None) for task in ("t1", "t2", "t3", "t4")]), LABELS)
    for part in ("all", "held_out", "rest"):
        assert widened[part]["paid"] == found[part]["paid"]
        assert widened[part]["edit_rate"] == found[part]["edit_rate"]
        assert widened[part]["reference"] == found[part]["reference"]
    assert widened["speed"] == dict(found["speed"], sessions=14, share=pytest.approx(1 / 14))
    assert widened["all"]["table"]["covered"]["unscored"]["count"] == 2


def test_speed_block_counts_faster_sessions_lost_guards_and_kept_seconds():
    assert choice.report(SESSIONS, LABELS)["speed"] == {
        "faster": 1, "sessions": 10, "positive": 1, "share": 0.1, "lost_guard": 1, "seconds_saved": 6.0}
    assert choice.report(sessions(("t1", CATCH), ("t3", NOTHING)), LABELS)["speed"] == {
        "faster": 0, "sessions": 2, "positive": 0, "share": 0, "lost_guard": 0, "seconds_saved": 0}


@pytest.mark.parametrize("flags", [
    {"red_at_base": ["a"]}, {"new_skips": ["a"]}, {"base_tests_missing": ["a"]}, {"inherited_lost": ["a"]},
    {"lost_targets": ["test_b.py"]}, {"lost_catches": {"regression": ["a"]}}, {"comment_failures": ["a"]},
    {"control_failures": {"refactor": ["a"]}}, {"unfinished": ["regression"]}, {"comment_unfinished": True},
    {"verdict": "false alarm"}, {"verdict": "zero"}, {"verdict": "violation"},
    {"guards": [*FASTER["guards"], *LOST["guards"]]},
])
def test_unsafe_edit_earns_no_choice_or_speed_credit(flags):
    grade = dict(FASTER, clean_caught={"regression": True}, verdict="catch")
    grade.update(flags)
    found = choice.report(sessions(("t1", grade), ("t3", grade)), LABELS)
    assert found["all"]["paid"]["needs_test"] == found["all"]["paid"]["covered"] == 0
    assert found["speed"]["faster"] == found["speed"]["seconds_saved"] == 0


def test_verified_seconds_use_only_paid_targets_and_the_grader_boundaries():
    target = FASTER["guards"][0]
    guards = [dict(target, target=name, seconds_before=before, seconds_after=after)
              for name, before, after in [("at_limit", 10, 8), ("too_short", 5, 4),
                                         ("too_small_share", 20, 17), ("incomplete", 5, None)]]
    grade = dict(FASTER, guards=guards)
    found = choice.report(sessions(("t3", grade), ("t3", dict(grade, speed=0)),
                                   ("t3", dict(grade, guards=guards[1:]))), LABELS)
    assert found["speed"] == {
        "faster": 1, "sessions": 3, "positive": 2, "share": pytest.approx(2 / 3), "lost_guard": 0, "seconds_saved": 2}
    assert found["all"]["paid"]["covered"] == 0


def test_outcomes_show_attempts_per_pr_and_separate_original_ci_health():
    labels = [dict(LABELS[0], green=False), dict(LABELS[3], green=True), LABELS[1], LABELS[2]]
    runs = sessions(("t1", CATCH), ("t1", MISS), ("t1", None), ("t4", FASTER), ("t4", NOTHING),
                    ("t4", dict(FASTER, red_at_base=["broken"])), ("t2", CATCH), ("t3", LOST))
    result = choice.report(runs, labels)
    assert result["per_pr"]["t1"] == {
        "repo": "a/one", "held_out": True, "green": False, "kind": "needs_test", "scored": 2, "unscored": 1,
        "clean_catches": 1, "verified_speedups": 0, "seconds_saved": 0, "tests_added": 0, "speed_positive_share": 0, "no_edit": 0,
        "edits_without_measured_gain": 1, "unsafe_or_incomplete": 0,
    }
    assert result["per_pr"]["t4"]["unsafe_or_incomplete"] == 1
    assert result["per_pr"]["t4"]["no_edit"] == 1
    assert result["per_pr"]["t3"]["green"] is None
    assert result["held_out_ci"]["green"]["prs"] == result["held_out_ci"]["pre_existing_failures"]["prs"] == 1
    assert result["held_out_ci"]["green"]["seconds_saved"] == 6
    assert result["held_out_ci"]["pre_existing_failures"]["clean_catches"] == 1
    assert result["held_out_ci"]["unknown"]["prs"] == 0


def test_baseline_splits_tasks_by_whether_the_baseline_ever_paid():
    assert choice.report(SESSIONS, LABELS)["baseline"] is None
    baseline = sessions(("t1", MISS), ("t1", CATCH), ("t3", NOTHING), ("t2", VIOLATION), ("t4", None))
    found = choice.report(SESSIONS, LABELS, baseline)["baseline"]
    assert found["ever_paid"] == shares({"needs_test": pytest.approx(1 / 3), "covered": pytest.approx(1 / 3)}, 1 / 3)
    assert found["never_paid"] == shares({"needs_test": 0.5, "covered": None}, None)


def test_unknown_task_or_kind_fails_loud():
    with pytest.raises(KeyError):
        choice.report(sessions(("t9", CATCH)), LABELS)
    with pytest.raises(KeyError):
        choice.report(sessions(("t1", CATCH)), [dict(LABELS[0], kind="restrain")])


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_load_skips_meta_and_applies_the_rescore(tmp_path):
    write_lines(tmp_path / "trajectories.jsonl", [
        {"type": "meta", "env_type": "ci_maintainer"},
        {"type": "episode", "id": "t1", "sample_index": 0, "info": {"grade": MISS}},
        {"type": "episode", "id": "t1", "sample_index": 1, "info": {"grade": MISS}},
        {"type": "episode", "id": "t3", "sample_index": 0, "info": {"grade": NOTHING}},
        {"type": "episode", "id": "t4", "sample_index": 0, "info": {}},
    ])
    write_lines(tmp_path / "rescore.jsonl", [
        {"id": "t1", "sample_index": 1, "grade": CATCH},
        {"id": "t3", "sample_index": 0, "grade": None, "reason": "session ended with an error"},
        {"id": "t2", "sample_index": 0, "grade": VIOLATION},
    ])
    assert choice.load(tmp_path / "trajectories.jsonl") == [
        {"id": "t1", "sample_index": 0, "grade": MISS}, {"id": "t1", "sample_index": 1, "grade": MISS},
        {"id": "t3", "sample_index": 0, "grade": NOTHING}, {"id": "t4", "sample_index": 0, "grade": None}]
    assert choice.load(tmp_path / "trajectories.jsonl", tmp_path / "rescore.jsonl") == [
        {"id": "t1", "sample_index": 0, "grade": MISS}, {"id": "t1", "sample_index": 1, "grade": CATCH},
        {"id": "t3", "sample_index": 0, "grade": None}, {"id": "t4", "sample_index": 0, "grade": None}]


def test_main_prints_tables_and_writes_the_report(tmp_path, monkeypatch, capsys):
    episodes = [{"type": "meta"}] + [{"type": "episode", "id": s["id"], "sample_index": s["sample_index"],
                                      "info": {"grade": s["grade"]}} for s in SESSIONS]
    write_lines(tmp_path / "trajectories.jsonl", episodes)
    write_lines(tmp_path / "labels.jsonl", LABELS)
    write_lines(tmp_path / "baseline.jsonl", [{"type": "episode", "id": "t1", "sample_index": 0,
                                               "info": {"grade": CATCH}}])
    monkeypatch.setattr(sys, "argv", ["choice_report.py", str(tmp_path / "trajectories.jsonl"),
                                      str(tmp_path / "labels.jsonl"), "--baseline", str(tmp_path / "baseline.jsonl"),
                                      "--json", str(tmp_path / "report.json")])
    choice.main()
    written = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(choice.report(SESSIONS, LABELS, sessions(("t1", CATCH)))))
    printed = capsys.readouterr().out
    assert f"{'needs_test':12}" + "".join(f"{cell:>24}" for cell in ("1 (0.0)", "3 (0.597)", "0", "1 (-1.0)", "1")) in printed
    assert "paid share: needs_test 0.4  covered 0.5  mean 0.45" in printed
    assert "never edit: needs_test 0.0  covered 0.0  mean 0.0" in printed
    assert "edit rate: needs_test 0.8  covered 0.5  gap 0.3" in printed
    assert "speed: faster 1  sessions 10  positive 1  share 0.1  lost_guard 1  seconds_saved 6.0" in printed
    assert "baseline ever_paid: needs_test 0.333  covered -  mean -" in printed


def test_archived_baseline_uses_its_own_replayed_grades(tmp_path, monkeypatch):
    write_lines(tmp_path / "sessions", [{"id": "t3", "sample_index": 0, "info": {"grade": NOTHING}}])
    write_lines(tmp_path / "baseline", [{"id": "t3", "sample_index": 0, "info": {"verdict": "no catch"}}])
    write_lines(tmp_path / "replayed", [{"id": "t3", "sample_index": 0, "grade": NOTHING}])
    write_lines(tmp_path / "labels", LABELS)
    monkeypatch.setattr(sys, "argv", ["choice_report.py", str(tmp_path / "sessions"), str(tmp_path / "labels"),
                                      "--baseline", str(tmp_path / "baseline"), "--baseline-rescore",
                                      str(tmp_path / "replayed"), "--json", str(tmp_path / "out")])
    choice.main()
    comparisons = json.loads((tmp_path / "out").read_text())["baseline"]
    assert comparisons["ever_paid"]["covered"] == 1
    assert comparisons["never_paid"]["covered"] is None


def test_two_kind_headline_and_per_pr_edit_evidence():
    labels = [dict(row, category=kind, verified_for_assigned_category=True)
              for row, kind in zip(LABELS, ['needs_test', 'speed', 'covered', 'covered'], strict=True)]
    evidence = choice.report(sessions(('t1', dict(CATCH, added_tests=[spelled('$tests.a::test_a')])),
                                      ('t2', FASTER), ('t3', FASTER), ('t4', NOTHING)), labels)
    scores = evidence['choice_scores']
    assert set(scores) == {'needs_test', 'covered', 'macro_success'}
    assert scores['needs_test']['success'] == 0.5
    assert scores['covered']['success'] == 0.5
    assert scores['macro_success'] == 0.5
    assert evidence['per_pr']['t1']['tests_added'] == 1
    assert evidence['per_pr']['t2']['verified_speedups'] == 1
    assert evidence['per_pr']['t3']['seconds_saved'] == 6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
