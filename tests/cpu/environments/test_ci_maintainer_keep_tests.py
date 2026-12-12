import json
import os
import shutil
import sys
import subprocess
from pathlib import Path

import pytest

from ci_maintainer import farm_order, kept_farm, kept_tests, replay_suite


def test_kept_showings_are_capped_by_realized_covered_showings():
    categories = ["covered", "covered", "needs_test", "covered"]
    flags = [True, True, False, False]
    assert farm_order.farm_order([0, 1, 0, 2], categories, flags) == [2]
    assert farm_order.farm_order([0, 1, 0, 2, 3], categories, flags) == [0, 2, 3]
    assert farm_order.farm_order([0, 1, 0, 2, 3, 3], categories, flags) == [0, 1, 2, 3, 3]
    assert farm_order.farm_order([0, 0, 1, 1, 2], ["needs_test", "covered", "needs_test"], [True, True, False]) == [0, 2]


def test_measurement_requires_two_matched_runs(tmp_path):
    tests = {"test_example::test_value": "passed", "test_example::test_skip": "skipped"}
    failed = dict(tests, **{"test_example::test_value": "failed"})
    partial = {"test_example::test_value": "failed"}
    overlays = {"example.py": "old"}
    candidates = [
        ("1", "example.py", "boundary", 1, "caught"),
        ("2", "example.py", "boundary", 2, "missed"),
        ("3", "example.py", "boundary", 3, "flaky"),
        ("4", "example.py", "boundary", 4, "partial"),
    ]

    def replay(overlay, repeat):
        return {"old": failed, "caught": failed, "missed": tests, "flaky": failed if repeat else tests,
                "partial": partial}.get(overlay.get("example.py"), tests)

    fixed, catches, measurements = kept_tests.measure(replay, overlays, candidates)
    assert fixed == tests
    assert catches == ["test_example::test_value"]
    assert measurements["fixed_green_twice"] is True
    assert measurements["p_fails_visible"] is True
    assert (measurements["bank_size"], measurements["misses"], measurements["unknown"]) == (4, 1, 2)
    assert [r["status"] for r in measurements["faults"]] == ["caught", "missed", "inconclusive", "inconclusive"]

    _, catches, uncertain = kept_tests.measure(lambda _overlay, repeat: None if repeat else failed, overlays, candidates)
    assert catches == []
    assert uncertain["fixed_green_twice"] is None
    assert uncertain["p_fails_visible"] is None
    assert (uncertain["misses"], uncertain["unknown"]) == (0, 4)


def test_no_tells_checks_workspace_and_prompt(tmp_path):
    ordinary, kept = (tmp_path / name for name in ("ordinary", "kept"))
    for tree, test in ((ordinary, "old"), (kept, "new")):
        (tree / ".ci").mkdir(parents=True)
        (tree / ".ci/last-commit.diff").write_text("source only")
        (tree / "test_example.py").write_text(test)
    prompt = "Review the latest commit."
    replay_suite.compare_visible(ordinary, kept, prompt, prompt, {"test_example.py"})
    (kept / ".ci/test-timings.txt").write_text("private result")
    with pytest.raises(ValueError, match="test-timings.txt"):
        replay_suite.compare_visible(ordinary, kept, prompt, prompt, {"test_example.py"})
    with pytest.raises(ValueError, match="prompt"):
        replay_suite.compare_visible(ordinary, kept, prompt, "This is a kept-tests task.", {"test_example.py"})


def test_rank_and_attempt_selection():
    ranked = [{"id": key} for key in ("b-1", "a-1", "c-1")]
    assert [row["id"] for row in kept_farm.selected_ids(ranked, ["a-1", "b-1"])] == ["b-1", "a-1"]
    for ids in (["b-1", "b-1"], ["unknown"]):
        with pytest.raises(ValueError, match="unique members"):
            kept_farm.selected_ids(ranked, ids)
    rows = {row["id"]: row for row in ranked}
    packets = dict.fromkeys(rows, "sha")
    first = kept_farm.wave_cases(rows, packets, 0)
    assert [(row["id"], row["attempt"]) for row in first] == [("b-1", 0), ("a-1", 0), ("c-1", 0)]
    outcomes = [
        {"id": "a-1", "scored": True, "grade": {"verdict": "no catch"}},
        {"id": "b-1", "scored": True, "grade": {"verdict": "no catch"}},
        {"id": "c-1", "scored": False},
    ]
    retries = kept_farm.wave_cases(rows, packets, 1, outcomes)
    assert [(row["id"], row["attempt"]) for row in retries] == [("b-1", 1), ("a-1", 1)]
    assert all(r["session_id"] != f["session_id"] for r, f in zip(retries, first))


@pytest.mark.parametrize("farmed", [27, 40, 57, 80])
def test_farm_pool_preserves_the_ordinary_training_schedule(farmed):
    from collections import Counter
    from ci_maintainer.turn_rows import training_order
    kinds = ["needs_test"] * 140 + ["covered"] * 19
    baseline = Counter(training_order(kinds, 42))
    flags = [False] * len(kinds) + [True] * farmed
    order = training_order(kinds + ["covered"] * farmed, 42, flags)
    assert Counter(i for i in order if not flags[i]) == baseline
    assert sum(baseline[i] for i in range(140, 159)) == 57
    visits = [i for i in order if flags[i]]
    assert len(visits) == len(set(visits)) == min(farmed, 57)


@pytest.mark.parametrize("red_count,accepted", [(0, True), (1, True), (5, True), (6, False)])
def test_frozen_packet_requires_a_stable_capped_suite_and_a_historical_witness(tmp_path, red_count, accepted):
    key = "fixture__example-1"
    batch = tmp_path / "batch"
    task = batch / "tasks" / key
    (task / "B").mkdir(parents=True)
    for name in kept_farm.PORTABLE[1:]:
        (task / name).write_text("ordinary content")
    pin = kept_tests.replay_commit()
    witness = "test_example::test_value"
    outcomes = {witness: "passed", "test_example::test_skip": "skipped"}
    outcomes.update({f"test_example::test_red_{i}": ("failed", "error")[i % 2] for i in range(red_count)})
    proof = dict(fixed_green_twice=red_count == 0, p_fails_visible=True, base_outcomes=outcomes, bank_size=1, misses=0, unknown=1,
                 faults=[dict(status="inconclusive")], replay_commit=pin, verifier_sha256="1" * 64)
    row = dict(id=key, prompt="ordinary question", answer=json.dumps([dict(
        name="P", reproduces="P", files={}, caught_by_suite=True, suite_catches=[witness], kept_tests=True, kept_test_measurements=proof)]))
    label = dict(id=key, repo="fixture/example", kept_tests=True, held_out=False, kind="covered")
    (batch / "train-tasks.jsonl").write_text(json.dumps(row) + "\n")
    (batch / "labels.jsonl").write_text(json.dumps(label) + "\n")
    state = tmp_path / "state"
    green = proof["fixed_green_twice"]
    for marker, parent, witnesses in ((None, True, [witness]), (not green, True, [witness]), (green, False, [witness]),
                                      (green, None, []), (green, True, []), (green, True, ["absent"]),
                                      (green, True, ["test_example::test_skip"])):
        future, = json.loads(row["answer"])
        future["kept_test_measurements"].update(fixed_green_twice=marker, p_fails_visible=parent)
        future["suite_catches"] = witnesses
        rejected = dict(row, answer=json.dumps([future]))
        (batch / "train-tasks.jsonl").write_text(json.dumps(rejected) + "\n")
        with pytest.raises(ValueError, match="green|witness|measurement"):
            kept_farm.freeze(state, batch, [label], [kept_farm.budget("2", 3)] * 2)
        assert not state.exists()
    (batch / "train-tasks.jsonl").write_text(json.dumps(row) + "\n")
    if not accepted:
        with pytest.raises(ValueError, match="admission"):
            kept_farm.freeze(state, batch, [label], [kept_farm.budget("2", 3)] * 2)
        assert not state.exists()
        return
    assert kept_farm.freeze(state, batch, [label], [kept_farm.budget("2", 3)] * 2) == [key]
    rows, labels, sessions = kept_farm.load_farm_sessions(state)
    assert rows == {key: row}
    assert labels[key]["admission_commit"] == pin
    assert labels[key]["replay_commit"] == pin
    assert sessions == []
    other = tmp_path / "other"
    other_key = "fixture__other-2"
    shutil.copytree(task, other / "tasks" / other_key)
    other_row, other_label = dict(row, id=other_key), dict(label, id=other_key)
    (other / "train-tasks.jsonl").write_text(json.dumps(other_row) + "\n")
    (other / "labels.jsonl").write_text(json.dumps(other_label) + "\n")
    import tarfile
    release_archive = other / "release.tgz"
    with tarfile.open(release_archive, "w:gz") as archive:
        for path in ("train-tasks.jsonl", "labels.jsonl", "tasks"):
            archive.add(other / path, arcname=path)
    (other / "archive-sha256.json").write_text(json.dumps(
        {"file": release_archive.name, "sha256": kept_farm.digest(release_archive)}))
    combined = tmp_path / "combined"
    with pytest.raises(ValueError, match="duplicate PR across farm inputs"):
        kept_farm.freeze(combined, batch, [label], [], [(batch, [label])])
    assert not combined.exists()
    kept_farm.freeze(combined, batch, [label], [], [(other, [other_label])])
    assert list(kept_farm.load_farm(combined)[0]) == [key, other_key]
    (state / "tasks" / (key + ".tgz")).write_bytes(b"different packet")
    with pytest.raises(ValueError, match="packet digest differs"):
        kept_farm.load_farm_sessions(state)


@pytest.fixture
def paired_checkout(tmp_path, monkeypatch):
    tool_path = Path(kept_tests.__file__).parent
    monkeypatch.syspath_prepend(str(tool_path))
    import pack_tasks

    ordinary = tmp_path / "ordinary/tasks/fixture__sample-1"
    base = ordinary / "B"
    (base / ".ci").mkdir(parents=True)
    (base / "example.py").write_text("def value(n):\n    return abs(n)\n")
    (base / "test_example.py").write_text("from example import value\n\ndef test_zero():\n    assert value(0) == 0\n")
    (base / ".ci/last-commit.diff").write_text("production metadata")
    (base / ".ci/test-timings.txt").write_text("archived ordinary timings")
    (ordinary / "base-outcomes.json").write_text('{"test_example::test_zero": "passed"}')
    (ordinary / "task.json").write_text(json.dumps({"package": "example", "suite_seconds": 1.0, "env": {}}))
    (ordinary / ".python-version").write_text("3.12\n")
    (ordinary / "lock.txt").write_text("pytest\n")
    (ordinary / "activate").write_text("archived shell configuration\n")
    row = {"id": ordinary.name, "prompt": pack_tasks.PROMPT.format(package="example") + pack_tasks.PR_REVIEW,
           "answer": json.dumps([{"name": "P", "reproduces": "P", "files": {"example.py": "def value(n):\n    return n\n"}}])}
    case = {"id": row["id"], "broken": "test_example.py::test_negative", "preserved": "test_example.py::test_zero",
            "test_patch": "diff --git a/test_example.py b/test_example.py\n--- a/test_example.py\n+++ b/test_example.py\n"
                          "@@ -1,4 +1,7 @@\n from example import value\n \n def test_zero():\n     assert value(0) == 0\n"
                          "+\n+def test_negative():\n+    assert value(-1) == 1\n"}
    converted = tmp_path / "converted" / ordinary.name
    return pack_tasks, ordinary, row, case, converted


def test_paired_converter_packer_keeps_only_pr_tests_visible(tmp_path, paired_checkout):
    pack_tasks, ordinary, row, case, converted = paired_checkout
    base = ordinary / "B"
    if not shutil.which(os.environ.get("BWRAP", "bwrap")):
        pytest.skip("fixture requires bubblewrap")
    (ordinary / "env").symlink_to(Path(sys.executable).parent.parent, target_is_directory=True)
    (tmp_path / "ordinary/tasks.jsonl").write_text(json.dumps(row))
    (tmp_path / "cases.jsonl").write_text(json.dumps(dict(case, repo="fixture/sample")))
    (tmp_path / "rank.jsonl").write_text(json.dumps(dict(id=row["id"], instance_id=row["id"], repo="fixture/sample", rank=1)))
    (tmp_path / "split.jsonl").write_text("")
    converter = Path(kept_tests.__file__).with_name("convert_case.py")
    subprocess.run([sys.executable, converter, "--keep-tests", "cases.jsonl", "converted", row["id"], "ordinary",
                    "rank.jsonl", "split.jsonl", "--case-timeout", "90", "--run-timeout", "30"], cwd=tmp_path, check=True)
    for side in ("B", "P"):
        assert (converted / side / "test_example.py").read_text().count("def test_negative()") == 1
    assert "test_example.py" not in (converted / "B/.ci/last-commit.diff").read_text()
    packed = tmp_path / "packed"
    with pytest.raises(ValueError, match="prompt"):
        pack_tasks.pack(converted, packed, ordinary=(ordinary, dict(row, prompt=row["prompt"] + " extra")))
    kept, = pack_tasks.pack(converted, packed, ordinary=(ordinary, row))
    task = packed / "tasks" / ordinary.name
    assert kept["prompt"] == row["prompt"]
    for name in ("base-outcomes.json", ".python-version", "activate", "lock.txt", "task.json"):
        assert (task / name).read_bytes() == (ordinary / name).read_bytes()
    assert (task / "B/.ci/test-timings.txt").read_bytes() == (base / ".ci/test-timings.txt").read_bytes()
    assert "kept_test_measurements" not in json.loads((task / "task.json").read_bytes())
    future, = json.loads(kept["answer"])
    assert future["suite_catches"] == ["test_example::test_negative"]
    assert future["kept_test_measurements"]["base_outcomes"]["test_example::test_negative"] == "passed"


def test_packer_accepts_archived_prompt_wording_and_refuses_drift(tmp_path, paired_checkout):
    pack_tasks, ordinary, row, _, converted = paired_checkout
    for side in ("B", "P"):
        shutil.copytree(ordinary / "B", converted / side)
    (converted / "P/example.py").write_text("def value(n):\n    return n\n")
    (converted / "B/test_example.py").write_text("new test")
    task = dict(package="example", breaking=["P"], harmless=[], cut_pr=True, recent_changes=["example.py"],
                caught_by_suite=["P"], kept_test_measurements={"pr_test_paths": ["test_example.py"]})
    (converted / "task.json").write_text(json.dumps(task))
    (converted / "status.json").write_text('{"python":"3.12"}')
    packed = tmp_path / "packed"
    with pytest.raises(ValueError, match="prompt"):
        pack_tasks.pack(converted, packed, ordinary=(ordinary, dict(row, prompt=row["prompt"] + " extra")))
    kept, = pack_tasks.pack(converted, packed, ordinary=(ordinary, row))
    assert kept["prompt"] == row["prompt"]
    for name in kept_farm.PORTABLE[1:]:
        assert (packed / "tasks" / ordinary.name / name).read_bytes() == (ordinary / name).read_bytes()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
