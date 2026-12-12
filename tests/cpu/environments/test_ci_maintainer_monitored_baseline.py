import json
import os
import shutil
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest

from tests.common.sample_tree import spelled

NEEDS_TRACER = pytest.mark.skipif(
    os.geteuid() != 0 or not shutil.which("strace"), reason="baseline replay requires root and strace"
)

SCOPE = {
    "pytest_args": ["-q", "-p", "no:cacheprovider", "--continue-on-collection-errors", "tests"],
    "source": "fixture",
}
TEST = """import os
from pathlib import Path

def test_original():
    assert os.getuid() != 0
    assert os.environ["TZ"] == "UTC"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["http_proxy"] == "http://127.0.0.1:9"
    assert not Path("main.sh").exists()
    Path("replay-only").touch(exist_ok=False)
"""
NODE = spelled("$tests.test_sample::test_original")


def make_task(tmp_path, code=TEST, expected=None):
    task = tmp_path / "demo"
    tests = task / "B/tests"
    tests.mkdir(parents=True)
    (tests / "test_sample.py").write_text(code)
    (task / "task.json").write_text("{}")
    (task / "base-outcomes.json").write_text(json.dumps({NODE: "passed"} if expected is None else expected))
    (task / "env").symlink_to(sys.prefix, target_is_directory=True)
    for path in (tmp_path, *tmp_path.parents[:2]):
        path.chmod(0o755)
    return task


@NEEDS_TRACER
def test_recorded_suite_runs_as_unprivileged_once_on_a_copy(tmp_path):
    baseline = import_module("ci_maintainer.monitored_baseline")
    task = make_task(tmp_path)
    result = baseline.check_case(task, SCOPE, timeout=20)
    assert result["status"] == "passed"
    assert result["exact_archive_match"] and result["network_trace_missing"] is False
    assert result["network_use"] == [] and result["observed_tests"] == 1
    assert not (task / "B/replay-only").exists()
    assert json.loads((task / "base-outcomes.json").read_text()) == {NODE: "passed"}


@NEEDS_TRACER
def test_added_removed_and_changed_outcomes_report_source_path(tmp_path):
    baseline = import_module("ci_maintainer.monitored_baseline")
    task = make_task(
        tmp_path,
        TEST + "\ndef test_added():\n    pass\n",
        {NODE: "skipped", spelled("$tests.test_sample::test_removed"): "passed"},
    )
    result = baseline.check_case(task, SCOPE, timeout=20)
    assert result["status"] == "mismatch"
    assert not result["exact_archive_match"] and result["network_use"] == []
    changes = {row["test_id"]: (row["path"], row["expected"], row["observed"]) for row in result["mismatches"]}
    assert changes == {
        spelled("$tests.test_sample::test_added"): (spelled("$tests/test_sample.py"), None, "passed"),
        NODE: (spelled("$tests/test_sample.py"), "skipped", "passed"),
        spelled("$tests.test_sample::test_removed"): (spelled("$tests/test_sample.py"), "passed", None),
    }


@NEEDS_TRACER
def test_connection_rejects_an_exact_match(tmp_path):
    baseline = import_module("ci_maintainer.monitored_baseline")
    code = (
        TEST
        + """
    import socket
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b"lo")
        probe.settimeout(0.1)
        probe.connect_ex(("1.1.1.1", 9))
"""
    )
    result = baseline.check_case(make_task(tmp_path, code), SCOPE, timeout=20)
    assert result["status"] == "outbound" and result["exact_archive_match"]
    assert result["network_trace_missing"] is False and result["network_use"] == ["1.1.1.1"]


def test_missing_runtime_is_not_reported_as_outbound(tmp_path):
    baseline = import_module("ci_maintainer.monitored_baseline")
    result = baseline.check_case(tmp_path / "missing", SCOPE, timeout=20)
    assert result["status"] == "missing_runtime"
    assert result["network_use"] == [] and result["network_trace_missing"] is None
    assert "env/bin/python" in result["reason"]


def test_admission_artifact_filters_original_rows_and_binds_actual_dataset(tmp_path, monkeypatch):
    baseline = import_module("ci_maintainer.monitored_baseline")
    source = tmp_path / "grpo-tasks.jsonl"
    source.write_text('{"id":"eligible","prompt":"Keep this."}\n{"id":"blocked","prompt":"Drop this."}\n'
                      '{"id":"owkin__PyDESeq2-356","prompt":"Slow guard."}\n')
    rows = baseline.read_dataset(source)
    passed = {
        "id": "eligible",
        "status": "passed",
        "exact_archive_match": True,
        "network_use": [],
        "network_trace_missing": False,
    }
    failed = dict(passed, id="blocked", status="outbound", network_use=["192.0.2.1"])
    output = tmp_path / "gate"
    output.mkdir()
    held = dict(passed, id="owkin__PyDESeq2-356")
    reports = [passed, failed, held]
    assert baseline.admitted(held)
    baseline.write_admission(output, rows, reports)
    dataset = output / "grpo-monitored-tasks.jsonl"
    assert dataset.read_text() == '{"id":"eligible","prompt":"Keep this."}\n'
    before_hold = tmp_path / "before-hold"
    before_hold.mkdir()
    with monkeypatch.context() as prior:
        prior.setattr(baseline, "runnable_in_group", lambda *_: True)
        baseline.write_admission(before_hold, rows, reports)
    with pytest.raises(ValueError, match="differ from the admitted baseline cases"):
        baseline.verify_admission([before_hold / baseline.DATASET])
    train = import_module("ci_maintainer.train")
    isolated = SimpleNamespace(environment_type="ci_maintainer", environment_kwargs={"network": "isolated"})
    with pytest.raises(ValueError, match="GRPO guard cost hold.*PyDESeq2-356"):
        train.configure_trainer(object, isolated, None, None, dataset=[str(source)])
    assert train.configure_trainer(object, isolated, None, None, dataset=str(dataset)) is object
    installed = []
    dataset.with_suffix('.sweep.json').write_text(json.dumps(dict(
        stage='grpo', runner_kind='hf-job', ids=['eligible'], dataset_sha256=baseline.replay.sha(dataset))))
    monkeypatch.setattr(train, "install_strace", lambda: installed.append(True))
    env = SimpleNamespace(environment_type="ci_maintainer", environment_kwargs={"network": "monitored"})
    rollouts = SimpleNamespace(enable_prefetch=False)
    settings = SimpleNamespace(
        do_eval=False,
        eval_on_start=False,
        eval_strategy="no",
        steps_per_generation=4,
        gradient_accumulation_steps=4,
        num_iterations=1,
    )
    assert train.configure_trainer(object, env, rollouts, settings, dataset=[str(dataset)]) is not object
    assert installed == [True]
    with pytest.raises(ValueError, match="grpo-monitored-tasks.jsonl"):
        train.configure_trainer(object, env, rollouts, settings, dataset=[str(source)])
    dataset.write_text(source.read_text())
    with pytest.raises(ValueError, match="SHA-256"):
        train.configure_trainer(object, env, rollouts, settings, dataset=[str(dataset)])
    assert installed == [True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
