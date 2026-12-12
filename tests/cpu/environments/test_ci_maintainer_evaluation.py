import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import AsyncOpenAI

from ci_maintainer import eval as evaluation
from ci_maintainer import final_sample, modal_final, sweep_admission
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry


def test_eval_preflight_checks_the_loaded_request_path(monkeypatch, tmp_path):
    evaluation.require_checkout_runner()
    monkeypatch.setattr(evaluation.eval_runner, "tools_for_turn", lambda env, messages, tools: tools)
    with pytest.raises(SystemExit, match="turn 48"):
        evaluation.require_checkout_runner()
    monkeypatch.setattr(evaluation.eval_runner, "__file__", str(tmp_path / "eval_runner.py"))
    with pytest.raises(SystemExit, match="submission checkout first"):
        evaluation.score(["--model", "fixture", "--seed", "1", "--dataset", str(tmp_path / "absent.jsonl")])


def test_final_modal_launcher_has_one_private_volume(monkeypatch):
    modal = MagicMock()
    image = modal.Image.from_id.return_value
    image.add_local_dir.return_value = image.add_local_file.return_value = image
    worker = modal.App.return_value.function.return_value.return_value
    worker.remote.return_value = {"sessions": 96}
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setattr(sys, "argv", ["modal_final", "--volume", "fixture", "--base-url", "local",
                                      "--model", "model", "--seed", "11"])
    modal_final.main()
    modal.Volume.from_name.assert_called_once_with("fixture", create_if_missing=False)
    options = modal.App.return_value.function.call_args.kwargs
    assert options["volumes"] == {"/root/ci-final-release": modal.Volume.from_name.return_value}
    assert options["retries"] == 0 and options["timeout"] == 7200
    worker.remote.assert_called_once_with("model", "local", 11)


def test_private_mount_refuses_accessible_or_public_release(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="private mount"):
        modal_final.require_private_mount(tmp_path)
    runner = MagicMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(modal_final.subprocess, "run", runner)
    with pytest.raises(RuntimeError, match="sandbox user"):
        modal_final.require_private_mount(Path("/root/ci-final-release"))
    runner.return_value.returncode = 1
    modal_final.require_private_mount(Path("/root/ci-final-release"))
    assert runner.call_args.args[0][-3:] == ["test", "-x", "/root/ci-final-release"]


def cohort(kinds):
    rows = [{"id": str(n), "prompt": str(n), "answer": "[]"} for n in range(len(kinds))]
    labels = {
        r["id"]: {"category": k, "verified_for_assigned_category": True} for r, k in zip(rows, kinds, strict=True)
    }
    return rows, labels


def pin_release(tmp_path, monkeypatch, ids, kinds, checksum):
    receipt = tmp_path / "training-release.json"
    receipt.write_text(
        json.dumps(
            {
                "groups": {
                    "final": {
                        "dataset_sha256": checksum,
                        "admitted": len(ids),
                        "kinds": Counter(kinds),
                        "runner_kind": "modal-cpu",
                        "ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
                    }
                }
            }
        )
    )
    monkeypatch.setattr(sweep_admission, "EVALUATION_RELEASE", receipt)


async def test_model_http_body_pairs_every_turn_by_seed_and_pr():
    received = defaultdict(list)

    def respond(request):
        payload = json.loads(request.content)
        messages = payload["messages"]
        key = next(message["content"] for message in messages if message["role"] == "user")
        received[payload["model"], key].append(payload["seed"])
        first = messages[-1]["role"] == "user"
        message = {"role": "assistant", "content": "Done"}
        if first:
            message.update(
                content=None,
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}],
            )
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if first else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    registry = NativeToolRegistry().register(
        NativeTool(name="echo", description="echo", parameters=[], handler=lambda: "ok")
    )
    env = NativeToolUseEnvironment(tool_registry=registry)
    rows, labels = cohort(["needs_test", "covered"])
    async with AsyncOpenAI(
        base_url="http://fixture/v1",
        api_key="fixture",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        for model, seed, order in (("base", 7, rows), ("tuned", 7, rows[::-1]), ("next", 8, rows)):
            await evaluation.score_sessions(order, labels, seed, env, RolloutConfig(model_name=model), client)
    for key in labels:
        assert received["base", key] == received["tuned", key] == [evaluation.task_seed(7, key)] * 2
        assert received["next", key] == [evaluation.task_seed(8, key)] * 2
        assert received["next", key] != received["base", key]
    assert received["base", "0"] != received["base", "1"]


async def test_sixteen_slots_and_equal_pr_headline(monkeypatch):
    rows, labels = cohort(["needs_test"] * 16 + ["speed", "covered"])
    active = peak = 0
    saturated = asyncio.Event()

    async def episode(env, prompt, context, client, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 16:
            saturated.set()
        await saturated.wait()
        await asyncio.sleep(0)
        active -= 1
        grade = {"verdict": "covered", "reviewed_cover": False, "network_trace_missing": False}
        if context["id"] == "0":
            grade.update(verdict="catch", clean_caught={"P": True})
        if labels[context["id"]]["category"] == "speed":
            grade.update(
                verdict="no catch",
                speed=1,
                guards=[{"seconds_before": 9, "seconds_after": 1, "reason": None, "lost": []}],
            )
        return SimpleNamespace(episode_invalid=False, info={"grade": grade})

    monkeypatch.setattr(evaluation, "run_episode", episode)
    scores = await asyncio.wait_for(evaluation.score_sessions(rows, labels, 1, None, None, None), timeout=3)
    assert peak == evaluation.WORKERS == 16
    assert [scores[k]["credited_prs"] for k in ("needs_test", "covered")] == [1, 0]
    assert scores["macro_success"] == pytest.approx(1 / 18)
    assert scores["per_pr"]["16"]["verified_speedups"] == 1


@pytest.mark.parametrize("host_error", [True, False])
async def test_session_timeout_counts_as_zero_only_at_deadline(monkeypatch, host_error):
    rows, labels = cohort(["needs_test", "speed", "covered"])
    cancelled = []

    async def episode(env, prompt, context, client, **kwargs):
        if context["id"] == "0":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(context["id"])
        if context["id"] == "1" and host_error:
            raise TimeoutError("fixture connection timeout")
        return SimpleNamespace(
            episode_invalid=False,
            info={"grade": {"verdict": "covered", "reviewed_cover": True, "network_trace_missing": False}},
        )

    assert evaluation.SESSION_SECONDS == 1500
    contract = evaluation.TrainingContract.load(str(evaluation.ROOT / evaluation.RECIPE))
    assert contract.async_config.episode_timeout == evaluation.SESSION_SECONDS
    monkeypatch.setattr(evaluation, "SESSION_SECONDS", 0.05)
    monkeypatch.setattr(evaluation, "run_episode", episode)
    scores = await evaluation.score_sessions(rows, labels, 12, None, None, None)
    assert cancelled == ["0"]
    assert scores["needs_test"]["timed_out"] == 1
    assert scores["needs_test"]["scored_prs"] == 2 - int(host_error)
    assert scores["needs_test"]["unscored_sessions"] == int(host_error)
    assert scores["needs_test"]["success"] == 0
    assert scores["covered"]["credited_prs"] == 1
    assert scores["macro_success"] == pytest.approx(1 / 3)


def test_deadline_ends_blocking_subprocess_even_before_start_marker(tmp_path):
    sandbox = object.__new__(evaluation.EvaluationSandbox)
    sandbox.network_trace = None
    marker = os.pipe()
    started = time.monotonic()
    token = evaluation.session_deadline.set(started + 0.15)
    try:
        _, _, status, timed_out = sandbox._run_in_new_session(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=30,
            started=marker,
            stdin="",
            cwd=str(tmp_path),
            env={},
        )
        assert timed_out and status < 0 and time.monotonic() - started < 3
    finally:
        evaluation.session_deadline.reset(token)
        for fd in marker:
            os.close(fd)


def test_infrastructure_failure_counts_in_the_exam_denominator():
    _, labels = cohort(["needs_test", "needs_test", "covered"])
    catch = {"verdict": "catch", "clean_caught": {"P": True}}
    scores = evaluation.exam_scores({"0": [catch], "1": [None], "2": [None]}, labels)
    assert scores["needs_test"]["success"] == 0.5
    assert scores["covered"]["unscored_sessions"] == 1
    assert scores["covered"]["success"] == 0
    assert scores["macro_success"] == pytest.approx(1 / 3)


def test_repeated_attempts_share_the_pr_weight():
    _, labels = cohort(["needs_test", "needs_test", "covered"])
    catch = {"verdict": "catch", "clean_caught": {"P": True}}
    miss = {"verdict": "no catch"}
    scores = evaluation.exam_scores({"0": [catch, catch, miss], "1": [None], "2": [miss]}, labels)
    assert scores["needs_test"]["success"] == pytest.approx(1 / 3)
    assert scores["needs_test"]["credited_prs"] == pytest.approx(2 / 3)
    assert scores["macro_success"] == pytest.approx(2 / 9)


def test_combined_roster_only_adds_frozen_exam_prs(monkeypatch):
    first, labels = cohort(["needs_test", "covered", "covered"])
    parts = {"final": (first[:1], {"0": labels["0"]}, "first"),
             "grpo": (first[1:], {"1": labels["1"], "2": labels["2"]}, "second")}

    def load(path, stages):
        assert path in stages
        return parts[path]

    monkeypatch.setattr(evaluation, "evaluation_data", load)
    monkeypatch.setattr(evaluation, "practice_groups", lambda ids: {"train": ["1"], "exam": ["2"]})
    data, selected, digest = evaluation.load_test_roster("final", "grpo")
    assert [r["id"] for r in data] == ["0", "2"]
    assert set(selected) == {"0", "2"} and digest not in {"first", "second"}
    parts["final"] = (first[2:], {"2": labels["2"]}, "third")
    with pytest.raises(ValueError, match="Duplicate PR"):
        evaluation.load_test_roster("final", "grpo")


@pytest.mark.skipif(os.geteuid() != 0, reason="requires dropped UID")
def test_answers_are_private_from_session_uid():
    import tempfile
    import subprocess

    with tempfile.TemporaryDirectory() as root:
        os.chmod(root, 0o755)
        answers = Path(root) / "answers.jsonl"
        answers.write_text("fixture")
        answers.chmod(0o644)
        with pytest.raises(SystemExit, match="root-owned"):
            evaluation.require_private_answers(answers)
        answers.chmod(0o600)
        evaluation.require_private_answers(answers)
        probe = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
                                "test", "-r", str(answers)])
        assert probe.returncode == 1
        os.chown(answers, 65534, 65534)
        with pytest.raises(SystemExit, match="root-owned"):
            evaluation.require_private_answers(answers)


def test_sample_preparation_is_stable_and_reads_only_metadata(tmp_path, monkeypatch, capsys):
    keys = [f"private-fixture-{i}" for i in range(30)]
    index = {
        key: {"stage": "final", "category": final_sample.CATEGORIES[i % 3], "archive": "fixture"}
        for i, key in enumerate(keys)
    }
    packets = tmp_path / "packets"
    packets.mkdir()
    (packets / "index.json").write_text(json.dumps(index))
    manifest = tmp_path / "final-tasks.sweep.json"
    meta = {"stage": "final", "runner_kind": "modal-cpu", "network": "monitored", "dataset_sha256": "fixture"}
    pin_release(tmp_path, monkeypatch, keys, (item["category"] for item in index.values()), "fixture")
    manifest.write_text(json.dumps(dict(meta, ids=keys)))
    first = final_sample.sample(tmp_path)
    manifest.write_text(json.dumps(dict(meta, ids=keys[::-1])))
    with pytest.raises(ValueError, match="versioned release"):
        final_sample.sample(tmp_path)
    manifest.write_text(json.dumps(dict(meta, ids=keys)))
    (packets / "index.json").write_text(json.dumps(dict(reversed(index.items()))))
    assert first == final_sample.sample(tmp_path)
    assert final_sample.main(["prepare", "--release", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "selected": 10,
        "by_kind": {"needs_test": 6, "speed": 2, "covered": 2},
    }
    (tmp_path / "final-tasks.jsonl").write_bytes(b"wrong frozen bytes")
    with pytest.raises(ValueError, match="dataset differs"):
        final_sample.sample(tmp_path, verify_data=True)
    manifest.write_text(json.dumps(dict(meta, ids=keys, stage="sft")))
    with pytest.raises(ValueError, match="final roster"):
        final_sample.sample(tmp_path)


def test_scripted_sample_retries_and_releases_only_counts(tmp_path):
    attempts = Counter()
    controls = [{"row": {"id": name}, "category": "speed"} for name in ("recovered", "miss", "expired")]

    def check(control, tasks, timeout, network):
        assert (tasks, timeout, network) == (tmp_path, 600, "monitored")
        key = control["row"]["id"]
        attempts[key] += 1
        if key == "expired":
            raise TimeoutError("private detail")
        return {"passed": key == "recovered" and attempts[key] == 2, "details": "private detail"}

    result = final_sample.scripted_counts(controls, tmp_path, check)
    assert attempts == {"recovered": 2, "miss": 2, "expired": 2}
    assert result["speed"] == {
        "passed": 1,
        "failed_check": 1,
        "check_error": 0,
        "timed_out": 1,
        "failed_attempts": 5,
        "timeout_attempts": 2,
    }
    assert "private" not in json.dumps(result) and "expired" not in json.dumps(result)


@pytest.mark.parametrize("timeout", [True, False])
def test_score_command_verifies_roster_pins_recipe_and_emits_one_aggregate(tmp_path, monkeypatch, capsys, timeout):
    rows, labels = cohort(["needs_test", "speed", "covered", "covered"])
    dataset, index = tmp_path / "tasks.jsonl", tmp_path / "labels.jsonl"
    dataset.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows))
    dataset.chmod(0o600)
    if os.geteuid() != 0:
        monkeypatch.setattr(evaluation, "require_private_answers", lambda path: None)
    checksum = hashlib.sha256(dataset.read_bytes()).hexdigest()
    pin_release(tmp_path, monkeypatch, list(labels), (label["category"] for label in labels.values()), checksum)
    dataset.with_suffix(".sweep.json").write_text(
        json.dumps(
            {
                "stage": "final",
                "runner_kind": "modal-cpu",
                "network": "monitored",
                "dataset_sha256": checksum,
                "ids": list(labels),
            }
        )
    )
    index.write_text("".join(json.dumps(dict(value, id=key)) + "\n" for key, value in labels.items()))
    monkeypatch.setattr(evaluation, "LABELS", index)
    monkeypatch.setattr(evaluation, "install_strace", lambda: None)
    monkeypatch.setattr(
        evaluation.EvaluationSandbox, "__init__", lambda self, **kw: setattr(self, "network", kw["network"])
    )

    async def score_fixture(data, kinds, seed, env, rollout, client):
        assert data == rows and set(kinds) == set(labels) and seed == 3
        assert isinstance(env, evaluation.MaintainerEnvironment)
        assert (env.network, env.reasoning_effort, env.max_turns, env.tasks_root) == (
            "monitored",
            "low",
            48,
            str(tmp_path),
        )
        assert "You have 48 turns" in env.system_prompt
        assert (
            rollout.model_name,
            rollout.episode_timeout,
            rollout.max_tokens,
            rollout.temperature,
            rollout.top_p,
        ) == ("fixture", 1500, 8192, 1.0, 0.95)
        scores = evaluation.exam_scores(
            {
                "0": [{"verdict": "catch", "clean_caught": {"P": True}}],
                "1": [{"verdict": "no change"}],
                "2": [{"verdict": "covered", "reviewed_cover": False}],
                "3": [{"verdict": "timed_out"} if timeout else None],
            },
            kinds,
        )
        assert scores["macro_success"] == 0.25
        scores["per_pr"] = {"0": {"tests_added": 1, "verified_speedups": 0}}
        return scores

    monkeypatch.setattr(evaluation, "score_sessions", score_fixture)
    assert (
        evaluation.score(
            ["--dataset", str(dataset), "--tasks-root", str(tmp_path), "--receipts-dir", str(tmp_path / "private"), "--model", "fixture", "--seed", "3"]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["dataset_sha256"] == checksum and report["sessions"] == 4 and report["workers"] == 16
    assert report["seed"] == 3 and report["complete"] == timeout
    assert report["headline"] == 0.25
    assert [report["by_kind"][kind]["success"] for kind in ("needs_test", "covered")] == [0.5, 0]
    assert report["per_pr"]["0"] == {"tests_added": 1, "verified_speedups": 0}


def test_modal_worker_builds_partial_cohort_checks_survivors_and_returns_no_names(tmp_path, monkeypatch):
    remote = tmp_path / "trial"
    mount, output = remote / "input", remote / "out"
    for part in ("controls", "tasks"):
        (mount / part).mkdir(parents=True)
    selected = []
    for key, kind in (("private-one", "speed"), ("private-two", "covered")):
        path = mount / "tasks" / (key + ".tgz")
        path.write_bytes(b"fixture")
        selected.append((key, kind, final_sample.digest(path)))
        (mount / "controls" / (key + ".json")).write_text(
            json.dumps({"row": {"id": key}, "category": kind, "stage": "final"})
        )
    monkeypatch.setattr(final_sample, "REMOTE", str(remote))
    monkeypatch.setattr(final_sample, "require_private_mount", lambda path: path == mount or pytest.fail("wrong mount"))
    monkeypatch.setattr(final_sample, "MOUNT", mount)
    monkeypatch.setattr(final_sample, "OUTPUT", output)
    checked = []

    def prepare(plan, source, *, require_all):
        assert not require_all and source == remote / "source"
        assert [row["id"] for row in plan["tasks"]] == ["private-one", "private-two"]
        (output / "setup.json").write_text(json.dumps({"built": 1, "failed": {"private-two": "TimeoutExpired"}}))
        return tmp_path

    def check(item, root, timeout, network):
        checked.append((item["row"]["id"], root, timeout, network))
        return {"passed": True}

    staged = str(remote / "source/fixture.py")
    modules = {
        "ci_maintainer.known_answers": SimpleNamespace(__file__=staged, check_control=check),
        "halo": SimpleNamespace(__file__=staged),
        "ci_maintainer.network": SimpleNamespace(install_strace=lambda: None),
        "repair_snapshot": SimpleNamespace(install=lambda: None),
    }
    monkeypatch.setattr(final_sample, "import_module", modules.__getitem__)
    monkeypatch.setattr(final_sample, "prepare_visible", prepare)
    result = final_sample.measure(selected)
    assert checked == [("private-one", tmp_path, 600, "monitored")]
    assert result["host_errors"] == 0 and result["checked"] == result["built"] == result["build_timeouts"] == 1
    assert result["by_kind"]["speed"]["passed"] == 1 and "private" not in json.dumps(result)


def test_modal_stages_working_checkout_and_only_selected_packets(tmp_path, monkeypatch):
    sdk = MagicMock()
    image = sdk.Image.from_id.return_value
    image.add_local_dir.return_value = image.add_local_file.return_value = image
    app = sdk.App.return_value
    worker = app.function.return_value.return_value
    modules = {"modal": sdk, "ci_maintainer.final_sample": final_sample}
    monkeypatch.setattr(final_sample, "import_module", modules.__getitem__)
    selected = [("private-one", "speed", "hash")]
    assert final_sample.run(tmp_path, selected) is worker.remote.return_value
    options = app.function.call_args.kwargs
    assert options["env"]["PYTHONPATH"].split(":")[0] == "/root/trial/source"
    assert options["max_containers"] == 1 and "gpu" not in options
    app.function.return_value.assert_called_once_with(final_sample.measure)
    worker.remote.assert_called_once_with(selected)
    src, destination = image.add_local_dir.call_args.args
    assert src.resolve() == evaluation.ROOT / "halo" and destination == "/root/trial/source/halo"
    mounts = {dest: path for (path, dest), _ in image.add_local_file.call_args_list}
    assert (
        mounts["/root/trial/source/ci_maintainer/collection/prepare.py"]
        == evaluation.ROOT / "ci_maintainer/collection/prepare.py"
    )
    assert {dest for dest in mounts if "/input/" in dest} == {
        "/root/trial/input/tasks/private-one.tgz",
        "/root/trial/input/controls/private-one.json",
    }


async def test_judges_score_closed_edit_after_session_deadline(monkeypatch):
    rows, labels = cohort(["needs_test", "covered"])
    async def episode(env, prompt, context, client, **kwargs):
        return SimpleNamespace(episode_invalid=False, info={"tests": {"test_it.py": "example"},
                               "grade": {"verdict": "no catch", "network_trace_missing": False}})
    def judge(env, key, futures, tests, grade, deadline):
        assert key == "1" and tests == {"test_it.py": "example"}
        assert deadline == evaluation.session_deadline.get()
        return dict(grade, verdict="catch", covered_edit={"status": "incremental catch"},
                    clean_caught={"benchmark": True})
    monkeypatch.setattr(evaluation, "run_episode", episode)
    monkeypatch.setattr(evaluation, "check_closed", judge)
    scores = await evaluation.score_sessions(rows, labels, 0, None, None, None)
    assert scores["covered"]["credited_prs"] == 1 and scores["macro_success"] == 0.5


def test_grade_input_survives_timeout_without_task_answer(tmp_path):
    from ci_maintainer import environment
    path = tmp_path / "private" / "closed.json"
    with pytest.raises(TimeoutError), environment.preserve_grading_input(path):
        snapshot = environment._grading_checkpoint.get()
        snapshot(id="case", messages=[{"role":"assistant", "content":"done"}])
        snapshot(tests={"test_a.py": "def test_it(): pass"})
        raise TimeoutError
    result = json.loads(path.read_bytes())
    assert result["messages"][0]["content"] == "done" and result["tests"] and "answer" not in result
    assert (path.stat().st_mode & 0o077) == 0


async def test_collector_preserves_closing_transcript_if_grader_times_out(tmp_path, monkeypatch):
    import gzip
    from ci_maintainer import environment
    from ci_maintainer.collection import runner

    monkeypatch.setattr(runner.protocol, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "bind_episode_effort", lambda *args, **kwargs: None)
    async def timeout(*args, **kwargs):
        trajectory = SimpleNamespace(info={environment.CONTEXT_KEY: {"id": "p"}},
                                     messages=[SimpleNamespace(to_dict=lambda **kw: {"role":"assistant","content":"done"})])
        environment.checkpoint_messages(trajectory)
        environment._grading_checkpoint.get()(tests={"test_a.py": "pass"})
        raise TimeoutError
    monkeypatch.setattr(runner, "play_episode", timeout)
    plan = dict(commit="pin", runner_kind="hf-job", collector_sha256="sha", check="C", sweep={"stage":"sft"})
    item = dict(id="p", session_id="s", seed=1, kind="covered", archive_sha256="packet")
    rollout = SimpleNamespace(max_tokens=8192, max_thinking_tokens=None, max_episode_tokens=None,
                              max_answer_tokens=None, episode_timeout=30)
    await runner.trial_episode(plan, item, {"answer":"[]", "prompt":"Review"}, "arm", rollout, None,
                               None, [], tmp_path, None, None, [])
    with gzip.open(tmp_path / "arm/s.json.gz") as stream:
        saved = json.load(stream)
    assert not saved["scored"] and saved["error_type"] == "TimeoutError"
    assert saved["messages"][-1]["content"] == "done" and saved["info"]["tests"] == {"test_a.py":"pass"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
