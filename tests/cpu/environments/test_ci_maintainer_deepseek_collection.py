import asyncio
import gzip
import hashlib
import json
import os
import sys
import tarfile
import time
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from ci_maintainer import deepseek_collection as collection
from ci_maintainer.collection import baseline, hosts, protocol, receipts
from ci_maintainer.choice_split import choice_kind
from tests.common.sample_tree import spelled


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(protocol.encoded(value))


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(protocol.encoded(r) for r in rows))


def test_extra_covered_wave_only_uses_selected_training_cases(release):
    tasks, _, _, _ = collection.schedule(release, "full")
    labels = {r["id"]: r for r in protocol.read_rows(release / "entrants/index.jsonl")}
    held = {labels["sft-12"]["repo"]}
    cases = collection.extra_covered(tasks, ["sft-13", "check-0", "moved"], labels, held)
    assert [(k, group[0]["id"]) for k, group in cases.items()] == [
        ("sft", "sft-13"), ("check", "check-0"), ("reassigned", "moved")]
    assert all(group[0]["attempt"] == 5 for group in cases.values())
    for ids in ([], ["moved", "moved"], ["practice-only"], ["sft-12"], ["check-1"]):
        with pytest.raises(ValueError):
            collection.extra_covered(tasks, ids, labels, held)


@pytest.fixture
def release(tmp_path, monkeypatch):
    from ci_maintainer.collection import practice as split
    packets = {}
    labels = []
    cohort = []
    versioned = {"groups": {}}
    for stage, kinds in (("sft", ["speed"] * 12 + ["covered"] * 18 + ["needs_test"]),
                         ("check", ["covered", "needs_test"])):
        tasks = []
        for i, kind in enumerate(kinds):
            key = f"{stage}-{i}"
            row = {"id": key, "prompt": "visible", "answer": "[]"}
            tasks.append(row)
            labels.append({"id": key, "repo": f"owner/{key}", "group": stage, "held_out": False, "category": kind,
                               "verified_for_assigned_category": True})
            packet = tmp_path / f"release/packets/tasks/{key}.tgz"
            packet.parent.mkdir(parents=True, exist_ok=True)
            packet.write_bytes(key.encode())
            packets[key] = {"stage": stage, "category": kind, "archive": protocol.digest(packet)}
            save(tmp_path / f"release/packets/controls/{key}.json", {"row": row, "stage": stage, "category": kind})
            if stage == "sft" and kind != "needs_test":
                cohort.append({"id": key, "seed": protocol.arm_seed("C", "cohort"), "kind": kind,
                                   "archive_sha256": packets[key]["archive"]})
        frozen = tmp_path / f"release/{stage}-tasks.jsonl"
        lines(frozen, tasks)
        save(frozen.with_suffix(".sweep.json"), {"commit": ("f" if stage == "sft" else "a") * 40, "ids": [r["id"] for r in tasks],
             "stage": stage, "runner_kind": collection.HOSTS[stage], "network": "monitored", "dataset_sha256": protocol.digest(frozen)})
        versioned["groups"]["sft" if stage == "sft" else "sft_former_check"] = {
            "manifest": frozen.name, "runner_kind": collection.HOSTS[stage], "admitted": len(tasks),
            "dataset_sha256": protocol.digest(frozen), "kinds": {k: kinds.count(k) for k in set(kinds)}}
    practice = tmp_path / "release/grpo-monitored-tasks.jsonl"
    lines(practice, [{"id": "practice-only"}, {"id": "moved", "prompt": "visible", "answer": "[]"}])
    save(tmp_path / "split.json", {"train": ["moved"], "exam": ["practice-only"]})
    monkeypatch.setattr(split, "SPLIT", tmp_path / "split.json")
    labels.append(dict(id="moved", repo="owner/moved", group="grpo", held_out=False, category="covered", verified_for_assigned_category=True))
    packet = tmp_path / "release/packets/tasks/moved.tgz"
    packet.write_bytes(b"fixture")
    packets["moved"] = dict(stage="grpo", category="covered", archive=protocol.digest(packet))
    save(tmp_path / "release/packets/controls/moved.json", dict(stage="grpo", category="covered", row=protocol.read_rows(practice)[1]))
    save(practice.with_suffix(".sweep.json"), {"stage": "grpo", "commit": "b" * 40, "ids": ["practice-only", "moved"], "runner_kind": "hf-job",
                                              "network": "monitored", "dataset_sha256": protocol.digest(practice)})
    versioned["groups"]["grpo"] = {"manifest": practice.name, "admitted": 2, "dataset_sha256": protocol.digest(practice)}
    save(tmp_path / "release/training-release.json", versioned)
    save(tmp_path / "ci_maintainer/tasks/training-release.json", versioned)
    lines(tmp_path / "entrants/index.jsonl", labels)
    save(tmp_path / "release/packets/index.json", packets)
    save(tmp_path / "validation-repos.json", {"repos": []})
    save(tmp_path / "trials/check-c/startup2/plan.json", {"check": "C", "arms": ["deepseek"], "tasks": cohort})
    save(tmp_path / "baseten-one-turn.json", {"passed": True, "requested": protocol.NEBIUS, "returned": protocol.NEBIUS,
         "thinking_field": "reasoning_content", "thinking_characters": 340, "estimated_usd": 0.00151536})
    jobs = []
    for i, attempt in enumerate(("check-c", "check-c/startup2")):
        save(tmp_path / f"trials/{attempt}/cpu.job.json", {"id": str(i)})
        jobs.append({"id": str(i), "seconds": (30, 135)[i], "status": ("ERROR", "COMPLETED")[i],
                         "per_hour": 1, "category": "stronger_provider_cpu"})
    save(tmp_path / "release/billing.json", {"hf_jobs": jobs, "nebius_usage_with_preflight": 0.02464592})
    save(tmp_path / "trials/check-c/startup2/results/nebius-spend.json",
         {"unresolved_requests": 0, "committed_upper_usd": 0.02313056})
    return tmp_path


def test_full_counts_matching_trial_inside_quotas(release):
    trial, _, _, cohort = collection.schedule(release, "trial")
    full, _, sweep, credited = collection.schedule(release, "full")
    assert credited == trial["sft"] == cohort
    assert len(cohort) == 30 and len(full["sft"]) == 19 and len(full["check"]) == 3
    assert {case["kind"] for cases in full.values() for case in cases} == {"needs_test", "covered"}
    assert [(s["id"], s["attempt"]) for s in full["reassigned"]] == [("moved", 0), ("moved", 1)]
    all_slots = cohort + full["sft"] + full["check"] + full["reassigned"]
    assert all(s["id"] != "practice-only" for s in all_slots)
    assert len({(s["id"], s["seed"]) for s in all_slots}) == len(all_slots)
    assert all(sum(s["id"] == row["id"] for s in all_slots) == collection.REPEATS[choice_kind(row["kind"])] for row in all_slots)
    assert {k: v["runner_kind"] for k, v in sweep.items()} == collection.HOSTS
    budget = collection.trial_budget(release)
    assert budget["nebius_cap_nusd"] == 11_975_354_080 and budget["timeout_seconds"] == 114 * 60
    assert budget["compute_cap_nusd"] + 4 * hosts.HF_MINUTE_NUSD <= 2_000_000_000


def test_trial_ignores_check_and_rejects_membership_drift(release, monkeypatch):
    original = Path.read_bytes
    def read(path):
        if "check-tasks" in path.name or "final" in path.name:
            pytest.fail("trial opened held data")
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    collection.schedule(release, "trial")
    path = release / "trials/check-c/startup2/plan.json"
    plan = receipts.read(path)
    plan["tasks"][0]["id"] = "check-0"
    save(path, plan)
    with pytest.raises(ValueError, match="outside the approved trial"):
        collection.schedule(release, "trial")


def test_trial_requires_a_frozen_practice_list(release):
    tasks, _, sweeps, trial = collection.schedule(release, "trial")
    practice = release / "release/grpo-monitored-tasks.jsonl"
    lines(practice, [{"id": "different-task"}])
    with pytest.raises(ValueError, match="known-answer sweep"):
        collection.verify_release(release, release, sweeps, tasks, trial, "trial")


def test_visible_packet_tamper_rejected_before_dispatch(release):
    tasks, rows, sweeps, _ = collection.schedule(release, "trial")
    (release / "release/packets/tasks/sft-0.tgz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="visible archive"):
        collection.worker_plan(release, collection.REPO, "sft", "trial", tasks["sft"], rows, sweeps["sft"], {})


def test_worker_plan_uses_committed_runtime_and_a_separate_admission_pin(release, monkeypatch):
    repaired = {"sft-12": b"repaired archive"}
    tasks, rows, sweeps, trial = collection.schedule(release, "full", repaired=repaired)
    monkeypatch.setattr(collection, "grader_commit", lambda repo, sweep: sweep["commit"])
    monkeypatch.setattr(collection, "runtime_commit", lambda repo, admission: "e" * 40)
    monkeypatch.setattr(collection.subprocess, "check_output", lambda cmd: cmd[-1].encode())
    plan, files = collection.worker_plan(release, release, "sft", "full", tasks["sft"], rows, sweeps["sft"], {},
                                         repaired=repaired)
    assert plan["commit"] == "e" * 40 and plan["admission_commit"] == sweeps["sft"]["commit"]
    assert files["runner.py"] == f"{plan['commit']}:ci_maintainer/collection/runner.py".encode()
    original = next(case for case in trial if case["id"] == "sft-12")
    planned = [case for case in plan["tasks"] if case["id"] == "sft-12"]
    assert len(planned) == 1 and planned[0]["original_archive_sha256"] == original["archive_sha256"]
    assert files["tasks/sft-12.tgz"] == repaired["sft-12"]


def test_legacy_trial_migration_uses_the_original_base_without_rewriting_receipts(tmp_path, monkeypatch):
    from ci_maintainer import sft_rows

    key = "p"
    base = tmp_path / "release/packets/tasks/p.tgz"
    base.parent.mkdir(parents=True)
    with tarfile.open(base, "w:gz") as archive:
        for path in ("B/tests/test_guard.py", "P/tests/test_future.py"):
            member = tarfile.TarInfo(path)
            member.size = 1
            archive.addfile(member, BytesIO(b"x"))
    messages = [{"role": "assistant", "content": "test_guard"}]
    grade = {"verdict": "no change", "train_reward": 0}
    entry = dict(id=key, seed=7, grade=grade, kind="covered", messages=messages,
                 E1_sft_training_admitted=True, E2_frozen_harness=True, E4_closed_naturally=True,
                 E5_no_flagged_network=True)
    trial = {key: dict(seed=7, archive_sha256=protocol.digest(base))}
    rows = {key: {"answer": "[{}]"}}

    def rescore(report, transcript, futures, base_files):
        assert report == grade and transcript == messages
        assert futures == [{}] and base_files == {spelled("$tests/test_guard.py")}
        return {"verdict": "covered", "reviewed_cover": True, "train_reward": 1}

    monkeypatch.setattr(sft_rows, "rescore_transcript_grade", rescore)
    migrated = collection.migrated_trial_session(entry, tmp_path, rows, trial)
    assert migrated["own_kind_credit"] and migrated["rows_session_eligible"]
    assert migrated["grade"]["reviewed_cover"] and entry["grade"] == grade
    former_speed = collection.migrated_trial_session(dict(entry, kind="speed"), tmp_path, rows, trial)
    assert former_speed["kind"] == "needs_test" and not former_speed["own_kind_credit"]
    assert protocol.digest(base) == trial[key]["archive_sha256"]
    current = dict(entry, admission_commit="current")
    assert collection.migrated_trial_session(current, tmp_path, rows, trial) is current


def test_pulled_round_one_review_rescores_prior_credit(tmp_path):
    key = "example"
    calls = [("read_file", {"path": "src/public.py"}, "def public(): pass"),
             ("run_bash_command", {"command": spelled("python -m pytest $tests/test_api.py -q 2>&1 | tail -20")},
              "1 passed in 0.1s")]
    messages = []
    for i, (name, args, reply) in enumerate(calls):
        messages.extend([dict(role="assistant", tool_calls=[dict(id=str(i), function=dict(name=name, arguments=json.dumps(args)))]),
                         dict(role="tool", tool_call_id=str(i), content=reply)])
    messages.append(dict(role="assistant", content="test_public covers this change."))
    row = dict(id=key, kind="covered", messages=messages, grade=dict(verdict="covered", train_reward=0),
               E1_sft_training_admitted=True, E2_frozen_harness=True, E4_closed_naturally=True, E5_no_flagged_network=True)
    futures = [dict(reproduces=True, caught_by_suite=True, suite_catches=[spelled("$tests.test_api::test_public")], files={"src/public.py": ""})]
    updated = collection.migrated_trial_session(row, tmp_path, {key: {"answer": json.dumps(futures)}}, {})
    assert updated["own_kind_credit"] and updated["grade"]["train_reward"] == 1
    assert row["grade"]["train_reward"] == 0
    assert not collection.migrated_trial_session(dict(updated, messages=[]), tmp_path,
                                                 {key: {"answer": json.dumps(futures)}}, {})["own_kind_credit"]
    assert updated["own_kind_credit"]


def test_dry_cli_has_no_provider_dependencies(release, monkeypatch, capsys):
    for name in ("modal", "huggingface_hub", "dotenv"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(collection, "grader_commit", lambda repo, sweep: sweep["commit"])
    monkeypatch.setattr(collection, "runtime_commit", lambda repo, admission: admission)
    monkeypatch.setattr(collection, "REPO", release)
    monkeypatch.setattr(collection.subprocess, "check_output", lambda *a, **kw: b"frozen template")
    monkeypatch.setattr(baseline, "repaired_archives", lambda _: {})
    for phase in ("trial", "full"):
        monkeypatch.setattr(sys, "argv", ["deepseek_collection", phase, "--root", str(release)])
        collection.main()
        result = json.loads(capsys.readouterr().out)
        assert result["player"] == protocol.NEBIUS and result["trial_sessions"] == 30
        if phase == "full":
            assert result["total_sessions"] == 54 and result["hosts"]["modal-cpu"]["nebius_cap_nusd"] is None
    monkeypatch.setattr(sys, "argv", ["deepseek_collection", "full", "--root", str(release), "--launch"])
    with pytest.raises(ValueError, match="terminal HF job receipt"):
        collection.main()
    assert not (release / "deepseek-collection").exists()


def test_only_correction_requests_with_tools_ask_for_one_call():
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    today = {"model": protocol.NEBIUS, "messages": [], "tools": tools, "tool_choice": "auto", "reasoning_effort": "low",
             "max_completion_tokens": 8, "service_tier": "default", "store": False, "extra_body": {"seed": 1}}
    assert json.dumps(protocol.nebius_body([], tools, 8, 1)) == json.dumps(today)
    assert protocol.nebius_body([], tools, 8, 1, True) == dict(today, parallel_tool_calls=False)
    untooled = {k: v for k, v in today.items() if k not in ("tools", "tool_choice")}
    assert json.dumps(protocol.nebius_body([], None, 8, 1, True)) == json.dumps(untooled)


def run_provider_turn(tmp_path, responses):
    class Client:
        async def post(self, path, *, json, timeout):
            assert path == "/v1/chat/completions" and json["model"] == protocol.NEBIUS and timeout == 10
            reply = next(responses)
            return SimpleNamespace(is_success=True, headers={}, json=lambda: reply)
    def parse(reply, limits):
        choice = reply["choices"][0]
        return SimpleNamespace(reasoning=choice["message"].get("reasoning_content") or "",
                               finish_reason=choice["finish_reason"], tokens=reply["usage"]["completion_tokens"],
                               tool_calls=choice["message"].get("tool_calls", []))
    limits = SimpleNamespace(max_tokens=32, request_timeout=10)
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    async def turn(trace):
        return await protocol.provider_turn(Client(), [], [], limits, 0, budget, "slot/1", trace, parse)
    return budget, turn


def reply(thinking, calls, finish="stop"):
    return {"model": protocol.NEBIUS, "service_tier": "default", "usage": {"prompt_tokens": 31, "completion_tokens": 7},
                "choices": [{"finish_reason": finish, "message": {"reasoning_content": thinking, "tool_calls": calls}}]}


def test_missing_tool_reasoning_is_kept_and_next_request_runs(tmp_path):
    action = [{"id": "call-1", "function": {"name": "list_files", "arguments": "{}"}}]
    responses = iter([reply(None, action, "tool_calls"), reply("done", [])])
    budget, turn = run_provider_turn(tmp_path, responses)
    first, second = {}, {}
    assert asyncio.run(turn(first)).tool_calls == action
    assert first["reasoning_status"] == "missing_tool_call" and first["raw_thinking"] == {"reasoning_content": None}
    assert not budget.stopped
    asyncio.run(turn(second))
    assert second["reasoning_status"] == "present" and budget.new_id == 2 and not budget.held


@pytest.mark.parametrize("fault", ["model", "tier", "usage", "body"])
def test_invalid_provider_reply_only_ends_its_session(tmp_path, fault):
    data = reply("thought", [])
    if fault == "model":
        data["model"] = "wrong-model"
    if fault == "tier":
        data["service_tier"] = "other"
    if fault == "usage":
        data["usage"].pop("prompt_tokens")
    if fault == "body":
        data = []
    budget, turn = run_provider_turn(tmp_path, iter([data, reply("ok", [])]))
    trace = {}
    with pytest.raises((protocol.RequestError, ValueError)):
        asyncio.run(turn(trace))
    assert not budget.held and not budget.stopped
    assert budget.unknown_nusd == protocol.request_bound(32)
    assert asyncio.run(turn({})).finish_reason == "stop"
    assert protocol.NebiusBudget(budget.path).stats() == budget.stats()


def test_unreadable_json_keeps_the_next_session_runnable(tmp_path):
    responses = iter([httpx.Response(200, content=b"truncated"), httpx.Response(200, json=reply("ok", []))])
    async def post(*args, **kwargs):
        return next(responses)
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    limits = SimpleNamespace(max_tokens=32, request_timeout=1)
    client = SimpleNamespace(post=post)
    with pytest.raises(ValueError):
        asyncio.run(protocol.provider_turn(client, [], [], limits, 1, budget, "a/1", {}, None))
    gen = SimpleNamespace(reasoning="", finish_reason="stop", tokens=7, tool_calls=[])
    assert asyncio.run(protocol.provider_turn(client, [], [], limits, 1, budget, "b/1", {}, lambda *_: gen)) is gen
    assert budget.unknown_nusd == protocol.request_bound(32) and not budget.held


@pytest.mark.parametrize(("status", "header", "expected"), [
    (529, "3600", 10), (529, "10", 10), (529, "3", 3), (529, "0", 0), (529, "", 1),
    (429, "3600", 3600), (429, "3", 3), (429, "", 60)])
def test_provider_retry_wait(status, header, expected):
    assert protocol.ProviderHTTPError(status, [], header, {}).retry_after == expected


@pytest.mark.parametrize("failure", ["connect", "rate", "busy", "read", "overload", "zero_usage", "billed_error"])
def test_transient_retry_is_bounded_and_audited(tmp_path, failure):
    attempts = []
    async def post(path, *, json, timeout):
        attempts.append(json)
        if len(attempts) == 1:
            if failure == "connect":
                raise httpx.ConnectError("offline")
            if failure == "read":
                raise httpx.ReadTimeout("lost response")
            status = {"rate": 429, "busy": 529}.get(failure, 503)
            data = {}
            if failure in {"zero_usage", "billed_error"}:
                data["usage"] = {"prompt_tokens": 0 if failure == "zero_usage" else 12, "completion_tokens": 0}
            if failure == "billed_error":
                data["model"] = protocol.NEBIUS
            return httpx.Response(status, headers={"retry-after": "0"}, json=data)
        return httpx.Response(200, json=reply("ok", []))

    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    limits = SimpleNamespace(max_tokens=32, request_timeout=1)
    trace = {}
    gen = SimpleNamespace(reasoning="", finish_reason="stop", tokens=7, tool_calls=[])
    assert asyncio.run(protocol.provider_turn(SimpleNamespace(post=post), [], [], limits, 1, budget,
                                              "slot/1", trace, lambda *_: gen)) is gen
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert trace["retry_of"] == 1 and trace["ledger_request"] == 2
    assert not budget.held
    assert budget.unknown_nusd == (protocol.request_bound(32) if failure in {"read", "overload"} else 0)
    accrued = 12 * protocol.INPUT_RATE if failure == "billed_error" else 0
    assert budget.settled == protocol.usage_cost(reply("ok", [])["usage"], 32) + accrued
    assert protocol.NebiusBudget(budget.path).stats() == budget.stats()


@pytest.mark.parametrize("http_error", [False, True])
def test_transport_failure_keeps_cost_bound_and_other_session_can_finish(tmp_path, http_error):
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    class Client:
        async def post(self, *args, **kwargs):
            if http_error:
                return httpx.Response(503, headers={"retry-after": "0"}, json={})
            raise TimeoutError("no reply")
    limits = SimpleNamespace(max_tokens=32, request_timeout=1)
    with pytest.raises((protocol.RequestError, TimeoutError)):
        asyncio.run(protocol.provider_turn(Client(), [], [], limits, 1, budget, "session-a/1", {}, None))
    assert not budget.stopped and not budget.held and budget.unknown_nusd == 2 * protocol.request_bound(32)
    serial = asyncio.run(budget.reserve("session-b/1", 32))
    asyncio.run(budget.settle(serial, {"prompt_tokens": 10, "completion_tokens": 3}, 32))
    assert budget.settled > 0 and budget.committed == budget.settled + 2 * protocol.request_bound(32)
    assert protocol.NebiusBudget(budget.path).stats() == budget.stats()
    budget.cap = budget.committed
    with pytest.raises(protocol.BudgetStop):
        asyncio.run(asyncio.wait_for(budget.reserve("session-c/1", 32), 0.5))


@pytest.mark.parametrize(("failures", "billed"), [(2, False), (4, False), (5, False), (2, True)])
def test_repeated_overload_retries_identical_request_with_accounted_reservations(tmp_path, monkeypatch, failures, billed):
    calls, sleeps = [], []
    async def sleep(seconds):
        sleeps.append(seconds)
    async def post(path, *, json, timeout):
        calls.append(json)
        if len(calls) <= failures:
            data = {"model": protocol.NEBIUS, "usage": {"prompt_tokens": 10, "completion_tokens": 0}} if billed else {}
            return httpx.Response(529, headers={"retry-after": "1"}, json=data)
        return httpx.Response(200, json=reply("ok", []))
    monkeypatch.setattr(protocol.asyncio, "sleep", sleep)
    monkeypatch.setattr(protocol.random, "uniform", lambda low, high: high)
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl", cap=protocol.request_bound(32) + 100_000)
    limits = SimpleNamespace(max_tokens=32, request_timeout=1)
    trace = {}
    gen = SimpleNamespace(reasoning="", finish_reason="stop", tokens=7, tool_calls=[])
    turn = protocol.provider_turn(SimpleNamespace(post=post), [], [], limits, 177, budget, "slot/1", trace, lambda *_: gen)
    success = not billed and failures <= protocol.OVERLOAD_RETRIES
    if success:
        assert asyncio.run(turn) is gen
    else:
        with pytest.raises(protocol.ProviderHTTPError, match="HTTP 529"):
            asyncio.run(turn)
    assert len(calls) == (2 if billed else min(failures + 1, 5))
    assert all(body == calls[0] for body in calls)
    assert sleeps == ([1] if billed else [2, 4, 8, 10][:len(calls)-1])
    assert [*trace.get("earlier_retries", []), trace["retry_of"], trace["ledger_request"]] == list(range(1, len(calls) + 1))
    expected = (protocol.usage_cost(reply("ok", [])["usage"], 32) if success else
                len(calls) * 10 * protocol.INPUT_RATE if billed else 0)
    assert not budget.held and budget.settled == budget.committed == expected
    assert protocol.NebiusBudget(budget.path, cap=budget.cap).stats() == budget.stats()


@pytest.mark.parametrize(("header", "wait"), [({}, 60), ({"retry-after": "30"}, 30)])
def test_rate_limit_retries_until_it_clears_and_releases_each_refusal(tmp_path, monkeypatch, header, wait):
    calls, sleeps = [], []
    async def sleep(seconds):
        sleeps.append(seconds)
    async def post(path, *, json, timeout):
        calls.append(json)
        if len(calls) <= 6:
            return httpx.Response(429, headers=header, json={})
        return httpx.Response(200, json=reply("ok", []))
    monkeypatch.setattr(protocol.asyncio, "sleep", sleep)
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    limits = SimpleNamespace(max_tokens=32, request_timeout=1)
    trace = {}
    gen = SimpleNamespace(reasoning="", finish_reason="stop", tokens=7, tool_calls=[])
    assert asyncio.run(protocol.provider_turn(SimpleNamespace(post=post), [], [], limits, 1, budget,
                                              "slot/1", trace, lambda *_: gen)) is gen
    assert len(calls) == 7 and all(body == calls[0] for body in calls) and sleeps == [wait] * 6
    assert [*trace["earlier_retries"], trace["retry_of"], trace["ledger_request"]] == list(range(1, 8))
    released = [row["reason"] for row in protocol.read_rows(budget.path) if row["event"] == "release"]
    assert released == ["http_429"] * 6 and not budget.held
    assert budget.settled == budget.committed == protocol.usage_cost(reply("ok", [])["usage"], 32)


def test_requests_wait_for_room_under_the_reported_token_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "TOKEN_WINDOW_SECONDS", 0.5)
    sent = []
    async def post(path, *, json, timeout):
        sent.append(time.monotonic())
        return httpx.Response(200, headers={"x-ratelimit-limit-tokens": "100"}, json=reply("ok", []))
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    limits = SimpleNamespace(max_tokens=32, request_timeout=1)
    gen = SimpleNamespace(reasoning="", finish_reason="stop", tokens=7, tool_calls=[])
    async def turn(key, prompt_tokens):
        await protocol.provider_turn(SimpleNamespace(post=post), [], [], limits, 1, budget, key, {}, lambda *_: gen,
                                     False, prompt_tokens)
    async def sessions():
        await turn("a/1", 0)
        await turn("b/1", 40)
        await turn("a/2", 31)
    asyncio.run(sessions())
    assert budget.token_limit == 100
    assert sent[1] - sent[0] < 0.4 and sent[2] - sent[0] > 0.45

    in_flight = protocol.NebiusBudget(tmp_path / "in-flight.jsonl")
    in_flight.token_limit = 100
    async def refused():
        first = await in_flight.reserve("c/1", 32, 80)
        waiter = asyncio.create_task(in_flight.reserve("d/1", 32, 20))
        await asyncio.sleep(0.1)
        assert not waiter.done()
        await in_flight.release(first, "http_429")
        await asyncio.wait_for(waiter, 0.1)
    asyncio.run(refused())


def trial_receipts(root, retries=0, rejections=1):
    tasks, _, sweeps, _ = collection.schedule(root, "trial")
    cases, sweep = tasks["sft"], sweeps["sft"]
    state = root / "deepseek-collection/trial-sft"
    results = state / "results"
    (results / "deepseek").mkdir(parents=True)
    plan = dict(phase="trial", model=protocol.NEBIUS, runner_kind="hf-job", tasks=cases, sweep=sweep,
                commit=sweep["commit"], collector_sha256="worker", group="trial", **collection.trial_budget(root))
    save(state / "plan.json", plan)
    save(state / "job.json", {"id": "job", "group": "trial", "minute_nusd": hosts.HF_MINUTE_NUSD})
    save(state / "meter.json", {"id": "job", "group": "trial", "status": "COMPLETED", "started_at": "2026-12-08T00:00:00+00:00",
         "finished_at": "2026-12-08T00:20:01+00:00", "minute_nusd": hosts.HF_MINUTE_NUSD})
    budget = protocol.NebiusBudget(results / "nebius-ledger.jsonl", plan["nebius_cap_nusd"])
    usage = {"prompt_tokens": 12001, "completion_tokens": 125}
    for index, case in enumerate(cases):
        key = case["session_id"] + "/1"
        retry = {}
        if index < retries:
            previous = []
            for _ in range(rejections):
                first = asyncio.run(budget.reserve(key, 8192))
                asyncio.run(budget.release(first, "http_529"))
                previous.append(first)
            retry["retry_of"] = previous[-1]
            if len(previous) > 1:
                retry["earlier_retries"] = previous[:-1]
        serial = asyncio.run(budget.reserve(key, 8192))
        asyncio.run(budget.settle(serial, usage, 8192))
        entry = dict(**case, commit=plan["commit"], collector_sha256="worker", source=protocol.NEBIUS,
                     model=protocol.NEBIUS, runner_kind="hf-job", network="monitored", admission_stage="sft",
                     scored=True, reasoning_valid=True, request_failures=0, blocked_requests=0,
                     turn_stats=[{"turn": 1, "max_tokens": 8192, "usage": usage, "request_dispatched": True, "ledger_request": serial,
                         "provider_model": protocol.NEBIUS, "provider_tool_calls": 1, "reasoning_present": False,
                         "reasoning_status": "missing_tool_call", **retry}])
        (results / "deepseek" / (case["session_id"] + ".json.gz")).write_bytes(gzip.compress(protocol.encoded(entry)))
    summary = {"valid": True, "scheduled": 30, "started": 30, "scored": 30, "failed_requests": 0, "blocked_requests": 0,
                   "provider_budget": budget.stats()}
    save(results / "deepseek.summary.json", summary)
    save(results / "completed.json", {"commit": plan["commit"], "group": "trial", "valid": True, "arms": {"deepseek": summary}})
    save(results / "nebius-spend.json", budget.stats())
    return state, cases, sweep, usage


@pytest.mark.parametrize(("stage", "sessions"), [("sft", 25), ("check", 11), ("reassigned", 16)])
def test_topup_can_keep_four_requests_in_flight_until_its_dispatch_cutoff(tmp_path, stage, sessions):
    measured = dict(sessions=30, nebius_nusd=3_156_163_360, hf_compute_nusd=766_682_000)
    original = collection.full_budget(measured, sessions, stage)
    capped = collection.full_budget(measured, sessions, stage, topup=True)
    bound = protocol.request_bound(8192)
    cutoff = original["nebius_cap_nusd"]
    assert capped["nebius_cap_nusd"] == cutoff + 4 * bound
    assert capped["nebius_dispatch_cutoff_nusd"] == cutoff
    assert collection.full_budget(measured, 1, stage, topup=True)["nebius_cap_nusd"] == collection.full_budget(measured, 1, stage)["nebius_cap_nusd"] + bound
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl", capped["nebius_cap_nusd"], dispatch_cutoff=cutoff)
    budget.settled = cutoff - 1
    async def check():
        serials = await asyncio.wait_for(asyncio.gather(*(budget.reserve(f"slot/{i}", 8192) for i in range(4))), 1)
        assert budget.committed == budget.cap - 1
        waiter = asyncio.create_task(budget.reserve("queued", 8192))
        await asyncio.sleep(0)
        assert not waiter.done()
        await budget.settle(serials[0], {"prompt_tokens": 1, "completion_tokens": 0}, 8192)
        with pytest.raises(protocol.BudgetStop, match="dispatch cutoff"):
            await asyncio.wait_for(waiter, 1)
        await budget.release(serials[1], "http_529")
        with pytest.raises(protocol.BudgetStop, match="dispatch cutoff"):
            await budget.reserve("retry", 8192)
        for serial in serials[2:]:
            await budget.settle(serial, {"prompt_tokens": 1, "completion_tokens": 0}, 8192)
    asyncio.run(check())
    assert not budget.held and budget.stats()["dispatch_cutoff_reached"] and budget.new_id == 4


@pytest.mark.parametrize(("stage", "minutes"), [("sft", 80), ("reassigned", 60), ("check", 50)])
def test_covered_topup_uses_fixed_host_time_and_prices_it(stage, minutes):
    measured = dict(sessions=30, nebius_nusd=3_156_163_360, hf_compute_nusd=766_682_000)
    for count in (1, 25):
        plan = collection.full_budget(measured, count, stage, topup=True)
        assert plan["timeout_seconds"] == minutes * 60
        if stage == "check":
            assert plan["nonpreemptible"]
            assert plan["compute_cap_nusd"] == (50 * 60 + hosts.MODAL_OVERHEAD_SECONDS) * 3 * hosts.MODAL_SECOND_NUSD
        else:
            assert plan["compute_cap_nusd"] == minutes * hosts.HF_MINUTE_NUSD


@pytest.mark.parametrize("unknown", [False, True])
def test_topup_stops_at_exact_cutoff_including_unsettled_charges(tmp_path, unknown):
    path = tmp_path / "ledger.jsonl"
    usage = {"prompt_tokens": 2, "completion_tokens": 3}
    bound = protocol.request_bound(8192)
    cutoff = bound if unknown else protocol.usage_cost(usage, 8192)
    budget = protocol.NebiusBudget(path, cutoff + 4 * bound, dispatch_cutoff=cutoff)
    serial = asyncio.run(budget.reserve("slot/1", 8192))
    if unknown:
        asyncio.run(budget.unknown(serial))
    else:
        asyncio.run(budget.settle(serial, usage, 8192))
    assert budget.committed == cutoff
    restored = protocol.NebiusBudget(path, budget.cap, dispatch_cutoff=cutoff)
    assert restored.stats() == budget.stats()
    with pytest.raises(protocol.BudgetStop, match="dispatch cutoff"):
        asyncio.run(restored.reserve("slot/2", 8192))


def test_observed_cost_and_distinct_session_export(release):
    state, cases, sweep, usage = trial_receipts(release)
    measurement = receipts.measured_trial(state, cases, sweep, required=True)
    assert measurement["nebius_nusd"] == 30 * protocol.usage_cost(usage, 8192)
    assert measurement["hf_minutes"] == 21 and measurement["hf_compute_nusd"] == 21 * hosts.HF_MINUTE_NUSD
    hf = collection.full_budget(measurement, 134, "sft")
    modal = collection.full_budget(measurement, 111, "check")
    assert hf["nebius_cap_nusd"] + modal["nebius_cap_nusd"] == pytest.approx(1.3 * 245 * protocol.usage_cost(usage, 8192), abs=2)
    assert hf["timeout_seconds"] // 60 * hosts.HF_MINUTE_NUSD <= hf["compute_cap_nusd"]
    assert (modal["timeout_seconds"] + hosts.MODAL_OVERHEAD_SECONDS) * hosts.MODAL_SECOND_NUSD <= modal["compute_cap_nusd"]
    output = release / "all.jsonl"
    assert receipts.export_sessions(output, [(state, cases)]) == 30
    assert len(protocol.read_rows(output)) == 30
    with pytest.raises(ValueError, match="duplicate session"):
        receipts.export_sessions(release / "duplicate.jsonl", [(state, cases), (state, cases)])
    assert not (release / "duplicate.jsonl").exists()


def test_topup_export_accepts_reordering_only(release):
    state, cases, _, _ = trial_receipts(release)
    path = state / "plan.json"
    plan = receipts.read(path)
    save(path, dict(plan, phase="topup"))
    reordered = list(reversed(cases))
    output = release / "topup.jsonl"
    assert receipts.export_sessions(output, [(state, reordered)]) == len(cases)
    assert [r["session_id"] for r in protocol.read_rows(output)] == [c["session_id"] for c in cases]
    for invalid in (reordered[:-1], [*reordered[:-1], reordered[0]],
                    [dict(reordered[0], attempt=99), *reordered[1:]]):
        with pytest.raises(ValueError, match="invalid collection contract"):
            list(receipts.archives(state, invalid))
    duplicate = [*cases, cases[0]]
    save(path, dict(plan, phase="topup", tasks=duplicate))
    with pytest.raises(ValueError, match="invalid collection contract"):
        list(receipts.archives(state, duplicate))
    save(path, plan)
    with pytest.raises(ValueError, match="invalid collection contract"):
        list(receipts.archives(state, reordered))


def test_two_runtime_pins_export_together_but_cannot_be_substituted(release):
    state, cases, _, _ = trial_receipts(release)
    groups = []
    for i, pin in enumerate(("a" * 40, "b" * 40)):
        other = release / str(i)
        case = cases[i]
        folder = other / "results/deepseek"
        folder.mkdir(parents=True)
        plan = receipts.read(state / "plan.json")
        save(other / "plan.json", dict(plan, commit=pin, admission_commit=plan["commit"], tasks=[case]))
        name = case["session_id"] + ".json.gz"
        entry = json.loads(gzip.decompress((state / "results/deepseek" / name).read_bytes()))
        (folder / name).write_bytes(gzip.compress(protocol.encoded(dict(entry, commit=pin, admission_commit=plan["commit"]))))
        groups.append((other, [case]))
    path = release / "both.jsonl"
    assert receipts.export_sessions(path, groups) == 2
    assert [row["commit"] for row in protocol.read_rows(path)] == ["a" * 40, "b" * 40]
    save(other / "plan.json", dict(receipts.read(other / "plan.json"), commit="a" * 40))
    with pytest.raises(ValueError, match="differs from its plan"):
        receipts.export_sessions(release / "mismatch.jsonl", groups)


def test_old_provider_marker_does_not_poison_valid_archives(release, capsys):
    state, cases, sweep, _ = trial_receipts(release)
    save(state / "results/provider-invalid.json", {"serial": 31})
    assert receipts.export_sessions(state / "sessions.jsonl", [(state, cases)]) == 30
    path = state / "results/deepseek" / (cases[-1]["session_id"] + ".json.gz")
    entry = json.loads(gzip.decompress(path.read_bytes()))
    entry["turn_stats"][0]["provider_model"] = "other"
    path.write_bytes(gzip.compress(protocol.encoded(entry)))
    assert receipts.export_sessions(state / "others.jsonl", [(state, cases)]) == 29
    assert cases[-1]["session_id"] in capsys.readouterr().err
    with pytest.raises(ValueError, match="provider"):
        receipts.measured_trial(state, cases, sweep, required=True)


@pytest.mark.parametrize("rejections", [1, 4])
def test_rejected_requests_leave_all_thirty_receipts_eligible(release, rejections):
    state, cases, sweep, usage = trial_receipts(release, retries=4, rejections=rejections)
    measured = receipts.measured_trial(state, cases, sweep, required=True)
    assert measured["nebius_nusd"] == 30 * protocol.usage_cost(usage, 8192)
    assert measured["nebius_unknown_max_nusd"] == 0
    assert receipts.export_sessions(state / "all.jsonl", [(state, cases)]) == 30
    path = state / "results/deepseek" / (cases[0]["session_id"] + ".json.gz")
    entry = json.loads(gzip.decompress(path.read_bytes()))
    entry["turn_stats"][0].pop("retry_of")
    path.write_bytes(gzip.compress(protocol.encoded(entry)))
    with pytest.raises(ValueError, match="reservation mismatch"):
        receipts.measured_trial(state, cases, sweep, required=True)


def test_timeout_uses_host_runtime_and_accounts_for_teardown(release):
    state, cases, sweep, _ = trial_receipts(release)
    meter = state / "meter.json"
    data = dict(receipts.read(meter), status="TIMEOUT", finished_at="2026-12-08T01:55:01+00:00")
    save(meter, dict(data, running_seconds=114 * 60 + 1))
    measured = receipts.measured_trial(state, cases, sweep, required=True)
    assert measured["hf_minutes"] == 115 and measured["hf_wall_seconds"] == 115 * 60 + 1
    save(meter, dict(data, finished_at="2026-12-08T01:54:01+00:00"))
    assert receipts.measured_trial(state, cases, sweep, required=True)["hf_minutes"] == 115
    save(meter, dict(data, running_seconds=115 * 60 + 1))
    with pytest.raises(ValueError, match="cap"):
        receipts.measured_trial(state, cases, sweep, required=True)


@pytest.mark.parametrize("change", ["invalid", "wrong_job", "missing_archive", "unsettled", "mismatched_tokens"])
def test_invalid_trial_cannot_supply_full_budget(release, change):
    state, cases, sweep, _ = trial_receipts(release)
    results = state / "results"
    if change == "invalid":
        path = results / "completed.json"
        save(path, {**receipts.read(path), "valid": False})
    elif change == "wrong_job":
        path = state / "meter.json"
        save(path, {**receipts.read(path), "id": "another-job"})
    elif change == "missing_archive":
        path = results / "deepseek" / (cases[0]["session_id"] + ".json.gz")
        path.rename(path.with_suffix(".incomplete"))
    else:
        path = results / "nebius-ledger.jsonl"
        ledger = protocol.read_rows(path)
        if change == "mismatched_tokens":
            ledger[-1]["usage"]["prompt_tokens"] -= 1
        else:
            ledger = ledger[:-1]
        lines(path, ledger)
    with pytest.raises(ValueError):
        receipts.measured_trial(state, cases, sweep, required=True)


@pytest.mark.parametrize("scored", [26, 27, 30])
@pytest.mark.parametrize("timed_out", [False, True])
def test_partial_trial_exports_and_gate_uses_grades(release, scored, timed_out):
    state, cases, sweep, _ = trial_receipts(release)
    results = state / "results"
    for case in cases[scored:]:
        path = results / "deepseek" / (case["session_id"] + ".json.gz")
        if timed_out:
            path.rename(path.with_suffix(".partial"))
        else:
            entry = json.loads(gzip.decompress(path.read_bytes()))
            entry.update(scored=False, request_failures=1)
            path.write_bytes(gzip.compress(protocol.encoded(entry)))
    summary = results / "deepseek.summary.json"
    complete = results / "completed.json"
    if timed_out:
        summary.rename(summary.with_suffix(".partial"))
        complete.rename(complete.with_suffix(".partial"))
        (results / "nebius-spend.json").rename(results / "spend.partial")
        meter = state / "meter.json"
        save(meter, dict(receipts.read(meter), status="ERROR", timed_out=True))
    else:
        counts = dict(receipts.read(summary), valid=scored >= 27, scored=scored, failed_requests=30-scored)
        save(summary, counts)
        save(complete, dict(receipts.read(complete), valid=counts["valid"], arms={"deepseek": counts}))
    assert receipts.export_sessions(state / "export.jsonl", [(state, cases)]) == scored
    if scored >= 27:
        assert receipts.measured_trial(state, cases, sweep, required=True)["sessions"] == scored
    else:
        with pytest.raises(ValueError, match="27 required"):
            receipts.measured_trial(state, cases, sweep, required=True)


def test_hf_submission_uses_one_bounded_cpu_job(tmp_path, monkeypatch):
    hf = MagicMock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf)
    monkeypatch.setattr(hosts, "credentials", lambda repo: {"HF_TOKEN": "fixture-hf", "BASETEN_API_KEY": "fixture-b"})
    api = hf.HfApi.return_value
    api.bucket_info.return_value.private = True
    api.list_jobs.return_value = []
    api.list_jobs_hardware.return_value = [SimpleNamespace(name="cpu-xl", accelerator=None, unit_label="minute",
                                                          unit_cost_micro_usd=16667)]
    api.run_job.return_value.id = "fixture-job"
    plan = {"group": "trial", "runner_kind": "hf-job", "nebius_cap_nusd": 123, "timeout_seconds": 6900}
    hosts.launch(tmp_path, tmp_path, "private", plan, {"plan.json": b"fixture"})
    args = api.run_job.call_args.kwargs
    assert args["attempts"] == 1 and args["timeout"] == "115m" and args["flavor"] == "cpu-xl"
    assert args["command"] == ["bash", "-ec", hosts.COMMAND] and args["env"] == {"TZ": "UTC"}
    assert args["secrets"] == {"BASETEN_API_KEY": "fixture-b", "HF_TOKEN": "fixture-hf"}
    assert receipts.read(tmp_path / "job.json")["minute_nusd"] == hosts.HF_MINUTE_NUSD
    with pytest.raises(ValueError, match="submission"):
        hosts.launch(tmp_path, tmp_path, "private", plan, {})
    api.run_job.assert_called_once()


@pytest.mark.parametrize("phase", ["full", "topup"])
def test_modal_submission_uses_prior_hf_secret_and_single_worker(tmp_path, monkeypatch, phase):
    modal = MagicMock()
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setattr(hosts, "credentials", lambda repo: {"BASETEN_API_KEY": "fixture-b"})
    app = modal.App.return_value
    app.app_id = "fixture-app"
    worker = app.function.return_value.return_value
    worker.spawn.return_value.object_id = "fixture-call"
    measured = dict(sessions=30, nebius_nusd=3_156_163_360, hf_compute_nusd=766_682_000)
    plan = {"group": f"{phase}-check", "runner_kind": "modal-cpu",
            **collection.full_budget(measured, 11, "check", topup=phase == "topup")}
    hosts.launch(tmp_path, tmp_path, "unused", plan, {"plan.json": b"fixture"})
    config = app.function.call_args.kwargs
    assert config["max_containers"] == 1 and config["retries"] == 0
    assert config["timeout"] == (3000 if phase == "topup" else 1277)
    assert config.get("nonpreemptible", False) is (phase == "topup")
    assert config["cpu"] == (16, 16) and config["memory"] == (24576, 32768)
    modal.Secret.from_name.assert_called_once_with("huggingface-secret")
    modal.Secret.from_dict.assert_called_once_with({"BASETEN_API_KEY": "fixture-b"})
    worker.spawn.assert_called_once_with(plan["group"], hosts.COMMAND)



def test_wrong_modal_python_fails_before_remote_access_or_claim(tmp_path, monkeypatch):
    modal = MagicMock()
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setattr(sys, "version_info", (3, 11))
    with pytest.raises(ValueError, match="local Python 3.12"):
        hosts.launch_modal(tmp_path, {}, {}, {})
    assert not (tmp_path / "submission.json").exists()
    assert not modal.mock_calls


@pytest.mark.parametrize("status", ["FAILURE", "SUCCESS", "TIMEOUT", "PENDING", "wrong_call", "download_error"])
def test_modal_pull_receipt_requires_terminal_call_and_all_archives(tmp_path, monkeypatch, status):
    job = dict(group="full-check", id="fc-original", volume="group-volume")
    save(tmp_path / "job.json", job)
    save(tmp_path / "plan.json", dict(group=job["group"], runner_kind="modal-cpu"))
    modal = MagicMock()
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "modal.volume", SimpleNamespace(FileEntryType=SimpleNamespace(FILE="file")))
    node = SimpleNamespace(function_call_id=job["id"] if status != "wrong_call" else "fc-other",
                           status=SimpleNamespace(name="FAILURE" if status in {"wrong_call", "download_error"} else status))
    modal.FunctionCall.from_id.return_value.get_call_graph.return_value = [node]
    volume = modal.Volume.from_name.return_value
    volume.iterdir.return_value = [SimpleNamespace(path="out/deepseek/a.json.gz", type="file")]
    if status == "download_error":
        volume.read_file_into_fileobj.side_effect = OSError("interrupted pull")
    if status in {"PENDING", "wrong_call", "download_error"}:
        with pytest.raises((ValueError, OSError)):
            hosts.pull(tmp_path, None, None)
        assert not (tmp_path / "meter.json").exists()
        return
    hosts.pull(tmp_path, None, None)
    assert receipts.read(tmp_path / "meter.json")["status"] == status
    assert hosts.terminal_modal_pull(tmp_path)
    save(tmp_path / "job.json", dict(job, id="fc-other"))
    assert not hosts.terminal_modal_pull(tmp_path)


def test_topup_handles_terminal_unscored_attempts():
    from ci_maintainer.collection.topup import decisions
    cases = [{"id": k, "kind": "covered", "attempt": 1} for k in ("a", "b", "c", "d", "e")]
    attempts = {"a": {0: None, 1: (True, True)}, "b": {0: (False, True), 1: None},
                "c": {0: None, 1: (False, False)}, "d": {0: None, 1: None}, "e": {0: None}}
    selected, report = decisions({"sft": cases}, attempts)
    assert selected["sft"] == {"a": 2, "b": 3, "c": 1, "d": 2}
    assert report["prs_by_reason"]["awaiting_pair"] == 1 and report["first_only"] == {"unscored": 1}


def test_topup_requires_two_real_grades_and_keeps_whole_attempt_blocks():
    from ci_maintainer.collection.topup import decisions

    cases = [{"id": str(i), "kind": "covered", "attempt": 1} for i in range(32)]
    attempts = {str(i): {0: (False, True), 1: (False, False)} for i in range(32)}
    attempts["0"] = {0: (True, True), 1: (True, True)}
    attempts["1"] = {0: (True, True), 1: (False, False)}
    attempts["2"] = {0: (False, False), 1: (False, False)}
    attempts["3"] = {0: (True, True)}
    selection, report = decisions({"sft": cases[:5]}, attempts)
    assert selection == {"sft": {"1": 2, "4": 3}}
    assert report["first_only"] == {"credited": 1}
    assert report["prs_by_reason"] == dict(two_credits=1, one_credit=1, edited_twice=1,
                                           awaiting_pair=1, no_credit_left_alone=1)
    capped, report = decisions({"sft": cases}, attempts)
    assert report["requested_sessions"] > 78 >= report["scheduled_sessions"] >= 76
    assert all(n in {2, 3} for n in capped["sft"].values())
    assert decisions({"sft": list(reversed(cases))}, attempts)[0] == capped


def test_topup_reuses_trial_as_first_grade_and_keeps_new_seeds(release, monkeypatch):
    tasks, rows, _, trial = collection.schedule(release, "full")
    packets = receipts.read(release / "release/packets/index.json")
    key = "sft-12"
    base = release / "deepseek-collection"
    for folder in ("trial-sft", "full-sft", "full-check", "full-reassigned"):
        save(base / folder / "plan.json", {})
        if folder != "full-check":
            save(base / folder / "results/completed.json", {})
    def archives(state, cases, *, include_unscored):
        assert include_unscored
        for case in cases:
            if case["id"] == key:
                yield dict(case, scored=True, grade={"verdict": "no change"})
    monkeypatch.setattr(receipts, "archives", archives)
    monkeypatch.setattr(collection, "migrated_trial_session", lambda e, *_: e)
    preview, report = collection.topup_tasks(release, tasks, rows, trial, packets, {}, trial_only=True)
    assert not any(preview.values()) and report["first_only"] == {"left_alone": 1}
    for launch in (False, True):
        with pytest.raises(ValueError, match=r"pull the remaining.*full-check"):
            collection.topup_tasks(release, tasks, rows, trial, packets, {}, launch=launch)
    job = dict(group="full-check", id="fc-original")
    save(base / "full-check/job.json", job)
    save(base / "full-check/meter.json", dict(job, status="FAILURE", session_archives=[]))
    wave, _ = collection.topup_tasks(release, tasks, rows, trial, packets, {})
    assert [c["attempt"] for c in wave["sft"]] == [2, 3, 4]
    assert len({c["seed"] for c in wave["sft"] + [c for c in trial + tasks["sft"] if c["id"] == key]}) == 5
    assert not (base / "topup-wave.json").exists()
    assert collection.topup_tasks(release, tasks, rows, trial, packets, {}, launch=True)[0] == wave




@pytest.mark.parametrize("shell_edit", [False, True])
def test_correction_teacher_reads_the_fresh_checkout(tmp_path, monkeypatch, shell_edit):
    import hashlib
    import os
    from dataclasses import replace
    from ci_maintainer.collection import runner
    from halo.environments.episodes.episode_scoring import EpisodeGrade

    if os.name != "posix":
        pytest.skip("uses the Linux session sandbox")
    key = "fresh"
    task = tmp_path / "tasks" / key
    (task / "B").mkdir(parents=True)
    (task / "B/value.py").write_text("fresh checkout value")
    (task / "env/bin").mkdir(parents=True)
    (task / "env/bin/python").symlink_to(sys.executable)
    (task / "activate").touch()
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    monkeypatch.setattr(protocol, "OUTPUT", tmp_path)
    (tmp_path / "deepseek").mkdir()
    call = {"type": "function", "id": "r", "function": {"name": "read_file", "arguments": '{"path":"value.py"}'}}
    prefix = dict(turns=[[call]], model="student", revision="a" * 40)
    if shell_edit:
        prefix["turns"].append([{"id": "w", "type": "function", "function": {"name": "run_bash_command",
                                 "arguments": json.dumps({"command": "echo pass > test_student.py"})}}])
    case = collection.session(key, "covered", 0, {"archive": "archive"})
    case.update(correction=True, student_prefix_sha256=hashlib.sha256(protocol.encoded(prefix)).hexdigest())
    plan = {"check": "C", "commit": "b" * 40, "runner_kind": "hf-job", "collector_sha256": "fixture", "sweep": {"stage": "sft"}}
    seen = []
    class Client:
        async def post(self, path, *, json, timeout):
            seen.append((json["messages"], "tools" in json, "tool_choice" in json, "parallel_tool_calls" in json))
            final = reply(None, [])
            final["choices"][0]["message"]["content"] = "Reviewed."
            return SimpleNamespace(is_success=True, headers={}, json=lambda: final)
    def grade(trajectory, context=None):
        trajectory.info["grade"] = dict(network_trace_missing=False, network_use=[], verdict="covered", reviewed_cover=True, train_reward=1)
        return EpisodeGrade(1.)
    env = runner.CorrectionEnvironment(tasks_root=str(task.parent), sandbox_backend="local",
                                       max_turns=30 if shell_edit else 2, reasoning_effort="low")
    def snapshot(session, spec, timeout):
        changed = session.read_file("test_student.py") is not None
        if spec.get("snapshot"):
            return {"tests": ["test_student.py"] if changed else []}
        assert not changed
        return {}
    monkeypatch.setattr(env, "_run_grader", snapshot)
    monkeypatch.setattr(env, "_grade_episode", grade)
    contract = runner.TrainingContract.load(protocol.RECIPE)
    limits = replace(contract.async_config.get_rollout_config(stop_token_ids=None, reasoning_end_token_id=None, in_process_group=False), episode_timeout=60)
    measure = SimpleNamespace(measure=lambda *args: dict(gemma_prefix_matches=True, gemma_row_tokens=23))
    try:
        record = asyncio.run(runner.trial_episode(plan, case, dict(prompt="Review the suite", answer="[]"), "deepseek",
                            limits, env, Client(), env.get_tools_schema(), task.parent,
                            protocol.NebiusBudget(tmp_path / "ledger"), measure, [], prefix))
    finally:
        env.close()
    assert len(seen) == 1, record.get("error")
    messages, has_tools, automatic, single_call = seen[0]
    assert any(m["role"] == "tool" and m["content"].startswith("fresh checkout value") for m in messages)
    assert has_tools == automatic == single_call == shell_edit
    if not shell_edit:
        assert messages[-1]["role"] == "user" and "Summarize" in messages[-1]["content"]
        assert record["messages"][-1]["summary_only"]
        exported, = runner.session_turns(record, lambda candidate, tools: 23 if tools is None else None)
        assert exported["tools"] is None
    assert record.get("student_shell_edit_turn") == (2 if shell_edit else None)
    assert record["scored"] and record["builder_eligible_turns"] == 1, record.get("error")


def test_replayed_shell_commands_leave_no_grader_files(tmp_path, monkeypatch):
    from ci_maintainer.collection import runner
    from halo.environments.episodes.episode_scoring import EpisodeGrade

    if os.name != "posix":
        pytest.skip("uses the Linux session sandbox")
    key = "listed"
    task = tmp_path / "tasks" / key
    (task / "B").mkdir(parents=True)
    (task / "B/value.py").write_text("value = 1\n")
    (task / "env/bin").mkdir(parents=True)
    (task / "env/bin/python").symlink_to(sys.executable)
    (task / "activate").touch()
    (task / "task.json").write_text("{}")
    (task / "base-outcomes.json").write_text("{}")
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    monkeypatch.setattr(protocol, "OUTPUT", tmp_path)
    (tmp_path / "deepseek").mkdir()
    def listing(call_id):
        return {"type": "function", "id": call_id,
                "function": {"name": "run_bash_command", "arguments": json.dumps({"command": "ls -A"})}}
    prefix = {"turns": [[listing("s1")], [listing("s2")]], "model": "student", "revision": "a" * 40}
    case = collection.session(key, "covered", 0, {"archive": "archive"})
    case.update(correction=True, student_prefix_sha256=hashlib.sha256(protocol.encoded(prefix)).hexdigest())
    plan = {"check": "C", "commit": "b" * 40, "runner_kind": "hf-job", "collector_sha256": "fixture", "sweep": {"stage": "sft"}}
    closing = reply(None, [])
    closing["choices"][0]["message"]["content"] = "Reviewed."
    replies = iter([reply(None, [listing("t1")], "tool_calls"), closing])
    class Client:
        async def post(self, path, *, json, timeout):
            data = next(replies)
            return SimpleNamespace(is_success=True, headers={}, json=lambda: data)
    def grade(trajectory, context=None):
        trajectory.info["grade"] = {"network_trace_missing": False, "network_use": [], "verdict": "covered",
                                    "reviewed_cover": True, "train_reward": 1}
        return EpisodeGrade(1.)
    env = runner.CorrectionEnvironment(tasks_root=str(task.parent), sandbox_backend="local", max_turns=30,
                                       reasoning_effort="low")
    grader = env._run_grader
    monkeypatch.setattr(env, "_run_grader", lambda session, spec, timeout:
                        grader(session, spec, timeout) if spec.get("snapshot") else {})
    monkeypatch.setattr(env, "_grade_episode", grade)
    contract = runner.TrainingContract.load(protocol.RECIPE)
    limits = replace(contract.async_config.get_rollout_config(stop_token_ids=None, reasoning_end_token_id=None,
                                                              in_process_group=False), episode_timeout=60)
    measure = SimpleNamespace(measure=lambda *args: {"gemma_prefix_matches": True, "gemma_row_tokens": 23})
    try:
        record = asyncio.run(runner.trial_episode(plan, case, {"prompt": "Review the suite", "answer": "[]"}, "deepseek",
                                                  limits, env, Client(), env.get_tools_schema(), task.parent,
                                                  protocol.NebiusBudget(tmp_path / "ledger"), measure, [], prefix))
    finally:
        env.close()
    listings = [m["content"] for m in record["messages"] if m["role"] == "tool"]
    assert len(listings) == 3 and listings == [listings[0]] * 3 and "guards.py" not in listings[0], listings
    assert not record["refused_outside_write"] and not record["turn_stats"][0]["calls"][0]["source_edit_attempt"]


def test_replayed_calls_name_this_sessions_workspace_root(tmp_path, monkeypatch):
    from ci_maintainer.collection import runner
    from halo.environments.episodes.episode_scoring import EpisodeGrade

    if os.name != "posix":
        pytest.skip("uses the Linux session sandbox")
    key = "rooted"
    task = tmp_path / "tasks" / key
    (task / "B").mkdir(parents=True)
    (task / "B/value.py").write_text("value = 1\n")
    (task / "env/bin").mkdir(parents=True)
    (task / "env/bin/python").symlink_to(sys.executable)
    (task / "activate").touch()
    (task / "task.json").write_text("{}")
    (task / "base-outcomes.json").write_text("{}")
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    monkeypatch.setattr(protocol, "OUTPUT", tmp_path)
    (tmp_path / "deepseek").mkdir()
    def shell(call_id, command):
        return {"type": "function", "id": call_id,
                "function": {"name": "run_bash_command", "arguments": json.dumps({"command": command})}}
    student_root = "/tmp/halo_sandbox_m8k4vr_l"
    rooted, plain = shell("s1", f"cd {student_root} && pwd && cat value.py"), shell("s2", "ls -A")
    prefix = {"turns": [[rooted], [plain]], "model": "student", "revision": "a" * 40}
    digest = hashlib.sha256(protocol.encoded(prefix)).hexdigest()
    case = collection.session(key, "covered", 0, {"archive": "archive"})
    case.update(correction=True, student_prefix_sha256=digest)
    plan = {"check": "C", "commit": "b" * 40, "runner_kind": "hf-job", "collector_sha256": "fixture", "sweep": {"stage": "sft"}}
    closing = reply(None, [])
    closing["choices"][0]["message"]["content"] = "Reviewed."
    seen = []
    class Client:
        async def post(self, path, *, json, timeout):
            seen.append(json["messages"])
            return SimpleNamespace(is_success=True, headers={}, json=lambda: closing)
    def grade(trajectory, context=None):
        trajectory.info["grade"] = {"network_trace_missing": False, "network_use": [], "verdict": "covered",
                                    "reviewed_cover": True, "train_reward": 1}
        return EpisodeGrade(1.)
    env = runner.CorrectionEnvironment(tasks_root=str(task.parent), sandbox_backend="local", max_turns=30,
                                       reasoning_effort="low")
    grader = env._run_grader
    monkeypatch.setattr(env, "_run_grader", lambda session, spec, timeout:
                        grader(session, spec, timeout) if spec.get("snapshot") else {})
    monkeypatch.setattr(env, "_grade_episode", grade)
    contract = runner.TrainingContract.load(protocol.RECIPE)
    limits = replace(contract.async_config.get_rollout_config(stop_token_ids=None, reasoning_end_token_id=None,
                                                              in_process_group=False), episode_timeout=60)
    measure = SimpleNamespace(measure=lambda *args: {"gemma_prefix_matches": True, "gemma_row_tokens": 23})
    try:
        record = asyncio.run(runner.trial_episode(plan, case, {"prompt": "Review the suite", "answer": "[]"}, "deepseek",
                                                  limits, env, Client(), env.get_tools_schema(), task.parent,
                                                  protocol.NebiusBudget(tmp_path / "ledger"), measure, [], prefix))
    finally:
        env.close()
    first, second = [m for m in record["messages"] if m.get("replayed_student")]
    output = next(m["content"] for m in record["messages"] if m["role"] == "tool")
    root = output.splitlines()[0]
    assert Path(root).is_absolute() and Path(root).name.startswith("halo_sandbox_") and root != student_root, output
    assert "value = 1" in output and "No such file" not in output, output
    assert first["tool_calls"] == [shell("s1", f"cd {root} && pwd && cat value.py")]
    assert any(m.get("tool_calls") == first["tool_calls"] for m in seen[0])
    assert second["tool_calls"] == [plain]
    assert hashlib.sha256(protocol.encoded(prefix)).hexdigest() == digest


@pytest.mark.parametrize(("phase", "turns"), [("correction", 48), ("full", 30)])
def test_only_correction_sessions_run_at_the_scoring_turn_limit(monkeypatch, phase, turns):
    from ci_maintainer.collection import runner

    built = {}
    def environment(**config):
        built.update(config)
        raise LookupError
    monkeypatch.setattr(runner, "CorrectionEnvironment", environment)
    monkeypatch.setattr(runner, "MaintainerEnvironment", environment)
    plan = dict(check="C", arms=["deepseek"], model=protocol.NEBIUS, recipe=protocol.RECIPE, phase=phase)
    with pytest.raises(LookupError):
        asyncio.run(runner.main(plan, Path("tasks")))
    assert built["max_turns"] == turns


def test_student_prefix_strips_old_results_and_stops_before_entire_edit_turn():
    from ci_maintainer.collection.corrections import replay_prefix

    def call(name):
        return {"id": "x", "type": "function", "function": {"name": name, "arguments": "{}"}}
    read = {"role": "assistant", "reasoning": "student-secret", "content": "private", "tool_calls": [call("list_files")]}
    tool = {"role": "tool", "content": "old-output"}
    assert replay_prefix([read, tool, {"role": "assistant", "tool_calls": [call("read_file"), call("edit_file")]}]) == [[call("list_files")]]
    assert replay_prefix([{"role": "assistant", "content": "I would close"}]) == []
    assert len(replay_prefix([read, tool] * 19)) == 18
    with pytest.raises(ValueError, match="before the handoff"):
        replay_prefix([read, tool])


def test_correction_roster_uses_whole_hf_training_set_and_separate_seeds(release):
    from ci_maintainer.collection.corrections import correction_inputs

    tasks, _, _, trial = collection.schedule(release, "full")
    tasks["sft"] = trial + tasks["sft"]
    scheduled, _ = correction_inputs(tasks, None)
    hf = [c for s in ("sft", "reassigned") for c in tasks[s]]
    archives = {c["id"]: c["archive_sha256"] for c in hf}
    entries = [dict(id=key, model="student", revision="a" * 40, archive_sha256=digest,
                    messages=[dict(role="assistant", content="done")]) for key, digest in archives.items()]
    path = release / "student.jsonl"
    lines(path, entries)
    actual, prefixes = correction_inputs(tasks, path)
    assert set(prefixes) == set(archives) and set(actual) == {"sft", "reassigned"}
    assert {c["id"] for c in actual["sft"]} == {c["id"] for c in tasks["sft"]}
    assert not {c["seed"] for c in hf} & {c["seed"] for group in actual.values() for c in group}
    assert all(c["correction"] for group in actual.values() for c in group)
    assert len(actual["reassigned"]) == 2 and len(actual["sft"]) == 13 + 18 * 2
    lines(path, entries[:-1])
    with pytest.raises(ValueError, match="missing student"):
        correction_inputs(tasks, path)
    lines(path, [*entries, dict(entries[0], id="practice-only")])
    with pytest.raises(ValueError, match="outside"):
        correction_inputs(tasks, path)


def test_correction_ids_limit_both_launchers_to_a_separately_named_pilot(release, monkeypatch, capsys):
    from ci_maintainer import student_play

    monkeypatch.setattr(collection, "grader_commit", lambda repo, sweep: sweep["commit"])
    monkeypatch.setattr(collection, "runtime_commit", lambda repo, admission: admission)
    monkeypatch.setattr(collection, "REPO", release)
    monkeypatch.setattr(collection.subprocess, "check_output", lambda *a, **kw: b"frozen template")
    monkeypatch.setattr(baseline, "repaired_archives", lambda _: {})
    monkeypatch.setattr(student_play, "repaired_archives", lambda _: {})
    plans = []
    plan_worker = collection.worker_plan

    def worker_plan(*args, **kwargs):
        plans.append(plan_worker(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(collection, "worker_plan", worker_plan)
    ids = release / "pilot.txt"
    ids.write_text("sft-30\nsft-12\nmoved\n")
    save(release / "deepseek-collection/trial-sft/meter.json", {})
    planning = ["deepseek_collection", "correction", "--root", str(release), "--ids", str(ids)]
    monkeypatch.setattr(sys, "argv", [*planning, "--nebius-usd", "6", "--cpu-minutes", "90"])
    collection.main()
    hf = json.loads(capsys.readouterr().out)["hosts"]
    assert {k: (v["scheduled"], v["kinds"]) for k, v in hf.items()} == {
        "hf-job": (3, {"needs_test": 1, "covered": 2}), "reassigned": (2, {"covered": 2})}
    assert {c["id"] for plan, _ in plans for c in plan["tasks"]} == {"sft-30", "sft-12", "moved"}
    assert all(plan["group"].endswith("-pilot") for plan, _ in plans)
    assert all((plan["nebius_cap_nusd"], plan["timeout_seconds"]) == (6_000_000_000, 5400) for plan, _ in plans)
    pulled = []
    monkeypatch.setattr(hosts, "pull", lambda state, *a, **kw: pulled.append(state.name))
    monkeypatch.setattr(sys, "argv", [*planning, "--status"])
    collection.main()
    assert pulled == ["correction-pilot-sft"]
    assert set(student_play.roster(release, ids)[1]) == {"sft-30", "sft-12", "moved"}
    ids.write_text("sft-30\ncheck-0\n")
    with pytest.raises(ValueError, match="--ids"):
        student_play.roster(release, ids)
    monkeypatch.setattr(sys, "argv", planning)
    with pytest.raises(ValueError, match="--ids"):
        collection.main()


def test_versioned_release_rejects_replaced_frozen_list(release):
    tasks, _, sweeps, trial = collection.schedule(release, "full")
    collection.verify_release(release, release, sweeps, tasks, trial, "full")
    sweeps["check"]["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="versioned"):
        collection.verify_release(release, release, sweeps, tasks, trial, "full")


@pytest.mark.parametrize(("correction", "farm_edit"), [(False, False), (True, False), (False, True)])
def test_worker_archives_the_unreasoned_tool_call_and_closing_reply(tmp_path, monkeypatch, correction, farm_edit):
    pytest.importorskip("torch")
    from ci_maintainer.collection import runner
    from halo.environments.episodes.messages import Message

    monkeypatch.setattr(protocol, "OUTPUT", tmp_path)
    (tmp_path / "deepseek").mkdir()
    action = [{"type": "function", "id": "call-1", "function": {"name": "list_files", "arguments": "{}"}}]
    final = reply(None, [])
    final["choices"][0]["message"]["content"] = "Tests cover it."
    responses = iter([final] if correction else [reply(None, action, "tool_calls"), final])
    class Client:
        async def post(self, *args, **kwargs):
            assert kwargs["json"].get("parallel_tool_calls") is (False if correction else None)
            if correction:
                assert kwargs["json"]["messages"][-1]["content"] == "tests"
                assert all("student-secret" not in str(m) for m in kwargs["json"]["messages"])
            data = next(responses)
            return SimpleNamespace(is_success=True, headers={}, json=lambda: data)
    limits = SimpleNamespace(max_tokens=64, max_thinking_tokens=None, max_answer_tokens=None, max_episode_tokens=100,
                             capture_routed_experts=False, capture_token_ids=False, capture_candidate_logprobs=0,
                             backend="vllm", episode_timeout=20, request_timeout=10)
    async def play(env, prompt, ctx, effort, turn, rollout, **kwargs):
        messages = [Message("system", "system"), Message("user", prompt)]
        first = await turn([msg.to_dict() for msg in messages], limits, effort)
        messages.extend([Message("assistant", "Checking files." if farm_edit else "", tool_calls=first.tool_calls),
                         Message("tool", "tests", name="list_files", tool_call_id="call-1")])
        second = await turn([msg.to_dict() for msg in messages], limits, effort)
        messages.append(Message("assistant", second.text, thinking=second.reasoning))
        grade = {"network_trace_missing": False, "network_use": [], "verdict": "covered", "train_reward": 1,
                     "reviewed_cover": True}
        if farm_edit:
            grade.update(verdict="no catch", train_reward=0, reviewed_cover=False)
        traj = SimpleNamespace(messages=messages, info={runner.COMPLETED_KEY: True, "grade": grade},
                               total_reward=1, done=True, truncated=False, reasoning_effort="low", episode_invalid=False)
        return SimpleNamespace(trajectory=traj, turns=[first, second], generated=14, lost_turn=None)
    monkeypatch.setattr(runner, "play_episode", play)
    monkeypatch.setattr(runner, "bind_episode_effort", lambda *a, **kw: SimpleNamespace(level="low"))
    measure = SimpleNamespace(measure=lambda *a: {"gemma_prefix_matches": True, "gemma_row_tokens": 31})
    plan = {"check": "C", "commit": "a" * 40, "runner_kind": "modal-cpu", "collector_sha256": "collector",
                "sweep": {"stage": "check"}}
    if farm_edit:
        plan["sweep"]["stage"] = "kept-farm"
        def judge(env, key, futures, tests, grade, deadline):
            assert key == "case" and grade["verdict"] == "no catch"
            return dict(grade, verdict="catch", train_reward=1, clean_caught={"benchmark": True},
                        covered_edit={"status": "incremental catch"})
        monkeypatch.setattr(runner, "check_closed", judge)
    case = collection.session("case", "covered", 0, {"archive": "archive"})
    prefix = None
    if correction:
        import hashlib
        prefix = dict(turns=[action], model="student", revision="e" * 40)
        case.update(correction=True, student_prefix_sha256=hashlib.sha256(protocol.encoded(prefix)).hexdigest())
    budget = protocol.NebiusBudget(tmp_path / "ledger.jsonl")
    estimates = []
    reserve = budget.reserve
    async def estimated(key, max_tokens, tokens):
        estimates.append(tokens)
        return await reserve(key, max_tokens, tokens)
    monkeypatch.setattr(budget, "reserve", estimated)
    row = {"prompt": "visible", "answer": "[]"}
    record = asyncio.run(runner.trial_episode(plan, case, row, "deepseek", limits, SimpleNamespace(max_turns=30),
                                              Client(), [], tmp_path, budget, measure, [], prefix))
    assert record["scored"], record.get("error")
    assert estimates == ([0] if correction else [0, 31])
    assert record["runner_kind"] == "modal-cpu" and record["commit"] == plan["commit"] and record["done"]
    assert record["reasoning_valid"] and not record["all_turns_reasoning"] and record["builder_eligible_turns"] == (1 if correction else 2)
    archived = json.loads(gzip.decompress((tmp_path / "deepseek" / (case["session_id"] + ".json.gz")).read_bytes()))
    assert archived["messages"][2]["tool_calls"] == action
    if farm_edit:
        assert archived["credits"]["covered"] and archived["grade"]["covered_edit"]["seconds"] >= 0
    if correction:
        assert archived["messages"][2]["replayed_student"] and archived["student_turns_replayed"] == 1
        assert len(archived["turn_stats"]) == 1
        assert [r["turn"] for r in runner.session_turns(archived, lambda *_: 30)] == [4]
    else:
        assert archived["messages"][2]["reasoning_status"] == "missing_tool_call"
    assert archived["messages"][-1]["reasoning_status"] == "missing" and not budget.stopped
    assert archived["turn_stats"][0]["usable_turn"] and archived["turn_stats"][0]["raw_thinking"] == {"reasoning_content": None}
    summary = runner.readout([case], [record])
    assert summary["valid"] and summary["missing_no_call_reasoning"] == 1
    assert summary["missing_tool_call_reasoning"] == (0 if correction else 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
