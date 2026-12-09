import gzip
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from ci_maintainer.collection.protocol import (
    NEBIUS,
    TRIAL_MIN_SCORED,
    NebiusBudget,
    encoded,
    read_rows,
    reasoning_status,
    request_bound,
    usage_cost,
)


def nano(amount):
    number = Decimal(str(amount)) * 1_000_000_000
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError("invalid amount in the cost receipt")
    return int(number)


def read(path):
    return json.loads(path.read_bytes())


def archives(state, cases, *, include_unscored=False):
    plan = read(state / "plan.json")
    if plan.get("phase") == "topup":
        by_id = {case["session_id"]: case for case in cases}
        order = [case["session_id"] for case in plan["tasks"]]
        if len(by_id) != len(cases) or len(order) != len(cases) or set(order) != by_id.keys():
            raise ValueError("invalid collection contract")
        cases = [by_id[key] for key in order]
    if plan["tasks"] != cases or plan["model"] != NEBIUS:
        raise ValueError("invalid collection contract")
    paths = {p.name: p for p in (state / "results/deepseek").glob("*.json.gz")}
    if paths.keys() - {case["session_id"] + ".json.gz" for case in cases}:
        raise ValueError("unexpected session archive")
    for case in cases:
        path = paths.get(case["session_id"] + ".json.gz")
        if path is None:
            continue
        entry = json.loads(gzip.decompress(path.read_bytes()))
        if (any(entry.get(k) != case.get(k) for k in ("id", "session_id", "seed", "kind", "archive_sha256",
                                                      "original_archive_sha256", "correction", "student_prefix_sha256"))
                or entry["commit"] != plan["commit"] or entry["collector_sha256"] != plan["collector_sha256"]
                or entry.get("admission_commit", entry["commit"]) != plan.get("admission_commit", plan["commit"])
                or entry["source"] != NEBIUS or entry["model"] != NEBIUS or entry["runner_kind"] != plan["runner_kind"]
                or entry["network"] != "monitored" or entry["admission_stage"] != plan["sweep"]["stage"]):
            raise ValueError(f"{case['session_id']} differs from its plan")
        if entry["scored"] and (not entry["reasoning_valid"] or not entry["turn_stats"]
                                or entry["request_failures"] or entry["blocked_requests"]):
            raise ValueError(f"{case['session_id']} has an inconsistent grade")
        if entry["scored"]:
            try:
                for turn in entry["turn_stats"]:
                    if (turn["provider_model"] != NEBIUS or turn.get("service_tier") not in (None, "default")
                            or not turn["request_dispatched"] or "request_error" in turn):
                        raise ValueError("invalid provider turn")
                    usage_cost(turn["usage"], turn["max_tokens"])
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                reason = f"{case['session_id']} has an invalid provider turn"
                if include_unscored:
                    raise ValueError(reason) from error
                sys.stderr.write(f"Excluded: {reason}\n")
                continue
        if entry["scored"] or include_unscored:
            yield dict(entry, attempt=case["attempt"])


def export_sessions(output, groups, *, transform=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "sessions.jsonl"
        seen = set()
        with tmp.open("wb") as stream:
            for state, cases in groups:
                for entry in archives(state, cases):
                    key = (entry["id"], entry["seed"])
                    if key in seen:
                        raise ValueError(f"duplicate session {key}")
                    seen.add(key)
                    stream.write(encoded(transform(entry) if transform else entry))
        if output.exists():
            raise FileExistsError(output)
        os.link(tmp, output)
    return len(seen)


def measured_trial(state, cases, sweep, *, required):
    if not (state / "meter.json").exists() and not required:
        return None
    results = state / "results"
    try:
        plan = read(state / "plan.json")
        meter = read(state / "meter.json")
        job = read(state / "job.json")
    except FileNotFoundError as error:
        raise ValueError("complete trial archives, cost ledger and terminal HF job receipt are required") from error
    if (plan["phase"] != "trial" or plan["model"] != NEBIUS or plan["runner_kind"] != "hf-job"
            or plan["tasks"] != cases or plan["sweep"] != sweep
            or plan.get("admission_commit", plan["commit"]) not in sweep["commits"]
            or len(cases) != 30):
        raise ValueError("the trial completion receipt differs from the admitted cohort")
    timed_out = meter["status"] in {"TIMEOUT", "TIMED_OUT"} or (
        meter["status"] in {"ERROR", "CANCELED"} and meter.get("timed_out") is True)
    if ((meter["status"] != "COMPLETED" and not timed_out) or meter["id"] != job["id"] or job["group"] != plan["group"]
            or meter["minute_nusd"] != job["minute_nusd"] or meter["minute_nusd"] <= 0
            or meter["group"] != plan["group"]):
        raise ValueError("the HF job receipt does not identify the completed trial")
    seconds = (datetime.fromisoformat(meter["finished_at"]) - datetime.fromisoformat(meter["started_at"])).total_seconds()
    running = meter.get("running_seconds")
    if running is not None and (type(running) is not int or not 0 < running <= math.ceil(seconds)):
        raise ValueError("invalid HF running duration")
    minutes = math.ceil((running if running is not None else seconds) / 60)
    if (seconds <= 0 or (not timed_out and minutes * 60 > plan["timeout_seconds"])
            or minutes * meter["minute_nusd"] > plan["compute_cap_nusd"]):
        raise ValueError("the measured HF job duration is outside the trial cap")
    requests = {}
    entries = list(archives(state, cases, include_unscored=True))
    scored = sum(entry["scored"] for entry in entries)
    if scored < TRIAL_MIN_SCORED:
        raise ValueError(f"only {scored} of 30 trial sessions were scored; 27 required")
    summary = None
    if not timed_out or (results / "completed.json").exists():
        complete = read(results / "completed.json")
        summary = read(results / "deepseek.summary.json")
        if (not complete["valid"] or not summary["valid"] or complete["commit"] != plan["commit"]
                or complete["group"] != plan["group"] or complete["arms"] != {"deepseek": summary}
                or (summary["scheduled"], summary["started"], summary["scored"]) != (30, len(entries), scored)):
            raise ValueError("trial summary differs from the session archives")
    retries = {}
    for entry in entries:
        for turn in entry["turn_stats"]:
            if not turn["request_dispatched"] or "request_error" in turn:
                if entry["scored"]:
                    raise ValueError("failed request in a graded session")
                continue
            status = reasoning_status(turn["reasoning_present"], turn["provider_tool_calls"])
            serial = turn["ledger_request"]
            if (turn["provider_model"] != NEBIUS
                    or status != turn["reasoning_status"] or serial in requests):
                raise ValueError("invalid provider reply or duplicate trial request")
            requests[serial] = (f"{entry['session_id']}/{turn['turn']}", turn["max_tokens"], turn["usage"])
            if "retry_of" in turn:
                following = serial
                for first in (turn["retry_of"], *reversed(turn.get("earlier_retries", []))):
                    if first in retries or first >= following:
                        raise ValueError("invalid trial retry")
                    retries[first] = requests[serial][:2]
                    following = first
    ledger_path = results / "nebius-ledger.jsonl"
    budget = NebiusBudget(ledger_path, plan["nebius_cap_nusd"])
    if (not requests or (budget.held and not timed_out)
            or (summary and (summary["provider_budget"] != budget.stats()
                             or read(results / "nebius-spend.json") != budget.stats()))):
        raise ValueError("the Nebius trial ledger is incomplete")
    expected_ids = {case["session_id"] for case in cases}
    archived_ids = {entry["session_id"] for entry in entries if entry["scored"]}
    reserved, settled, failed = {}, set(), set()
    for event in read_rows(ledger_path):
        serial = event["serial"]
        if event["event"] == "reserve":
            key, limit = event["request"], event["max_completion_tokens"]
            session_id, _, turn_number = key.rpartition("/")
            if (serial in reserved or session_id not in expected_ids or not turn_number.isdecimal()
                    or event["bound_nusd"] != request_bound(limit)
                    or (serial in requests and requests[serial][:2] != (key, limit))
                    or (serial in retries and retries[serial] != (key, limit))
                    or (session_id in archived_ids and serial not in requests and serial not in retries)):
                raise ValueError("trial request reservation mismatch")
            reserved[serial] = limit
        elif event["event"] in {"unknown", "release"}:
            if serial in requests or serial not in reserved or serial in settled or serial in failed:
                raise ValueError("invalid unresolved trial request")
            failed.add(serial)
        else:
            if (serial not in reserved or serial in settled or serial in failed
                    or (serial in requests and requests[serial][2] != event["usage"])
                    or event["charge_nusd"] != usage_cost(event["usage"], reserved[serial])):
                raise ValueError("trial charge does not match the provider-reported usage")
            settled.add(serial)
    if (not requests.keys() <= settled or not retries.keys() <= (failed | settled)
            or retries.keys() & requests.keys() or budget.settled <= 0):
        raise ValueError("the trial lacks a settled charge for every provider request")
    return {"sessions": scored, "scheduled": len(cases), "nebius_nusd": budget.settled,
                "nebius_unknown_max_nusd": budget.committed - budget.settled, "hf_minutes": minutes, "hf_wall_seconds": seconds,
                "hf_compute_nusd": minutes * meter["minute_nusd"], "hf_job_id": job["id"]}
