import gzip
import json
import math
import os
import tempfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from ci_maintainer.collection.protocol import (
    NEBIUS,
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


def archives(state, cases):
    plan = read(state / "plan.json")
    complete = read(state / "results/completed.json")
    if (plan["tasks"] != cases or plan["model"] != NEBIUS or complete["group"] != plan["group"]
            or complete["commit"] != plan["commit"] or complete["arms"].keys() != {"deepseek"}
            or not complete["valid"] or not complete["arms"]["deepseek"]["valid"]):
        raise ValueError("completed collection does not match the scheduled sessions")
    paths = {p.name: p for p in (state / "results/deepseek").glob("*.json.gz")}
    if paths.keys() != {case["session_id"] + ".json.gz" for case in cases}:
        raise ValueError("the session archives are incomplete or duplicated")
    for case in cases:
        entry = json.loads(gzip.decompress(paths[case["session_id"] + ".json.gz"].read_bytes()))
        if (any(entry[k] != case[k] for k in ("id", "session_id", "seed", "kind", "archive_sha256"))
                or entry["commit"] != plan["commit"] or entry["collector_sha256"] != plan["collector_sha256"]
                or entry["source"] != NEBIUS or entry["model"] != NEBIUS or entry["runner_kind"] != plan["runner_kind"]
                or entry["network"] != "monitored" or entry["admission_stage"] != plan["sweep"]["stage"]
                or not entry["scored"] or not entry["reasoning_valid"] or not entry["turn_stats"]
                or entry["request_failures"] or entry["blocked_requests"]):
            raise ValueError(f"{case['session_id']} is not a completed collection session")
        yield entry


def export_sessions(output, groups):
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
                    stream.write(encoded(entry))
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
        complete = read(results / "completed.json")
        meter = read(state / "meter.json")
        job = read(state / "job.json")
        spend = read(results / "nebius-spend.json")
        summary = read(results / "deepseek.summary.json")
    except FileNotFoundError as error:
        raise ValueError("complete trial archives, cost ledger and terminal HF job receipt are required") from error
    if (plan["phase"] != "trial" or plan["model"] != NEBIUS or plan["runner_kind"] != "hf-job"
            or plan["tasks"] != cases or plan["sweep"] != sweep or plan["commit"] not in sweep["commits"]
            or len(cases) != 30 or complete["commit"] != plan["commit"] or not complete["valid"]
            or complete["arms"] != {"deepseek": summary} or not summary["valid"]
            or any(summary[k] != len(cases) for k in ("scheduled", "started", "scored"))
            or summary["failed_requests"] or summary["blocked_requests"]):
        raise ValueError("the trial completion receipt differs from the admitted cohort")
    if (meter["status"] != "COMPLETED" or meter["id"] != job["id"] or job["group"] != plan["group"]
            or meter["minute_nusd"] != job["minute_nusd"] or meter["minute_nusd"] <= 0
            or meter["group"] != plan["group"] or complete["group"] != plan["group"]):
        raise ValueError("the HF job receipt does not identify the completed trial")
    seconds = (datetime.fromisoformat(meter["finished_at"]) - datetime.fromisoformat(meter["started_at"])).total_seconds()
    minutes = math.ceil(seconds / 60)
    if seconds <= 0 or minutes * 60 > plan["timeout_seconds"] or minutes * meter["minute_nusd"] > plan["compute_cap_nusd"]:
        raise ValueError("the measured HF job duration is outside the trial cap")
    requests = {}
    for entry in archives(state, cases):
        for turn in entry["turn_stats"]:
            status = reasoning_status(turn["reasoning_present"], turn["provider_tool_calls"])
            serial = turn["ledger_request"]
            if (not turn["request_dispatched"] or "request_error" in turn or turn["provider_model"] != NEBIUS
                    or status == "missing" or status != turn["reasoning_status"] or serial in requests):
                raise ValueError("invalid provider reply or duplicate trial request")
            requests[serial] = (f"{entry['session_id']}/{turn['turn']}", turn["max_tokens"], turn["usage"])
    ledger_path = results / "nebius-ledger.jsonl"
    budget = NebiusBudget(ledger_path, plan["nebius_cap_nusd"])
    if not requests or budget.held or budget.stats() != spend or summary["provider_budget"] != spend:
        raise ValueError("the Nebius trial ledger is incomplete")
    reserved, settled = set(), set()
    for event in read_rows(ledger_path):
        serial = event["serial"]
        key, limit, usage = requests[serial]
        if event["event"] == "reserve":
            if (serial in reserved or (event["request"], event["max_completion_tokens"]) != (key, limit)
                    or event["bound_nusd"] != request_bound(limit)):
                raise ValueError("trial request reservation mismatch")
            reserved.add(serial)
        else:
            if serial not in reserved or serial in settled or event["usage"] != usage or event["charge_nusd"] != usage_cost(usage, limit):
                raise ValueError("trial charge does not match the provider-reported usage")
            settled.add(serial)
    if requests.keys() != reserved or reserved != settled or budget.settled <= 0:
        raise ValueError("the trial lacks a settled charge for every provider request")
    return {"sessions": len(cases), "nebius_nusd": budget.settled, "hf_minutes": minutes,
                "hf_compute_nusd": minutes * meter["minute_nusd"], "hf_job_id": job["id"]}
