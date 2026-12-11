import hashlib
import json
import re

from ci_maintainer.choice_split import choice_kind
from ci_maintainer.collection.protocol import arm_seed, encoded, read_rows


def replay_prefix(messages, stopped_before=None):
    turns = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if len(turns) == 18:
            return turns
        if message.get("truncated") or message.get("cut_tool_calls") or message.get("finish_reason") in ("length", "abort"):
            raise ValueError("incomplete student turn in the replay prefix")
        if (not calls and message.get("content")) or any(c["function"]["name"] in ("edit_file", "write_file") for c in calls):
            return turns
        turns.append([{"id": c["id"], "type": "function", "function": {
            "name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for c in calls])
    if len(turns) != 18 and stopped_before not in {"edit_file", "write_file", "closing_message"}:
        raise ValueError("student transcript ends before the handoff boundary")
    return turns


def roster_subset(tasks, path):
    ids = set(path.read_text(encoding="utf-8-sig").splitlines())
    kept = {stage: [case for case in tasks[stage] if case["id"] in ids] for stage in ("sft", "reassigned")}
    if {case["id"] for cases in kept.values() for case in cases} != ids:
        raise ValueError("--ids must name PRs of the HF correction roster")
    return kept


def correction_inputs(tasks, path):
    scheduled = {}
    archives = {}
    for stage in ("sft", "reassigned"):
        by_id = {c["id"]: c for c in tasks[stage]}
        scheduled[stage] = []
        for key, original in by_id.items():
            archives[key] = original["archive_sha256"]
            for attempt in range(2 if original["kind"] == "covered" else 1):
                seed = arm_seed("correction", f"cohort/{attempt}")
                scheduled[stage].append(dict(original, kind=choice_kind(original["kind"]), attempt=attempt, seed=seed, correction=True,
                                             session_id=f"deepseek__{key}__{seed}"))
    prefixes = {}
    if path:
        identity = None
        for row in read_rows(path):
            key = row["id"]
            if key in prefixes or key not in archives or row["archive_sha256"] != archives[key]:
                raise ValueError("student prefix outside this training roster, duplicated or on another checkout")
            pin = (row["model"], row["revision"])
            if not pin[0] or not re.fullmatch("[0-9a-f]{40}", pin[1]) or (identity and identity != pin):
                raise ValueError("one pinned student checkpoint is required")
            identity = pin
            prefixes[key] = dict(model=pin[0], revision=pin[1], turns=replay_prefix(row["messages"], row.get("stopped_before")))
        if prefixes.keys() != archives.keys():
            raise ValueError("missing student transcripts for the correction roster")
        for cases in scheduled.values():
            for case in cases:
                case["student_prefix_sha256"] = hashlib.sha256(encoded(prefixes[case["id"]])).hexdigest()
    return scheduled, prefixes
