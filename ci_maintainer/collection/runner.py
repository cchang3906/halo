import asyncio
import gzip
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace

import httpx
from jinja2.exceptions import TemplateError

from ci_maintainer.choice_report import mean, outcome_counts, paid
from ci_maintainer.choice_split import CHOICE_KINDS, choice_kind
from ci_maintainer.covered_judge import check_closed
from ci_maintainer.environment import MaintainerEnvironment, preserve_grading_input, successful_grade
from ci_maintainer.eval import MAX_TURNS
from ci_maintainer.replay_suite import writable_test
from ci_maintainer.session_archive import hidden_literals
from ci_maintainer.sft_rows import attempted_source_write, cover_evidence
from ci_maintainer.turn_rows import MAX_TARGET_REASONING_TOKENS, session_turns
from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_INVALID_REASON_KEY,
    OUTPUT_BUDGET_EXHAUSTED_KEY,
)
from halo.environments.episodes.messages import REASONING_KEYS, task_prompt
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.rollouts.engine_wire import tools_for_turn, turn_from_chat_completion
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode
from halo.environments.rollouts.eval_runner import serialize_trajectory

if __package__:
    from . import protocol
else:
    import protocol

EDIT_TOOLS = {"edit_file", "write_file"}
DECL = re.compile(r"(?m)^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)")
SANDBOX_ROOT = re.compile(r"/(?:var/)?tmp/halo_sandbox_\w+")



def argument_object(call):
    args = call.get("function", {}).get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return {}
    return args if isinstance(args, dict) else {}


def tool_error(name, args, reply, refused):
    if reply is None:
        return "not executed"
    if not refused and not reply.startswith(("Error", "Tool call refused")):
        return None
    path = args.get("path")
    if isinstance(path, str) and not writable_test(path):
        return "outside tests"
    error = reply.casefold()
    if "missing a required argument" in error or "exactly one of old_string" in error:
        return "missing or conflicting arguments"
    if any(fragment in error for fragment in ("not found", "match", "ambiguous", "not unique", "unique excerpt")):
        return "text missing or not unique"
    return "refused" if refused else "tool error"


def tool_marks(message, replies, task, timing_lines):
    marks = []
    for call in message.tool_calls or []:
        name, call_id = call["function"]["name"], call["id"]
        args = argument_object(call)
        path = args.get("path")
        reply = replies.get(call_id)
        refused = call_id in message.refused_call_ids
        error = tool_error(name, args, reply, refused)
        source_attempt = name in EDIT_TOOLS and isinstance(path, str) and not writable_test(path)
        if name == "run_bash_command" and reply and reply.startswith("Workspace changes undone:"):
            source_attempt = attempted_source_write([
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call_id, "content": reply},
            ])
        added = False
        if name == "edit_file" and error is None and isinstance(path, str):
            old, new = (set(DECL.findall(args.get(field) or "")) for field in ("old_string", "new_string"))
            added = any(item.startswith(("test", "Test")) for item in new - old) and (task / "B" / path).is_file()
        timing_name = name == "read_file" and str(path).replace("\\", "/").endswith(".ci/test-timings.txt")
        shell = name == "run_bash_command"
        timing_name |= shell and "test-timings" in (args.get("command") or "")
        matched = sum(line in (reply or "") for line in timing_lines)
        marks.append({
            "id": call_id, "name": name, "executed": reply is not None, "refused": refused, "error": error,
            "source_edit_attempt": source_attempt, "additive_existing_edit": added,
            "used_insert": bool(args.get("insert_before")),
            "read_timings": bool((timing_name and matched) or (shell and matched >= 2)),
        })
    return marks


class GemmaRows:
    def __init__(self):
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig

        from halo.data.turn_markers import resolve_eos_token_ids

        args = {"revision": protocol.GEMMA_REVISION, "token": os.environ["HF_TOKEN"]}
        self.tokenizer = AutoTokenizer.from_pretrained(protocol.GEMMA, **args)
        self.tokenizer.chat_template = (protocol.MOUNT / "gemma-template.jinja").read_text(encoding="utf-8")
        self.eos = resolve_eos_token_ids(self.tokenizer, AutoConfig.from_pretrained(protocol.GEMMA, **args),
                                         GenerationConfig.from_pretrained(protocol.GEMMA, **args))
        self.fields = {"conversation_field": "messages", "tools_field": "tools", "reasoning_effort_field": "reasoning_effort"}

    def measure(self, observation, sampled, tools):
        from halo.data.chat_render import render_conversation, tokenize_rendered, tokenize_training_conversation

        row = {"messages": [*observation, sampled], "tools": tools, "reasoning_effort": "low"}
        expected = render_conversation(self.tokenizer, observation, dict(row, messages=observation),
                                       add_generation_prompt=True, **self.fields)
        prompt_ids = tokenize_rendered(self.tokenizer, expected, for_generation=True, truncation=False,
                                       padding=False)["input_ids"]
        train = tokenize_training_conversation(self.tokenizer, row["messages"], row, self.eos, **self.fields)["input_ids"]
        opening = "<|channel>thought\n"
        approved_empty_thought = False
        if not sampled.get("reasoning_content") and observation[-1]["role"] == "tool" and expected.endswith(opening):
            without_opening = tokenize_rendered(self.tokenizer, expected.removesuffix(opening),
                                                for_generation=True, truncation=False, padding=False)["input_ids"]
            approved_empty_thought = len(prompt_ids) - len(without_opening) == 3 and train[:len(without_opening)] == without_opening
        return {"gemma_prefix_matches": train[:len(prompt_ids)] == prompt_ids, "gemma_row_tokens": len(train),
                "gemma_prompt_tokens": len(prompt_ids), "approved_empty_thought_prefix": approved_empty_thought}


def protect(value, literals):
    if isinstance(value, str):
        for text in literals:
            if text and text in value:
                value = value.replace(text, "[REDACTED]")
        return value
    if isinstance(value, dict):
        return {str(key): protect(item, literals) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [protect(item, literals) for item in value]
    return value


def credit(grade):
    return {kind: paid(kind, grade) for kind in CHOICE_KINDS}


class PrefixEdit(Exception):
    pass


class CorrectionEnvironment(MaintainerEnvironment):
    def _add_action_message(self, trajectory, action, context):
        state = trajectory.info[CONTEXT_KEY].get("student_replay")
        calls = context.get("tool_calls", []) if state and state["active"] else []
        if any(SANDBOX_ROOT.search(call["function"]["arguments"]) for call in calls):
            root = self._session_for(trajectory).workdir
            context["tool_calls"] = [dict(call, function=dict(call["function"], arguments=SANDBOX_ROOT.sub(
                root, call["function"]["arguments"]))) for call in calls]
        super()._add_action_message(trajectory, action, context)

    def _run_bash(self, command):
        state = self.active_trajectory().info[CONTEXT_KEY].get("student_replay")
        if not state or not state["active"]:
            return super()._run_bash(command)
        state["checked"] = False
        result = super()._run_bash(command)
        trajectory = self.active_trajectory()
        spec = {"task_dir": self._task(trajectory), "snapshot": True}
        snapshot = self._run_grader(self._session_for(trajectory), spec, self.code_timeout)
        self._restore(self._session_for(trajectory), spec["task_dir"], trajectory.info[CONTEXT_KEY]["id"])
        if snapshot["tests"] or snapshot.get("tests_deleted"):
            state["edited"] = True
        state["checked"] = True
        return result


async def trial_episode(plan, item, row, arm, rollout, env, client, tools, tasks, budget, gemma_rows, literals, prefix=None):
    key = item["id"]
    session_id = item["session_id"]
    arm_out = protocol.OUTPUT / arm
    grade_input = arm_out / "grade-inputs" / (session_id + ".json")
    traces, observations = [], []
    start = time.monotonic()
    record = {"id": key, "session_id": session_id, "seed": item["seed"], "source": protocol.NEBIUS, "model": protocol.NEBIUS, "arm": arm,
                  "kind": item["kind"], "network": "monitored", "commit": plan["commit"], "tools": tools,
                  "runner_kind": plan["runner_kind"], "collector_sha256": plan["collector_sha256"],
                  "admission_stage": plan["sweep"]["stage"], "archive_sha256": item["archive_sha256"]}
    if "admission_commit" in plan:
        record["admission_commit"] = plan["admission_commit"]
    if "original_archive_sha256" in item:
        record["original_archive_sha256"] = item["original_archive_sha256"]
    replay = []
    replayed = 0
    replay_state = {"active": False, "checked": True, "edited": False}
    if item.get("correction") is True:
        if prefix is None or hashlib.sha256(protocol.encoded(prefix)).hexdigest() != item["student_prefix_sha256"]:
            raise ValueError("missing or mismatched student prefix")
        replay = prefix["turns"]
        record.update(correction=True, student_prefix_sha256=item["student_prefix_sha256"],
                      student_model=prefix["model"], student_revision=prefix["revision"])

    async def turn(messages, limits, effort):
        if any(key in message for message in messages for key in (*REASONING_KEYS, "reasoning", "reasoning_details")):
            raise protocol.RequestError("Halo observation carried previous thinking")
        nonlocal replayed
        if replay_state["edited"]:
            raise PrefixEdit()
        if not replay_state["checked"]:
            raise ValueError("student shell replay could not verify the test snapshot")
        replay_state["active"] = replayed < len(replay)
        if replay_state["active"]:
            calls = replay[replayed]
            replayed += 1
            return TurnGeneration(text="", tool_calls=calls, reasoning="", tokens=0, finish_reason="tool_calls" if calls else "stop")
        started = time.monotonic()
        trace = {"turn": len(traces) + 1, "max_tokens": limits.max_tokens, "thinking_cap": limits.max_thinking_tokens,
                     "request_dispatched": False, "start_seconds": round(started - start, 3),
                     "prompt_sha256": hashlib.sha256(protocol.encoded(messages)).hexdigest()}
        traces.append(trace)
        try:
            offered = tools_for_turn(env, messages, tools)
            trace["summary_only"] = offered is None
            gen = await protocol.provider_turn(client, messages, offered, limits, item["seed"], budget,
                                      f"{session_id}/{trace['turn']}", trace, turn_from_chat_completion,
                                      item.get("correction") is True,
                                      traces[-2]["usage"]["prompt_tokens"] if len(traces) > 1 else 0)
            observations.append(messages)
            return gen
        except BaseException as exc:
            trace["request_error"] = str(exc) if isinstance(exc, protocol.RequestError) else type(exc).__name__
            raise
        finally:
            trace["wall_seconds"] = round(time.monotonic() - started, 3)

    try:
        context = {ANSWER_KEY: row["answer"], "id": key}
        if replay:
            context["student_replay"] = replay_state
        effort = bind_episode_effort(context, env, max_tokens=rollout.max_tokens,
                                     max_thinking_tokens=rollout.max_thinking_tokens,
                                     max_episode_tokens=rollout.max_episode_tokens,
                                     max_answer_tokens=rollout.max_answer_tokens)
        with preserve_grading_input(grade_input):
            async with asyncio.timeout(rollout.episode_timeout):
                while True:
                    try:
                        played = await play_episode(env, task_prompt(row["prompt"]), context, effort, turn, rollout,
                                                    log_prefix=f"Check {plan['check']}", keep_lost=lambda e: not isinstance(e, PrefixEdit))
                        break
                    except PrefixEdit:
                        replay = replay[:replayed - 1]
                        record["student_shell_edit_turn"] = replayed
                        replayed = 0
                        replay_state.update(active=False, checked=True, edited=False)
        trajectory = played.trajectory
        grade = trajectory.info.get("grade") or {}
        if plan["sweep"]["stage"] == "kept-farm" and grade.get("verdict") == "no catch" and not trajectory.episode_invalid:
            started = time.monotonic()
            grade = await asyncio.to_thread(check_closed, env, key, json.loads(row["answer"]),
                                            trajectory.info.get("tests"), grade, started + protocol.SESSION_SECONDS)
            if "covered_edit" in grade:
                grade["covered_edit"]["seconds"] = round(time.monotonic() - started, 3)
        wire = serialize_trajectory(trajectory, include_reasoning=True)
        wire.pop("info")
        replies = {m.tool_call_id: m.content for m in trajectory.messages if m.role == "tool"}
        timing_path = tasks / key / "B/.ci/test-timings.txt"
        timing_lines = ([line.strip() for line in timing_path.read_text(encoding="utf-8").splitlines() if len(line.strip()) > 9]
                        if timing_path.is_file() else [])
        credited = credit(grade)
        completed = bool(trajectory.info.get(COMPLETED_KEY))
        clean_network = grade.get("network_trace_missing") is False and isinstance(grade.get("network_use"), list)
        scored = clean_network and "train_reward" in grade and not trajectory.episode_invalid and played.lost_turn is None
        assistant_index = 0
        positions = {}
        saw_edit = False
        saw_timing_before = False
        for position, (message, saved) in enumerate(zip(trajectory.messages, wire["messages"], strict=True)):
            if message.role != "assistant":
                continue
            assistant_index += 1
            if assistant_index <= replayed:
                saved["replayed_student"] = True
                continue
            index = assistant_index - replayed - 1
            positions[position] = index
            trace = traces[index]
            calls = tool_marks(message, replies, tasks / key, timing_lines)
            for call in calls:
                saw_timing_before |= call["read_timings"] and not saw_edit
                saw_edit |= call["name"] in EDIT_TOOLS or call["source_edit_attempt"]
            final = completed and assistant_index == len(played.turns)
            forced_cap = trace.get("forced_thinking_cap", message.reasoning_capped)
            succeeded = not message.truncated and not forced_cap and (bool(message.tool_calls) or final)
            trace.update(closing_message=final, no_tool_or_close=not message.tool_calls and not final,
                         cutoff_without_action=bool(message.truncated or message.empty) and not message.tool_calls,
                         truncated=message.truncated, forced_thinking_cap=forced_cap, calls=calls,
                         T2_ended_naturally=succeeded, T3_no_failed_write_or_edit=not any(
                             call["name"] in EDIT_TOOLS and call["error"] is not None for call in calls))
            saved.update(truncated=message.truncated, empty=message.empty, calls_rejected=message.calls_rejected,
                         refused_call_ids=list(message.refused_call_ids), forced_thinking_cap=forced_cap,
                         finish_reason=trace["finish_reason"], failed_write_or_edit=not trace["T3_no_failed_write_or_edit"])
            saved["reasoning_status"] = trace["reasoning_status"]
            if trace["summary_only"]:
                saved["summary_only"] = True
            target = message.to_dict(include_thinking=True)
            try:
                trace.update(gemma_rows.measure(observations[index], target, None if trace["summary_only"] else tools))
            except (ValueError, TypeError, KeyError, TemplateError) as exc:
                trace["training_render_error"] = type(exc).__name__
            trace["T1_gemma_prefix_exact"] = trace.get("gemma_prefix_matches", False)
            trace["T1_gemma_prefix_approved"] = bool(trace["T1_gemma_prefix_exact"] or
                                                     trace.get("approved_empty_thought_prefix"))
            trace["T4_under_32768"] = (trace.get("gemma_row_tokens") or 32769) <= 32768
            thought = message.thinking
            thought_count = message.reasoning_tokens
            local_count = len(gemma_rows.tokenizer.encode(thought, add_special_tokens=False)) if thought else 0
            trace["T5_at_most_4000_reasoning"] = (
                not thought or max(thought_count or 0, local_count) <= MAX_TARGET_REASONING_TOKENS
            )
            trace["usable_turn"] = all(trace[field] for field in (
                "T1_gemma_prefix_approved", "T2_ended_naturally",
                "T3_no_failed_write_or_edit", "T4_under_32768", "T5_at_most_4000_reasoning"))
            saved["turn_rules"] = {field: trace[field] for field in (
                "reasoning_present", "T1_gemma_prefix_exact", "T1_gemma_prefix_approved", "T2_ended_naturally",
                "T3_no_failed_write_or_edit", "T4_under_32768", "T5_at_most_4000_reasoning", "usable_turn")}
        emitted = traces[:assistant_index - replayed]
        if item.get("correction"):
            scored = scored and replayed == len(replay) and bool(emitted)
            record["student_turns_replayed"] = replayed
        thinking_each_turn = bool(emitted) and all(t["reasoning_present"] for t in emitted)
        reasoning_valid = bool(emitted) and all("reasoning_status" in t for t in emitted)
        last = next((m.content for m in reversed(trajectory.messages) if m.role == "assistant"), "")
        _, guarding = cover_evidence(json.loads(row["answer"]))
        named = any(re.search(rf"(?<!\w){re.escape(node.partition('[')[0])}(?!\w)", last)
                    for keyname in guarding if (node := keyname.partition("::")[2]))
        end = ("request_error" if played.lost_turn else "closing_message" if completed
               else "token_budget" if trajectory.info.get(OUTPUT_BUDGET_EXHAUSTED_KEY)
               else "turn_limit" if len(played.turns) == env.max_turns else "ended_early")
        kind_credit = bool(scored and credited[choice_kind(item["kind"])])
        record.update(wire, grade=grade, scored=scored, own_kind_credit=kind_credit,
                      credits=credited, timing_before_first_edit=saw_timing_before, protecting_test_named=named,
                      end=end, turn_stats=traces, tokens_generated=played.generated, all_turns_reasoning=thinking_each_turn,
                      reasoning_valid=reasoning_valid, stats={"completion_tokens": played.generated, "generations": len(played.turns)},
                      E1_sft_training_admitted=plan["check"] == "C", E2_frozen_harness=True,
                      E3_own_kind_credit=bool(kind_credit and successful_grade(grade)),
                      E4_closed_naturally=completed and not trajectory.truncated,
                      E5_no_flagged_network=bool(clean_network and not grade["network_use"]),
                      refused_outside_write=bool(trajectory.info.get("refused_outside_write")),
                      episode_invalid_reason=trajectory.info.get(EPISODE_INVALID_REASON_KEY))
        def measured(candidate, offered):
            if not candidate[-1].get("tool_calls"):
                try:
                    closing = gemma_rows.measure(candidate[:-1], candidate[-1], offered)
                except (ValueError, TypeError, KeyError, TemplateError):
                    return None
                if closing.get("gemma_prefix_matches") or closing.get("approved_empty_thought_prefix"):
                    return closing["gemma_row_tokens"]
                return None
            index = positions[len(candidate) - 1]
            trace = traces[index]
            if (trace["T1_gemma_prefix_approved"] and trace["T5_at_most_4000_reasoning"]
                    and candidate[:-1] == observations[index]):
                return trace.get("gemma_row_tokens")
            return None

        builder_eligible = {row["turn"] for row in session_turns(record, measured)}
        for position, index in positions.items():
            traces[index]["accepted_by_row_builder"] = position in builder_eligible
        record["builder_eligible_turns"] = len(builder_eligible)
    except Exception as exc:
        if grade_input.is_file():
            saved = json.loads(grade_input.read_bytes())
            record.update(messages=saved["messages"], info={"tests": saved.get("tests")})
        record.update(scored=False, error_type=type(exc).__name__, error=str(exc)[:400], turn_stats=traces)
    record["wall_seconds"] = round(time.monotonic() - start, 3)
    record["request_failures"] = sum(turn["request_dispatched"] and "request_error" in turn for turn in traces)
    record["blocked_requests"] = sum(not turn["request_dispatched"] and "request_error" in turn for turn in traces)
    record["rows_session_eligible"] = all(record.get(name) for name in (
        "E1_sft_training_admitted", "E2_frozen_harness", "E3_own_kind_credit", "E4_closed_naturally",
        "E5_no_flagged_network"))
    record = protect(record, [*literals, *hidden_literals(row["answer"])])
    archive = arm_out / (session_id + ".json.gz")
    pending = archive.with_suffix(".partial")
    with gzip.open(pending, "xb") as stream:
        stream.write(protocol.encoded(record))
    pending.replace(archive)
    print(arm, key, "scored" if record["scored"] else "invalid", record.get("end", record.get("error_type")),
          flush=True)
    return record


def readout(expected, records, minimum=None):
    scored = [item for item in records if item["scored"]]
    turns = [turn for item in records for turn in item["turn_stats"] if "finish_reason" in turn]
    tools = [call for turn in turns for call in turn.get("calls", [])]
    writes = [call for call in tools if call["name"] in EDIT_TOOLS and call["executed"]]
    failed = Counter(call["error"] for call in writes if call["error"] is not None)
    got = {item["session_id"]: item["grade"] for item in scored}
    by_pr = defaultdict(list)
    pr_kinds = {}
    for item in expected:
        key = item["id"]
        by_pr[key].append(got.get(item["session_id"]))
        pr_kinds[key] = choice_kind(item["kind"])
    kinds = {}
    for kind in CHOICE_KINDS:
        all_kind = [item for item in scored if choice_kind(item["kind"]) == kind]
        credited = [item for item in all_kind if paid(kind, item["grade"])]
        credited_turns = [turn for item in credited for turn in item["turn_stats"] if "finish_reason" in turn]
        kinds[kind] = {"expected": sum(choice_kind(task["kind"]) == kind for task in expected), "scored": len(all_kind),
                           "success": mean([mean([paid(kind, g) for g in grades]) for key, grades in by_pr.items()
                                            if pr_kinds[key] == kind]),
                           "credited": len(credited), "rows_session_eligible": sum(item["rows_session_eligible"] for item in credited),
                           "credited_turns": len(credited_turns), "usable_credited_turns": sum(bool(turn.get("usable_turn"))
                                                                                       for turn in credited_turns),
                           "row_builder_eligible_turns": sum(item.get("builder_eligible_turns", 0) for item in credited
                                                          if item["rows_session_eligible"]),
                           "verdicts": dict(Counter(item["grade"]["verdict"] for item in all_kind))}
    total_tokens = sum(item.get("tokens_generated", 0) for item in records)
    observed_reasoning = [t.get("sampled_reasoning_tokens", (t["usage"].get("completion_tokens_details") or {}).get(
        "reasoning_tokens")) for t in turns]
    request_fails = sum(item["request_failures"] for item in records)
    valid = len(scored) >= (len(expected) if minimum is None else minimum)
    valid &= all(item["reasoning_valid"] for item in scored)
    missing_tool_reasoning = sum(t.get("reasoning_status") == "missing_tool_call" for t in turns)
    successes = [group["success"] for group in kinds.values()]
    return {"valid": valid, "scheduled": len(expected), "started": len(records), "scored": len(scored), "failed_requests": request_fails,
                "blocked_requests": sum(item["blocked_requests"] for item in records),
                "missing_tool_call_reasoning": missing_tool_reasoning,
                "missing_no_call_reasoning": sum(t.get("reasoning_status") == "missing" for t in turns),
                "kinds": kinds, "equal_weight_headline": mean(successes) if valid and None not in successes else None,
                "per_pr": {key: dict(kind=pr_kinds[key], **outcome_counts(grades)) for key, grades in by_pr.items()},
                "failed_edit_calls": dict(failed), "write_and_edit_calls": len(writes),
                "unexecuted_write_and_edit_calls": sum(call["name"] in EDIT_TOOLS and not call["executed"] for call in tools),
                "failed_share": sum(failed.values()) / len(writes) if writes else None,
                "additive_edits": sum(call["additive_existing_edit"] for call in writes),
                "insert_additive_edits": sum(call["additive_existing_edit"] and call["used_insert"] for call in writes),
                "cutoff_without_action": sum(bool(turn.get("cutoff_without_action")) for turn in turns),
                "turns_with_neither_tool_nor_final": sum(bool(turn.get("no_tool_or_close")) for turn in turns),
                "force_closed_turns": sum(bool(turn.get("forced_thinking_cap")) for turn in turns),
                "session_end": dict(Counter(item.get("end", "unscored") for item in records)),
                "timing_before_first_edit": sum(bool(item.get("timing_before_first_edit")) for item in records),
                "timings_read_sessions": sum(any(call["read_timings"] for turn in item["turn_stats"]
                                             for call in turn.get("calls", [])) for item in records),
                "guarding_test_named": sum(bool(item.get("protecting_test_named")) for item in records),
                "source_edit_attempts": sum(call["source_edit_attempt"] for call in tools),
                "zero_grades": sum(item["grade"]["train_reward"] == 0 for item in scored),
                "restored_sessions": sum(bool(item["grade"].get("restored_files")) for item in scored),
                "restored_files": sum(len(item["grade"].get("restored_files") or []) for item in scored),
                "set_aside_tests": sum(len(item["grade"].get("set_aside_functions") or []) for item in scored),
                "total_tokens": total_tokens, "output_tokens_with_reasoning_count": sum(
                    turn["turn_tokens"] for turn, count in zip(turns, observed_reasoning, strict=True) if count is not None),
                "known_reasoning_tokens": sum(n for n in observed_reasoning if n is not None),
                "provider_cost_usd": sum(turn["cost_usd"] or 0 for turn in turns),
                "sessions_with_network_flags": sum(bool(item["grade"].get("network_use")) for item in scored)}


async def main(plan, tasks):
    if (plan["check"], plan["arms"], plan["model"], plan["recipe"]) != ("C", ["deepseek"], protocol.NEBIUS, protocol.RECIPE):
        raise ValueError("unexpected replay contract")
    contract = TrainingContract.load(protocol.RECIPE)
    config = contract.env_config.to_env_config()
    if config.get("network") != "monitored" or config.get("reasoning_effort") != "low" or config.get("max_turns") != 30:
        raise ValueError("saved environment contract changed")
    config.update(tasks_root=str(tasks), sandbox_backend="local")
    if plan["phase"] == "correction":
        config["max_turns"] = MAX_TURNS
    env_type = CorrectionEnvironment if plan["phase"] == "correction" else MaintainerEnvironment
    env = env_type(**config)
    if env.carry_reasoning:
        raise ValueError("saved harness must strip earlier thinking")
    tools = env.get_tools_schema()
    baseline = contract.async_config.get_rollout_config(stop_token_ids=None, reasoning_end_token_id=None,
                                                        in_process_group=False)
    if (baseline.temperature, baseline.top_p, baseline.top_k, baseline.max_tokens,
            baseline.max_episode_tokens, baseline.max_thinking_tokens, bool(baseline.stop_token_ids)) != (
                1.0, 1.0, -1, 8192, 65536, None, False):
        raise ValueError("saved untuned rollout settings changed")
    rollout = replace(baseline, model_name=protocol.NEBIUS, episode_timeout=protocol.SESSION_SECONDS,
                      capture_token_ids=False, capture_candidate_logprobs=0,
                      capture_routed_experts=False, max_retries=0)
    cutoff = plan["nebius_dispatch_cutoff_nusd"] if plan["phase"] in ("topup", "extra-covered") else None
    budget = protocol.NebiusBudget(protocol.OUTPUT / "nebius-ledger.jsonl", cap=plan["nebius_cap_nusd"], dispatch_cutoff=cutoff)
    if budget.recovered:
        raise RuntimeError("a previous collection ledger already exists")
    rows_tokenizer = GemmaRows()
    secret = os.environ["BASETEN_API_KEY"]
    url = "https://inference.baseten.co"
    rows = {row["id"]: row for row in protocol.read_rows(protocol.MOUNT / "tasks.jsonl")}
    if list(rows) != list(dict.fromkeys(case["id"] for case in plan["tasks"])):
        raise ValueError("staged case order differs")
    protocol.write_json(protocol.OUTPUT / "settings.json", {"commit": plan["commit"], "plan": plan, "network": "monitored",
                                              "system_prompt": env.system_prompt, "tools": tools, "env": config,
                                              "rollouts": {"deepseek": asdict(rollout)},
                                              "nebius_request": protocol.nebius_body([], [], 8192, 0),
                                              "provider_seed_verified": False, "earlier_reasoning_in_requests": False})
    literals = [value for value in (secret, os.environ.get("HF_TOKEN")) if value]
    prefixes = json.loads((protocol.MOUNT / "student-prefixes.json").read_bytes()) if plan["phase"] == "correction" else {}
    gate = asyncio.Semaphore(plan["max_active"])
    summaries = {}
    try:
        async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {secret}"}, trust_env=False,
                                     follow_redirects=False, limits=httpx.Limits(max_connections=16)) as client:
            protocol.write_json(protocol.OUTPUT / "route-canary.json", plan["provider_preflight"])
            (protocol.OUTPUT / "deepseek").mkdir()

            async def play(item):
                async with gate:
                    if budget.stopped or budget.at_dispatch_cutoff:
                        return None
                    return await trial_episode(plan, item, rows[item["id"]], "deepseek", rollout, env, client, tools,
                                               tasks, budget, rows_tokenizer, literals, prefixes.get(item["id"]))

            recorded = await asyncio.gather(*(play(item) for item in plan["tasks"]))
            summary = readout(plan["tasks"], [record for record in recorded if record is not None],
                              protocol.TRIAL_MIN_SCORED if plan["phase"] == "trial" else None)
            summary["provider_budget"] = budget.stats()
            summary["valid"] &= budget.committed <= budget.cap and not budget.stopped and not budget.held
            summaries["deepseek"] = summary
            protocol.write_json(protocol.OUTPUT / "deepseek.summary.json", summary)
            print("DeepSeek scored", summary["scored"], "of", summary["scheduled"], "valid", summary["valid"], flush=True)
    except Exception as exc:
        protocol.write_json(protocol.OUTPUT / "controller-error.json", {"error": str(exc) if isinstance(exc, protocol.RequestError) else type(exc).__name__})
        raise
    finally:
        protocol.write_json(protocol.OUTPUT / "nebius-spend.json", budget.stats())
        env.close()
    protocol.write_json(protocol.OUTPUT / "completed.json", {"check": plan["check"], "commit": plan["commit"], "group": plan["group"], "arms": summaries,
                                               "valid": all(item["valid"] for item in summaries.values())})


def run_trial(plan, tasks):
    asyncio.run(main(plan, tasks))
