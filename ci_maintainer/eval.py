import argparse
import asyncio
import hashlib
import json
import logging
import os
import stat
import sys
import tempfile
import time
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
from huggingface_hub import snapshot_download
from openai import AsyncOpenAI

from ci_maintainer.choice_report import choice_scores, outcome_counts, rows
from ci_maintainer.choice_split import CATEGORIES, CHOICE_KINDS, choice_kind
from ci_maintainer.collection.practice import practice_groups
from ci_maintainer.collection.prepare import prepare_visible
from ci_maintainer.collection.protocol import RECIPE, SESSION_SECONDS
from ci_maintainer.covered_judge import check_closed
from ci_maintainer.environment import MaintainerEnvironment, UnprivilegedSandbox, preserve_grading_input
from ci_maintainer.eval_release import DATA, verify_release
from ci_maintainer.network import install_strace
from ci_maintainer.sweep_admission import verify_dataset, verify_evaluation_roster
from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.episodes.episode_keys import ANSWER_KEY, EPISODE_ERROR_KEY
from halo.environments.episodes.messages import task_prompt
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.registry import register_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import eval_runner
from halo.environments.rollouts.eval_runner import run_episode
from halo.environments.sandbox.local import LAUNCH_TIMEOUT_SECONDS
from halo.inference.openai_client import build_openai_client
from scripts.cli_arguments import add_openai_endpoint_args
from scripts.environments.inference.eval_env import configure_cli_logging, parse_args, run_generic_env_eval

WORKERS = 16
MAX_TURNS = 48
TOP_P = 0.95
ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "ci_maintainer/tasks/choice-split.jsonl"
session_deadline = ContextVar("ci_maintainer_eval_deadline")


def require_checkout_runner():
    path = Path(eval_runner.__file__).resolve()
    expected = (ROOT / "halo/environments/rollouts/eval_runner.py").resolve()
    if path != expected:
        raise SystemExit(
            f"Loaded Halo eval runner from {path}; expected {expected}. Put the submission checkout first on PYTHONPATH."
        )

    tools = [{"type": "function", "function": {"name": "probe", "parameters": {"type": "object", "properties": {}}}}]
    env = SimpleNamespace(
        max_turns=MAX_TURNS,
        summary_only_final_turn=MaintainerEnvironment.summary_only_final_turn,
        get_tools_schema=lambda: tools,
    )
    offered = []

    def capture(request):
        body = json.loads(request.content)
        offered.append(body.get("tools", "absent"))
        return httpx.Response(
            200,
            json={
                "id": "probe",
                "object": "chat.completion",
                "created": 0,
                "model": "probe",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
                ],
            },
        )

    async def probe():
        async with AsyncOpenAI(
            base_url="http://in-memory/v1",
            api_key="probe",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(capture)),
        ) as client:
            rollout = RolloutConfig(model_name="probe", max_tokens=1)
            effort = EpisodeEffort(level=None, thinking_cap=None, max_tokens=1)
            for prior_turns in (MAX_TURNS - 2, MAX_TURNS - 1):
                messages = [{"role": "assistant", "content": "ok"}] * prior_turns
                await eval_runner._request_turn(client, env, {}, messages, rollout, effort)

    asyncio.run(probe())
    if offered != [tools, "absent"]:
        raise SystemExit(f"Halo eval preflight failed: turn {MAX_TURNS - 1} must offer tools and turn {MAX_TURNS} must omit them.")
    sys.stderr.write(f"Halo eval preflight passed (turns {MAX_TURNS - 1} and {MAX_TURNS}): {path}\n")


def require_private_answers(path):
    info = Path(path).stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
        raise SystemExit("The evaluation dataset contains answers. It must be a root-owned regular file with mode 0600 or 0400.")


class EvaluationSandbox(UnprivilegedSandbox):
    def _run_in_new_session(self, argv, *, timeout, started=None, inherited=(), **kwargs):
        remaining = session_deadline.get() - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("CI maintainer session deadline reached")
        if started is not None and remaining <= timeout + LAUNCH_TIMEOUT_SECONDS:
            inherited = (*inherited, started[1])
            started = None
        return super()._run_in_new_session(
            argv, timeout=min(timeout, remaining), started=started, inherited=inherited, **kwargs
        )


def build_eval_environment(config):
    network = config.get("network", "monitored")
    if network not in ("monitored", "isolated"):
        raise SystemExit("CI maintainer evaluation requires monitored or isolated network")
    if (config.get("sandbox_backend") or "local").lower() != "local":
        raise SystemExit("CI maintainer evaluation requires the local sandbox")
    if config.get("reasoning_effort", "low") != "low":
        raise SystemExit("CI maintainer evaluation requires reasoning_effort=low")
    return MaintainerEnvironment(**dict(config, network=network, sandbox_backend="local", reasoning_effort="low"))


def scoring_contract():
    contract = TrainingContract.load(str(ROOT / RECIPE))
    return contract, dict(contract.env_config.to_env_config(), max_turns=MAX_TURNS)


def scoring_rollout(contract, env, model):
    return replace(contract.rollout_config(env), model_name=model, episode_timeout=SESSION_SECONDS, top_p=TOP_P)


def task_seed(seed, case):
    digest = hashlib.sha256(f"{seed}/{case}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


async def score_sessions(dataset, labels, seed, env, rollout, client):
    slots = asyncio.Semaphore(WORKERS)

    async def one(row):
        key = row["id"]
        async with slots:
            postgrade = False
            token = session_deadline.set(time.monotonic() + SESSION_SECONDS)
            try:
                receipts = getattr(env, "grade_inputs", None)
                path = receipts / (hashlib.sha256(key.encode()).hexdigest() + ".json") if receipts else None
                with preserve_grading_input(path):
                    async with asyncio.timeout(SESSION_SECONDS):
                        trajectory = await run_episode(
                            env,
                            task_prompt(row["prompt"]),
                            {"id": key, ANSWER_KEY: row[ANSWER_KEY]},
                            client,
                            rollout=rollout,
                            extra_body={"seed": task_seed(seed, key)},
                        )
                if time.monotonic() >= session_deadline.get():
                    return key, {"verdict": "timed_out"}, "timed_out"
                grade = trajectory.info.get("grade")
                if (
                    trajectory.episode_invalid
                    or EPISODE_ERROR_KEY in trajectory.info
                    or not grade
                    or grade.get("network_trace_missing") is not False
                    and not grade.get("network_use")
                ):
                    return key, None, "unscored"
                if choice_kind(labels[key]["category"]) == "covered" and grade["verdict"] == "no catch":
                    postgrade = True
                    deadline = time.monotonic() + SESSION_SECONDS
                    session_deadline.set(deadline)
                    started = time.monotonic()
                    grade = await asyncio.to_thread(check_closed, env, key, json.loads(row[ANSWER_KEY]),
                                                    trajectory.info.get("tests"), grade, deadline)
                    if "covered_edit" in grade:
                        grade["covered_edit"]["seconds"] = round(time.monotonic() - started, 3)
                    if path is not None and "covered_edit" in grade:
                        path.with_suffix(".grade.json").write_text(json.dumps(grade), encoding="utf-8")
                    if grade.get("network_trace_missing") and not grade.get("network_use"):
                        return key, None, "unscored"
                return key, grade, "scored"
            except TimeoutError:
                if not postgrade and time.monotonic() >= session_deadline.get():
                    return key, {"verdict": "timed_out"}, "timed_out"
                return key, None, "unscored"
            except Exception:
                return key, None, "unscored"
            finally:
                session_deadline.reset(token)

    results = await asyncio.gather(*(one(row) for row in dataset))
    scores = exam_scores({key: [grade] for key, grade, _ in results}, labels)
    for kind in CHOICE_KINDS:
        counts = scores[kind]
        counts["timed_out"] = sum(
            state == "timed_out" and choice_kind(labels[key]["category"]) == kind for key, _, state in results
        )
    scores["per_pr"] = {key: outcome_counts([grade]) for key, grade, _ in results}
    for key, grade, _ in results:
        if grade and "covered_edit" in grade:
            receipt = grade["covered_edit"]
            scores["per_pr"][key]["covered_edit"] = {k: receipt[k] for k in ("status", "scope", "reason", "seconds") if k in receipt}
    return scores


def exam_scores(by_pr, labels):
    return choice_scores(by_pr, labels, count_unscored=True)


def evaluation_data(path, stages):
    require_private_answers(path)
    ids = verify_dataset(path, stages, network="monitored")
    manifest = json.loads(path.with_suffix(".sweep.json").read_bytes())
    dataset = rows(path)
    labels = {row["id"]: row for row in rows(LABELS) if row["id"] in ids}
    if (
        len(ids) != len(dataset)
        or labels.keys() != ids
        or any(
            row["category"] not in CATEGORIES or not row["verified_for_assigned_category"] for row in labels.values()
        )
    ):
        raise ValueError("Evaluation requires a distinct verified category label for each admitted PR")
    verify_evaluation_roster(manifest, (label["category"] for label in labels.values()))
    return dataset, labels, manifest["dataset_sha256"]


def load_test_roster(path, include_exam_from):
    if not include_exam_from:
        return evaluation_data(path, {"grpo", "final"})
    dataset, labels, _ = evaluation_data(path, {"final"})
    source, source_labels, _ = evaluation_data(include_exam_from, {"grpo"})
    exam = set(practice_groups(source_labels)["exam"])
    if exam.intersection(labels):
        raise ValueError("Duplicate PR in the combined Test roster")
    dataset.extend(row for row in source if row["id"] in exam)
    labels.update({key: source_labels[key] for key in exam})
    digest = hashlib.sha256()
    for row in dataset:
        digest.update((json.dumps(row, sort_keys=True) + "\n").encode())
    return dataset, labels, digest.hexdigest()


def prepare_release(repo, private, public):
    snapshot_download(repo, repo_type="dataset", token=False, local_dir=private,
                      allow_patterns=[DATA, "tasks/*.tgz"], max_workers=4)
    (private / DATA).chmod(0o600)
    require_private_answers(private / DATA)
    dataset, labels, checksum = verify_release(private, {row["id"]: row for row in rows(LABELS)})
    tasks = prepare_visible({"tasks": dataset}, ROOT, mount=private, output=private, public=public)
    return dataset, labels, checksum, tasks


def score(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, default=Path("/tasks/final-tasks.jsonl"))
    source.add_argument("--release", help="Fetch the pinned evaluation dataset and build its environments.")
    parser.add_argument("--include-exam-from", type=Path, help="Add only the frozen exam PRs from the monitored release.")
    parser.add_argument("--tasks-root", type=Path, default=Path("/tasks/tasks"))
    parser.add_argument("--receipts-dir", type=Path, default=Path("eval-receipts"))
    add_openai_endpoint_args(parser, model_help="Served model name.")
    args = parser.parse_args(argv)
    require_checkout_runner()
    with ExitStack() as stack:
        if args.release:
            if args.include_exam_from:
                parser.error("--release already includes the complete Test roster")
            if os.geteuid() != 0:
                parser.error("--release needs root to build and isolate test environments")
            private = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ci-eval-", dir="/root")))
            public = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ci-eval-", dir="/var/tmp")))
            dataset, labels, dataset_sha256, args.tasks_root = prepare_release(args.release, private, public)
        else:
            dataset, labels, dataset_sha256 = load_test_roster(args.dataset, args.include_exam_from)
        return run_score(args, dataset, labels, dataset_sha256)


def run_score(args, dataset, labels, dataset_sha256):
    contract, config = scoring_contract()
    install_strace()
    sandbox = EvaluationSandbox(network="monitored", **config["sandbox_options"])
    env = build_eval_environment(dict(config, tasks_root=str(args.tasks_root), sandbox=sandbox))
    try:
        env.verify_backend()
        args.receipts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        env.grade_inputs = Path(tempfile.mkdtemp(prefix=f"seed-{args.seed}-", dir=args.receipts_dir)).resolve()
        sys.stderr.write(f"Private pre-grading transcripts and test snapshots: {env.grade_inputs}\n")
        rollout = scoring_rollout(contract, env, args.model)

        async def run():
            async with build_openai_client(args.base_url, args.api_key) as client:
                return await score_sessions(dataset, labels, args.seed, env, rollout, client)

        previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            scores = asyncio.run(run())
        finally:
            logging.disable(previous)
    finally:
        env.close()
        sandbox.close()
    complete = all(scores[kind]["unscored_sessions"] == 0 for kind in CHOICE_KINDS)
    headline = scores.pop("macro_success")
    per_pr = scores.pop("per_pr")
    sys.stdout.write(
        json.dumps(
            {
                "model": args.model,
                "seed": args.seed,
                "dataset_sha256": dataset_sha256,
                "sessions": len(dataset),
                "workers": WORKERS,
                "session_seconds": SESSION_SECONDS,
                "complete": complete,
                "headline": headline,
                "by_kind": scores,
                "per_pr": per_pr,
            }
        )
        + "\n"
    )
    return int(headline is None)


def main():
    if sys.argv[1:2] == ["score"]:
        return score(sys.argv[2:])
    register_environment("ci_maintainer", build_eval_environment, override=True)
    configure_cli_logging()
    args = parse_args()
    require_checkout_runner()
    network = json.loads(args.env_kwargs).get("network", "monitored")
    verify_dataset(args.dataset, {"grpo", "check", "final"}, network=network)
    require_private_answers(args.dataset)
    if network == "monitored":
        install_strace()
    run_generic_env_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
