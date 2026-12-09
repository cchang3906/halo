import argparse
import asyncio
import hashlib
import json
import logging
import sys
import time
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

from ci_maintainer.choice_report import choice_scores, outcome_counts, rows
from ci_maintainer.choice_split import CATEGORIES, CHOICE_KINDS, choice_kind
from ci_maintainer.collection.protocol import RECIPE, SESSION_SECONDS
from ci_maintainer.environment import MaintainerEnvironment, UnprivilegedSandbox
from ci_maintainer.network import install_strace
from ci_maintainer.sweep_admission import verify_dataset, verify_evaluation_roster
from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.episodes.episode_keys import ANSWER_KEY, EPISODE_ERROR_KEY
from halo.environments.episodes.messages import task_prompt
from halo.environments.registry import register_environment
from halo.environments.rollouts.eval_runner import run_episode
from halo.environments.sandbox.local import LAUNCH_TIMEOUT_SECONDS
from halo.inference.openai_client import build_openai_client
from scripts.cli_arguments import add_openai_endpoint_args
from scripts.environments.inference.eval_env import configure_cli_logging, parse_args, run_generic_env_eval

WORKERS = 16
ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "ci_maintainer/tasks/choice-split.jsonl"
session_deadline = ContextVar("ci_maintainer_eval_deadline")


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


def task_seed(seed, case):
    digest = hashlib.sha256(f"{seed}/{case}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


async def score_sessions(dataset, labels, seed, env, rollout, client):
    slots = asyncio.Semaphore(WORKERS)

    async def one(row):
        key = row["id"]
        async with slots:
            token = session_deadline.set(time.monotonic() + SESSION_SECONDS)
            try:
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
                return key, grade, "scored"
            except TimeoutError:
                if time.monotonic() >= session_deadline.get():
                    return key, {"verdict": "timed_out"}, "timed_out"
                return key, None, "unscored"
            except Exception:
                return key, None, "unscored"
            finally:
                session_deadline.reset(token)

    results = await asyncio.gather(*(one(row) for row in dataset))
    scores = choice_scores({key: [grade] for key, grade, _ in results}, labels)
    for kind in CHOICE_KINDS:
        counts = scores[kind]
        counts["credited_prs"] = round((counts["success"] or 0) * counts["scored_prs"])
        counts["timed_out"] = sum(
            state == "timed_out" and choice_kind(labels[key]["category"]) == kind for key, _, state in results
        )
    scores["per_pr"] = {key: outcome_counts([grade]) for key, grade, _ in results}
    return scores


def score(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("/tasks/final-tasks.jsonl"))
    parser.add_argument("--tasks-root", type=Path, default=Path("/tasks/tasks"))
    add_openai_endpoint_args(parser, model_help="Served model name.")
    args = parser.parse_args(argv)
    ids = verify_dataset(args.dataset, {"grpo", "final"}, network="monitored")
    manifest = json.loads(args.dataset.with_suffix(".sweep.json").read_bytes())
    dataset = rows(args.dataset)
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
    contract = TrainingContract.load(str(ROOT / RECIPE))
    config = contract.env_config.to_env_config()
    install_strace()
    sandbox = EvaluationSandbox(network="monitored", **config["sandbox_options"])
    env = build_eval_environment(dict(config, tasks_root=str(args.tasks_root), sandbox=sandbox))
    try:
        env.verify_backend()
        rollout = replace(contract.rollout_config(env), model_name=args.model, episode_timeout=SESSION_SECONDS)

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
    measured = scores.pop("macro_success")
    per_pr = scores.pop("per_pr")
    headline = measured if complete else None
    sys.stdout.write(
        json.dumps(
            {
                "model": args.model,
                "seed": args.seed,
                "dataset_sha256": manifest["dataset_sha256"],
                "sessions": len(ids),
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
    return int(not complete or headline is None)


def main():
    if sys.argv[1:2] == ["score"]:
        return score(sys.argv[2:])
    register_environment("ci_maintainer", build_eval_environment, override=True)
    configure_cli_logging()
    args = parse_args()
    network = json.loads(args.env_kwargs).get("network", "monitored")
    verify_dataset(args.dataset, {"grpo", "check", "final"}, network=network)
    if network == "monitored":
        install_strace()
    run_generic_env_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
