import argparse
import io
import json
import os
import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree.ElementTree import ParseError

from ci_maintainer import replay_suite as replay
from ci_maintainer.choice_split import runnable_in_group
from ci_maintainer.environment import UnprivilegedSandbox
from ci_maintainer.grader import junit_target
from ci_maintainer.network import ISOLATED_ENV, OFFLINE_ENV
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError

DATASET = "grpo-monitored-tasks.jsonl"
REPORT = "monitored-baseline.jsonl"
ADMISSION = "grpo-monitored-admission.json"


def command_for(task, workdir, facts, suite, network="monitored", *, staged=False):
    tree = Path(workdir) / "checkout"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        **facts.get("env", {}),
        "JAX_PLATFORMS": "cpu",
        **(OFFLINE_ENV if network == "monitored" else ISOLATED_ENV),
    }
    if facts.get("source_dir"):
        env["REPLAY_PRE"] = "{tree}/" + facts["source_dir"]
    pytest, env = replay.pytest_launch(task / "env/bin/python", tree, env)
    copy = shlex.join(["cp", "-RP", "--preserve=mode,timestamps", "--", str(task / "B"), str(tree)])
    argv = [
        "/usr/bin/env",
        *(f"{key}={value}" for key, value in env.items()),
        str(pytest),
        *suite,
        f"--junitxml={Path(workdir) / 'outcomes.xml'}",
    ]
    run = f"cd {shlex.quote(str(tree))} && exec {shlex.join(argv)}"
    return run if staged else f"{copy} && {run}"


def status_mismatches(base, archived, observed):
    files = set(replay.files(base))
    return [
        {
            "test_id": key,
            "path": junit_target(key, files),
            "expected": archived.get(key),
            "observed": observed.get(key),
            "reason": (
                "unexpected test"
                if key not in archived
                else "missing test"
                if key not in observed
                else "status changed"
            ),
        }
        for key in sorted(archived.keys() | observed.keys())
        if archived.get(key) != observed.get(key)
    ]


def check_case(task, scope, timeout, network="monitored"):
    task = task.absolute()
    report = {
        "id": task.name,
        "network_use": [],
        "network_trace_missing": None,
        "exact_archive_match": False,
        "mismatches": [],
    }
    missing = next(
        (
            name
            for name in ("env/bin/python", "env/bin/pytest")
            if not ((task / name).is_file() and os.access(task / name, os.X_OK))
        ),
        None,
    )
    report["missing_runtime"] = missing
    if not isinstance(scope, dict):
        return dict(report, status="missing_scope", reason="no recorded pytest arguments for this PR")
    report["scope_source"] = scope.get("source")
    suite = scope.get("pytest_args")
    if not isinstance(suite, list) or not suite or not all(isinstance(arg, str) and arg for arg in suite):
        return dict(
            report, status="missing_scope", reason=scope.get("reason") or "recorded pytest arguments are invalid"
        )
    report["pytest_args"] = suite
    if missing:
        return dict(report, status="missing_runtime", reason=f"{missing} is absent or non-executable")
    reference = task / "base-outcomes.json"
    try:
        archived = json.loads(reference.read_bytes())
        facts = json.loads((task / "task.json").read_bytes())
        if (
            not isinstance(archived, dict)
            or not archived
            or any(not isinstance(status, str) or status not in replay.RANK for status in archived.values())
        ):
            raise ValueError("expected a nonempty archived outcome map")
        if not isinstance(facts, dict) or not isinstance(facts.get("env", {}), dict):
            raise ValueError("expected task metadata with an environment mapping")
        if not (task / "B").is_dir():
            raise ValueError("B checkout directory is absent")
    except (OSError, ValueError) as error:
        return dict(report, status="missing_input", reason=str(error))
    report.update(archived_tests=len(archived), reference_sha256=replay.sha(reference))

    started = time.monotonic()
    session = result = content = None
    error = None
    try:
        with UnprivilegedSandbox(network=network, memory_limit_mb=0).open_session() as session:
            result = session.run(command_for(task, session.workdir, facts, suite, network), language="bash", timeout=timeout)
            content = session.read_file("outcomes.xml")
    except (OSError, ValueError, SandboxAgentFault, SandboxInfraError) as failure:
        error = str(failure)
    trace = session.network_trace if session is not None else None
    report.update(
        seconds=round(time.monotonic() - started, 3),
        network_use=sorted(trace.destinations) if trace else [],
        network_trace_missing=network == "monitored" and (trace is None or trace.missing or not trace.commands),
        pytest_exit=result.returncode if result is not None else None,
    )
    if content is not None:
        try:
            observed = replay.outcomes(io.StringIO(content))
            report.update(
                observed_tests=len(observed),
                exact_archive_match=observed == archived,
                mismatches=status_mismatches(task / "B", archived, observed) if observed != archived else [],
            )
        except ParseError as failure:
            error = f"invalid JUnit output: {failure}"

    if report["network_use"]:
        return dict(report, status="outbound", reason="observed non-loopback network destinations")
    if report["network_trace_missing"]:
        return dict(report, status="missing_trace", reason=error or "the network trace was incomplete")
    if result is not None and result.returncode in (126, 127):
        return dict(
            report,
            status="missing_runtime",
            missing_runtime="env/bin/pytest",
            reason=result.stderr.strip()[-400:] or "the pinned pytest launcher could not start",
        )
    if error or content is None or result.returncode not in (0, 1):
        detail = (result.stderr + result.stdout).strip()[-400:] if result is not None else ""
        return dict(report, status="incomplete", reason=error or detail or "pytest did not finish the recorded suite")
    if not report["exact_archive_match"]:
        return dict(report, status="mismatch", reason="pytest outcomes differ from the archived visible suite")
    return dict(report, status="passed")


def read_dataset(path):
    rows = [(json.loads(line)["id"], line) for line in path.read_bytes().splitlines() if line.strip()]
    ids = [case_id for case_id, _ in rows]
    if (
        not ids
        or any(
            not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", case_id)
            for case_id in ids
        )
        or len(ids) != len(set(ids))
    ):
        raise ValueError("expected a nonempty GRPO dataset with distinct task IDs")
    return rows


def admitted(report):
    return (
        report.get("status") == "passed"
        and report.get("exact_archive_match") is True
        and report.get("network_use") == []
        and report.get("network_trace_missing") is False
    )


def approved_ids(reports):
    return [report["id"] for report in reports if admitted(report) and runnable_in_group(report["id"], "grpo")]


def write_admission(output, rows, reports):
    if [case_id for case_id, _ in rows] != [report["id"] for report in reports]:
        raise ValueError("baseline reports must cover every GRPO input row in order")
    filtered, report_path = output / DATASET, output / REPORT
    with report_path.open("x", encoding="utf-8", newline="\n") as stream:
        for report in reports:
            stream.write(json.dumps(report) + "\n")
    approved = approved_ids(reports)
    approved_set = set(approved)
    with filtered.open("xb") as stream:
        for case_id, line in rows:
            if case_id in approved_set:
                stream.write(line + b"\n")
    with (output / ADMISSION).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {
                "dataset_sha256": replay.sha(filtered),
                "report_sha256": replay.sha(report_path),
                "approved_ids": approved,
            },
            stream,
        )
        stream.write("\n")
    return approved


def verify_admission(sources):
    if isinstance(sources, str):
        sources = [sources]
    if not sources or len(sources) != 1 or Path(sources[0]).name != DATASET:
        raise ValueError(f"monitored GRPO requires one local {DATASET}")
    dataset = Path(sources[0])
    manifest_path, report_path = dataset.with_name(ADMISSION), dataset.with_name(REPORT)
    try:
        manifest = json.loads(manifest_path.read_bytes())
        if replay.sha(dataset) != manifest["dataset_sha256"] or replay.sha(report_path) != manifest["report_sha256"]:
            raise ValueError("SHA-256 mismatch in the monitored GRPO admission artifacts")
        reports = [json.loads(line) for line in report_path.read_bytes().splitlines() if line.strip()]
        approved = approved_ids(reports)
        if (
            len({report["id"] for report in reports}) != len(reports)
            or [case_id for case_id, _ in read_dataset(dataset)] != approved
            or approved != manifest["approved_ids"]
        ):
            raise ValueError("monitored GRPO rows differ from the admitted baseline cases")
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"cannot verify monitored GRPO admission beside {dataset}: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay the recorded visible suites before monitored GRPO.")
    parser.add_argument("--dataset", type=Path, required=True, help="Frozen GRPO JSONL with one row per PR")
    parser.add_argument(
        "--tasks-root", type=Path, required=True, help="Directory containing each PR's B and pinned env"
    )
    parser.add_argument(
        "--scopes", type=Path, required=True, help="JSON object mapping PR IDs to pytest_args and source"
    )
    parser.add_argument("--output", type=Path, required=True, help="Directory for the report and filtered admission")
    parser.add_argument("--timeout", type=float, default=3600.0, help="Seconds allowed per PR")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.timeout <= 0:
        parser.error("jobs and timeout must be positive")
    rows = read_dataset(args.dataset)
    scopes = json.loads(args.scopes.read_bytes())
    if not isinstance(scopes, dict):
        parser.error("scopes must be an object keyed by PR ID")
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in (DATASET, REPORT, ADMISSION)):
        parser.error("choose an output directory without existing admission artifacts")

    def run(row):
        case_id, _ = row
        return check_case(args.tasks_root / case_id, scopes.get(case_id), args.timeout)

    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        reports = list(workers.map(run, rows))
    return int(len(write_admission(args.output, rows, reports)) != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
