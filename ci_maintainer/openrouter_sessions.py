import argparse
import concurrent.futures
import http.client
import io
import json
import logging
import os
import pwd
import re
import runpy
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from decimal import Decimal, InvalidOperation
from importlib import import_module
from pathlib import Path

from session_archive import session_dir, write_archive

OPENROUTER = "https://openrouter.ai/api/v1"
MODEL = "google/gemma-4-26b-a4b-it"
MAX_TOKENS = 16384
REQUEST_TIMEOUT = 300
DRY_KEY = "synthetic-ci-maintainer-dry-run-key"
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"
PINNED = "26cb82304affb14c28eca1ca4114162c670c6a1f"
NAMESPACE = (
    "/usr/bin/unshare",
    "--mount",
    "--propagation",
    "private",
    "--pid",
    "--fork",
    "--kill-child",
    "--mount-proc",
    "--",
)
JAIL = Path(__file__).with_name("session_namespace.sh").absolute()
CHECK_INTERVAL = 5


class LaunchError(Exception):
    pass


class SpendReached(LaunchError):
    def __init__(self, usage, limit):
        super().__init__(f"Current key usage ${usage} reached the ${limit} admission threshold.")
        self.usage = usage


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def positive_dollars(raw):
    try:
        value = Decimal(raw)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("must be a positive dollar amount") from None
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive dollar amount")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run isolated ci_maintainer sessions over validated task IDs on Linux as root."
    )
    parser.add_argument("--repo", type=Path, required=True, help="Halo checkout for the evaluation.")
    parser.add_argument("--commit", default=PINNED, help="Git commit to freeze via git archive.")
    parser.add_argument(
        "--python", type=Path, required=True, help="Halo Python interpreter accessible to sandbox UIDs."
    )
    parser.add_argument("--store", type=Path, required=True, help="Packed root with tasks/ and root-only tasks.jsonl.")
    parser.add_argument("--ids", type=Path, help="Validated IDs, one per line. Defaults to STORE/validated-ids.txt.")
    parser.add_argument(
        "--env-file", type=Path, required=True, help="Root-only dotenv with OPENROUTER_API_KEY or OPENAI_API_KEY."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for the private run files and sessions.tar.gz."
    )
    parser.add_argument("--workers", type=positive_int, required=True, help="Maximum concurrent evaluation sessions.")
    parser.add_argument(
        "--sessions", type=positive_int, required=True, help="Maximum total sessions, in validated file order."
    )
    parser.add_argument(
        "--samples-per-id", type=positive_int, default=1, help="Independent one-sample processes per ID."
    )
    parser.add_argument(
        "--max-turns", type=positive_int, default=30, help="Turn limit per session (30 in the OpenRouter experiment)."
    )
    parser.add_argument(
        "--wall-seconds", type=positive_int, required=True, help="Deadline for preflight and the evaluation process."
    )
    parser.add_argument(
        "--dollars",
        type=positive_dollars,
        required=True,
        help="Stop admitting sessions at this key usage in USD, or at this increase with --spend-delta.",
    )
    parser.add_argument("--spend-delta", action="store_true", help="Measure USD relative to the starting key usage.")
    parser.add_argument(
        "--base-url", default=OPENROUTER, help="OpenAI-compatible URL. BASE_URL/key must report data.usage."
    )
    parser.add_argument("--model", default=MODEL, help="Served untuned Gemma model name.")
    parser.add_argument(
        "--build-user",
        help="Local non-root user with uv for missing task interpreters. Defaults to the sudo user or store owner.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan the full run and verify one task through CLI dispatch with no API calls.",
    )
    parser.add_argument(
        "--dry-id", help="Choose the planned ID to exercise during --dry-run. Defaults to the first planned ID."
    )
    return parser.parse_args()


def private_file(path):
    try:
        file = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), encoding="utf-8")
    except OSError:
        raise LaunchError(f"Cannot open {path}. Use a regular root-owned file with mode 0600.") from None
    info = os.fstat(file.fileno())
    if info.st_uid or info.st_mode & 0o077 or not stat.S_ISREG(info.st_mode):
        file.close()
        raise LaunchError(f"Use a regular root-owned file with mode 0600 for {path}.")
    return file


def load_key(path, host):
    wanted = ("OPENROUTER_API_KEY", "OPENAI_API_KEY") if host == "openrouter.ai" else ("OPENAI_API_KEY",)
    values = {}
    with private_file(path) as file:
        for line in file:
            name, equals, value = line.strip().removeprefix("export ").partition("=")
            name = name.strip()
            if not equals or name not in wanted:
                continue
            if name in values:
                raise LaunchError(f"Duplicate {name} in the env file.")
            value = value.strip()
            if value[:1] in ('"', "'") and value[-1:] == value[:1]:
                value = value[1:-1]
            values[name] = value
    key = next((values[name] for name in wanted if values.get(name)), "")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", key):
        raise LaunchError(f"The env file must supply a literal bearer token in {' or '.join(wanted)}.")
    return key


def key_usage(base_url, key, timeout):
    request = urllib.request.Request(
        f"{base_url}/key", headers={"Authorization": f"Bearer {key}", "Accept": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.status != 200:
                raise ValueError("unexpected key usage status")
            data = json.loads(response.read(1024 * 1024), parse_float=Decimal)["data"]
        usage = data["usage"]
        if type(usage) not in (int, Decimal) or not Decimal(usage).is_finite() or usage < 0:
            raise ValueError("invalid key usage")
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError):
        raise LaunchError(
            "Could not verify current key usage. BASE_URL/key must return a numeric USD data.usage."
        ) from None
    return Decimal(usage)


def check_spend(base_url, key, limit, timeout):
    usage = key_usage(base_url, key, timeout)
    if usage >= limit:
        raise SpendReached(usage, limit)
    return usage


def select_tasks(ids_path, index, cap):
    ids = ids_path.read_text(encoding="utf-8-sig").split()
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", i) for i in ids):
        raise LaunchError("The validated ID file must contain unique task IDs.")
    selected_ids = ids[:cap]
    wanted = set(selected_ids)
    rows = {}
    with private_file(index) as file:
        for line in file:
            row = json.loads(line)
            row_id = row["id"]
            if row_id not in wanted:
                continue
            if row_id in rows or not isinstance(row["prompt"], str) or not isinstance(row["answer"], str):
                raise LaunchError(f"The task index has an invalid or duplicate selected row for {row_id}.")
            rows[row_id] = {name: row[name] for name in ("id", "prompt", "answer")}
    if missing := wanted - rows.keys():
        raise LaunchError(f"Validated ID absent from the root-only task index: {min(missing)}.")
    return [rows[row_id] for row_id in selected_ids]


def build_plan(rows, samples_per_id, cap):
    return [
        {"index": index, "id": row["id"], "sample_index": sample}
        for index, row in enumerate(rows)
        for sample in range(min(samples_per_id, cap - index * samples_per_id))
    ]


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise LaunchError("Wall-clock deadline reached before evaluation.")
    return seconds


def freeze_source(repo, ref, source, deadline):
    git = ["/usr/bin/git", "-c", f"safe.directory={repo}", "-C", str(repo)]
    commit = (
        subprocess.run(
            [*git, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            check=True,
            capture_output=True,
            timeout=remaining(deadline),
        )
        .stdout.decode()
        .strip()
    )
    archive = subprocess.run(
        [*git, "archive", "--format=tar", commit, "halo", "scripts", "ci_maintainer"],
        check=True,
        capture_output=True,
        timeout=remaining(deadline),
    ).stdout
    previous_umask = os.umask(0o022)
    try:
        source.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(source, filter="data")
    finally:
        os.umask(previous_umask)
    return commit


def jail_command(mode, source, store, output):
    return [*NAMESPACE, "/bin/bash", JAIL, mode, source, store, output]


def bounded(command, env, deadline, cancel=None):
    if deadline <= time.monotonic():
        return 124, b"Wall-clock deadline reached.\n"
    if cancel is not None and cancel.is_set():
        return 125, b"Evaluation stopped by the spend gate.\n"
    with subprocess.Popen(
        command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as child:
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or (cancel is not None and cancel.is_set()):
                if child.poll() is not None:
                    return child.returncode, child.communicate()[0]
                child.kill()
                output = child.communicate()[0]
                if left <= 0:
                    return 124, output + b"\nWall-clock deadline reached.\n"
                return 125, output + b"\nEvaluation stopped by the spend gate.\n"
            try:
                output, _ = child.communicate(timeout=left if cancel is None else min(0.2, left))
                return child.returncode, output
            except subprocess.TimeoutExpired:
                continue


def prepare_tasks(args, source, store, path, tasks, deadline):
    for task in tasks:
        if not (task / "B").is_dir() or any(
            not (task / name).is_file() for name in ("lock.txt", "task.json", ".python-version")
        ):
            raise LaunchError(f"Packed source or lock is missing for {task.name}.")
    missing = [task for task in tasks if not os.path.lexists(task / "env/bin/python")]
    if not missing:
        return
    try:
        builder = (
            pwd.getpwnam(args.build_user)
            if args.build_user
            else pwd.getpwuid(int(os.environ.get("SUDO_UID") or store.stat().st_uid))
        )
    except KeyError:
        raise LaunchError("Choose a local dependency-build user with --build-user.") from None
    if not builder.pw_uid:
        raise LaunchError("Missing packed interpreters require a non-root --build-user with uv.")
    build_path = f"{builder.pw_dir}/.local/bin:{SYSTEM_PATH}"
    if not shutil.which("uv", path=build_path):
        raise LaunchError("Install uv for the non-root dependency-build user before running the launcher.")
    shared_python = store / ".uv-python"
    if not shared_python.exists():
        shared_python.mkdir()
        os.chown(shared_python, builder.pw_uid, builder.pw_gid)
        shared_python.chmod(0o755)
    env = {
        "PATH": build_path,
        "HOME": builder.pw_dir,
        "LANG": "C.UTF-8",
        "UV_PYTHON_INSTALL_DIR": "/media/store/.uv-python",
        "UV_VENV_RELOCATABLE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if args.dry_run:
        env["UV_OFFLINE"] = "1"
    script = (
        "from pathlib import Path; import sys, convert_case; "
        'p = Path("/media/build"); convert_case.rebuild(p, Path(sys.argv[1]), (p / ".python-version").read_text().strip())'
    )
    for task in missing:
        target = task / "env"
        if target.exists():
            raise LaunchError(f"Incomplete packed environment at {target}. Build it cleanly before retrying.")
        building = Path(tempfile.mkdtemp(prefix=".env-stage-", dir=task))
        os.chown(building, builder.pw_uid, builder.pw_gid)
        building.chmod(0o755)
        code, output = bounded(
            [
                *jail_command("prepare", source, store, path),
                task,
                str(builder.pw_uid),
                str(builder.pw_gid),
                "/usr/bin/python3",
                "-c",
                script,
                f"/media/store/tasks/{task.name}/{building.name}",
            ],
            env,
            deadline,
        )
        log = path / f"prepare-{task.name}.log"
        log.write_bytes(output)
        if code or not os.path.lexists(building / "bin/python"):
            raise LaunchError(f"Dependency build failed for {task.name}. See {log}.")
        building.rename(target)


def probe_namespace(args, source, store, path, tasks, deadline):
    probe = """
        set -eu
        test ! -r /media/store/tasks.jsonl && test ! -r "$1" && test ! -x /media/job && test -x "$2" || exit 2
        shift 2
        for task do
            for path in B activate task.json base-outcomes.json; do
                test -r "$task/$path" || exit 3
            done
            test -x "$task/B" && test -x "$task/env/bin/python" || exit 3
        done
    """
    code, output = bounded(
        [
            *jail_command("eval", source, store, path),
            "/usr/bin/setpriv",
            "--reuid=65534",
            "--regid=65534",
            "--clear-groups",
            "--no-new-privs",
            "/bin/sh",
            "-c",
            probe,
            "permission-probe",
            args.env_file,
            args.python,
            *(f"/media/store/tasks/{task.name}" for task in tasks),
        ],
        {"PATH": SYSTEM_PATH},
        deadline,
    )
    (path / "namespace.log").write_bytes(output)
    if code == 2:
        raise LaunchError(
            "The sandbox UID must be denied both private files and able to execute the Halo interpreter."
        )
    if code == 3:
        raise LaunchError(
            "The sandbox UID must be able to read every selected task and execute its packed interpreter."
        )
    if code:
        raise LaunchError(f"Linux PID and mount namespace setup failed. See {path / 'namespace.log'}.")


def run_eval(args, source, store, path, row, key, deadline, cancel=None):
    path.mkdir()
    (path / "home").mkdir()
    (path / "tasks.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    switches = [
        "--env_type",
        "ci_maintainer",
        "--dataset",
        "/media/job/tasks.jsonl",
        "--prompt_field",
        "prompt",
        "--answer_field",
        "answer",
        "--context_fields",
        "id",
        "--id_field",
        "id",
        "--base_url",
        args.base_url,
        "--model",
        args.model,
        "--num_examples",
        "1",
        "--num_samples",
        "1",
        "--max_workers",
        "1",
        "--max_tokens",
        str(MAX_TOKENS),
        "--request_timeout",
        str(REQUEST_TIMEOUT),
        "--env_kwargs",
        json.dumps(
            {
                "tasks_root": "/media/store/tasks",
                "sandbox_options": {"memory_limit_mb": 0},
            }
        ),
        "--output_path",
        "/media/job/eval-results.json",
        "--save_trajectories",
        "/media/job/eval-trajectories.jsonl",
    ]
    if args.max_turns:
        switches += ["--max_turns", str(args.max_turns)]
    entry = ("-m", "ci_maintainer.eval")
    if args.dry_run:
        entry = (str(Path(__file__).absolute()), "_dry-eval", str(args.env_file))
    env = {
        "HOME": "/media/job/home",
        "TMPDIR": "/tmp",
        "PATH": f"{args.python.parent}:{SYSTEM_PATH}",
        "LANG": "C.UTF-8",
        "PYTHONPATH": "/media/source",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "OPENAI_API_KEY": key,
    }
    code, output = bounded(
        [*jail_command("eval", source, store, path), args.python, *entry, *switches], env, deadline, cancel
    )
    (path / "eval.log").write_bytes(output.replace(key.encode(), b"[REDACTED]"))
    return code


def dry_eval(env_file, switches):
    httpx = import_module("httpx")
    environment = import_module("ci_maintainer.environment")
    generic_env_eval = import_module("halo.entrypoints.generic_env_eval")

    class DryFinished(Exception):
        pass

    async def forbid_http(*_args, **_kwargs):
        raise RuntimeError("Unexpected HTTP call during dry run.")

    async def check_environment(
        env, examples, client, *, rollout, num_samples, max_workers, collect_trajectories, **_
    ):
        assert len(examples) == num_samples == max_workers == 1 and collect_trajectories
        assert isinstance(env.sandbox, environment.UnprivilegedSandbox) and env.sandbox.limits.memory_limit_mb == 0
        assert Path(environment.__file__).resolve().is_relative_to("/media/source")
        assert rollout.max_tokens == MAX_TOKENS and rollout.request_timeout == REQUEST_TIMEOUT
        assert client.api_key == DRY_KEY and DRY_KEY not in Path("/proc/self/cmdline").read_text()
        example = examples[0]
        row_id = example["id"]
        assert example["context"]["id"] == row_id and example["context"]["answer"]
        task = env._folder(row_id)
        checks = "\n".join(
            [
                "set -eu",
                'test "$(id -u)" -ne 0',
                "test -f .session",
                "test ! -r /media/store/tasks.jsonl",
                f"test ! -r {shlex.quote(env_file)}",
                "test ! -r /media/job/tasks.jsonl",
                'test -z "${OPENAI_API_KEY+x}${OPENROUTER_API_KEY+x}"',
                "if head -c 1 /proc/1/environ >/dev/null 2>&1; then exit 97; fi",
                f'TASK={shlex.quote(task)}; . "$TASK/activate"',
                'python -c "import os, pytest; print(os.geteuid(), pytest.__version__)"',
            ]
        )
        session = env._open_workspace(row_id)
        try:
            shell = session.run(checks, language="bash", timeout=30)
            python = session.run("import os; print(os.geteuid())", language="python", timeout=30)
            assert shell.ok, shell.error or shell.stderr
            assert python.ok, python.error or python.stderr
            uid, pytest_version = shell.stdout.split()
            assert int(uid) > 0 and uid == python.stdout.strip()
        finally:
            session.close()
        await client.close()
        logging.info(
            f"Dry run reached rollout dispatch for {row_id}, sandbox UID {uid}, packed pytest {pytest_version}."
        )
        logging.info(
            f"Model {rollout.model_name}, one sample in this process, {env.max_turns} turns, "
            f"{rollout.max_tokens} max tokens, {rollout.request_timeout:g}s request timeout, "
            f"temperature {rollout.temperature}, top_p {rollout.top_p}."
        )
        raise DryFinished

    httpx.AsyncClient.send = forbid_http
    generic_env_eval.collect_results = check_environment
    sys.argv = ["ci_maintainer.eval", *switches]
    try:
        runpy.run_module("ci_maintainer.eval", run_name="__main__")
    except DryFinished:
        return
    raise LaunchError("The evaluator did not reach the dry-run check.")


def run_batch(args, plan, key, deadline, start_usage, launch):
    threshold = start_usage + args.dollars if args.spend_delta else args.dollars
    if start_usage >= threshold:
        raise SpendReached(start_usage, threshold)
    logging.info(
        f"Starting key usage ${start_usage}. Admission stops at ${threshold}. "
        "Active evaluators stop when the gate closes. Requests already in flight and delayed reporting can overshoot. "
        "Use a provider-side limit for a hard cap."
    )
    status, last_usage, next_check = "completed", start_usage, time.monotonic()
    admitted, running, codes = 0, {}, {}
    cancel = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            while running or (status == "completed" and admitted < len(plan)):
                for future in tuple(running):
                    if future.done():
                        codes[running.pop(future)] = future.result()
                now = time.monotonic()
                if now >= deadline and status == "completed":
                    status = "wall_deadline"
                available = admitted < len(plan) and len(running) < args.workers
                if status == "completed" and (available or (running and now >= next_check)):
                    try:
                        last_usage = check_spend(args.base_url, key, threshold, min(15, deadline - now))
                    except SpendReached as error:
                        status, last_usage = "spend_threshold", error.usage
                        cancel.set()
                        logging.info(error)
                    except LaunchError as error:
                        status = "usage_unavailable"
                        cancel.set()
                        logging.info(error)
                    else:
                        next_check = time.monotonic() + CHECK_INTERVAL
                        if available and time.monotonic() < deadline:
                            running[pool.submit(launch, admitted, cancel)] = admitted
                            admitted += 1
                        continue
                if running:
                    timeout = max(0.001, min(next_check, deadline) - now) if status == "completed" else None
                    concurrent.futures.wait(running, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED)
        finally:
            cancel.set()
    if 124 in codes.values():
        status = "wall_deadline"
    elif status == "completed" and any(codes.values()):
        status = "eval_failed"
    return (
        codes,
        status,
        {
            "initial_usage_usd": str(start_usage),
            "last_usage_usd": str(last_usage),
            "admission_threshold_usd": str(threshold),
        },
    )


def main():
    args = parse_args()
    deadline = time.monotonic() + args.wall_seconds
    if sys.platform != "linux" or os.geteuid():
        raise LaunchError("Run on Linux as root so ci_maintainer drops privileges for its sandbox.")
    os.umask(0o077)
    args.repo, args.python = args.repo.resolve(), args.python.absolute()
    args.env_file = args.env_file.absolute()
    args.base_url = args.base_url.rstrip("/")
    endpoint = urllib.parse.urlsplit(args.base_url)
    if (
        not endpoint.hostname
        or endpoint.username is not None
        or endpoint.query
        or endpoint.fragment
        or (endpoint.scheme != "https" and not (endpoint.scheme == "http" and endpoint.hostname == "127.0.0.1"))
    ):
        raise LaunchError("Use an HTTPS base URL without embedded credentials, query or fragment.")
    key = load_key(args.env_file, endpoint.hostname)
    store = args.store.resolve()
    index = store / "tasks.jsonl"
    id_cap = (args.sessions + args.samples_per_id - 1) // args.samples_per_id
    rows = select_tasks(args.ids or store / "validated-ids.txt", index, id_cap)
    plan = build_plan(rows, args.samples_per_id, args.sessions)
    tasks = {row["id"]: store / "tasks" / row["id"].split("--", 1)[0] for row in rows}
    active_tasks = list(dict.fromkeys(tasks.values()))
    dry_ordinal = 0
    if args.dry_run:
        dry_id = args.dry_id or plan[0]["id"]
        if dry_id not in tasks:
            raise LaunchError("--dry-id must be present in the planned sessions.")
        dry_ordinal = next(i for i, row in enumerate(plan) if row["id"] == dry_id)
        active_tasks = [tasks[dry_id]]

    path = args.out.absolute()
    path.mkdir(mode=0o700)
    info = path.stat()
    if info.st_uid or info.st_mode & 0o077:
        raise LaunchError("--out must be on a Linux filesystem that enforces root-only directory permissions.")
    (path / "sessions").mkdir()
    source = path / "source"
    commit = freeze_source(args.repo, args.commit, source, deadline)
    (path / "plan.json").write_text(
        json.dumps({"commit": commit, "workers": args.workers, "sessions": plan}, indent=2) + "\n", encoding="utf-8"
    )
    logging.info(
        f"Planned {len(plan)} sessions for {len(rows)} validated IDs, up to {args.workers} concurrent. Frozen commit {commit}."
    )
    start_usage = None if args.dry_run else key_usage(args.base_url, key, min(15, remaining(deadline)))
    if start_usage is not None and not args.spend_delta and start_usage >= args.dollars:
        raise SpendReached(start_usage, args.dollars)
    prepare_tasks(args, source, store, path, active_tasks, deadline)
    probe_namespace(args, source, store, path, active_tasks, deadline)

    if args.dry_run:
        location = session_dir(path, dry_ordinal)
        row = rows[plan[dry_ordinal]["index"]]
        code = run_eval(args, source, store, location, row, DRY_KEY, deadline)
        if code == 0:
            logging.info("Dry run passed through CLI dispatch with one packed task. No API requests were made.")
        logging.info(f"Private dry-run log at {location / 'eval.log'}.")
        return code if code >= 0 else 128 - code

    def launch(i, cancel):
        return run_eval(args, source, store, session_dir(path, i), rows[plan[i]["index"]], key, deadline, cancel)

    codes, status, spending = run_batch(args, plan, key, deadline, start_usage, launch)
    settings = dict(
        model=args.model,
        commit=commit,
        num_samples=args.samples_per_id,
        max_workers=args.workers,
        max_tokens=MAX_TOKENS,
        request_timeout=REQUEST_TIMEOUT,
        wall_seconds=args.wall_seconds,
        status=status,
        **spending,
    )
    archive = write_archive(path, plan, codes, key, settings, {row["id"]: row["answer"] for row in rows})
    logging.info(f"{len(codes)}/{len(plan)} sessions admitted. Run status {status}. Session archive at {archive}.")
    return {"completed": 0, "wall_deadline": 124, "spend_threshold": 3}.get(status, 1)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    try:
        if sys.argv[1:2] == ["_dry-eval"]:
            dry_eval(sys.argv[2], sys.argv[3:])
        else:
            sys.exit(main())
    except LaunchError as error:
        sys.exit(f"STOP: {error}")
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, subprocess.SubprocessError):
        sys.exit("STOP: A local input, output or evaluation file was invalid or unavailable.")
