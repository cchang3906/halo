import argparse
import ast
import difflib
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from . import replay_suite, trial_speed

COMMIT = re.compile(r"[0-9a-f]{40}")
GITHUB = re.compile(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?/?$", re.IGNORECASE)


def git(repo, *argv):
    return subprocess.check_output(["git", "-C", repo, *argv], stderr=subprocess.PIPE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def timed_paths(base, timings):
    owners = {}
    for line in timings.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s\s{2,}(.+)", line)
        if match:
            seconds, node = match.groups()
            owner = node.partition("::")[0]
            owners[owner] = owners.get(owner, 0.0) + float(seconds)
    measured = {}
    for owner, seconds in owners.items():
        try:
            (rel,) = trial_speed.archived_scope(base, [owner])
        except ValueError:
            continue
        if replay_suite.writable_test(rel):
            measured[rel] = measured.get(rel, 0.0) + seconds
    if not measured:
        raise ValueError("no archived timing could be bound to an existing Python test file")
    return measured


def affected_slow_paths(name, measured):
    path = Path(name)
    return {
        slow
        for slow in measured
        if name == slow or (path.name == "conftest.py" and Path(slow).is_relative_to(path.parent))
    }


def speed_evidence(source, subject):
    lines = source.decode("utf-8", errors="replace").splitlines()
    removed = [line[1:] for line in lines if line.startswith("-") and not line.startswith("---")]
    added = [line[1:] for line in lines if line.startswith("+") and not line.startswith("+++")]
    wait = re.compile(r"\b(?:sleep\s*\(\s*|timeout\s*=\s*)(\d+(?:\.\d+)?)")
    evidence = []
    if sum(float(v) for v in wait.findall("\n".join(removed))) > sum(float(v) for v in wait.findall("\n".join(added))):
        evidence.append("shorter-wait")
    added_text = "\n".join(added)
    if re.search(r"""scope\s*=\s*["'](?:module|class|package|session)["']|def setUpClass\b""", added_text):
        evidence.append("shared-fixture")
    if re.search(r"\b(?:time|clock)\.(?:advance|tick)", added_text):
        evidence.append("virtual-clock")
    if re.search(
        r"\b(?:speed|fast(?:er)?|slow|perf(?:ormance)?|sleep|wait|fixtures?|cache|optimi[sz]\w*)\b",
        subject,
        re.IGNORECASE,
    ):
        evidence.append("upstream-title")
    return evidence


def upstream_candidates(base, upstream, expected_repo, landed, tip, scan_limit, slow_paths):
    if not COMMIT.fullmatch(landed) or not COMMIT.fullmatch(tip):
        raise ValueError("the studied merge and upstream tip must be full Git SHAs")
    match = GITHUB.fullmatch(git(upstream, "remote", "get-url", "origin").decode().strip())
    if not match or match.group(1).lower() != expected_repo.lower():
        raise ValueError("the staged Git origin does not match the task's canonical GitHub repository")
    repo = match.group(1)
    git(upstream, "merge-base", "--is-ancestor", landed, tip)
    history = (
        git(upstream, "rev-list", "--first-parent", "--ancestry-path", "--reverse", f"{landed}..{tip}")
        .decode()
        .splitlines()
    )
    candidates = []
    for index, commit in enumerate(history[:scan_limit]):
        parents, _, subject = git(upstream, "show", "-s", "--format=%P%x00%s", commit).decode().strip().partition("\0")
        if not parents:
            continue
        parent = parents.split()[0]
        try:
            git(upstream, "merge-base", "--is-ancestor", landed, parent)
        except subprocess.CalledProcessError as error:
            if error.returncode != 1:
                raise
            continue
        changes = git(upstream, "diff", "--name-status", "-z", "--no-renames", parent, commit)
        fields = changes.decode().strip("\0").split("\0") if changes else []
        paths = sorted(
            name
            for status, name in zip(fields[::2], fields[1::2], strict=True)
            if status == "M"
            and replay_suite.writable_test(name)
            and affected_slow_paths(name, slow_paths)
            and (base / name).is_file()
            and not (base / name).is_symlink()
        )
        if not paths:
            continue
        source = git(
            upstream, "diff", "--no-ext-diff", "--binary", "--full-index", "--no-renames", parent, commit, "--", *paths
        )
        evidence = speed_evidence(source, subject)
        if not evidence:
            continue
        applied = subprocess.run(
            ["git", "apply", "--check", "--whitespace=nowarn", "-"], cwd=base, input=source, capture_output=True
        )
        if applied.returncode:
            continue
        measured = sorted(set().union(*(affected_slow_paths(name, slow_paths) for name in paths)))
        priority = sum(1 if clue == "upstream-title" else 3 for clue in evidence)
        candidates.append(
            (
                (-priority, -sum(slow_paths[name] for name in measured), index),
                source,
                {
                    "route": "upstream",
                    "fixture_scope": "shared-fixture" in evidence,
                    "upstream_repo": repo,
                    "studied_merge": landed,
                    "upstream_tip": tip,
                    "upstream_parent": parent,
                    "upstream_commit": commit,
                    "upstream_url": f"https://github.com/{repo}/commit/{commit}",
                    "projected_paths": paths,
                    "unprojected_upstream_paths": sorted(set(fields[1::2]) - set(paths)),
                    "measured_slow_paths": measured,
                    "speed_evidence": evidence,
                    "base_files": {name: replay_suite.sha(base / name) for name in paths},
                    "upstream_before": {
                        name: digest(git(upstream, "cat-file", "blob", f"{parent}:{name}")) for name in paths
                    },
                    "upstream_after": {
                        name: digest(git(upstream, "cat-file", "blob", f"{commit}:{name}")) for name in paths
                    },
                },
            )
        )
    for _, source, receipt in sorted(candidates, key=lambda row: row[0]):
        yield source, receipt


def imported(module, name):
    return any(
        isinstance(node, ast.Import)
        and any(alias.name == name and alias.asname in (None, name) for alias in node.names)
        for node in module.body
    )


def shadowed(tree, names):
    return any(
        (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in names)
        or (isinstance(node, ast.arg) and node.arg in names)
        or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names)
        for node in ast.walk(tree)
    )


def call_attribute(node, owner, name):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == owner
    )


def sticky_event(function, initial, owner):
    assignments = [
        node
        for node in initial
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == owner
        and call_attribute(node.value, "threading", "Event")
        and not node.value.args
        and not node.value.keywords
    ]
    if len(assignments) != 1:
        return False
    uses = {node.targets[0] for node in assignments}
    uses.update(
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.attr in ("set", "is_set", "wait")
    )
    return all(
        node in uses for node in ast.walk(function) if isinstance(node, ast.Name) and node.id == owner
    ) and not any(isinstance(node, ast.arg) and node.arg == owner for node in ast.walk(function))


def narrow_waits(source):
    module = ast.parse(source)
    if not all(imported(module, name) for name in ("threading", "time")) or shadowed(module, {"threading", "time"}):
        return None
    lines = source.splitlines(keepends=True)
    edits = []
    for function in ast.walk(module):
        if not isinstance(function, ast.FunctionDef) or not function.name.startswith("test"):
            continue
        for index, (pause, assertion) in enumerate(itertools.pairwise(function.body)):
            if not isinstance(pause, ast.Expr) or not call_attribute(pause.value, "time", "sleep"):
                continue
            delay = pause.value
            if (
                len(delay.args) != 1
                or delay.keywords
                or not isinstance(delay.args[0], ast.Constant)
                or type(delay.args[0].value) not in (int, float)
                or delay.args[0].value <= 0
            ):
                continue
            if not isinstance(assertion, ast.Assert) or not isinstance(assertion.test, ast.Call):
                continue
            queried = assertion.test
            if (
                not isinstance(queried.func, ast.Attribute)
                or queried.func.attr != "is_set"
                or queried.args
                or queried.keywords
                or not isinstance(queried.func.value, ast.Name)
            ):
                continue
            if any(
                not (
                    isinstance(remainder, ast.Expr)
                    and isinstance(remainder.value, ast.Call)
                    and isinstance(remainder.value.func, ast.Attribute)
                    and remainder.value.func.attr == "join"
                )
                for remainder in function.body[index + 2 :]
            ):
                continue
            owner = queried.func.value.id
            if (
                not sticky_event(function, function.body[:index], owner)
                or pause.lineno + 1 != assertion.lineno
                or pause.lineno != pause.end_lineno
                or assertion.lineno != assertion.end_lineno
            ):
                continue
            if lines[pause.lineno - 1].strip() != ast.get_source_segment(source, pause):
                continue
            old = ast.get_source_segment(source, queried)
            if lines[assertion.lineno - 1].count(old) != 1:
                continue
            timeout = ast.get_source_segment(source, delay.args[0])
            fast_assert = lines[assertion.lineno - 1].replace(old, f"{owner}.wait({timeout})", 1)
            edits.append((pause.lineno - 1, assertion.lineno, fast_assert))
    for start, end, line in sorted(edits, reverse=True):
        lines[start:end] = [line]
    return "".join(lines) if edits else None


def bounded_waits(source):
    module = ast.parse(source)
    if shadowed(module, {"time", "asyncio"}):
        return None
    changing = []
    for function in ast.walk(module):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or not function.name.startswith("test"):
            continue
        body = list(ast.walk(function))
        clock_api = {"monotonic", "perf_counter", "process_time", "deadline", "datetime", "utcnow", "time", "Timer"}
        if not any(isinstance(node, ast.Assert) for node in body) or any(
            (isinstance(node, ast.Attribute) and node.attr in clock_api | {"raises", "assertRaises"})
            or (isinstance(node, ast.Name) and node.id in {"TimeoutError", "CancelledError"})
            for node in body
        ):
            continue
        for call in (node for node in body if isinstance(node, ast.Call)):
            if any(imported(module, name) and call_attribute(call, name, "sleep") for name in ("time", "asyncio")):
                literals = call.args[:1]
            elif imported(module, "asyncio") and call_attribute(call, "asyncio", "wait_for"):
                literals = [kw.value for kw in call.keywords if kw.arg == "timeout"] or call.args[1:2]
            else:
                continue
            for arg in literals:
                if (
                    isinstance(arg, ast.Constant)
                    and type(arg.value) in (int, float)
                    and arg.value >= 1
                    and math.isfinite(arg.value)
                    and arg.lineno == arg.end_lineno
                ):
                    changing.append((arg.lineno - 1, arg.col_offset, arg.end_col_offset, repr(arg.value / 4)))
    if not changing:
        return None
    lines = source.encode("utf-8").splitlines(keepends=True)
    for line, start, end, value in sorted(set(changing), reverse=True):
        lines[line] = lines[line][:start] + value.encode() + lines[line][end:]
    return b"".join(lines).decode("utf-8")


def checked_in_path(node, file, base):
    pieces = []
    while (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, str)
    ):
        piece = Path(node.right.value)
        if piece.is_absolute() or ".." in piece.parts:
            return None
        pieces.append(piece)
        node = node.left
    if (
        not pieces
        or not isinstance(node, ast.Attribute)
        or node.attr != "parent"
        or not isinstance(node.value, ast.Call)
        or not isinstance(node.value.func, ast.Name)
        or node.value.func.id != "Path"
        or len(node.value.args) != 1
        or node.value.keywords
        or not isinstance(node.value.args[0], ast.Name)
        or node.value.args[0].id != "__file__"
    ):
        return None
    path = file.parent.joinpath(*reversed(pieces)).resolve()
    return path if path.is_relative_to(base.resolve()) and path.is_file() else None


def immutable_file_read(node, module, file, base):
    if (
        file is None
        or base is None
        or not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Attribute)
        or node.func.attr not in ("read_text", "read_bytes")
        or not all(isinstance(value, ast.Constant) for value in (*node.args, *(kw.value for kw in node.keywords)))
    ):
        return False
    native_path = any(
        isinstance(entry, ast.ImportFrom)
        and entry.module == "pathlib"
        and any(value.name == "Path" and value.asname in (None, "Path") for value in entry.names)
        for entry in module.body
    )
    if not native_path or shadowed(module, {"Path", "__file__"}):
        return False
    resource = checked_in_path(node.func.value, file, base)
    if resource is None:
        return False
    mutators = {"write_text", "write_bytes", "open", "rename", "replace", "unlink", "touch"}
    return not any(
        isinstance(item, ast.Attribute)
        and item.attr in mutators
        and checked_in_path(item.value, file, base) == resource
        for item in ast.walk(module)
    )


def immutable_fixture_value(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or len(node.args) != 1 or node.keywords:
        return False
    argument = node.args[0]
    if node.func.id == "bytes":
        return isinstance(argument, ast.Constant) and type(argument.value) is int
    return (
        node.func.id in ("tuple", "frozenset")
        and isinstance(argument, ast.Call)
        and isinstance(argument.func, ast.Name)
        and argument.func.id == "range"
        and bool(argument.args)
        and not argument.keywords
        and all(isinstance(arg, ast.Constant) and type(arg.value) is int for arg in argument.args)
    )


def repeated_fixture(module, name):
    consumers = [
        node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test")
        and any(arg.arg == name for arg in (*node.args.args, *node.args.kwonlyargs))
    ]
    observes_identity = any(
        isinstance(node, ast.Compare)
        and any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops)
        and any(isinstance(value, ast.Name) and value.id == name for value in ast.walk(node))
        for consumer in consumers
        for node in ast.walk(consumer)
    )
    return len(consumers) >= 2 and not observes_identity


def widen_fixtures(source, file=None, base=None):
    module = ast.parse(source)
    if not imported(module, "pytest") or shadowed(module, {"pytest", "tuple", "range", "bytes", "frozenset"}):
        return None
    lines = source.splitlines(keepends=True)
    changed = False
    for fn in module.body:
        if not isinstance(fn, ast.FunctionDef) or len(fn.decorator_list) != 1:
            continue
        if any((fn.args.args, fn.args.posonlyargs, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)):
            continue
        if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
            continue
        result = fn.body[0].value
        if not immutable_fixture_value(result) and not immutable_file_read(result, module, file, base):
            continue
        decorator = fn.decorator_list[0]
        if not repeated_fixture(module, fn.name) or lines[decorator.lineno - 1].strip() not in (
            "@pytest.fixture",
            "@pytest.fixture()",
        ):
            continue
        lines[decorator.lineno - 1] = lines[decorator.lineno - 1].replace(
            lines[decorator.lineno - 1].strip(), '@pytest.fixture(scope="module")', 1
        )
        changed = True
    return "".join(lines) if changed else None


def mechanical_candidates(base, slow_paths):
    paths = {
        rel.as_posix(): affected_slow_paths(rel.as_posix(), slow_paths)
        for rel in replay_suite.files(base)
        if replay_suite.writable_test(rel.as_posix()) and not (base / rel).is_symlink()
    }
    for path in sorted(paths, key=lambda name: (-sum(slow_paths[target] for target in paths[name]), name)):
        if not paths[path]:
            continue
        try:
            before = (base / path).read_bytes().decode("utf-8")
            options = [
                ("wait", narrow_waits(before)),
                ("bounded-wait", bounded_waits(before)),
                ("fixture", widen_fixtures(before, base / path, base)),
            ]
        except (UnicodeDecodeError, SyntaxError):
            continue
        for route, after in options:
            if after is None:
                continue
            source = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True), after.splitlines(keepends=True), "a/" + path, "b/" + path
                )
            ).encode("utf-8")
            applied = subprocess.run(
                ["git", "apply", "--check", "--whitespace=nowarn", "-"], cwd=base, input=source, capture_output=True
            )
            if applied.returncode == 0:
                yield (
                    source,
                    {
                        "route": route,
                        "fixture_scope": route == "fixture",
                        "measured_slow_paths": sorted(paths[path]),
                        "base_files": {path: digest(before.encode("utf-8"))},
                    },
                )


def verifier_command(args, patch, out, fixture_scope):
    command = [
        sys.executable,
        "-m",
        "ci_maintainer.trial_speed",
        "--task",
        str(args.task),
        "--hidden",
        str(args.hidden),
        "--patch",
        str(patch),
        "--out",
        str(out),
        "--grader-commit",
        args.grader_commit,
    ]
    for name in ("env", "suite_scope"):
        if (value := getattr(args, name)) is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    if args.independent_seed:
        command.append("--independent-seed")
    if fixture_scope:
        command.append("--fixture-scope")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare upstream test-only speed patches or deterministic local candidates."
    )
    parser.add_argument("route", choices=("upstream", "mechanical"))
    for name in ("task", "hidden", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verifier-commit", required=True)
    parser.add_argument("--grader-commit")
    parser.add_argument("--env", type=Path)
    parser.add_argument("--suite-scope", type=Path)
    parser.add_argument(
        "--timings", type=Path, help="Archived timing report. Defaults to TASK/B/.ci/test-timings.txt."
    )
    parser.add_argument("--independent-seed", action="store_true")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--repo-slug")
    parser.add_argument("--pr-merge")
    parser.add_argument("--through")
    parser.add_argument("--scan-limit", type=int, default=200)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)
    if args.limit < 1 or args.scan_limit < 1:
        parser.error("candidate and scan limits must be positive")
    for name in ("task", "hidden", "out", "env", "suite_scope", "upstream", "timings"):
        if (path := getattr(args, name)) is not None:
            setattr(args, name, path.resolve())
    if not COMMIT.fullmatch(args.verifier_commit):
        parser.error("the verifier commit must be a full Git SHA")
    args.grader_commit = args.grader_commit or args.verifier_commit
    if not COMMIT.fullmatch(args.grader_commit):
        parser.error("the grader commit must be a full Git SHA")
    repo = Path(__file__).resolve().parents[1]
    pinned = git(repo, "cat-file", "blob", f"{args.verifier_commit}:ci_maintainer/trial_speed.py")
    if (repo / "ci_maintainer" / "trial_speed.py").read_bytes() != pinned:
        parser.error("the current trial_speed.py differs from the requested verifier commit")
    base = args.task / "B"
    if not base.is_dir():
        parser.error("the task must contain an archived B checkout")
    timing_file = args.timings or base / ".ci" / "test-timings.txt"
    slow_paths = timed_paths(base, timing_file)
    if args.route == "upstream":
        if not all((args.upstream, args.pr_merge, args.through)):
            parser.error("upstream requires --upstream, --pr-merge, and --through")
        slug = args.repo_slug or args.task.name.rsplit("-", 1)[0].replace("__", "/", 1)
        candidates = upstream_candidates(
            base, args.upstream, slug, args.pr_merge, args.through, args.scan_limit, slow_paths
        )
    else:
        candidates = mechanical_candidates(base, slow_paths)

    args.out.mkdir(parents=True)
    rows = []
    for index, (source, row) in enumerate(itertools.islice(candidates, args.limit), 1):
        child = args.out / f"candidate-{index:02d}"
        child.mkdir()
        patch = child / "reference.patch"
        patch.write_bytes(source)
        row.update(
            task_id=args.task.name,
            patch=patch.relative_to(args.out).as_posix(),
            patch_sha256=digest(source),
            verifier_commit=args.verifier_commit,
            verifier_sha256=digest(pinned),
            verifier_cwd=str(repo),
            archive_timings_sha256=replay_suite.sha(timing_file),
            status="candidate",
            verifier_argv=verifier_command(args, patch, child / "receipts", row["fixture_scope"]),
        )
        rows.append(row)
    (args.out / "candidates.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(f"{len(rows)} {args.route} candidates\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
