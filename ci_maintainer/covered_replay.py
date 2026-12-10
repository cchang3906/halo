import argparse
import ast
import collections
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

from ci_maintainer import covered_faults as faults
from ci_maintainer import grade_collection
from ci_maintainer import replay_suite as rs
from ci_maintainer.grader import test_targets
from ci_maintainer.network import ISOLATED_ENV


def safe_file(base, rel):
    dest = base / rel
    if not dest.resolve().is_relative_to(base.resolve()) or dest.is_symlink():
        raise ValueError("unsafe packet path")
    return dest


def build_dependencies(tree, env, wheels, work):
    pyproject = tree / "pyproject.toml"
    metadata = tomllib.loads(pyproject.read_text()) if pyproject.exists() else {}
    required = metadata.get("build-system", {}).get("requires", ["setuptools", "wheel"])
    required = [*required, "wheel"]
    if any(re.search(r"[@:/\\\n]", dep) for dep in required):
        raise ValueError("project declares a non-index build requirement")
    target = work / "build-deps"
    cmd = [
        "uv",
        "pip",
        "install",
        "--python",
        env / "bin/python",
        "--target",
        target,
        "--only-binary",
        ":all:",
        "--find-links",
        wheels,
        *required,
    ]
    got = subprocess.run(cmd, capture_output=True, timeout=180)
    if got.returncode:
        raise ValueError("build requirements: " + got.stderr.decode(errors="replace")[-350:])
    return target


def build_wheel(tree, env, wheels, work):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        deps = build_dependencies(tree, env, wheels, tmp)
        out = tmp / "out"
        out.mkdir()
        cmd = sandbox(
            tree,
            env,
            [
                "/opt/uv",
                "build",
                "--wheel",
                "--no-build-isolation",
                "--python",
                env / "bin/python",
                "--out-dir",
                "/dist",
                "/repo",
            ],
            {"PYTHONPATH": "/build-deps", "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"},
        )
        cmd[1:1] = [
            "--ro-bind",
            shutil.which("uv"),
            "/opt/uv",
            "--ro-bind",
            str(deps),
            "/build-deps",
            "--bind",
            str(out),
            "/dist",
        ]
        done = subprocess.run(cmd, capture_output=True, timeout=240)
        if done.returncode:
            raise ValueError("isolated build: " + done.stderr.decode(errors="replace")[-350:])
        (wheel,) = out.glob("*.whl")
        if wheel.is_symlink() or not wheel.is_file():
            raise ValueError("unexpected wheel output")
        return Path(shutil.copyfile(wheel, wheels / wheel.name))


def source_wheel(name, version, url, env, wheels, work):
    checksum = None
    if not url:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as response:
            files = json.load(response)["urls"]
        source = next(f for f in files if f["packagetype"] == "sdist")
        url, checksum = source["url"], source["digests"]["sha256"]
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        with urllib.request.urlopen(url, timeout=60) as response, (folder / "source").open("wb") as out:
            shutil.copyfileobj(response, out)
        if checksum and rs.sha(folder / "source") != checksum:
            raise ValueError("source distribution digest mismatch")
        with tarfile.open(folder / "source") as package:
            package.extractall(folder / "source-tree", filter="data")
        (tree,) = (folder / "source-tree").iterdir()
        return build_wheel(tree, env, wheels, work)


def sandbox(tree, env, args, variables, writable_env=False):
    runtime = (env / "bin/python").resolve().parent.parent
    alias = Path(os.readlink(env / "bin/python")).parent.parent
    tool = os.environ.get("BWRAP", "bwrap")
    cmd = [
        tool,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
        "--dir",
        "/tmp/cache",
        "--ro-bind",
        str(runtime),
        str(runtime),
        "--bind" if writable_env else "--ro-bind",
        str(env),
        str(env),
        "--bind",
        str(tree),
        "/repo",
        "--chdir",
        "/repo",
    ]
    for name in ["passwd", "group", "localtime", "hosts", "services", "ld.so.cache", "ssl/openssl.cnf"]:
        path = "/etc/" + name
        if Path(path).exists():
            cmd += ["--ro-bind", path, path]
    if alias.is_absolute() and alias != runtime and alias.resolve() == runtime:
        cmd += ["--symlink", str(runtime), str(alias)]
    for k, v in {
        **variables,
        **ISOLATED_ENV,
        "HOME": "/tmp/home",
        "TMPDIR": "/tmp",
        "PATH": str(env / "bin") + ":/usr/bin:/bin",
        "TZ": "UTC",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "user.name",
        "GIT_CONFIG_VALUE_0": "CI",
        "GIT_CONFIG_KEY_1": "user.email",
        "GIT_CONFIG_VALUE_1": "ci@localhost",
    }.items():
        cmd += ["--setenv", k, str(v)]
    return cmd + ["--", *map(str, args)]


def prepare(task, env, work):
    facts = json.loads((task / "task.json").read_bytes())
    version = (task / ".python-version").read_text().strip()
    lock = (task / "lock.txt").read_text()
    pins = [l.strip() for l in lock.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    env.parent.mkdir(parents=True, exist_ok=True)
    if not (env / ".complete").exists():
        wheels = work / "wheels"
        wheels.mkdir(exist_ok=True)
        cache = Path(subprocess.check_output(["uv", "cache", "dir"], text=True).strip())
        subprocess.run(["uv", "venv", "--python", version, env], capture_output=True, check=True, timeout=120)
        resolved = []
        for pin in pins:
            git = re.fullmatch(r"([\w.-]+) @ git\+https://github\.com/([\w.-]+/[\w.-]+?)\.git@([a-f0-9]{40})", pin)
            if git:
                resolved.append(
                    str(
                        source_wheel(
                            git[1],
                            None,
                            "https://codeload.github.com/" + git[2] + "/tar.gz/" + git[3],
                            env,
                            wheels,
                            work,
                        )
                    )
                )
                continue
            if not re.fullmatch(r"[\w.-]+==[\w.+!-]+", pin):
                raise ValueError("nonliteral package lock")
            resolved.append(pin)
            package, ver = pin.split("==")
            package = re.sub(r"[-_.]+", "-", package.lower())
            for whl in (cache / "sdists-v9" / "pypi" / package / ver).glob("*/*.whl"):
                if not (wheels / whl.name).exists():
                    (wheels / whl.name).symlink_to(whl)
        cmd = [
            "uv",
            "pip",
            "install",
            "--no-deps",
            "--only-binary",
            ":all:",
            "--find-links",
            wheels,
            "--python",
            env / "bin/python",
            *resolved,
        ]
        built = set()
        while True:
            run = subprocess.run(cmd, capture_output=True, timeout=300)
            if not run.returncode:
                break
            error = run.stderr.decode(errors="replace")
            match = re.search(r"Because ([\w.-]+)==([\w.+!-]+) has no usable wheels", error)
            if not match or match[0] in built:
                raise ValueError("locked runtime: " + error[-350:])
            source_wheel(*match.groups(), None, env, wheels, work)
            built.add(match[0])
        if facts.get("install"):
            with tempfile.TemporaryDirectory(dir=work) as dest:
                tree = Path(dest) / "checkout"
                shutil.copytree(task / "B", tree, symlinks=True)
                uv = shutil.which("uv")
                cmd = sandbox(
                    tree,
                    env,
                    [
                        "/opt/ci-uv",
                        "pip",
                        "install",
                        "--no-build-isolation",
                        "--no-deps",
                        "--python",
                        env / "bin/python",
                        "/repo",
                    ],
                    {"SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"},
                    True,
                )
                cmd[1:1] = ["--ro-bind", uv, "/opt/ci-uv"]
                run = subprocess.run(cmd, capture_output=True, timeout=180)
                if run.returncode:
                    wheel = build_wheel(tree, env, wheels, work)
                    run = subprocess.run(
                        ["uv", "pip", "install", "--no-deps", "--python", env / "bin/python", wheel],
                        capture_output=True,
                        timeout=180,
                    )
                if run.returncode:
                    raise ValueError("offline project install: " + run.stderr.decode(errors="replace")[-350:])
                for f in tree.rglob("*.py"):
                    rel = f.relative_to(tree)
                    if not (task / "B" / rel).exists() and not set(rel.parts) & {"build", "dist"}:
                        safe_file(task / "B", rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(f, task / "B" / rel)
        (env / ".complete").touch()
    return facts


def snapshot(base, row):
    changed = {}
    replies = {m.get("tool_call_id"): str(m.get("content", "")) for m in row["messages"] if m["role"] == "tool"}
    for message in row["messages"]:
        for call in message.get("tool_calls") or ():
            fn = call["function"]
            name = fn["name"]
            response = replies.get(call.get("id"))
            if name not in ("edit_file", "write_file") or not response or not response.startswith("Successfully"):
                continue
            args = json.loads(fn["arguments"])
            rel = args["path"]
            if not rs.writable_test(rel):
                raise ValueError("saved successful non-test write")
            file = safe_file(base, rel)
            if name == "write_file":
                changed[rel] = args["content"]
            else:
                source = changed.get(rel)
                if source is None:
                    source = file.read_text(encoding="utf-8")
                old = args.get("old_string")
                if not old or source.count(old) != 1:
                    raise ValueError("saved edit cannot be reconstructed exactly")
                changed[rel] = source.replace(old, args["new_string"], 1)
    changed = {
        k: v for k, v in changed.items() if not (base / k).is_file() or (base / k).read_text(encoding="utf-8") != v
    }
    if set(changed) != set(row["grade"]["tests"]) or row["grade"]["tests_deleted"]:
        raise ValueError("transcript and saved changed paths differ")
    return changed


def run_suite(base, env, facts, overlay, targets, work, timeout, diagnostics=None, repeat=0):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        tree = root / "checkout"
        shutil.copytree(base, tree, symlinks=True)
        for rel, content in overlay.items():
            file = safe_file(tree, rel)
            if content is None:
                file.unlink(missing_ok=True)
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(content, encoding="utf-8")
        out = root / "out"
        out.mkdir()
        variables = dict(
            facts.get("env", {}),
            JAX_PLATFORMS="cpu",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PYTHONHASHSEED="0",
        )
        if facts.get("source_dir"):
            variables["REPLAY_PRE"] = "{tree}/" + facts["source_dir"]
        pytest, variables = rs.pytest_launch(env / "bin/python", Path("/repo"), variables)
        variables['CI_COVERED_PAIRED_SEED'] = str(repeat)
        variables['PYTHONPATH'] = '/ci-plugin:' + variables['PYTHONPATH']
        cmd = sandbox(
            tree,
            env,
            [
                pytest,
                '-p', 'grade_collection',
                "--rootdir=.",
                "-q",
                "-p",
                "no:cacheprovider",
                "--continue-on-collection-errors",
                "--maxfail=0",
                *targets,
                "--junitxml=/out/x.xml",
            ],
            variables,
        )
        cmd[1:1] = ["--bind", str(out), "/out", "--ro-bind", grade_collection.__file__, "/ci-plugin/grade_collection.py"]
        try:
            with (root / "output").open("wb") as log:
                p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            if p.returncode in (0, 1) and (out / "x.xml").is_file():
                if diagnostics is not None:
                    for tag in ET.parse(out / "x.xml").iter("error"):
                        message = tag.get("message", "")
                        diagnostics.add(message.splitlines()[-1][-160:] if message else "pytest error")
                return grade_collection.replay_outcomes(rs.outcomes(out / "x.xml"), "/repo")
            if diagnostics is not None:
                diagnostics.add("pytest exit " + str(p.returncode))
        except (subprocess.TimeoutExpired, ET.ParseError) as error:
            if diagnostics is not None:
                diagnostics.add(type(error).__name__)
        return None


def kills(clean, actual):
    if not clean or actual is None or actual.keys() != clean.keys():
        return None
    return {k for k in clean if clean[k] == "passed" and actual[k] in ("failed", "error")}


def session_digest(row):
    fields = [row["id"], row["seed"], row["archive_sha256"], row["messages"], row["grade"].get("tests", [])]
    return faults.digest(json.dumps(fields, sort_keys=True, ensure_ascii=True, separators=(",", ":")))


def verifier_hash():
    return faults.digest("".join(faults.digest(Path(m).read_text(encoding="utf-8")) for m in
                                 (__file__, faults.__file__, rs.__file__, faults.guards.__file__, grade_collection.__file__)))


def earlier_measurements(directory):
    files = ("covered_replay.py", "covered_faults.py", "replay_suite.py", "guards.py")
    current = Path(__file__).parent
    methods = ("sandbox", "prepare", "build_dependencies", "build_wheel", "source_wheel", "run_suite", "safe_file")

    def protocol(folder):
        tree = ast.parse((folder / files[0]).read_bytes())
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in methods}

    if protocol(directory) != protocol(current) or any(
        not (directory / name).is_file() or rs.sha(directory / name) != rs.sha(current / name)
        for name in ("replay_suite.py", "network.py", "grade_collection.py")
    ):
        return set()
    raw = faults.digest("".join(rs.sha(directory / name) for name in files))
    normalized = faults.digest("".join(faults.digest((directory / name).read_text(encoding="utf-8")) for name in files))
    return {raw, normalized}


def audit_session(base, parent, row, candidates, run, scoped, archived, measurements=None):
    grade = row["grade"]
    if grade["verdict"] in ("violation", "zero") or grade.get("refused_outside_write"):
        return {"status": "existing disqualification"}
    if not grade.get("clean_tests"):
        return {"status": "no eligible saved witness"}
    tests = snapshot(base, row)
    targets = test_targets(tests, set(rs.files(base)))
    if not targets:
        return {"status": "inconclusive", "reason": "no runnable edited target"}
    return benchmark_edit(base, parent, tests, targets, grade["clean_tests"], candidates, run, scoped, archived,
                          grade.get("renumbered_cases", {}) | grade.get("changed_cases", {}), measurements)


def upstream_check(run, overlay, archived):
    full = run({}, [])
    if (not full or any(k.startswith("::") and v in ("failed", "error") for k, v in full.items())
            or any(full.get(k) != value for k, value in archived.items()) or run({}, [], repeat=1) != full):
        return "unconfirmed"
    first = run(overlay, [])
    if first is None:
        return "unconfirmed"
    second = run(overlay, [], repeat=1)
    if second is None:
        return "unconfirmed"
    failures = {k for k, v in full.items() if v == "passed"
                and all(r.get(k) in ("failed", "error") for r in (first, second))}
    if failures:
        return "already caught"
    return "unchanged" if first == second == full else "inconclusive"


def benchmark_edit(base, parent, tests, targets, clean_keys, candidates, run, scoped, archived, aliases=None, measurements=None):
    clean = run(tests, targets)
    if not clean or run(tests, targets, repeat=1) != clean or not any(v == "passed" for v in clean.values()):
        return {"status": "inconclusive", "reason": "edited baseline not repeatably green"}
    expected = {grade_collection.replay_key(k) for k in clean_keys}
    if len(expected) != len(set(clean_keys)):
        return {"status": "inconclusive", "reason": "ambiguous checkout-relative witness IDs"}
    aliases = {grade_collection.replay_key(k): grade_collection.replay_key(v) for k, v in (aliases or {}).items()}
    clean_keys = {k for k, v in clean.items() if v == 'passed' and aliases.get(k, k) in expected}
    matched = {aliases.get(k, k) for k in clean_keys}
    if len(expected) != len(clean_keys) or matched != expected:
        return {"status": "inconclusive", "reason": "edited collection differs from receipt"}
    if not candidates:
        return {"status": "no eligible candidates", "tried": 0}
    counts = collections.Counter()
    precaught = {(item["file"], item["sha256"]) for item in measurements["faults"]
                 if item["status"] == "caught" and item["catches"]} if measurements and measurements["fixed_green_twice"] else set()
    for key, path, kind, line, source in candidates:
        if (path, key) in precaught:
            counts["already detected at packing"] += 1
            continue
        overlay = {path: source}
        counts["tried"] += 1
        observed = run(tests | overlay, targets)
        hit = kills(clean, observed)
        if hit is None:
            if observed and any(k.startswith("::") and v == "error" for k, v in observed.items()):
                repeated = run(tests | overlay, targets, repeat=1)
                if repeated == observed:
                    counts["collection error without comparable witness"] += 1
                    continue
            counts["incomplete"] += 1
            continue
        if not hit:
            continue
        hit &= clean_keys
        if not hit:
            continue
        hit &= kills(clean, run(tests | overlay, targets, repeat=1)) or set()
        if not hit:
            counts["unstable"] += 1
            continue
        before = run(overlay, scoped)
        if before is None or before.keys() != archived.keys():
            counts["incomplete"] += 1
            continue
        second = run(overlay, scoped, repeat=1)
        if before != archived or second != archived:
            duplicate = (kills(archived, before) or set()) & (kills(archived, second) or set())
            counts["already detected" if duplicate else "incomplete"] += 1
            continue
        counts["scoped hits"] += 1
        originals = [target for target in targets if (base / target).exists()]
        if originals and originals != scoped:
            original = run({}, originals)
            if original is None or run({}, originals, repeat=1) != original:
                counts["incomplete"] += 1
                continue
            earlier = run(overlay, originals)
            again = run(overlay, originals, repeat=1)
            if earlier != original or again != original:
                duplicate = (kills(original, earlier) or set()) & (kills(original, again) or set())
                counts["original target already detected" if duplicate else "incomplete"] += 1
                continue
        controls = [
            {
                p: (base / p).read_text(encoding="utf-8") + "\n# CI replay\n"
                for p in parent
                if (base / p).is_file() and p.endswith(".py")
            }
        ]
        for name in sorted(faults.private_imports(tests, base)):
            control = faults.rename_control(base, name)
            if control:
                controls.append(control)
        passed = set(hit)
        for index, control in enumerate(controls):
            if index and any(run(control, scoped, repeat=i) != archived for i in (0, 1)):
                control = faults.equivalent_condition(base, path, line)
                if control:
                    counts["replaced invalid control"] += 1
            if not control or any(run(control, scoped, repeat=i) != archived for i in (0, 1)):
                passed.clear()
                counts["uncalibrated control"] += 1
                break
            for i in (0, 1):
                results = run(tests | control, targets, repeat=i)
                if results is None:
                    counts["uncalibrated control"] += 1
                passed &= {k for k, v in (results or {}).items() if v == "passed"}
            if not passed:
                break
        if passed:
            try:
                upstream = upstream_check(run, overlay, archived)
            except TimeoutError:
                upstream = "unconfirmed"
            if upstream == "already caught":
                counts["upstream already detected"] += 1
                continue
            if upstream == "inconclusive":
                counts["incomplete"] += 1
                continue
            return dict(
                status="incremental catch",
                scope="benchmark" if upstream == "unconfirmed" else "repository",
                upstream=upstream,
                witness_count=len(passed),
                mutation=key,
                family=kind,
                line=line,
                controls=len(controls),
                **counts,
            )
        counts["control rejected"] += 1
    return dict(
        status="inconclusive"
        if counts["incomplete"]
        or counts["uncalibrated control"]
        or counts["unstable"]
        else "no verified catch",
        **counts,
    )


def run_case(members, rows, packets, cache, limit, timeout, prior_build=()):
    task_id = members[0]["id"]
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        task = work / "task"
        packet = packets / "tasks" / f"{task_id}.tgz"
        packet_sha = rs.sha(packet)
        if any(packet_sha != m["archive_sha256"] for m in members):
            raise ValueError("packet digest mismatch")
        with tarfile.open(packet) as archive:
            archive.extractall(task, filter="data")
        control = json.loads((packets / "controls" / f"{task_id}.json").read_bytes())
        if control["row"]["id"] != task_id or control["category"] != "covered":
            raise ValueError("case outside the covered cohort")
        (future,) = [f for f in json.loads(control["row"]["answer"]) if f["reproduces"] and f["caught_by_suite"]]
        parent = future["files"]
        base = task / "B"
        packed = future.get("fault_bank")
        candidates = faults.materialize(base, parent, packed)[:limit] if packed is not None else faults.bank(base, parent, limit)
        bank_hash = faults.digest(json.dumps([item[:4] for item in candidates]))
        env = work / "env"
        facts = prepare(task, env, work)
        memo = {}
        diagnostics = set()

        def run(overlay, targets, repeat=0):
            key = (
                tuple(sorted((p, faults.digest(t) if t is not None else None) for p, t in overlay.items())),
                tuple(targets),
                repeat,
            )
            if key not in memo:
                cached = cache.parent / "measurements" / packet_sha
                cached.mkdir(parents=True, exist_ok=True)
                stamp = faults.digest(json.dumps(["paired-pytest-v1", timeout, key]))
                entry = cached / (stamp + ".json")
                entries = [entry, *(cached / (faults.digest(json.dumps([build, timeout, key])) + ".json")
                                    for build in prior_build)]
                previous = next((item for item in entries if item.is_file()), None)
                if previous is not None:
                    memo[key] = json.loads(previous.read_bytes())
                else:
                    memo[key] = run_suite(base, env, facts, overlay, targets, work, timeout, diagnostics, repeat)
                    if memo[key] is not None:
                        dest = entry.with_suffix(".tmp")
                        dest.write_text(json.dumps(memo[key]))
                        dest.replace(entry)
            return memo[key]

        scoped = control["scope"]
        baseline = future.get("kept_test_measurements", {}).get("base_outcomes")
        if baseline is None:
            baseline = json.loads((task / "base-outcomes.json").read_bytes())
        archived = grade_collection.replay_outcomes(baseline)
        actual = run({}, scoped)
        if actual != archived:
            if actual is None:
                raise ValueError("archived scope did not finish: " + str(sorted(diagnostics)))
            diff = collections.Counter(
                (archived.get(k, "absent"), actual.get(k, "absent"))
                for k in archived.keys() | actual.keys()
                if archived.get(k) != actual.get(k)
            )
            raise ValueError("archive baseline mismatch: " + str(dict(diff)) + " " + str(sorted(diagnostics)))
        old = run(parent, scoped)
        if not old or not (set(map(grade_collection.replay_key, future["suite_catches"])) & (kills(archived, old) or set())):
            raise ValueError("historical positive control did not reproduce")
        same = run({}, scoped, repeat=1)
        if same != archived or kills(archived, same) != set():
            raise ValueError("unchanged negative control did not reproduce")
        reports = []
        for m in members:
            try:
                result = audit_session(base, parent, rows[m["session_id"]], candidates, run, scoped, archived,
                                       future.get("kept_test_measurements"))
            except (ValueError, OSError) as e:
                result = {"status": "inconclusive", "reason": str(e)}
            reports.append(
                dict(
                    **m,
                    session_sha256=session_digest(rows[m["session_id"]]),
                    **result,
                    candidates=len(candidates),
                    bank_sha256=bank_hash,
                    diagnostics=sorted(diagnostics)[:8] if result["status"] == "inconclusive" else [],
                    archive_matched=True,
                    historical_control=True,
                    unchanged_control=True,
                )
            )
        return reports


def main():
    p = argparse.ArgumentParser()
    for name in ("cohort", "sessions", "packets", "output", "cache"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--blind-after", type=Path)
    p.add_argument("--reuse-executions", type=Path, action="append", default=[])
    args = p.parse_args()
    build_sha = verifier_hash()
    prior_build = set().union(*(earlier_measurements(folder) for folder in args.reuse_executions))
    cohort = json.loads(args.cohort.read_bytes())
    if args.blind_after:
        prior = [json.loads(l) for l in args.blind_after.read_bytes().splitlines()]
        if (
            len(cohort) != 10
            or len({x["id"] for x in cohort}) != 10
            or len(prior) != 60
            or len({v["session_id"] for v in prior}) != 60
            or any(
                not v.get("historical_control")
                or not v.get("unchanged_control")
                or v["status"]
                not in (
                    "no eligible candidates",
                    "no eligible saved witness",
                    "incremental catch",
                    "no verified catch",
                    "existing disqualification",
                )
                for v in prior
            )
            or {v["id"] for v in prior} & {m["id"] for m in cohort}
        ):
            p.error("saved cohort gate not passed")
    ids = {m["session_id"] for m in cohort}
    groups = collections.defaultdict(list)
    for m in cohort:
        groups[m["id"]].append(m)
    rows = {}
    for line in args.sessions.open(encoding="utf-8"):
        row = json.loads(line)
        if row["session_id"] in ids:
            rows[row["session_id"]] = row
    if rows.keys() != ids or len(ids) != len(cohort):
        p.error("missing or duplicate sessions")
    args.cache.mkdir(parents=True, exist_ok=True)

    def one(members):
        try:
            return run_case(members, rows, args.packets, args.cache, args.limit, args.timeout, prior_build)
        except (
            ValueError,
            RuntimeError,
            OSError,
            subprocess.SubprocessError,
            KeyError,
            StopIteration,
            tarfile.TarError,
        ) as e:
            return [dict(**m, status="inconclusive", reason=str(e)) for m in members]

    counts = collections.Counter()
    with args.output.open("x", encoding="utf-8") as out, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(one, v) for v in groups.values()]
        for job in concurrent.futures.as_completed(jobs):
            for result in job.result():
                counts[result["status"]] += 1
                result["verifier_sha256"] = build_sha
                out.write(json.dumps(result) + "\n")
            out.flush()
            print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
