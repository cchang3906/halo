import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

from tests.common.sample_tree import spelled

TOOLS = Path(__file__).resolve().parents[3] / "ci_maintainer"
SOURCE = "def value(n):\n    return n\n"
FIXED = "def value(n):\n    return abs(n)\n"
PRESERVED = "from example import value\n\n\ndef test_positive():\n    assert value(3) == 3\n"
ORIGINAL = "from example import value\n\n\ndef test_existing():\n    assert value(0) == 0\n"
SECRET = "private_pr_witness"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args]).decode()


def put(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode())


@pytest.fixture
def history(tmp_path, monkeypatch):
    repo = tmp_path / "origin"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "user.name", "Fixture")
    git(repo, "config", "core.autocrlf", "false")
    put(repo, ".gitattributes", "version.txt export-subst\narchive-only.txt export-ignore\n")
    put(repo, "version.txt", "commit=$Format:%H$\n")
    put(repo, "archive-only.txt", "present at checkout\n")
    put(repo, "pyproject.toml", '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "example"\nversion = "0.1"\n')
    put(repo, "example/__init__.py", SOURCE)
    put(repo, spelled("$tests/test_public.py"), ORIGINAL)
    put(repo, spelled("$tests/test_existing.py"), PRESERVED)
    put(repo, spelled("$tests/test_more.py"), 'import pytest\n\n\n@pytest.mark.parametrize("n", range(18))\ndef test_more(n):\n    assert n >= 0\n')
    put(repo, "pytest.ini", "[pytest]\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "original")
    before = git(repo, "rev-parse", "HEAD").strip()
    put(repo, "example/__init__.py", FIXED)
    patch = git(repo, "diff", "--", "example")
    put(repo, spelled("$tests/test_public.py"), ORIGINAL + f"\n\ndef test_{SECRET}():\n    assert value(-3) == 3\n")
    put(repo, spelled("$tests/test_added.py"), "from pathlib import Path\nfrom helpers import LABEL\n\n\n"
        f"def test_{SECRET}_passing():\n    assert Path(__file__).with_name('payload.txt').read_text().strip() == LABEL\n")
    put(repo, spelled("$tests/helpers.py"), f'LABEL = "{SECRET}"\n')
    put(repo, spelled("$tests/payload.txt"), SECRET + "\n")
    git(repo, "add", ".")
    test_patch = git(repo, "diff", "--cached", "--", "tests")
    git(repo, "commit", "-qm", "fix")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{repo.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/fixture/example")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    row = {
        "instance_id": "fixture__example-1", "repo": "fixture/example", "base_commit": before,
        "patch": patch, "test_patch": test_patch, "created_at": "2024-01-02 03:04:05",
        "license_name": 'BSD 3-Clause "New" or "Revised" License',
        "requirements": "pytest==8.4.1\n-e .\nlib @ https://example.invalid/lib\npkg>=2\nbad===3\nnumpy==2.1.0rc1",
        "install_config": {"python": "3.11", "pre_install": None, "env_yml_path": None}, "meta": {"num_modified_files": 99},
        "FAIL_TO_PASS": [spelled(f"$tests/test_public.py::test_{SECRET}")],
        "PASS_TO_PASS": [spelled("$tests/test_public.py::test_existing"), spelled("$tests/test_existing.py::test_positive"),
                         *(spelled(f"$tests/test_more.py::test_more[{i}]") for i in range(18))],
        "problem_statement": "PRIVATE_ISSUE_BODY", "hints_text": "PRIVATE_HINTS",
    }
    return row, git(repo, "rev-parse", "HEAD").strip()


def write_cases(tmp_path, rows, *args):
    source = tmp_path / "rows.jsonl"
    dest = tmp_path / "cases.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    subprocess.run([sys.executable, str(TOOLS / "rebench_cases.py"), str(source), str(dest), *args], check=True)
    return [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]


def test_writer_deduplicates_a_transferred_pr(tmp_path, history):
    row, _ = history
    identities = [("owkin/PyDESeq2", 1), ("scverse/PyDESeq2", 1), ("scverse/PyDESeq2", 2)]
    records = [dict(row, repo=repo, instance_id=f"{repo.replace('/', '__')}-{number}") for repo, number in identities]
    selected = write_cases(tmp_path, records, "--max-per-repo", "3")
    assert sorted(case["id"].rsplit("-", 1)[1] for case in selected) == ["1", "2"]


def test_writer_filters_and_freeze(tmp_path, history):
    row, _ = history
    valid = [dict(row, repo=f"group/repo{r}", instance_id=f"group__repo{r}-{i}") for r in range(5) for i in range(5)]
    bad = [
        {"FAIL_TO_PASS": []}, {"FAIL_TO_PASS": row["FAIL_TO_PASS"] + ["a unittest description"]},
        {"FAIL_TO_PASS": [spelled(f"$tests/t.py::test_{i}") for i in range(13)]}, {"PASS_TO_PASS": row["PASS_TO_PASS"][:19]},
        {"PASS_TO_PASS": [spelled(f"$tests/t.py::test_{i}") for i in range(3001)]}, {"license_name": "GNU General Public License v3.0"},
        {"install_config": dict(row["install_config"], pre_install=["make"])},
        {"install_config": dict(row["install_config"], env_yml_path=["env.yml"])},
        {"patch": row["patch"].replace("__init__.py", "worker.js")},
        {"patch": row["patch"] + row["patch"].replace("__init__.py", "worker.c")},
        {"patch": "".join(row["patch"].replace("__init__.py", f"m{i}.py") for i in range(6))},
    ]
    rows = [*valid, valid[0], *(dict(row, **v, instance_id=f"reject-{i}") for i, v in enumerate(bad))]
    selected = write_cases(tmp_path, rows, "--limit", "40", "--seed", "0")
    assert selected == write_cases(tmp_path, reversed(rows), "--limit", "40", "--seed", "0")
    assert len(selected) == len({c["id"] for c in selected}) == 10
    assert max(Counter(c["repo"] for c in selected).values()) == 2
    assert all(c["repo"].startswith("group/") for c in selected)
    assert selected != write_cases(tmp_path, rows, "--seed", "1", "--limit", "10")
    one = selected[0]
    assert one["broken"] == row["FAIL_TO_PASS"][0] and one["broken_is_test"] is True
    assert one["preserved"].startswith(spelled("$tests/test_existing.py::")) or one["preserved"].startswith(spelled("$tests/test_more.py::"))
    assert one["python"] == "3.11" and one["cutoff"].startswith("2024-01-02")
    assert one["pins"] == ["pytest==8.4.1", "numpy==2.1.0rc1"]
    assert all(one[k] == row[k] for k in ("base_commit", "patch", "test_patch", "license_name"))
    assert "hints_text" not in one and "problem_statement" not in one


@pytest.fixture
def convert(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    converter = importlib.import_module("convert_case")
    packer = importlib.import_module("pack_tasks")
    for name in (*converter.ENV, "REPLAY_PRE", "REPLAY_POST"):
        monkeypatch.delenv(name, raising=False)

    def build(case, out, cutoff, version, source_dir, extra):
        (out / "lock.txt").write_text("", encoding="utf-8")
        return sys.executable, "test interpreter"

    monkeypatch.setattr(converter, "build", build)
    monkeypatch.setattr(converter, "install", lambda *args: None)

    def run(case):
        case_list = tmp_path / "input.jsonl"
        case_list.write_text(json.dumps(case) + "\n", encoding="utf-8")
        work = tmp_path / "work"
        monkeypatch.setattr(sys, "argv", ["convert_case.py", str(case_list), str(work), case["id"]])
        converter.main()
        out = work / case["id"]
        return out, json.loads((out / "status.json").read_text(encoding="utf-8")), packer

    return run


def test_patch_case_withholds_entire_pr(tmp_path, history, convert):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, status, packer = convert(case)
    assert status["status"] == "task ready", status
    assert status["catching"] == 1 and status["pr_tests_withheld"] is True
    assert (out / "P/example/__init__.py").read_text() == SOURCE
    assert (out / "P/archive-only.txt").read_text() == (out / "B/archive-only.txt").read_text()
    assert (out / "B/example/__init__.py").read_text() == FIXED
    assert (out / "B/tests/test_public.py").read_text() == ORIGINAL
    assert not (out / "B/tests/test_added.py").exists() and not (out / "B/tests/payload.txt").exists()
    assert json.loads((out / "task.json").read_text())["recent_changes"] == ["example/__init__.py"]
    packed = tmp_path / "packed"
    task, = packer.pack(out, packed)
    assert json.loads(task["answer"])[0]["files"] == {"example/__init__.py": SOURCE}
    checkout = packed / "tasks" / case["id"] / "B"
    diff, timings = [checkout / rel for rel in packer.cc.REVIEW_FILES]
    assert diff.read_text() == row["patch"]
    assert timings.read_text().splitlines()[0] == f"Visible suite: {status['suite_seconds']:.1f} seconds"
    assert len(timings.read_text().splitlines()) == 21
    assert spelled("$tests.test_existing::test_positive") in timings.read_text()
    assert not diff.stat().st_mode & 0o222 and not timings.stat().st_mode & 0o222
    assert all(rel.as_posix() in task["prompt"] for rel in packer.cc.REVIEW_FILES)
    assert "example/__init__.py" not in task["prompt"]
    assert json.loads((checkout.parent / "task.json").read_text())["suite_seconds"] == status["suite_seconds"]
    exported = [json.dumps(task).encode(), *(p.read_bytes() for p in packed.rglob("*") if p.is_file())]
    assert all(x.encode() not in blob for blob in exported for x in (SECRET, row["problem_statement"], row["hints_text"]))
    assert all(SECRET.encode() not in p.read_bytes() for p in out.rglob("*") if p.is_file())


def test_private_replay_stays_outside_task_directory(tmp_path, history, monkeypatch):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    monkeypatch.syspath_prepend(str(TOOLS))
    converter = importlib.import_module("convert_case")
    out = tmp_path / "work" / case["id"]
    out.mkdir(parents=True)
    converter.fetch(case, out)
    with converter.witness_trees(case, out) as (fixed, before, results):
        assert all(not path.is_relative_to(out) for path in (fixed, before, results))
        assert (fixed / spelled("$tests/payload.txt")).read_text() == (before / spelled("$tests/payload.txt")).read_text()
        assert not (out / "B/tests/payload.txt").exists()
    assert not fixed.exists() and not before.exists()


def test_two_commit_case_still_converts(history, convert):
    row, fixed = history
    case = {"id": "historical", "repo": row["repo"], "B": fixed, "P": row["base_commit"], "broken": row["FAIL_TO_PASS"][0],
            "preserved": spelled("$tests/test_existing.py::test_positive"), "broken_is_test": True, "python": "3.11"}
    out, status, _ = convert(case)
    assert status["status"] == "task ready", status
    assert f"test_{SECRET}" in {r["name"] for r in json.loads((out / "withheld.json").read_text())}


def test_pytest_launch_in_collection_replays_and_grading(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    converter = importlib.import_module("convert_case")
    grader = importlib.import_module("grader")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("REPLAY_PRE", "{tree}/src")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    task = tmp_path / "task"
    base, previous = task / "B", task / "P"
    (task / "env/bin").mkdir(parents=True)
    python = task / "env/bin/python"
    python.symlink_to(sys.executable)
    (python.parent / "pytest").symlink_to(Path(sys.executable).with_name("pytest"))
    assertions = (
        "import os, sys, time\nfrom pathlib import Path\nfrom demo import value\n"
        "assert Path(sys.argv[0]).name == 'pytest'\n"
        "assert Path(os.environ['PATH'].split(os.pathsep)[0]) == Path(sys.argv[0]).parent\n"
        "assert os.environ['TZ'] == 'UTC' and time.localtime(0).tm_hour == 0\n"
    )
    for tree, value in ((base, 1), (previous, 2)):
        put(tree, "src/demo.py", f"value = {value}\n")
        put(tree, spelled("$tests/test_public.py"), assertions + "def test_value():\n    assert value == 1\n")
    node = spelled("$tests/test_public.py::test_value")
    targets, count = converter.scope({"broken": node, "preserved": node, "broken_is_test": True}, python, base, "src")
    assert (targets, count) == (["tests"], 1)
    summary, outcomes = converter.rs.main(base, previous, python, tmp_path / "replay", "demo", targets)
    key = spelled("$tests.test_public::test_value")
    assert summary["passed_at_base_not_at_patch"] == {key: ["passed", "failed"]}
    put(task, "task.json", json.dumps({"source_dir": "src"}))
    put(task, "base-outcomes.json", json.dumps(outcomes))
    session = tmp_path / "session"
    shutil.copytree(base, session)
    put(session, "test_added.py", assertions + "def test_added():\n    assert value == 1\n")
    monkeypatch.chdir(session)
    report = grader.grade({"task_dir": str(task), "run_timeout": 10, "futures": [
        {"name": "P", "reproduces": "P", "files": {"src/demo.py": "value = 2\n"}},
    ]})
    assert report["verdict"] == "catch" and report["clean_caught"] == {"P": True}


def test_new_root_witness_with_existing_basename(tmp_path, history, convert):
    row, _ = history
    origin = tmp_path / "origin"
    git(origin, "checkout", "-q", "--detach", row["base_commit"])
    put(origin, "tests/__init__.py", "")
    git(origin, "add", "tests/__init__.py")
    git(origin, "commit", "-qm", "package test modules")
    row["base_commit"] = git(origin, "rev-parse", "HEAD").strip()
    put(origin, "test_existing.py", "from example import value\n\n\ndef test_negative():\n    assert value(-3) == 3\n")
    git(origin, "add", "test_existing.py")
    row["test_patch"] = git(origin, "diff", "--cached")
    row["FAIL_TO_PASS"] = ["test_existing.py::test_negative"]
    case, = write_cases(tmp_path, [row])
    out, status, _ = convert(case)
    assert status["status"] == "task ready", status
    assert not (out / "B/test_existing.py").exists() and (out / "B/tests/test_existing.py").exists()


def test_unusable_patch_has_named_failure(tmp_path, history, convert):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    case["test_patch"] = "an invalid patch"
    out, status, _ = convert(case)
    assert "test_patch" in status["status"] and "task ready" not in status["status"]
    assert not (out / "task.json").exists()


@pytest.mark.parametrize(("change", "reason"), [
    (lambda case: dict(case, test_patch=case["test_patch"].replace("value(-3) == 3", "value(3) == 3")), "did not reproduce"),
    (lambda case: dict(case, preserved=spelled(f"$tests/test_added.py::test_{SECRET}_passing")), "preserved test"),
])
def test_failed_witness_is_not_packable(tmp_path, history, convert, change, reason):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, status, _ = convert(change(case))
    assert reason in status["status"]
    assert not (out / "task.json").exists()


def test_any_pr_test_may_reproduce_the_break(tmp_path, history, convert):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, status, _ = convert(dict(case, broken=spelled("$tests/test_public.py::test_existing"), preserved=spelled("$tests/test_more.py::test_more[99]")))
    assert status["status"] == "task ready", status


def visible_test_at_base(tmp_path, row, body, extra_checks=()):
    origin = tmp_path / "origin"
    git(origin, "checkout", "-q", "--detach", row["base_commit"])
    put(origin, spelled("$tests/test_visible.py"), f"from example import value\n\n\ndef test_visible():\n    assert {body}\n"
        + "".join(f"\n\ndef test_extra_{i}():\n    assert {check}\n" for i, check in enumerate(extra_checks)))
    git(origin, "add", spelled("$tests/test_visible.py"))
    git(origin, "commit", "-qm", "visible test")
    row["base_commit"] = git(origin, "rev-parse", "HEAD").strip()
    case, = write_cases(tmp_path, [row])
    return case


@pytest.mark.parametrize(("failed", "expected"), [(24, "task ready"), (25, "task ready"), (26, "visible suite exceeds red share limit")])
def test_visible_red_share_after_withholding(tmp_path, history, convert, failed, expected):
    row, _ = history
    extra_checks = [False] * (failed - 1) + [True] * (80 - failed)
    out, status, _ = convert(visible_test_at_base(tmp_path, row, "value(1) == 2", extra_checks))
    assert status["status"] == expected, status
    assert (status["visible_not_passed"], status["collected"], status["green"]) == (failed, 100, False)
    assert (out / "task.json").exists() == (expected == "task ready")


def test_visible_outcome_that_differs_between_revisions_is_not_packable(tmp_path, history, convert):
    row, _ = history
    out, status, _ = convert(visible_test_at_base(tmp_path, row, "value(-3) == -3"))
    assert "differs between the revisions" in status["status"]
    assert not (out / "task.json").exists()


def test_filter_overrides_and_safe_id(tmp_path, history):
    row, _ = history
    row.update(instance_id="../../CON--/unsafe.", repo="other/repo", license_name="BSD License",
               FAIL_TO_PASS=["some unittest description", "test_public.py::TestA::test_zero[1::2]"],
               PASS_TO_PASS=["test_public.py::TestA::test_positive"],
               install_config=dict(row["install_config"], pre_install=["echo ignored"], env_yml_path=["env.yml"]))
    fix = row["patch"]
    row["patch"] += fix.replace("example/__init__.py", "helper.js")
    assert write_cases(tmp_path, [row]) == []
    case, = write_cases(tmp_path, [row], "--min-pass-to-pass", "1", "--allow-mixed-fail-ids", "--allow-other-source",
                        "--allow-pre-install", "--allow-env-yml", "--licenses", "BSD License")
    assert "/" not in case["id"] and ".." not in case["id"] and "--" not in case["id"]
    assert case["broken"] == row["FAIL_TO_PASS"][1] and case["preserved"] == row["PASS_TO_PASS"][0]
    assert "install_config" not in case and "pre_install" not in case


def test_writer_counts_renames_and_keeps_metadata_files(tmp_path, history):
    row, _ = history
    rename = "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n"
    readme = row["patch"].replace("example/__init__.py", "README.md")
    assert len(write_cases(tmp_path, [dict(row, patch=rename + readme)], "--max-python-files", "1")) == 1
    assert write_cases(tmp_path, [dict(row, patch=rename.replace("old.py", "old.cpp"))]) == []


def test_parquet_and_jsonl_shards_match(tmp_path, history):
    parquet = pytest.importorskip("pyarrow.parquet")
    arrow = pytest.importorskip("pyarrow")
    row, _ = history
    expected = write_cases(tmp_path, [row])
    shards = tmp_path / "shards"
    shards.mkdir()
    parquet.write_table(arrow.Table.from_pylist([row]), shards / "filtered-00000.parquet")
    (shards / "test.jsonl").write_text(json.dumps(row) + "\n")
    out = tmp_path / "parquet-out.jsonl"
    subprocess.run([sys.executable, str(TOOLS / "rebench_cases.py"), str(shards), str(out)], check=True)
    assert [json.loads(line) for line in out.read_text().splitlines()] == expected


def test_cut_patch_keeps_fixed_metadata_on_both_revisions(tmp_path, history, convert):
    row, _ = history
    origin = tmp_path / "origin"
    git(origin, "checkout", "-q", "--detach", row["base_commit"])
    put(origin, "README.md", "old\n")
    put(origin, "example/_version.py", '__version__: str = "0.1"\n')
    put(origin, "example/version.py", '__version__ = "0.1"; mode = "old"\n')
    put(origin, spelled("$tests/test_metadata.py"), "from pathlib import Path\nfrom example._version import __version__\n\n"
        "def test_metadata():\n    assert Path('README.md').read_text().strip() == 'new'\n    assert __version__ == '0.2'\n")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "metadata at base")
    row["base_commit"] = git(origin, "rev-parse", "HEAD").strip()
    put(origin, "README.md", "new\n")
    put(origin, "example/_version.py", '__version__: str = "0.2"\n')
    put(origin, "example/version.py", '__version__ = "0.2"; mode = "new"\n')
    put(origin, "example/__init__.py", FIXED)
    row["patch"] = git(origin, "diff")

    case, = write_cases(tmp_path, [row])
    out, status, packer = convert(case)
    assert status["status"] == "task ready", status
    for path in ("README.md", "example/_version.py"):
        assert (out / "B" / path).read_bytes() == (out / "P" / path).read_bytes()
    assert json.loads((out / "task.json").read_text())["recent_changes"] == ["example/__init__.py", "example/version.py"]
    put(out / "P", "generated.py", "extra = 1\n")
    task, = packer.pack(out, tmp_path / "packed")
    prompt_diff = (out / "B/.ci/last-commit.diff").read_text()
    assert "README.md" not in prompt_diff and "example/_version.py" not in prompt_diff
    assert "example/version.py" in prompt_diff and "example/__init__.py" in prompt_diff
    assert json.loads(task["answer"])[0]["files"] == {
        "example/__init__.py": SOURCE,
        "example/version.py": '__version__ = "0.1"; mode = "old"\n',
    }


@pytest.mark.parametrize("source_dir", ["", "src"])
def test_single_module_layout(tmp_path, monkeypatch, source_dir):
    monkeypatch.syspath_prepend(str(TOOLS))
    converter = importlib.import_module("convert_case")
    put(tmp_path, "setup.py", "from setuptools import setup\n")
    put(tmp_path / source_dir, "foo.py", SOURCE)
    assert converter.package_of(tmp_path, "owner/python-foo") == ("foo", source_dir)


@pytest.mark.parametrize(("repo", "source_dir", "other", "package"), [
    ("yukinarit/pyserde", "", "bench", "serde"),
    ("Duke-GCB/DukeDSClient", "src", "DukeDS", "ddsc"),
])
def test_package_layout_follows_changed_source(tmp_path, monkeypatch, repo, source_dir, other, package):
    monkeypatch.syspath_prepend(str(TOOLS))
    converter = importlib.import_module("convert_case")
    put(tmp_path, f"{other}/__init__.py", "")
    source = Path(source_dir) / package
    put(tmp_path / source, "__init__.py", "")
    put(tmp_path / source, "core.py", SOURCE)
    files = [(source / "core.py").as_posix(), f"{other}/test_example.py"]
    assert converter.package_of(tmp_path, repo, files) == (package, source_dir)


def test_selector_counts_old_python(tmp_path, history):
    row, _ = history
    source = tmp_path / "rows.jsonl"
    dest = tmp_path / "cases.jsonl"
    older = [
        dict(row, instance_id=f"fixture-{version}", install_config=dict(row["install_config"], python=version))
        for version in ("2.7", "3.7.17")
    ]
    source.write_text("".join(json.dumps(case) + "\n" for case in [*older, row]), encoding="utf-8")
    done = subprocess.run([sys.executable, str(TOOLS / "rebench_cases.py"), str(source), str(dest)], capture_output=True, text=True, check=True)
    assert json.loads(done.stdout)["excluded"]["Python <3.8"] == 2
    assert [json.loads(line)["id"] for line in dest.read_text().splitlines()] == [row["instance_id"]]


def test_packer_skips_reserved_root_and_keeps_valid_case(tmp_path, history, convert):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, status, _ = convert(case)
    assert status["status"] == "task ready", status
    reserved = tmp_path / "reserved"
    shutil.copytree(out, reserved)
    put(reserved / "B", "main.py", "value = 1\n")
    missing = tmp_path / "missing-future"
    missing.mkdir()
    shutil.copy2(out / "task.json", missing / "task.json")
    packed = tmp_path / "packed"
    done = subprocess.run([sys.executable, str(TOOLS / "pack_tasks.py"), str(packed), str(reserved), str(missing), str(out)],
                          capture_output=True, text=True, check=True)
    assert "reserved" in done.stderr and "main.py" in done.stderr
    assert "missing future checkout: P" in done.stderr
    assert [json.loads(line)["id"] for line in (packed / "tasks.jsonl").read_text().splitlines()] == [case["id"]]
    assert sorted(p.name for p in (packed / "tasks").iterdir()) == [case["id"]]


@pytest.mark.parametrize(("covered", "redundant"), [(False, False), (True, False), (True, True)])
def test_validate_runs_real_grader_without_exporting_pr_tests(tmp_path, history, convert, covered, redundant):
    row, fixed = history
    origin = tmp_path / "origin"
    row["test_patch"] = git(origin, "diff", row["base_commit"], fixed, "--", spelled("$tests/test_public.py"))
    if redundant:
        row["test_patch"] = row["test_patch"].replace("value(-3) == 3", "value(3) == 3")
    if covered:
        case = visible_test_at_base(tmp_path, row, "value(-3) == 3")
    else:
        case, = write_cases(tmp_path, [row])
    out, status, packer = convert(case)
    assert status["status"] == "task ready", status
    packed = tmp_path / "packed"
    task, = packer.pack(out, packed)
    future, = json.loads(task["answer"])
    assert bool(future.get("caught_by_suite")) == covered
    assert ("fault_bank" in future) == covered
    if covered:
        assert future["suite_catches"] == [spelled("$tests.test_visible::test_visible")]
        assert future["fault_bank"] == packer.covered_faults.manifest(out / "B", future["files"])
    assert "fault_bank" not in task["prompt"] and "fault_bank" not in (packed / "tasks" / case["id"] / "task.json").read_text()
    assert "covered" not in task["prompt"].lower() and "test_visible" not in task["prompt"]
    (packed / "tasks.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
    python = packed / "tasks" / case["id"] / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    (python.parent / "pytest").symlink_to(Path(sys.executable).with_name("pytest"))
    accepted = tmp_path / "accepted.txt"
    result = subprocess.run([sys.executable, str(TOOLS / "rebench_batch.py"), "validate", str(tmp_path / "cases.jsonl"),
                             str(packed), str(accepted)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert accepted.read_text().splitlines() == [case["id"]], result.stderr
    assert ("both scored zero main" in result.stderr) == covered
    assert all(SECRET.encode() not in p.read_bytes() for p in packed.rglob("*") if p.is_file() and not p.is_symlink())


def test_portable_archive_contains_only_accepted_store(tmp_path, history, convert, monkeypatch):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, status, packer = convert(case)
    assert status["status"] == "task ready", status
    packed = tmp_path / "packed"
    row, = packer.pack(out, packed)
    name = row["id"]
    index = packed / "tasks.jsonl"
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    index.chmod(0o600)
    put(packed, "validated-ids.txt", name + "\n")
    for extra in (f"tasks/{name}/env/bin/python", f"tasks/{name}/test_patch", "tasks/rejected/B/module.py"):
        put(packed, extra, SECRET)

    monkeypatch.syspath_prepend(str(TOOLS))
    batch = importlib.import_module("rebench_batch")
    for manifest in batch.MANIFESTS[1:]:
        batch.write_rows(packed / manifest, [])
    archive = batch.write_archive(packed, [name], tmp_path)
    assert archive == packed / "tasks.tar.gz" and archive.stat().st_mode & 0o777 == 0o600
    restored = tmp_path / "restored"
    with tarfile.open(archive) as tar:
        assert tar.getmember("tasks.jsonl").mode == 0o600
        assert all(tar.getmember(f).mode == 0o600 for f in batch.MANIFESTS)
        assert {member.name.split("/")[2] for member in tar if member.name.startswith(f"tasks/{name}/")} == {
            "B", ".python-version", "activate", "base-outcomes.json", "lock.txt", "task.json",
        }
        assert sorted(member.name for member in tar if member.name.count("/") == 1) == [f"tasks/{name}"]
        tar.extractall(restored, filter="data")
    assert (restored / "tasks.jsonl").read_bytes() == index.read_bytes()
    assert (restored / "validated-ids.txt").read_text().splitlines() == [name]
    assert (restored / "tasks" / name / "B/example/__init__.py").read_text() == FIXED
    assert (packed / "tasks" / name / "env/bin/python").exists()


def test_batch_splits_repos_and_keeps_a_status_for_failures(tmp_path, history, monkeypatch, capsys):
    row, fixed = history
    monkeypatch.syspath_prepend(str(TOOLS))
    batch = importlib.import_module("rebench_batch")
    repo = tmp_path / "origin"
    row["test_patch"] = git(repo, "diff", row["base_commit"], fixed, "--", spelled("$tests/test_public.py"))
    first = row["repo"]
    second = next(f"fixture/repo{i}" for i in range(20) if batch.rc.held_out(f"fixture/repo{i}") != batch.rc.held_out(first))
    assert batch.rc.held_out(first.upper()) == batch.rc.held_out(first)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_1", f"url.{repo.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", f"https://github.com/{second}")
    fakebin = tmp_path / "bin"
    put(fakebin, "uv", f"#!{sys.executable}\nfrom pathlib import Path\nimport sys\nif sys.argv[1] == 'venv':\n"
        "    bindir = Path(sys.argv[-1]) / 'bin'\n    bindir.mkdir(parents=True)\n"
        f"    (bindir / 'python').symlink_to({sys.executable!r})\n"
        f"    (bindir / 'pytest').symlink_to({str(Path(sys.executable).with_name('pytest'))!r})\n")
    (fakebin / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", str(fakebin) + os.pathsep + os.environ["PATH"])
    source = tmp_path / "rows.jsonl"
    out = tmp_path / "store"
    failed = dict(row, instance_id="failed-fetch", base_commit="f" * 40)
    source.write_text("".join(json.dumps(r) + "\n" for r in (row, dict(row, repo=second, instance_id="second-case"), failed)))
    timeouts = []
    trace = batch.guards.executed_functions
    def timed_trace(*args, **kwargs):
        timeouts.append(kwargs["timeout"])
        return trace(*args, **kwargs)
    monkeypatch.setattr(batch.guards, "executed_functions", timed_trace)
    monkeypatch.setattr(sys, "argv", ["rebench_batch.py", "batch", str(source), str(out), "--seed", "0", "--jobs", "2",
                                     "--case-timeout", "600", "--run-timeout", "30"])
    batch.main()
    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout)["accepted"] == 2, stderr
    assert len(timeouts) == 2 and all(30 < t < 600 for t in timeouts)
    labels, statuses = (batch.read_jsonl(out / name) for name in ("labels.jsonl", "statuses.jsonl"))
    assert {s["id"] for s in statuses} == {row["instance_id"], "second-case", "failed-fetch"}
    assert [s["id"] for s in statuses if not s["accepted"]] == ["failed-fetch"]
    assert {r["held_out"] for r in labels} == {True, False}
    assert all(r["kind"] == "strengthen" and r["green"] and r["collected"] == 20 and r["visible_not_passed"] == 0
               and r["suite_seconds"] > 0 for r in labels)
    for split, name in ((False, "train-tasks.jsonl"), (True, "held-out-tasks.jsonl")):
        assert [r["id"] for r in batch.read_jsonl(out / name)] == [r["id"] for r in labels if r["held_out"] == split]
        assert (out / name).stat().st_mode & 0o777 == 0o600
    assert all(SECRET not in (out / name).read_text() for name in batch.MANIFESTS)


def test_task_kind_uses_visible_calls_and_fails_on_missing_trace(tmp_path, history, convert, monkeypatch):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, status, packer = convert(case)
    exported = tmp_path / "store"
    task, = packer.pack(out, exported)
    batch = importlib.import_module("rebench_batch")
    folder = exported / "tasks" / case["id"]
    def label():
        return batch.task_label(case, task, folder, status, tmp_path, batch.time.monotonic() + 5)
    monkeypatch.setattr(batch.guards, "executed_functions", lambda *args, **kw: set())
    assert label()["kind"] == "coverage"
    monkeypatch.setattr(batch.guards, "executed_functions", lambda *args, **kw: None)
    with pytest.raises(RuntimeError, match="trace did not complete"):
        label()
    task["answer"] = json.dumps([dict(json.loads(task["answer"])[0], caught_by_suite=True)])
    assert label()["kind"] == "covered"


def test_task_package_keeps_the_required_runtime_condition(tmp_path, history, convert):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, _, packer = convert(case)
    spec = json.loads((out / "task.json").read_text())
    (out / "task.json").write_text(json.dumps(dict(spec, requires_readonly_environment=True, collect_at_build=True, use_locked_backend=True)))
    packer.pack(out, tmp_path / "store")
    target = tmp_path / "store/tasks" / case["id"] / "task.json"
    assert json.loads(target.read_text())["requires_readonly_environment"] is True
    assert json.loads(target.read_text())["collect_at_build"] is True
    assert json.loads(target.read_text())["use_locked_backend"] is True


def test_rebuild_collects_the_suite_only_when_the_task_asks(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    converter = importlib.import_module("convert_case")
    monkeypatch.setattr(converter, "locked_python", lambda lock, env, version: Path(sys.executable))
    put(tmp_path, "B/tests/__init__.py", "from pathlib import Path\nPath(__file__).with_name('collected').touch()\n")
    put(tmp_path, "B/tests/test_a.py", "def test_a():\n    pass\n")
    put(tmp_path, "B/pytest.ini", "[pytest]\naddopts = --no-such-option\n")
    for fact, collected in (({}, False), ({"collect_at_build": True, "env": {"PYTEST_ADDOPTS": "-o addopts="}}, True)):
        put(tmp_path, "task.json", json.dumps(fact))
        converter.rebuild(tmp_path, tmp_path / "env", "3.11")
        assert (tmp_path / "B/tests/collected").exists() is collected


def test_review_files_survive_restore_comment_and_harmless_overlay(tmp_path, history, convert, monkeypatch):
    row, _ = history
    case, = write_cases(tmp_path, [row])
    out, _, packer = convert(case)
    spec = json.loads((out / "task.json").read_text())
    spec["harmless"] = ["H"]
    (out / "task.json").write_text(json.dumps(spec))
    shutil.copytree(out / "B", out / "H", ignore=shutil.ignore_patterns(".ci"))
    task, = packer.pack(out, tmp_path / "store")
    futures = json.loads(task["answer"])
    assert futures[1]["files"] == {}
    base = out / "B"
    checkout = tmp_path / "session"
    shutil.copytree(base, checkout)
    for path in packer.cc.REVIEW_FILES:
        assert not packer.rs.writable_test(path.as_posix())
        (checkout / path).unlink()
        put(checkout, path, "changed")
    restored = packer.rs.restore_workspace(base, checkout, case["id"])
    assert all(path.as_posix() in restored and (checkout / path).read_bytes() == (base / path).read_bytes()
               for path in packer.cc.REVIEW_FILES)
    put(checkout, "test_review.py", "from pathlib import Path\n\ndef test_review():\n" +
        "".join(f"    assert Path({p.as_posix()!r}).read_bytes() == {(base / p).read_bytes()!r}\n" for p in packer.cc.REVIEW_FILES))
    (out / "env").symlink_to(sys.prefix, target_is_directory=True)
    monkeypatch.chdir(checkout)
    report = importlib.import_module("grader").grade({"task_dir": str(out), "futures": futures, "run_timeout": 5})
    assert report["verdict"] == "no catch" and report["comment_failures"] == [] and report["false_alarms"] == {"H": []}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
