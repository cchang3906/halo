import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.common.sample_tree import spelled

TOOLS = Path(__file__).resolve().parents[3] / "ci_maintainer"


@pytest.fixture
def covered(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("covered_cases")


def candidate(repo, number, files):
    return {
        "nameWithOwner": repo,
        "isFork": False,
        "diskUsage": 20,
        "licenseInfo": {"spdxId": "MIT"},
        "pullRequest": {
            "number": number,
            "title": "Fix failing tests",
            "body": None,
            "url": f"https://github.com/{repo}/pull/{number}",
            "mergedAt": "2024-01-01T00:00:00Z",
            "mergeCommit": {"oid": "f" * 40, "parents": {"nodes": [{"oid": "e" * 40}]}},
            "files": {"totalCount": len(files), "nodes": [{"path": name} for name in files]},
        },
    }


@pytest.mark.cpu
def test_source_intake_rejects_test_fixture_edits(covered):
    valid = candidate("encode/starlette", 11, ["starlette/responses.py", "README.md"])
    assert covered.source_candidate(valid)["repo"] == "encode/starlette"
    for path in (spelled("$tests/fixtures/input.json"), "test/expected.txt", "starlette/test_responses.py", "test.py"):
        with pytest.raises(ValueError, match="test"):
            covered.source_candidate(candidate("encode/starlette", 11, ["starlette/responses.py", path]))


def test_builds_eligible_source_without_a_pr_config(covered, tmp_path, monkeypatch):
    record = candidate("jlchen5/fmd5sum", 11, ["fmd5sum/main.py"])
    key = covered.pr_key("jlchen5/fmd5sum", 11)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"records": {key: record}, "leads": {key: {}}, "attempts": []}))
    used = tmp_path / "used.jsonl"
    used.touch()
    out = tmp_path / "out"
    seen = []

    def build(row, config, folder):
        seen.append((row["pr"], config, folder))
        return {"kind": "covered"}

    monkeypatch.setattr(covered, "build_case", build)
    monkeypatch.setattr(sys, "argv", ["covered_cases.py", str(out), "--split", "train", "--used", str(used),
                                     "--snapshot", str(snapshot), "--build"])
    covered.main()
    assert seen == [(11, covered.AUTO_CONFIG, out)]
    assert json.loads((out / "replay-results.json").read_bytes())[key]["status"] == "verified"


@pytest.mark.cpu
def test_held_out_candidates_ignore_used_prs_and_input_order(covered):
    inputs = [
        covered.source_candidate(candidate(repo, number, ["pkg/mod.py"]))
        for repo, number in [
            ("encode/starlette", 11),
            ("moble/quaternionic", 12),
            ("rsheftel/pandas_market_calendars", 13),
            ("django/asgiref", 14),
        ]
    ]
    used = {"EnCoDe/Starlette#11"}
    selected = covered.select_candidates(inputs, used, held=True, seed=21, limit=2)
    assert {row["repo"] for row in selected} == {"moble/quaternionic", "rsheftel/pandas_market_calendars"}
    assert selected == covered.select_candidates(reversed(inputs), used, held=True, seed=21, limit=2)
    assert len(covered.select_candidates(inputs, used, held=True, seed=21, limit=1)) == 1


@pytest.mark.cpu
def test_hidden_replay_requires_stable_existing_assertion(covered):
    fixed = {spelled("$tests.test_value::test_public"): "passed", spelled("$tests.test_value::test_other"): "skipped"}
    hidden = {spelled("$tests.test_value::test_public"): "failed", spelled("$tests.test_value::test_other"): "skipped"}
    assert covered.suite_catches(fixed, hidden) == [spelled("$tests.test_value::test_public")]
    with pytest.raises(ValueError, match="same tests"):
        covered.suite_catches(fixed, {spelled("$tests.test_value::test_public"): "failed"})
    with pytest.raises(ValueError, match="assertion"):
        covered.suite_catches(fixed, hidden | {spelled("$tests.test_value::test_public"): "error"})


@pytest.mark.cpu
def test_generator_uses_pinned_python_test_dependencies_and_build_backend(covered, tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.9,<3.12"\n[project.optional-dependencies]\ntests=["pytest-cov"]\n'
        '[build-system]\nrequires=["flit_core==3.9"]\n')
    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True)
    (tmp_path / ".travis.yml").write_text("python: [3.8")
    (workflows / "legacy.yml").write_text("matrix: [")
    (workflows / spelled("$tests.yml")).write_text("jobs:\n  test:\n    strategy:\n      matrix:\n        python: [3.10, 3.13]\n")
    (tmp_path / "requirements-test.txt").touch()
    config = covered.historical_settings(tmp_path)
    assert config["python"] == "3.10"
    assert config["build_requires"] == ["flit_core==3.9"]
    assert config["extras"] == ["tests"] and config["requirement_files"] == ["requirements-test.txt"]
    (tmp_path / ".python-version").write_text("3.9.12")
    assert covered.historical_settings(tmp_path)["python"] == "3.9.12"
    (tmp_path / ".python-version").write_text("3.7")
    with pytest.raises(ValueError, match="supported interpreter"):
        covered.historical_settings(tmp_path)


@pytest.mark.cpu
def test_build_replays_each_installed_checkout_with_its_own_package(covered, tmp_path, monkeypatch):
    row = covered.source_candidate(candidate("example/built", 10, ["example/value.py"]))
    fixed_python = tmp_path / "fixed-python"
    historical_python = tmp_path / "historical-python"
    interpreters = {"B": fixed_python, "P": historical_python}

    def prepare(row, work, **options):
        for role in interpreters:
            (work / role).mkdir()
            (work / role / "LICENSE").write_text("MIT", encoding="utf-8")
        return ["example/value.py"], "diff", work / "repo.git"

    def build(case, work, *args):
        (work / "lock.txt").write_text("pytest==8.3.5\n", encoding="utf-8")
        return fixed_python, "pins"

    def locked(lock, env, version):
        assert lock.read_text(encoding="utf-8") == "pytest==8.3.5\n"
        return historical_python

    def install(python, checkout, source_dir):
        assert python == interpreters[checkout.name]
        (checkout / "_version.py").write_text(checkout.name, encoding="utf-8")

    def replay(python, checkout, *args):
        assert python == interpreters[checkout.name]
        assert (checkout / "_version.py").read_text(encoding="utf-8") == checkout.name
        return {"code": 0}, {"example::test_same": "passed"}

    sandbox = SimpleNamespace(UnprivilegedSandbox=lambda: SimpleNamespace(_wrap_command=None))
    monkeypatch.setitem(sys.modules, "ci_maintainer.environment", sandbox)
    monkeypatch.setattr(covered, "prepare_checkouts", prepare)
    monkeypatch.setattr(covered.cc, "build", build)
    monkeypatch.setattr(covered.cc, "locked_python", locked, raising=False)
    monkeypatch.setattr(covered.cc, "install", install)
    monkeypatch.setattr(covered, "replay", replay)
    config = dict(python="3.11", package="example", source_dir="", install=True, scope=["tests"])
    with pytest.raises(ValueError, match="historical checkout does not produce"):
        covered.build_case(row, config, tmp_path / "proof")


@pytest.mark.cpu
def test_portable_replay_uses_only_packed_changes_on_built_tree(covered, tmp_path, monkeypatch):
    tree = tmp_path / "B"
    tree.mkdir()
    (tree / "_version.py").write_text("generated", encoding="utf-8")
    (tree / "module.py").write_text("fixed", encoding="utf-8")
    (tree / "fixed_only.py").touch()
    files = {"module.py": "old", "old/package.py": "historical", "fixed_only.py": None}

    def inspect(command, *, cwd, **options):
        assert (cwd / "_version.py").read_text(encoding="utf-8") == "generated"
        assert (cwd / "module.py").read_text(encoding="utf-8") == "old"
        assert (cwd / "old/package.py").read_text(encoding="utf-8") == "historical"
        assert not (cwd / "fixed_only.py").exists()
        Path(command[-1].removeprefix("--junitxml=")).write_text("<testsuite/>", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(covered.subprocess, "run", inspect)
    covered.replay(sys.executable, tree, tmp_path, "portable-hidden", [], {"env": {}, "source_dir": ""},
                   10, lambda cmd, cwd: cmd, files)
    assert (tree / "fixed_only.py").exists()
    assert (tree / "module.py").read_text(encoding="utf-8") == "fixed"


@pytest.mark.cpu
def test_prepare_checkouts_preserves_patch_line_endings(covered, tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    git = covered.cc.sh
    git("git", "init", upstream)
    config = tmp_path / "gitconfig"
    git("git", "config", "--file", config, f"url.{upstream.as_uri()}.insteadOf", "https://github.com/example/mixed")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    (upstream / ".gitattributes").write_bytes(b"*.py -text\n")
    before = b"def value():\r\n    return 1\r\n\n"
    after = before.replace(b"return 1", b"return 2")
    commits = []
    for contents in (before, after):
        (upstream / "value.py").write_bytes(contents)
        git("git", "-C", upstream, "add", ".")
        git("git", "-C", upstream, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org", "commit", "-m", "value")
        commits.append(git("git", "-C", upstream, "rev-parse", "HEAD").strip())
    row = covered.source_candidate(candidate("example/mixed", 1, ["value.py"]))
    row["mergeCommit"] = {"oid": commits[1], "parents": {"nodes": [{"oid": commits[0]}]}}
    work = tmp_path / "work"
    work.mkdir()
    changed, _, _ = covered.prepare_checkouts(row, work)
    assert changed == ["value.py"]
    assert (work / "B/value.py").read_bytes() == after
    assert (work / "P/value.py").read_bytes() == before


@pytest.mark.cpu
def test_review_matches_converter_timing_format(covered, tmp_path):
    xml = tmp_path / "base.xml"
    xml.write_text(
        spelled('<testsuite><testcase classname="$tests.test_a" name="test_alpha" time="0.01234"/>'
        '<testcase classname="$tests.test_b" name="test_beta" time="1.2259"/></testsuite>'),
        encoding="utf-8",
    )
    tree = tmp_path / "B"
    tree.mkdir()
    covered.write_review(tree, "diff --git a/pkg.py b/pkg.py\n", xml, 2.19)
    assert (tree / ".ci/last-commit.diff").read_bytes() == b"diff --git a/pkg.py b/pkg.py\n"
    assert (tree / ".ci/test-timings.txt").read_bytes() == (
        b"Visible suite: 2.2 seconds\n1.226s  tests.test_b::test_beta\n0.012s  tests.test_a::test_alpha\n"
    )


@pytest.mark.cpu
def test_verify_checks_the_side_before_opening_an_input(covered, tmp_path, monkeypatch):
    args = ["covered_cases.py", "verify", str(tmp_path / "missing"), str(tmp_path / "config"), str(tmp_path / "out"),
            "--repo", "LEPTURE/captcha", "--side", "train"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="2"):
        covered.main()


@pytest.mark.cpu
def test_verify_uses_the_pinned_source_and_config(covered, tmp_path, monkeypatch, capsys):
    source = candidate("lepture/captcha", 60, ["captcha/image.py"])
    row = covered.source_candidate(source)
    config = {"python": "3.11", "scope": ["tests"]}
    for name, value in (("source", row), ("config", config)):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    calls = []
    def build(source, config, out):
        calls.append((source, config, out))
        return {"id": "lepture__captcha-60", "held_out": True}
    monkeypatch.setattr(covered, "build_case", build)
    monkeypatch.setattr(sys, "argv", ["covered_cases.py", "verify", str(tmp_path / "source"), str(tmp_path / "config"),
                                     str(tmp_path / "out"), "--repo", "lepture/captcha", "--side", "test"])
    covered.main()
    assert calls == [(row, config, tmp_path / "out")]
    assert json.loads(capsys.readouterr().out)["held_out"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
