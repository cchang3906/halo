import importlib
import json
import sys
from pathlib import Path

import pytest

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
    for path in ("tests/fixtures/input.json", "test/expected.txt", "starlette/test_responses.py", "test.py"):
        with pytest.raises(ValueError, match="test"):
            covered.source_candidate(candidate("encode/starlette", 11, ["starlette/responses.py", path]))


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
    fixed = {"tests.test_value::test_public": "passed", "tests.test_value::test_other": "skipped"}
    hidden = {"tests.test_value::test_public": "failed", "tests.test_value::test_other": "skipped"}
    assert covered.suite_catches(fixed, hidden) == ["tests.test_value::test_public"]
    with pytest.raises(ValueError, match="same tests"):
        covered.suite_catches(fixed, {"tests.test_value::test_public": "failed"})
    with pytest.raises(ValueError, match="assertion"):
        covered.suite_catches(fixed, hidden | {"tests.test_value::test_public": "error"})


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
        '<testsuite><testcase classname="tests.test_a" name="test_alpha" time="0.01234"/>'
        '<testcase classname="tests.test_b" name="test_beta" time="1.2259"/></testsuite>',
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
