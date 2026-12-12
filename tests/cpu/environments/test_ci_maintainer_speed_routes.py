import difflib
import hashlib
import subprocess
from types import SimpleNamespace

import pytest

from ci_maintainer import speed_routes
from tests.common.sample_tree import spelled

WAIT_TEST = """import threading
import time

def test_ready():
    ready = threading.Event()
    worker = threading.Timer(0.01, ready.set)
    worker.start()
    time.sleep(2)
    assert ready.is_set(), "worker did not publish readiness"
    worker.join()
"""

FIXTURE = """import pytest

@pytest.fixture
def values():
    return tuple(range(100000))

def test_first(values):
    assert values[1] == 1

def test_last(values):
    assert values[-1] == 99999
"""


@pytest.mark.cpu
def test_wait_route_keeps_timeout_message_and_cleanup():
    changed = speed_routes.narrow_waits(WAIT_TEST)
    assert changed == WAIT_TEST.replace("    time.sleep(2)\n    assert ready.is_set()", "    assert ready.wait(2)")
    assert (
        speed_routes.narrow_waits(WAIT_TEST.replace("    worker.start()", "    publish(ready)\n    worker.start()"))
        is None
    )
    assert (
        speed_routes.narrow_waits(WAIT_TEST.replace("    worker.start()", "    ready.clear()\n    worker.start()"))
        is None
    )
    assert speed_routes.narrow_waits(WAIT_TEST.replace("threading.Event()", "new_event()")) is None


@pytest.mark.cpu
def test_fixture_scope_is_limited_to_repeated_immutable_setup():
    assert speed_routes.widen_fixtures(FIXTURE) == FIXTURE.replace(
        "@pytest.fixture", '@pytest.fixture(scope="module")'
    )
    assert speed_routes.widen_fixtures(FIXTURE.replace("tuple(range(100000))", "list(range(100000))")) is None
    assert speed_routes.widen_fixtures(FIXTURE.replace("def values():", "def values(tmp_path):")) is None
    assert speed_routes.widen_fixtures(FIXTURE.replace("def test_last(values):", "def test_last(other):")) is None
    assert (
        speed_routes.widen_fixtures(FIXTURE.replace("assert values[-1] == 99999", "assert values is not previous"))
        is None
    )


@pytest.mark.cpu
def test_upstream_patch_requires_later_test_only_applicable_commit(tmp_path, monkeypatch):
    repo = tmp_path / "upstream"
    base = tmp_path / "B"
    repo.mkdir()
    base.mkdir()
    file = base / "test_wait.py"
    file.write_text("import time\n\ndef test_demo():\n    time.sleep(4)\n", encoding="utf-8")
    landed, candidate, newtip = "1" * 40, "2" * 40, "3" * 40
    source = (
        b"--- a/test_wait.py\n+++ b/test_wait.py\n@@ -2,3 +2,3 @@\n \n"
        b" def test_demo():\n-    time.sleep(4)\n+    time.sleep(1)\n"
    )

    def git(path, *argv):
        assert path == repo
        if argv[:2] == ("remote", "get-url"):
            return b"https://github.com/sample/widget.git\n"
        if argv[0] == "rev-list":
            return f"{candidate}\n{newtip}\n".encode()
        if argv[0] == "merge-base":
            if argv[-1] == candidate:
                raise subprocess.CalledProcessError(1, ["git", *argv])
            return b""
        if argv[0] == "show":
            parent = landed if argv[-1] == candidate else candidate
            return (parent + "\n").encode()
        if argv[0] == "diff" and "--name-status" in argv:
            return b"M\x00test_wait.py\x00"
        if argv[0] == "diff":
            return source
        if argv[0] == "cat-file":
            return file.read_bytes().replace(b"4", b"1") if argv[-1].startswith(candidate) else file.read_bytes()
        raise AssertionError(argv)

    monkeypatch.setattr(speed_routes, "git", git)
    candidates = list(
        speed_routes.upstream_candidates(base, repo, "sample/widget", landed, newtip, 8, {"test_wait.py": 4.0})
    )
    assert len(candidates) == 1
    patch, proof = candidates[0]
    assert patch == source
    assert proof["upstream_commit"] == candidate and proof["studied_merge"] == landed
    assert proof["upstream_url"] == "https://github.com/sample/widget/commit/" + candidate
    assert proof["base_files"]["test_wait.py"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert file.read_text().endswith("    time.sleep(4)\n")


@pytest.mark.cpu
def test_candidate_invocation_uses_pinned_verifier_and_fixture_mode(tmp_path):
    args = SimpleNamespace(
        task=tmp_path / "task",
        hidden=tmp_path / "rows.jsonl",
        env=None,
        suite_scope=None,
        grader_commit="a" * 40,
        independent_seed=True,
    )
    proof = speed_routes.verifier_command(args, tmp_path / "trial.patch", tmp_path / "receipts", True)
    assert proof[1:3] == ["-m", "ci_maintainer.trial_speed"]
    assert proof[-2:] == ["--independent-seed", "--fixture-scope"]
    assert proof[proof.index("--grader-commit") + 1] == "a" * 40
    assert proof[proof.index("--patch") + 1] == str(tmp_path / "trial.patch")


@pytest.mark.cpu
def test_bounded_waits_do_not_touch_clock_assertions_or_timeout_expectations():
    source = """import asyncio
import time

async def test_worker(worker):
    await asyncio.sleep(4)
    item = await asyncio.wait_for(worker.start(), timeout=12)
    assert item.finished
"""
    assert speed_routes.bounded_waits(source) == source.replace("sleep(4)", "sleep(1.0)").replace(
        "timeout=12", "timeout=3.0"
    )
    assert speed_routes.bounded_waits(source.replace("assert item.finished", "assert time.monotonic() > 4")) is None
    assert (
        speed_routes.bounded_waits(source.replace("assert item.finished", "assert item.error is TimeoutError")) is None
    )


@pytest.mark.cpu
def test_scope_route_preserves_a_checked_in_fixture_load(tmp_path):
    base = tmp_path / "B"
    base.mkdir()
    (base / "large.json").write_text('{"input": true}', encoding="utf-8")
    source = FIXTURE.replace("import pytest", "import pytest\nfrom pathlib import Path").replace(
        "tuple(range(100000))", '(Path(__file__).parent / "large.json").read_text(encoding="utf-8")'
    )
    file = base / "test_large.py"
    file.write_text(source, encoding="utf-8")
    assert speed_routes.widen_fixtures(source, file, base) == source.replace(
        "@pytest.fixture", '@pytest.fixture(scope="module")'
    )
    assert speed_routes.widen_fixtures(source.replace(' / "large.json"', ' / "../outside.json"'), file, base) is None
    assert (
        speed_routes.widen_fixtures(
            source.replace("assert values[1] == 1", '(Path(__file__).parent / "large.json").write_text("changed")'),
            file,
            base,
        )
        is None
    )


@pytest.mark.cpu
def test_slow_paths_use_packed_junit_timings(tmp_path):
    test_file = tmp_path / "tests" / "test_wait.py"
    test_file.parent.mkdir()
    test_file.touch()
    timing = tmp_path / "timings"
    timing.write_text(
        spelled("Visible suite: 16.0 seconds\n4.000s  $tests.test_wait.TestWorker::test_first\n"
        "2.500s  $tests.test_wait.TestWorker::test_last\n"),
        encoding="utf-8",
    )
    assert speed_routes.timed_paths(tmp_path, timing) == {spelled("$tests/test_wait.py"): 6.5}


@pytest.mark.cpu
def test_upstream_projects_only_measured_test_changes_and_prioritizes_in_earliest_window(tmp_path, monkeypatch):
    repo, base = tmp_path / "upstream2", tmp_path / "B"
    repo.mkdir()
    base.mkdir()
    file = base / "test_wait.py"
    original = "import time\n\ndef test_demo():\n    time.sleep(4)\n"
    file.write_text(original, encoding="utf-8")
    landed, housekeeping, fast, recent = (char * 40 for char in "1234")
    by_commit = {
        housekeeping: (landed, "Reorganize fixture setup", original.replace("time.sleep(4)", "time.sleep(4)  # noqa")),
        fast: (
            housekeeping,
            "Clean up tests",
            original.replace("time.sleep(4)", "time.sleep(1)")
            + '\n@pytest.fixture(scope="module")\ndef shared():\n    return "data"\n',
        ),
    }
    changed_files = b"M\x00pkg/source.py\x00M\x00test_wait.py\x00M\x00test_untimed.py\x00"
    (base / "test_untimed.py").write_text("def test_unrelated():\n    assert True\n", encoding="utf-8")

    def git(path, *argv):
        assert path == repo
        if argv[0] == "remote":
            return b"https://github.com/sample/widget.git\n"
        if argv[0] == "merge-base":
            return b""
        if argv[0] == "rev-list":
            assert not any(part.startswith("--max-count") for part in argv)
            return f"{housekeeping}\n{fast}\n{recent}\n".encode()
        if argv[0] == "show":
            parent, subject, _ = by_commit[argv[-1]]
            return f"{parent}\x00{subject}\n".encode()
        if argv[0] == "diff" and "--name-status" in argv:
            return changed_files
        if argv[0] == "diff":
            assert argv[-2:] == ("--", "test_wait.py")
            new = by_commit[argv[argv.index("--") - 1]][2]
            return "".join(
                difflib.unified_diff(
                    original.splitlines(True), new.splitlines(True), "a/test_wait.py", "b/test_wait.py"
                )
            ).encode()
        if argv[0] == "cat-file":
            return by_commit.get(argv[-1].split(":", 1)[0], ("", "", original))[2].encode()
        raise AssertionError(argv)

    monkeypatch.setattr(speed_routes, "git", git)
    choices = list(
        speed_routes.upstream_candidates(base, repo, "sample/widget", landed, recent, 2, {"test_wait.py": 4.0})
    )
    assert [receipt["upstream_commit"] for _, receipt in choices] == [fast, housekeeping]
    assert choices[0][1]["projected_paths"] == ["test_wait.py"]
    assert choices[0][1]["measured_slow_paths"] == ["test_wait.py"]
    assert choices[0][1]["speed_evidence"] == ["shorter-wait", "shared-fixture"]
    assert choices[0][1]["fixture_scope"] is True
    assert choices[1][1]["fixture_scope"] is False
    assert b"pkg/source.py" not in choices[0][0] and b"test_untimed.py" not in choices[0][0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
