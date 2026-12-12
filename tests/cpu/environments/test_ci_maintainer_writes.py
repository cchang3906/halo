import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ci_maintainer import replay_suite as replay
from tests.common.sample_tree import spelled


@pytest.mark.parametrize(("name", "allowed"), [
    (spelled("$tests/helpers.py"), True), ("src/optax/chain_test.py", True), ("src/brainstate/test_jit.py", True),
    ("conftest.py", True), ("src/solver.py", False), (spelled("$tests/data.txt"), False),
    (spelled("$tests/../solver.py"), False), ("/tests/helper.py", False), ("C:/tests/helper.py", False),
    (r"tests\helper.py", False), (".git/tests/helper.py", False), (".grade/test_jit.py", False),
])
def test_write_paths(name, allowed):
    assert replay.writable_test(name) is allowed


@pytest.fixture
def checkout(tmp_path):
    base, work = tmp_path / "B", tmp_path / "session"
    for name, content in {
        "lib/solver.py": b"original\n", "lib/ops.py": b"ops\n", spelled("$tests/test_solver.py"): b"old test\n",
        spelled("$tests/input.bin"): bytes(range(256)), "pyproject.toml": b"[project]\n",
    }.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    shutil.copytree(base, work)
    (work / ".session").write_bytes(b"case")
    return base, work


def cleanup(base, work):
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-", "--restore-workspace", str(base), "case"], cwd=work,
        input=Path(replay.__file__).read_bytes(), capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    return json.loads(proc.stdout)


@pytest.mark.parametrize(('command', 'modified', 'denied'), [
    (spelled('pytest $tests/test_solver.py::test_one -vv'), False, False),
    (spelled('pytest $tests/test_solver.py -q 2>&1'), False, False),
    (spelled('pytest $tests/test_solver.py -q'), True, False),
    ('echo side-effect > events.jsonl', False, False),
    (spelled('pytest $tests/test_solver.py; echo extra'), False, False),
    (spelled('pytest --junitxml=events.jsonl $tests/test_solver.py'), False, False),
])
def test_audit_generated_suite_output(checkout, command, modified, denied):
    base, work = checkout
    log = work / 'reports' / 'events.jsonl'
    log.parent.mkdir()
    log.write_text('event')
    cached = Path(spelled('$tests/.pytest_cache/v/cache/nodeids'))
    (work / cached).parent.mkdir(parents=True)
    (work / cached).write_text(spelled('["$tests/test_solver.py::test_one"]'))
    if modified:
        (work / spelled('$tests/test_solver.py')).write_text('modified')
    flags = ['--write-audit']
    if replay.plain_pytest(command):
        flags.append('--pytest-artifacts')
    result = subprocess.run([sys.executable, '-I', '-S', '-', '--restore-workspace', str(base), 'case', *flags],
                            cwd=work, input=Path(replay.__file__).read_bytes(), capture_output=True, check=True)
    assert json.loads(result.stdout)['refused_outside_write'] is denied
    assert not log.parent.exists()
    assert not (work / cached).exists()
    (work / 'lib/solver.py').write_text('changed source')
    result = subprocess.run([sys.executable, '-I', '-S', '-', '--restore-workspace', str(base), 'case', *flags],
                            cwd=work, input=Path(replay.__file__).read_bytes(), capture_output=True, check=True)
    assert json.loads(result.stdout)['refused_outside_write']


def test_shell_keeps_only_test_edits(checkout):
    base, work = checkout
    (work / "lib/solver.py").write_bytes(b"modified\n")
    (work / "lib/ops.py").unlink()
    (work / spelled("$tests/test_solver.py")).write_bytes(b"stronger\n")
    (work / spelled("$tests/input.bin")).write_bytes(b"changed fixture")
    (work / spelled("$tests/helper.py")).write_bytes(b"helper\n")
    (work / "new").mkdir()
    (work / "new/test_jit.py").write_bytes(b"new sibling test\n")
    (work / "new/source.py").write_bytes(b"stray\n")
    (work / "notes.txt").write_bytes(b"notes")
    (work / ".session").write_bytes(b"other task")
    (work / "json.py").write_bytes(b"raise RuntimeError('workspace module was imported')")
    (work / ".pytest_cache").mkdir()
    (work / ".pytest_cache/README.md").write_bytes(b"cache")
    notice = cleanup(base, work)
    assert "lib/solver.py" in notice and "notes.txt" in notice
    assert not any(name.startswith(".") for name in notice) and not (work / ".pytest_cache").exists()
    for name in ("lib/solver.py", "lib/ops.py", spelled("$tests/input.bin")):
        assert (work / name).read_bytes() == (base / name).read_bytes()
    assert (work / ".session").read_bytes() == b"case"
    assert (work / spelled("$tests/test_solver.py")).read_bytes() == b"stronger\n"
    assert (work / spelled("$tests/helper.py")).read_bytes() == b"helper\n"
    assert (work / "new/test_jit.py").read_bytes() == b"new sibling test\n"
    assert not any((work / name).exists() for name in ("notes.txt", "new/source.py", "json.py"))
    assert not cleanup(base, work)


def test_deleted_test_still_reaches_grader_and_swapped_source_is_restored(checkout):
    base, work = checkout
    (work / spelled("$tests/test_solver.py")).unlink()
    (work / "lib/solver.py").unlink()
    (work / "lib/solver.py/test_fake.py").parent.mkdir()
    (work / "lib/solver.py/test_fake.py").write_bytes(b"fake")
    cleanup(base, work)
    assert (work / "lib/solver.py").read_bytes() == b"original\n"
    assert not (work / spelled("$tests/test_solver.py")).exists()


def test_test_alias_cannot_write_through_to_a_protected_file(checkout):
    base, work = checkout
    alias = work / spelled("$tests/test_alias.py")
    os.link(work / "lib/solver.py", alias)
    cleanup(base, work)
    alias.write_bytes(b"valid new test")
    assert (work / "lib/solver.py").read_bytes() == b"original\n"
    assert (base / "lib/solver.py").read_bytes() == b"original\n"


def test_source_timestamp_is_restored_and_missing_session_marker_is_rebuilt(checkout):
    base, work = checkout
    source = work / "lib/solver.py"
    original = (base / "lib/solver.py").stat()
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns - 10_000_000_000))
    (work / ".session").unlink()
    assert "lib/solver.py" in cleanup(base, work)
    assert source.stat().st_mtime_ns == original.st_mtime_ns
    assert (work / ".session").read_bytes() == b"case"


def test_running_replay_script_manually_cannot_roll_back_an_unrelated_checkout(checkout):
    base, work = checkout
    unrelated = work / "draft.txt"
    unrelated.write_bytes(b"keep this")
    result = subprocess.run(
        [sys.executable, "-B", replay.__file__, "--restore-workspace", str(base), "case"], cwd=work, capture_output=True,
    )
    assert result.returncode != 0
    assert unrelated.read_bytes() == b"keep this"


def test_linked_directory_is_never_followed(checkout, tmp_path):
    base, work = checkout
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "solver.py"
    sentinel.write_bytes(b"keep")
    shutil.rmtree(work / "lib")
    try:
        (work / "lib").symlink_to(outside, target_is_directory=True)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(work / "lib"), str(outside)], check=True, capture_output=True)
    cleanup(base, work)
    assert sentinel.read_bytes() == b"keep"
    assert (work / "lib/solver.py").read_bytes() == b"original\n"
    assert (work / "lib/ops.py").read_bytes() == b"ops\n"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
