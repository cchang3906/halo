import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ci_maintainer import covered_faults as cf
from ci_maintainer import covered_replay as cr


def test_partial_reverts_compile_and_keep_unaffected_sibling(tmp_path):
    a = "def left(x):\n    return x + 1\n\ndef right(x):\n    return x + 1\n"
    b = a.replace("+ 1", "+ 2")
    (tmp_path / "lib.py").write_text(b)
    bank = cf.bank(tmp_path, {"lib.py": a})
    values = set()
    for _, _, _, _, source in bank:
        ns = {}
        exec(source, ns)
        values.add((ns["left"](0), ns["right"](0)))
    assert {(1, 2), (2, 1)} <= values
    assert (1, 1) not in values
    assert cf.bank(tmp_path, {"lib.py": a}) == bank


def test_omit_method_and_keep_receiver(tmp_path):
    old = "def f(x):\n    return x.decode()\n"
    new = "def f(x):\n    return x.decode().strip().lower()\n"
    (tmp_path / "lib.py").write_text(new)
    assert any("return x.decode().strip()" in x[-1] for x in cf.bank(tmp_path, {"lib.py": old}))


def test_private_pack_round_trip_and_digest(tmp_path):
    base = tmp_path / "lib.py"
    old = "def f(n):\n    return 'λ' if n > 1 else 'x'\n"
    base.write_text(old.replace("> 1", ">= 3"), encoding="utf-8")
    parent = {"lib.py": old}
    packed = json.loads(json.dumps(cf.manifest(tmp_path, parent)))
    expected = cf.bank(tmp_path, parent)
    assert expected and cf.materialize(tmp_path, parent, packed) == expected
    assert cf.manifest(tmp_path, {"lib.py": base.read_text(encoding="utf-8")})["mutations"] == []
    packed["mutations"][0]["replace"] += " "
    with pytest.raises(ValueError, match="variant differs"):
        cf.materialize(tmp_path, parent, packed)
    base.write_text(old, encoding="utf-8")
    with pytest.raises(ValueError, match="source differs"):
        cf.materialize(tmp_path, parent, packed)


def test_one_piece_mutation_and_private_control(tmp_path):
    old = "def _thing(x):\n    return (x + 1) * 2\n"
    new = old.replace("* 2", "* 3")
    (tmp_path / "lib.py").write_text(new)
    bank = cf.bank(tmp_path, {"lib.py": old})
    assert any(" * 4" in item[-1] for item in bank)
    assert all("x + 1" in item[-1] for item in bank)
    (name,) = cf.private_imports({"test_x.py": "from lib import _thing"})
    renamed = cf.rename_control(tmp_path, name)
    assert set(renamed) == {"lib.py"} and "_thing" not in renamed["lib.py"]


def check(tmp_path, mutate, *, private=False, shared=False, slow=False, measurements=None):
    old = "def _parse(x):\n    return x>1\n"
    (tmp_path / "lib.py").write_text(old)
    model = "from lib import _parse\n" if private else "def test_gap(): pass\n"
    key = "test_new::test_gap"
    row = {
        "grade": {"tests": ["test_new.py"], "verdict": "no catch", "clean_tests": [key], "tests_deleted": []},
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "w",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "test_new.py", "content": model}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "w", "content": "Successfully wrote"},
        ],
    }
    archived = {"original::test_basic": "passed"}
    variant = old.replace(">1", ">=1")
    candidate = ("digest", "lib.py", "operator", 2, variant)

    def run(overlay, scope, repeat=0):
        if "test_new.py" in overlay:
            state = "passed"
            if overlay.get("lib.py") == variant:
                state = mutate(repeat)
            if private and "_ci_private" in overlay.get("lib.py", ""):
                state = "failed"
            return {key: state}
        if not scope and slow:
            return None
        if not scope and shared:
            return dict(archived, other="failed" if overlay.get("lib.py") == variant else "passed")
        return archived.copy()

    return cr.audit_session(tmp_path, {"lib.py": old}, row, [candidate], run, ["test_original.py"], archived, measurements)


def test_scoring_positive_and_negative_controls(tmp_path):
    assert check(tmp_path, lambda _: "failed")["status"] == "incremental catch"
    assert check(tmp_path, lambda _: "passed")["status"] == "no verified catch"
    assert check(tmp_path, lambda n: "passed" if n else "failed")["status"] == "inconclusive"
    assert check(tmp_path, lambda _: "failed", private=True)["control rejected"] == 1
    assert check(tmp_path, lambda _: "failed", shared=True)["status"] == "no verified catch"
    assert check(tmp_path, lambda _: "failed", slow=True)["scope"] == "benchmark"
    assert check(tmp_path, lambda _: "failed")["scope"] == "repository"


def test_only_preconfirmed_catches_skip_running_the_same_fault(tmp_path):
    measurement = {"fixed_green_twice": True, "faults": [
        {"file": "lib.py", "sha256": "digest", "status": "caught", "catches": ["original::test_basic"]}]}
    outcome = check(tmp_path, lambda _: pytest.fail("preconfirmed fault was executed"), measurements=measurement)
    assert outcome == {"status": "no verified catch", "already detected at packing": 1}
    for override in ({"file": "other.py"}, {"sha256": "different"}, {"catches": []}, {"status": "inconclusive"}):
        changed = dict(measurement, faults=[dict(measurement["faults"][0], **override)])
        assert check(tmp_path, lambda _: "failed", measurements=changed)["status"] == "incremental catch"
    assert check(tmp_path, lambda _: "failed", measurements=dict(measurement, fixed_green_twice=False))["status"] == "incremental catch"


def test_missing_collection_is_inconclusive():
    assert cr.kills({"a": "passed"}, {}) is None
    assert cr.kills({"a": "passed"}, None) is None


@pytest.mark.skipif(not shutil.which(os.environ.get("BWRAP", "bwrap")), reason="requires bubblewrap")
def test_real_isolated_positive_and_negative_controls(tmp_path):
    env = Path(sys.prefix)
    if not (env / "bin/python").is_symlink() or not (env / "bin/pytest").exists():
        pytest.skip("requires a pytest virtualenv")
    base = tmp_path / "base"
    base.mkdir()
    private = tmp_path / "host-only"
    private.touch()
    source = "def value(x):\n    return x>0\n"
    (base / "lib.py").write_text(source)
    (base / "test_lib.py").write_text("from lib import value\ndef test_value(): assert value(1)\n")
    test = "from lib import value\ndef test_boundary(): assert not value(0)\n"
    run = lambda overlay, targets: cr.run_suite(base, env, {}, overlay, targets, tmp_path, 30)
    changed = {"lib.py": source.replace(">0", ">=0")}
    edited = {"test_boundary.py": test}
    assert run({}, []) == run(changed, []) == {"test_lib::test_value": "passed"}
    assert run(edited, ["test_boundary.py"]) == {"test_boundary::test_boundary": "passed"}
    assert run(edited | changed, ["test_boundary.py"]) == {"test_boundary::test_boundary": "failed"}
    command = cr.sandbox(
        base,
        env,
        [
            "/bin/sh",
            "-c",
            'test ! -e "$1" && test ! -d /mnt/c && test "$(ls /sys/class/net 2>/dev/null)" = "" && ! grep -q eth /proc/net/dev',
            "check",
            str(private),
        ],
        {},
    )
    subprocess.run(command, check=True)


def test_closed_grade_runs_packed_and_legacy_banks_in_real_sandbox(tmp_path):
    import time
    from ci_maintainer import covered_judge
    from ci_maintainer.choice_report import paid
    from ci_maintainer.environment import MaintainerEnvironment

    if not shutil.which("unshare") or os.geteuid() == 0:
        pytest.skip("requires an unprivileged Linux user with network namespaces")
    if subprocess.run(["unshare", "--net", "--map-current-user", "true"], capture_output=True).returncode:
        pytest.skip("user network namespace unavailable")
    task = tmp_path / "example"
    base = task / "B"
    base.mkdir(parents=True)
    source = "def left(x):\n    return x + 2\n\ndef right(x):\n    return x + 2\n"
    parent = {"library.py": source.replace("+ 2", "+ 1")}
    (base / "library.py").write_text(source)
    guard = "test_guard::test_left"
    (base / "test_guard.py").write_text("from library import left\ndef test_left(): assert left(0) == 2\n")
    (task / "env").symlink_to(sys.prefix)
    (task / "task.json").write_text(json.dumps({"env": {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}}))
    (task / "base-outcomes.json").write_text(json.dumps({guard: "passed"}))
    tests = {"test_new.py": "from library import right\ndef test_right(): assert right(0) == 2\n"}
    grade = dict(verdict="no catch", score=-0.01, train_reward=0, clean_tests=["test_new::test_right"],
                 tests=list(tests), clean_caught={})
    future = dict(reproduces="P", caught_by_suite=True, suite_catches=[guard], files=parent)
    env = MaintainerEnvironment(tasks_root=str(tmp_path), sandbox_backend="local", sandbox_options={"memory_limit_mb": 0})
    try:
        for extra in ({}, dict(fault_bank=cf.manifest(base, parent), benchmark_scope=["test_guard.py"])):
            out = covered_judge.check_closed(env, "example", [dict(future, **extra)], tests, grade, time.monotonic()+120)
            assert paid("covered", out), out
            assert out["train_reward"] == pytest.approx(0.99)
            assert out["covered_edit"]["scope"] == "repository"
        assert covered_judge.check_closed(env, "example", [future], {}, grade, time.monotonic())["covered_edit"]["status"] == "inconclusive"
    finally:
        env.close()


def test_covered_receipt_provenance_and_training_action(tmp_path):
    from ci_maintainer import turn_rows
    from ci_maintainer.choice_report import paid

    session = dict(id="p", seed=1, kind="covered", session_id="s", archive_sha256="packet",
                   messages=[{"role": "assistant", "content": "done"}], done=True, truncated=False,
                   grade=dict(verdict="no catch", score=-0.01, train_reward=0, tests=["test_new.py"],
                              network_trace_missing=False, network_use=[]))
    receipt = dict(id="p", session_id="s", archive_sha256="packet", verifier_sha256="earlier-scorer",
                   session_sha256=cr.session_digest(session), historical_control=True, unchanged_control=True,
                   archive_matched=True, status="incremental catch", scope="benchmark", mutation="a", controls=1,
                   witness_count=1)
    checked = turn_rows.apply_covered_receipt(session, receipt)
    assert paid("covered", checked["grade"]) and turn_rows.demonstrated_kind(checked, "covered") == "needs_test"
    assert turn_rows.select_sessions([checked], {"p": "covered"}) == [checked]
    with pytest.raises(ValueError):
        turn_rows.apply_covered_receipt(dict(session, seed=2), receipt)
    with pytest.raises(ValueError):
        turn_rows.apply_covered_receipt(session, dict(receipt, historical_control=False))
    assert not paid("covered", dict(checked["grade"], network_use=["outside"]))


def test_unchanged_witness_in_edited_file_does_not_get_benchmark_credit(tmp_path):
    path = "test_optional.py"
    code = "def test_existing(): pass"
    (tmp_path / path).write_text(code)
    (tmp_path / "lib.py").write_text("x=1")
    key = "test_optional::test_existing"
    archived = {"test_default::test_basic": "passed"}
    def run(overlay, targets, repeat=0):
        if targets == ["test_default.py"]:
            return archived
        if not targets:
            return None
        return {key: "failed" if overlay.get("lib.py") == "x=2" else "passed"}
    result = cr.benchmark_edit(tmp_path, {"lib.py": "x=0"}, {path: code+"\n# note"}, [path], [key],
                               [("hash", "lib.py", "operator", 1, "x=2")], run, ["test_default.py"], archived)
    assert result["status"] == "no verified catch" and result["original target already detected"] == 1

def test_witness_keys_match_only_checkout_paths_and_declared_aliases(tmp_path):
    from ci_maintainer import grade_collection as gc
    old = "lib::test_file[/tmp/halo_sandbox_ab/.grade/checkout/data/a]"
    live = "lib::test_file[/tmp/session-x/checkout/data/a]"
    key = gc.replay_key(live, "/tmp/session-x/checkout")
    assert key == gc.replay_key(old)
    assert gc.replay_key("lib::test_file[/external/data/a]") != key
    with pytest.raises(ValueError, match="ambiguous"):
        gc.replay_outcomes({old: "passed", live: "passed"}, "/tmp/session-x/checkout")
    def grade(expected):
        return cr.benchmark_edit(tmp_path, {}, {}, [], expected, [], lambda *a, **k: {key: 'passed', 'modified': 'passed'},
                                 [], {}, {'modified':'previous'})
    assert grade([old, 'previous'])['status'] == 'no eligible candidates'
    assert grade([old, 'previous', 'removed'])['status'] == 'inconclusive'


def test_invalid_private_control_replaced_at_changed_condition(tmp_path):
    source = "def _parse(x):\n    return 1 if x is None else x[0]\n"
    (tmp_path/'lib.py').write_text(source)
    variant = source.replace('x is None', 'True')
    model = 'from lib import _parse'
    ref = {'old::test_guard': 'passed'}
    def run(overlay, paths, repeat=0):
        if 'test_new.py' in overlay:
            return {'new::test_value': 'failed' if overlay.get('lib.py') == variant else 'passed'}
        if '_ci_private_' in overlay.get('lib.py', ''):
            return {'old::test_guard': 'failed'}
        return ref
    result = cr.benchmark_edit(tmp_path, {'lib.py':source}, {'test_new.py':model}, ['test_new.py'], ['new::test_value'],
                              [('key','lib.py','take-branch',2,variant)], run, ['old.py'], ref)
    assert result['status']=='incremental catch' and result['replaced invalid control']==1 and result['controls']==2
    rewritten = cf.equivalent_condition(tmp_path, 'lib.py', 2)['lib.py']
    ns = {}
    exec(rewritten, ns)
    assert ns['_parse'](None) == 1 and ns['_parse']([10]) == 10


def test_one_off_old_failure_never_counts_as_duplicate(tmp_path):
    source = 'value = 2\n'
    (tmp_path/'lib.py').write_text(source)
    ref = {'old::test_guard':'passed'}
    def run(overlay, paths, repeat=0):
        if 'test_new.py' in overlay:
            return {'new': 'failed' if overlay.get('lib.py') == 'value=0' else 'passed'}
        if overlay.get('lib.py') == 'value=0' and not repeat:
            return {'old::test_guard':'failed'}
        return ref
    grade = cr.benchmark_edit(tmp_path, {'lib.py':source}, {'test_new.py':'pass'}, ['test_new.py'], ['new'],
                              [('key','lib.py','operator',1,'value=0')], run, ['old.py'], ref)
    assert grade['status']=='inconclusive' and grade.get('already detected',0)==0


def test_paired_seeds_are_independent_of_checkout_path(tmp_path, monkeypatch):
    import random
    from types import SimpleNamespace
    from ci_maintainer import grade_collection as gc
    states = []
    before = random.getstate()
    try:
        for folder, seed in [('original', '0'), ('variant', '0'), ('repeat', '1')]:
            root = tmp_path/folder
            root.mkdir()
            monkeypatch.chdir(root)
            monkeypatch.setenv('CI_COVERED_PAIRED_SEED', seed)
            gc.pytest_runtest_setup(SimpleNamespace(nodeid=f'test_lib.py::test_example[{root}/data/example]'))
            states.append(random.getstate())
    finally:
        random.setstate(before)
    assert states[0] == states[1] and states[0] != states[2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
