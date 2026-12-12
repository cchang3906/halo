import json
import subprocess
import sys

import pytest

from ci_maintainer import sft_rows
from tests.common.sample_tree import spelled


TOOLS = [{'type': 'function', 'function': {'name': name}} for name in ('read_file', 'run_bash_command', 'edit_file')]
HEADER = {'type': 'meta', 'model': 'gemma', 'system_prompt': 'Review this PR.'}


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return path


def review_messages(test='test_roundtrip', scope='pkg/core.py'):
    messages = [{'role': 'user', 'content': 'Review the PR.'}]
    for i, (path, content) in enumerate([(scope, 'def encode(x): return x'), (spelled('$tests/test_api.py'), f'def {test}():\n    assert encode(3) == 3')]):
        call = {'id': str(i), 'type': 'function',
                'function': {'name': 'read_file', 'arguments': json.dumps({'path': path})}}
        messages.extend([{'role': 'assistant', 'tool_calls': [call]},
                         {'role': 'tool', 'tool_call_id': str(i), 'content': content}])
    call = {'id': 'run', 'type': 'function', 'function': {'name': 'run_bash_command',
            'arguments': json.dumps({'command': spelled(f'pytest $tests/test_api.py::{test} -q')})}}
    return [*messages, {'role': 'assistant', 'tool_calls': [call]},
            {'role': 'tool', 'tool_call_id': 'run', 'content': '. [100%]\n1 passed in 0.02s'},
            {'role': 'assistant', 'content': 'Existing test_roundtrip covers this behaviour.'}]


def episode(task, sample=0, **kwargs):
    return dict({'type': 'episode', 'id': task, 'sample_index': sample, 'done': True, 'truncated': False,
                 'status': 'scored', 'info': {}, 'messages': review_messages()}, **kwargs)


def grade(verdict='catch', main=1, speed=0, **flags):
    return dict(verdict=verdict, main=main, clean_caught={'P': bool(main)}, speed=speed, score=main + speed, **flags)


def gate(tmp_path, episodes, grades, held=(), covered=(), count=None, header=HEADER, groups=None):
    ids = sorted({e['id'] for e in episodes})
    labels = [{'id': i, 'repo': 'example/' + i, 'held_out': i in held,
               'group': (groups or {}).get(i, 'test' if i in held else 'sft'),
               'kind': 'covered' if i in covered else 'coverage'} for i in ids]
    futures = [{'id': i, 'answer': json.dumps([{'name': 'P', 'reproduces': 'P', 'files': {'pkg/core.py': 'HIDDEN BODY'},
                'caught_by_suite': i in covered, 'suite_catches': [spelled('$tests.test_api::test_roundtrip')] if i in covered else []}])}
               for i in ids]
    keys = [{'id': e['id'], 'sample_index': e['sample_index'], 'grade': g} for e, g in zip(episodes, grades, strict=True)]
    output = tmp_path / 'out.jsonl'
    write_rows(tmp_path / 'raw.jsonl', [dict(header, tools=TOOLS)])
    paths = [write_rows(tmp_path / name, rows) for name, rows in
             [('archive.jsonl', [HEADER, *episodes]), ('labels.jsonl', labels), ('regrade.jsonl', reversed(keys)),
              ('train-tasks.jsonl', futures)]]
    sft_rows.export_gate(*paths, output, tmp_path / 'raw.jsonl', count or (lambda row: 50), 32768)
    return [json.loads(line) for line in output.read_text().splitlines()]


def test_archive_uses_regrade_by_id_and_sample_and_exports_only_trainer_fields(tmp_path):
    episodes = [episode('a', 1), episode('a', 0), episode('b'), episode('c'), episode('d')]
    speed = grade('no catch', 0, 0.35, guards=[{'reason': None, 'lost': [], 'seconds_before': 10, 'seconds_after': 6}])
    rows = gate(tmp_path, episodes, [grade('no catch', 0), grade(), speed,
                                     grade('no change', 0), grade()], held={'d'}, covered={'b', 'c'})
    assert [(r['id'], r['sample_index'], r['actions']) for r in rows] == [
        ('a', 0, ['catch']), ('b', 0, ['speed']), ('c', 0, ['no edit'])]
    assert all(r['tools'] == TOOLS and r['messages'] == review_messages() and r['tokens'] == 50 for r in rows)
    assert all(set(r) == {'id', 'sample_index', 'repo', 'actions', 'tokens', 'messages', 'tools', 'source',
                          'reasoning_effort'} for r in rows)
    assert all(r['source'] == 'gemma' and r['reasoning_effort'] == 'low' for r in rows)
    assert 'HIDDEN BODY' not in (tmp_path / 'out.jsonl').read_text()


@pytest.mark.parametrize('bad', [
    {'red_at_base': ['test_red']}, {'new_skips': ['test_skip']}, {'comment_failures': ['test_hash']},
    {'control_failures': {'refactor': ['test_private']}}, {'lost_targets': [spelled('$tests/test_api.py')]},
    {'lost_catches': {'regression': ['test_old']}}, {'guards': [{'reason': None, 'lost': ['fault1']}]},
    {'inherited_lost': ['test_old']}, {'unfinished': ['P']}, {'comment_unfinished': True}, {'network_use': ['192.0.2.1']},
])
def test_an_unsafe_edit_never_becomes_a_demonstration(tmp_path, bad):
    assert gate(tmp_path, [episode('a')], [grade(**bad)]) == []


def test_unverified_speed_is_excluded_from_training(tmp_path):
    assert gate(tmp_path, [episode('a')], [grade('no catch', 0, 0.35)]) == []


def test_no_edit_requires_inspection_of_the_change_and_an_actual_covering_test(tmp_path):
    episodes = [episode('a', 0, truncated=True), episode('a', 1, messages=review_messages('test_unrelated')),
                episode('a', 2, messages=review_messages(scope='docs/overview.rst')),
                episode('b'), episode('a', 3, messages=[{'role': 'assistant', 'content': 'Covered by test_roundtrip.'}])]
    assert gate(tmp_path, episodes, [grade('no change', 0)] * len(episodes), covered={'a'}) == []


def test_no_edit_recognizes_a_shell_read_of_changed_source_but_not_a_listing():
    evidence = ({'pkg/core.py'}, {spelled('$tests.test_api::test_roundtrip')})
    for command, output, expected in [('cat pkg/core.py', 'def encode(x): return x', ['no edit']),
                                      ('rg --files pkg/core.py', 'pkg/core.py', [])]:
        messages = review_messages()
        messages[1]['tool_calls'][0]['function'] = {'name': 'run_bash_command',
                                                    'arguments': json.dumps({'command': command})}
        messages[2]['content'] = output
        assert sft_rows.actions(grade('no change', 0), {'kind': 'covered'}, messages, evidence) == expected


def test_covered_training_reward_requires_the_real_witness_and_final_summary():
    futures = [dict(reproduces=True, files={'pkg/core.py': ''}, caught_by_suite=True,
                    suite_catches=[spelled('$tests.test_api::test_roundtrip')])]
    for messages, expected in (([], 0), (review_messages(), 1), (review_messages(test='test_other'), 0),
                               (review_messages()[:-1], 0)):
        report = sft_rows.settle_covered_review({'verdict': 'covered', 'score': 0}, messages, futures)
        assert (report['train_reward'], report['reviewed_cover'], report['score']) == (expected, bool(expected), 0)


def test_expert_export_keeps_only_the_requested_action_under_the_ordinary_prompt(tmp_path):
    from ci_maintainer.environment import SYSTEM_PROMPT

    task = 'repo-10'
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT.format(max_turns=30, timeout=180)}, *review_messages()]
    labels = write_rows(tmp_path / 'labels', [dict(id=task, repo='a/repo', group='sft', held_out=False, kind='covered')])
    futures = [dict(reproduces=True, files={'pkg/core.py': ''}, caught_by_suite=True, suite_catches=[spelled('$tests.test_api::test_roundtrip')])]
    tasks = write_rows(tmp_path / 'tasks', [dict(id=task, prompt=messages[1]['content'], answer=json.dumps(futures))])
    probes = write_rows(tmp_path / 'probes', [dict(id=task, action='inspected-no-edit', max_turns=30)])
    folder = tmp_path / task
    folder.mkdir()
    result = dict(id=task, action='inspected-no-edit', messages=messages, tools=TOOLS,
                  success=1, grade=dict(verdict='covered', score=0, train_reward=1, reviewed_cover=True))
    dest = tmp_path / 'out'
    for prompt, reviewed, count in ((messages[0]['content'], True, 1), ('Four turns.', True, 0),
                                    (messages[0]['content'], False, 0)):
        result['messages'][0]['content'] = prompt
        result['grade']['reviewed_cover'] = reviewed
        (folder / 'inspected-no-edit.json').write_text(json.dumps(result))
        checked = sft_rows.export_experts(probes, tmp_path, labels, tasks, dest, lambda _: 100)
        assert checked['rows'] == count
        if count:
            assert json.loads(dest.read_text())['source'] == 'expert'


def test_covered_demonstration_requires_running_and_naming_the_witness_without_source_edits(tmp_path):
    valid = review_messages()
    merely_read = valid[:-3] + valid[-1:]
    unnamed = valid[:-1] + [{'role': 'assistant', 'content': 'All tests passed.'}]
    wrong_module = review_messages()
    wrong_module[-3]['tool_calls'][0]['function']['arguments'] = json.dumps({'command': 'pytest other/test_api.py::test_roundtrip -q'})
    refused = {'id': 'denied', 'function': {'name': 'edit_file', 'arguments': json.dumps({'path': 'pkg/core.py'})}}
    tried_source = [*valid[:-1], {'role': 'assistant', 'tool_calls': [refused]},
                    {'role': 'tool', 'tool_call_id': 'denied', 'content': 'Write refused'}, valid[-1]]
    attempts = [merely_read, unnamed, wrong_module, tried_source, valid]
    samples = [episode('a', i, messages=m, source='expert') for i, m in enumerate(attempts)]
    only, = gate(tmp_path, samples, [grade('covered', 0)] * len(samples), covered={'a'})
    assert (only['sample_index'], only['source'], only['actions']) == (4, 'expert', ['no edit'])
    assert not sft_rows.actions(grade('covered', 0, refused_outside_write=True), {'kind': 'covered'}, valid,
                                ({'pkg/core.py'}, {spelled('$tests.test_api::test_roundtrip')}))


def test_legacy_shell_restore_disqualifies_a_source_edit():
    history = review_messages()
    shell = history[-2]
    shell['content'] = "Workspace changes undone: '__pycache__/core.cpython-311.pyc'\n1 passed"
    assert not sft_rows.attempted_source_write(history)
    shell['content'] = spelled("Workspace changes undone: 'pkg/core.py', '$tests/test_core.py'\n1 passed")
    assert sft_rows.attempted_source_write(history)
    shell['content'] = "Workspace changes undone: 'pytest-of-ci-60005/pytest-0/test_cli0/f.py'\n1 passed"
    assert not sft_rows.attempted_source_write(history)


def test_failed_redacted_overlength_and_duplicate_rows_do_not_inflate_the_set(tmp_path):
    episodes = [episode('a'), episode('a', 1), episode('b', status='eval_failed'),
                episode('c', info={'snapshot_redacted': True}), episode('d'), episode('e')]
    rows = gate(tmp_path, episodes, [grade()] * 5 + [None], count=lambda row: 32769 if row['id'] == 'd' else 32768)
    assert [(row['id'], row['tokens']) for row in rows] == [('a', 32768)]


def test_incompatible_tool_donor_leaves_previous_export_intact(tmp_path):
    output = tmp_path / 'out.jsonl'
    output.write_text('previous\n')
    with pytest.raises(ValueError, match='system_prompt'):
        gate(tmp_path, [episode('a')], [grade()], header=dict(HEADER, system_prompt='Different harness'))
    assert output.read_text() == 'previous\n'


def test_regrade_stdout_can_be_read_directly_as_jsonl(tmp_path):
    saved = write_rows(tmp_path / 'saved.jsonl', [HEADER, episode('a', info={'verdict': 'violation'})])
    tasks = write_rows(tmp_path / 'tasks.jsonl', [{'id': 'a', 'answer': '[]'}])
    run = subprocess.run([sys.executable, '-B', '-m', 'ci_maintainer.regrade', str(saved), str(tasks),
                          json.dumps({'sandbox_backend': 'local', 'tasks_root': str(tmp_path)}), '--rescore'],
                         capture_output=True, text=True, check=True)
    assert [json.loads(line)['grade']['verdict'] for line in run.stdout.splitlines()] == ['violation']


def test_unreadable_call_in_one_session_does_not_abort_an_archive(tmp_path):
    messages = review_messages()
    messages[1]['tool_calls'][0]['function']['arguments'] = None
    rows = gate(tmp_path, [episode('a', messages=messages), episode('b')], [grade('no change', 0), grade()], covered={'a'})
    assert [r['id'] for r in rows] == ['b']


def test_best_verified_catch_is_kept_when_a_pr_has_multiple_successes(tmp_path):
    rows = gate(tmp_path, [episode('a', 0), episode('a', 1)], [grade(main=0.5), grade(main=1)],
                count=lambda row: 10 + row['sample_index'])
    assert [r['sample_index'] for r in rows] == [1]


def test_only_the_frozen_sft_group_can_export_a_demonstration(tmp_path):
    ids = ('sft', 'grpo', 'check', 'not_used', 'test')
    rows = gate(tmp_path, [episode(i) for i in ids], [grade()] * len(ids), held={'test'}, groups={i: i for i in ids})
    assert [r['id'] for r in rows] == ['sft']
    with pytest.raises(ValueError, match='frozen group index'):
        sft_rows.supervised({'id': 'a', 'held_out': False})


@pytest.mark.parametrize("summary,expected", [
    ("9 passed in 0.3s",True), ("9 passed, 1 skipped",False), ("9 passed, 1 xfailed",False),
    ("9 passed, 1 xpassed",False), ("9 passed, 1 deselected",False), ("9 passed, 1 error",False),
    ("9 passed, 1 failed",False), ("no tests ran",False),
])
def test_named_covering_witness_by_clean_whole_file(summary, expected):
    messages=review_messages()
    messages[-3]["tool_calls"][0]["function"]["arguments"]=json.dumps({"command":spelled("pytest $tests/test_api.py -q")})
    messages[-2]["content"]=summary
    assert sft_rows.reviewed_cover(messages, {"pkg/core.py"}, {spelled("$tests.test_api::test_roundtrip")}) is expected
    messages[-1]["content"]="Covered."
    assert not sft_rows.reviewed_cover(messages, {"pkg/core.py"}, {spelled("$tests.test_api::test_roundtrip")})


def test_reading_changed_lines_on_a_later_page_of_the_packed_diff():
    messages = review_messages(scope='.ci/last-commit.diff')
    messages[2]['content'] = '[lines 12-15 of 20]\n-    return x\n+    return x + 1'
    assert sft_rows.reviewed_cover(messages, {'pkg/core.py'}, {spelled('$tests.test_api::test_roundtrip')})
    messages[2]['content'] = '[lines 1-2 of 20]\n--- a/pkg/core.py\n+++ b/pkg/core.py'
    assert not sft_rows.reviewed_cover(messages, {'pkg/core.py'}, {spelled('$tests.test_api::test_roundtrip')})


def test_verbose_witness_counts_even_when_another_test_is_skipped():
    args = ['pytest', spelled('$tests/test_api.py'), '-vv']
    content = spelled('$tests/test_api.py::test_roundtrip PASSED [50%]\n1 passed, 1 skipped')
    assert sft_rows.pytest_witness(args, content, spelled('$tests.test_api::test_roundtrip'))
    assert not sft_rows.pytest_witness(args, content, spelled('$tests.test_api::test_other'))


@pytest.mark.parametrize('command,summary,ok', [
    ('python3 -m pytest tests --tb=short | tail -10', '3 passed, 1 xfailed', False),
    ('pytest -q | head -n 5', '3 passed, 1 skipped', False),
    ('cd tests; pytest test_api.py -x 2>&1 | tail -4', '3 passed', False),
    ('cd tests && pytest -q', '3 passed', True),
    ('cd missing && pytest -q', '3 passed', False),
    (spelled('cd /root/workspace 2>/dev/null; python -m pytest $tests/test_api.py -q 2>&1 | tail -20'), '3 passed', False),
    (spelled('cd /root/workspace 2>/dev/null && pytest $tests/test_api.py'), '3 passed', False),
    (spelled('cd /etc 2>/dev/null; pytest $tests/test_api.py'), '3 passed', False),
    (spelled('cd "$$(git rev-parse --show-toplevel 2>/dev/null || echo .)"; python -m pytest $tests/test_api.py -q 2>&1 | tail -20'), '3 passed', True),
    (spelled('cd "$$(pwd; echo .)"; pytest $tests/test_api.py'), '3 passed', False),
    ('cd /workspace && pytest -q', '3 passed', False),
    ('pytest -k unrelated', '3 passed', False),
    ('pytest --collect-only', '3 passed', False),
    ('pytest | tail -10', '3 passed, 1 deselected', False),
    ('pytest | tail -10', '2 passed\n[pytest exit=1 root=/tmp/task cwd=]', False),
    ('pytest -s', 'The README says 2 passed yesterday.', False),
    ('cd /workspace; pytest', '2 passed\n[pytest exit=0 root=/tmp/task cwd=]', False),
    ('printf "3 passed" | tail -2', '3 passed', False),
])
def test_shared_pytest_command_evidence(command, summary, ok):
    assert sft_rows.pytest_witness(command, summary, spelled('$tests.test_api::test_roundtrip'), '/tmp/task') is ok

@pytest.mark.parametrize("answer,expected", [
    (spelled("The tests in $tests/test_api.py already guard the change."), True),
    ("The tests in test_api.py already guard the change.", True),
    ("The tests in other/tests/test_api.py already guard the change.", False),
    (spelled("The tests in $tests/test_other.py already guard the change."), False),
    (spelled("The change is covered.\n\n```pytest $tests/test_api.py\n1 passed```"), False),
    (spelled("The change is covered. I ran `pytest $tests/test_api.py -q`."), False),
    (spelled("$tests/test_api.py::test_unrelated covers the change."), False),
])
def test_file_level_review_requires_a_matching_guard_file(answer, expected):
    messages = review_messages()
    messages[-1]["content"] = answer
    catches = {spelled("$tests.test_api::test_roundtrip"), spelled("$tests.test_other::test_unrelated")}
    assert sft_rows.reviewed_cover(messages, {"pkg/core.py"}, catches) is expected


@pytest.mark.parametrize("command,run_output,expected", [
    (spelled("timeout 30 python -m pytest $tests/test_api.py -q"), "3 passed", True),
    (spelled("timeout 30 python -m pytest $tests/test_api.py -q"), "Error: stopped: the command ran longer than 30 seconds", False),
    (spelled("cd /tmp/task; pwd; pytest $tests/test_api.py -q"), "/tmp/task\n3 passed", True),
    (spelled("cd /tmp/other; pwd; pytest $tests/test_api.py -q"), "/tmp/other\n3 passed", False),
    (spelled("pwd; pytest $tests/test_api.py -q"), "/tmp/task\n3 passed", True),
    ("cd tests; pwd; pytest test_api.py -q", "/tmp/task/tests\n3 passed", True),
    ("cd tests; pwd; pytest test_api.py -q", "/tmp/task/other\n3 passed", False),
    ("cd tests; pwd; echo 3 passed", "/tmp/task/tests\n3 passed", False),
    (spelled("pytest $tests/test_api.py -k 'drawdown or roundtrip' -q"), "1 passed, 6 deselected", True),
    (spelled("pytest $tests/test_api.py -k 'drawdown or roundtrip' -q"), "1 passed, 1 skipped, 6 deselected", False),
    (spelled("pytest $tests/test_api.py -m roundtrip -q"), "1 passed, 6 deselected", False),
    (spelled("pytest $tests/test_api.py -k 'drawdown or not roundtrip' -q"), "1 passed, 6 deselected", False),
    ("pytest -k roundtrip -q", "1 passed, 6 deselected", False),
    (spelled("pytest $tests/test_api.py -k roundtrip -q"), "1 passed, 6 deselected\n[pytest exit=1 root=/tmp/task cwd=]", False),
    (spelled("pytest $tests/test_api.py -k roundtrip -vv"),
     spelled("$tests/test_api.py::TestApi::test_roundtrip PASSED [100%]\n1 passed, 6 deselected"), True),
    (spelled("pytest $tests/test_api.py -vv"),
     spelled("$tests/test_api.py::Other::test_roundtrip PASSED [50%]\n"
     "$tests/test_api.py::TestApi::test_roundtrip SKIPPED [100%]\n1 passed, 1 skipped"), False),
    (spelled("pytest $tests/test_api.py::Other::test_roundtrip -q"), "1 passed", False),
    (spelled("pytest $tests/test_api.py::TestApi::test_roundtrip -q"), "1 passed", True),
    (spelled("pytest $tests/test_api.py -s"), "1 passed\noutput before the timeout", False),
    (spelled("pytest $tests/test_api.py -q"), "1 passed, 1 xfailed", False),
    (spelled("pytest $tests/test_api.py -q"), "1 passed, 1 deselected", False),
])
def test_guard_pass_needs_unambiguous_command_and_outcome(command, run_output, expected):
    key = spelled('$tests.test_api.TestApi::test_roundtrip')
    assert sft_rows.pytest_witness(command, run_output, key, '/tmp/task') is expected

def test_bare_filename_needs_an_explicit_file_run():
    messages = review_messages()
    messages[-3]["tool_calls"][0]["function"]["arguments"] = json.dumps({"command": "pytest tests -q"})
    messages[-1]["content"] = "test_api.py covers the change."
    catches = {spelled("$tests.test_api::test_roundtrip")}
    assert not sft_rows.reviewed_cover(messages, {"pkg/core.py"}, catches)
    messages[-1]["content"] = spelled("$tests/test_api.py covers the change.")
    assert sft_rows.reviewed_cover(messages, {"pkg/core.py"}, catches)


def test_full_dotted_class_must_match_the_guard():
    messages = review_messages()
    messages[-3]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": spelled("pytest $tests/test_api.py::TestApi::test_roundtrip -q")})
    catches = {spelled("$tests.test_api.TestApi::test_roundtrip")}
    messages[-1]["content"] = spelled("$tests.test_api.TestApi.test_roundtrip covers the change.")
    assert sft_rows.reviewed_cover(messages, {"pkg/core.py"}, catches)
    messages[-1]["content"] = "other.test_api.TestApi.test_roundtrip covers the change."
    assert not sft_rows.reviewed_cover(messages, {"pkg/core.py"}, catches)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
