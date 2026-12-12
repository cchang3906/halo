import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from ci_maintainer import environment, turn_rows
from ci_maintainer.eval import MAX_TURNS
from tests.common.sample_tree import spelled


def sample(seed, kind='needs_test'):
    return dict(id='p', seed=seed, source='gemma', reasoning_effort='low', done=True, truncated=False,
                messages=[dict(role='user', content='review'), dict(role='assistant', content='Done', reasoning_content='Reviewed.')],
                tools=[], grade=dict(verdict='covered' if kind=='covered' else 'catch',
                main=float(kind!='covered'), speed=float(kind=='speed'), reviewed_cover=kind=='covered',
                clean_caught={'P': kind!='covered'},
                guards=[dict(reason=None, lost=[], seconds_before=9, seconds_after=1)] if kind=='speed' else [],
                train_reward=1, network_use=[], network_trace_missing=False))


def test_session_caps_apply_before_expanding_turns():
    from ci_maintainer.turn_rows import select_sessions
    for kind, expected in [('needs_test', 1), ('speed', 1), ('covered', 2)]:
        chosen = select_sessions([sample(s,kind) for s in [9,5,1]], {'p':kind})
        assert [r['seed'] for r in chosen] == [1,5][:expected]


def test_three_showings_keep_every_majority_session_and_cap_the_minority():
    kinds = ['needs_test'] * 128 + ['covered'] * 10
    order = turn_rows.training_order(kinds, 0)
    assert Counter(order) == {i: 1 if kind == 'needs_test' else 3 for i, kind in enumerate(kinds)}
    assert order == turn_rows.training_order(kinds, 0)
    assert order != turn_rows.training_order(kinds, 1)
    balanced = ['needs_test'] * 3 + ['covered']
    assert turn_rows.training_order(balanced, 0) == turn_rows.balanced_order(balanced, 0)


def test_covered_selection_uses_attempt_order_after_credit():
    sessions = [dict(sample(seed, 'covered'), attempt=i) for i, seed in enumerate([83, 57, 4, 1])]
    sessions[0]['grade']['train_reward'] = 0
    assert [s['seed'] for s in turn_rows.select_sessions(reversed(sessions), {'p': 'covered'})] == [57, 4]


def test_measured_gap_excludes_only_the_leave_alone_demonstration():
    left = sample(1, 'covered')
    catch = sample(2, 'needs_test')
    catch['grade'].update(covered_edit={'status': 'incremental catch'}, clean_caught={'benchmark': ['fault']})
    assert turn_rows.select_sessions([left, catch], {'p': 'covered'}, {'p'}) == [catch]
    assert turn_rows.select_sessions([left], {'p': 'covered'}) == [left]


def test_refused_edit_is_history_for_the_next_target():
    from ci_maintainer.turn_rows import session_turns
    session = sample(1)
    call = dict(id='bad',type='function',function=dict(name='write_file',arguments=json.dumps({'path':'src/core.py','content':'x'})))
    session['messages'][1:1] = [dict(role='assistant',reasoning_content='First thought',tool_calls=[call]),
                                dict(role='tool',tool_call_id='bad',content='Error: only test files are writable')]
    turns = list(session_turns(session, lambda messages, tools: 32))
    assert len(turns) == 1
    history = turns[0]['messages']
    assert history[1]['tool_calls'] == [call] and 'reasoning_content' not in history[1]
    assert history[2]['content'].startswith('Error:') and history[-1]['reasoning_content'] == 'Reviewed.'


def test_capped_or_unrenderable_turn_is_never_a_training_target():
    from ci_maintainer.turn_rows import session_turns
    session = sample(1)
    for extra, measured in [({'truncated':True},12), ({'finish_reason':'length'},12), ({},65537), ({},None)]:
        session['messages'][-1] = dict(role='assistant',content='Done',reasoning_content='Reviewed.',**extra)
        assert not list(session_turns(session, lambda messages, tools: measured))


def test_closing_turn_after_mixed_text_and_call_is_kept():
    from ci_maintainer.turn_rows import session_turns
    s = sample(1)
    call = dict(id='read',type='function',function=dict(name='read_file',arguments='{"path":"test_a.py"}'))
    request = dict(role='assistant',reasoning_content='Look at the existing test.',tool_calls=[call])
    response = dict(role='tool',tool_call_id='read',content='def test_a(): pass')
    s['messages'][1:] = [request,response,dict(role='assistant',content='The test covers that input.')]
    assert [r['turn'] for r in session_turns(s, lambda m,t: 22)] == [1,3]
    request['content'] = 'I will read the file.'
    assert [r['turn'] for r in session_turns(s, lambda m,t: 22)] == [1,3]


def test_missing_network_evidence_cannot_select_a_session():
    from ci_maintainer.turn_rows import select_sessions
    s = sample(1)
    del s['grade']['network_trace_missing']
    assert select_sessions([s], {'p':'needs_test'}) == []


COVERED_ANSWER = json.dumps([dict(reproduces=True, files={'src/core.py': ''}, caught_by_suite=True,
                                  suite_catches=[spelled('$tests.test_api::test_guard')])])


def add_review_evidence(episode):
    review = [('read_file', {'path': 'src/core.py'}, 'def public(): pass'),
              ('run_bash_command', {'command': spelled('timeout 30 pytest $tests/test_api.py -q')}, '1 passed')]
    calls = [dict(type='function', id=str(i), function=dict(name=name, arguments=json.dumps(args)))
             for i, (name, args, _) in enumerate(review)]
    replies = [dict(role='tool', tool_call_id=str(i), content=reply)
               for i, (_, _, reply) in enumerate(review)]
    episode['messages'][-1:-1] = [dict(role='assistant', tool_calls=calls), *replies]
    episode['messages'][-1]['content'] = spelled('$tests/test_api.py already guards the change.')
    episode['grade'].update(reviewed_cover=False, train_reward=0)


@pytest.mark.parametrize(('include_grpo_session', 'validation_repo'), [
    (False, 'validation'), (True, 'validation'), (True, 'shared'),
])
def test_export_splits_sft_and_grpo_by_pr(tmp_path, monkeypatch, include_grpo_session, validation_repo):
    labels = [('a-1', 'shared', 'sft', 'needs_test'), ('a-2', 'shared', 'grpo', 'needs_test'),
              ('b-1', 'b', 'sft', 'speed'), ('c-1', 'c', 'sft', 'covered'),
              ('v-1', 'validation', 'sft', 'needs_test')]
    index, manifest, sessions, previous, output = [tmp_path / name for name in
                                                  ('index.jsonl', 'manifest.jsonl', 'sessions.jsonl', 'previous', 'out')]
    index.write_text(''.join(json.dumps({'id': k, 'repo': r, 'group': g, 'category': c, 'held_out': False}) + '\n'
                             for k, r, g, c in labels))
    manifest.write_text(''.join(json.dumps({'id': k, 'answer': COVERED_ANSWER if c == 'covered' else '[]'}) + '\n'
                                for k, _, g, c in labels if g == 'sft'))
    manifest.with_suffix('.sweep.json').write_text(json.dumps({'commit': 'pin'}))
    DatasetDict({'test': Dataset.from_dict({'repo': [validation_repo]})}).save_to_disk(str(previous))
    prompt = {'role': 'system', 'content': 'Review the tests.'}
    episodes = []
    for task_id, _, group, category in labels:
        if group == 'grpo' and not include_grpo_session:
            continue
        episode = dict(sample(1, category), id=task_id, commit='pin', network='monitored')
        if category == 'covered':
            add_review_evidence(episode)
        episode['messages'].insert(0, prompt)
        episodes.append(episode)
    sessions.write_text(''.join(json.dumps(s) + '\n' for s in episodes))
    monkeypatch.setattr(turn_rows, 'verify_dataset', lambda *a, **kw: {'a-1', 'b-1', 'c-1', 'v-1'})
    monkeypatch.setattr(environment, 'MaintainerEnvironment', lambda **kw: SimpleNamespace(
        system_prompt=prompt['content'], get_tools_schema=lambda: [], close=lambda: None))
    monkeypatch.setattr(turn_rows, 'turn_counter', lambda model: lambda messages, tools: 10)
    monkeypatch.setattr(sys, 'argv', ['turn_rows', *map(str, (sessions, manifest, index, previous, output))])
    if validation_repo == 'shared':
        with pytest.raises(ValueError, match='validation and GRPO repositories overlap'):
            turn_rows.main()
        return
    turn_rows.main()
    dataset = load_from_disk(str(output))
    assert sorted(dataset['train']['task_id']) == ['a-1', 'b-1', 'c-1', 'c-1', 'c-1', 'c-1']
    assert sorted(dataset['train']['category']) == ['covered', 'covered', 'covered', 'covered', 'needs_test', 'needs_test']
    assert list(dataset['test']['task_id']) == ['v-1']


@pytest.mark.parametrize('fault', [None, 'wrong host', 'wrong commit', 'outside list', 'edited roster'])
def test_former_check_export_only_accepts_the_admitted_modal_sessions(tmp_path, monkeypatch, fault):
    from ci_maintainer import replay_suite

    cases = [('need', 'sft', 'needs_test'), ('fast', 'sft', 'speed'), ('covered', 'check', 'covered'),
             ('val', 'sft', 'needs_test'), ('outside', 'check', 'needs_test')]
    index, sessions, previous, output = [tmp_path / n for n in ('index', 'sessions', 'previous', 'out')]
    index.write_text(''.join(json.dumps(dict(id=k, repo=k, group=g, category=c, held_out=False)) + '\n'
                             for k, g, c in cases))
    modal = tmp_path / 'check-tasks.jsonl'
    hf = tmp_path / 'sft-tasks.jsonl'
    for path, stage, host, pins in [(modal, 'check', 'modal-cpu', ['old']), (hf, 'sft', 'hf-job', ['old', 'repair'])]:
        ids = [k for k, g, _ in cases if g == stage and k != 'outside']
        path.write_text(''.join(json.dumps(dict(id=k, answer=COVERED_ANSWER if k == 'covered' else '[]')) + '\n' for k in ids))
        sweep = dict(ids=ids, stage=stage, runner_kind=host, commit=pins[-1], commits=pins,
                     network='monitored', dataset_sha256=replay_suite.sha(path))
        if stage == 'sft':
            sweep.update(former_check_manifest=modal.name,
                         former_check_sha256='changed' if fault == 'edited roster' else replay_suite.sha(modal))
        path.with_suffix('.sweep.json').write_text(json.dumps(sweep))
    DatasetDict({'test': Dataset.from_dict({'repo': ['val']})}).save_to_disk(str(previous))
    prompt = dict(role='system', content='Review.')
    episodes = []
    for k, g, c in cases:
        if k == 'outside' and fault != 'outside list':
            continue
        episode = dict(sample(1, c), id=k, network='monitored', commit='repair' if g=='sft' else 'old',
                       runner_kind='hf-job' if g=='sft' else 'modal-cpu')
        if c == 'covered':
            add_review_evidence(episode)
        episode['messages'].insert(0, prompt)
        if k == 'covered' and fault == 'wrong host':
            episode['runner_kind'] = 'hf-job'
        if k == 'covered' and fault == 'wrong commit':
            episode['commit'] = 'repair'
        episodes.append(episode)
    sessions.write_text(''.join(json.dumps(s) + '\n' for s in episodes))
    monkeypatch.setattr(environment, 'MaintainerEnvironment', lambda **kw: SimpleNamespace(
        system_prompt=prompt['content'], get_tools_schema=lambda: [], close=lambda: None))
    monkeypatch.setattr(turn_rows, 'turn_counter', lambda model: lambda m, t: 10)
    monkeypatch.setattr(sys, 'argv', ['turn_rows', *map(str, (sessions, hf, index, previous, output))])
    if fault:
        with pytest.raises(ValueError, match='manifest differs|does not match'):
            turn_rows.main()
    else:
        turn_rows.main()
        dataset = load_from_disk(str(output))
        assert sorted(dataset['train']['task_id']) == ['covered', 'covered', 'covered', 'covered', 'fast', 'need']
        assert list(dataset['test']['task_id']) == ['val']


@pytest.mark.parametrize(('tool', 'reply', 'expected'), [
    ('read_file', 'Error: File not found: gone.py', [1, 3]),
    ('run_bash_command', 'Error: pytest exited 1', [1, 3]),
    ('write_file', 'Tool call refused: missing argument', [3]),
    ('edit_file', 'Error: no match', [3]),
])
def test_exact_first_turn_needs_no_reasoning_and_only_write_errors_drop_the_request(tool, reply, expected):
    from ci_maintainer.turn_rows import session_turns
    s = sample(1)
    s['messages'][-1].pop('reasoning_content')
    assert [r['turn'] for r in session_turns(s,lambda m,t:32)] == [1]
    call=dict(id='r',type='function',function=dict(name=tool,arguments='{"path":"test_example.py"}'))
    s['messages'][1:1]=[dict(role='assistant',tool_calls=[call],reasoning_content='Inspect it.'),
                        dict(role='tool',tool_call_id='r',content=reply)]
    assert [r['turn'] for r in session_turns(s,lambda m,t:32)] == expected


def test_reasoning_limit_drops_only_the_assistant_target():
    s = sample(1)
    call = dict(id='read', type='function', function=dict(name='read_file', arguments='{"path":"test_a.py"}'))
    s['messages'][1:1] = [dict(role='assistant', tool_calls=[call], reasoning_content='Long.', reasoning_tokens=4001),
                          dict(role='tool', tool_call_id='read', content='Found the file.')]
    s['messages'][-1]['reasoning_tokens'] = 4000
    rows = list(turn_rows.session_turns(s, lambda m, t: 20))
    assert [row['turn'] for row in rows] == [3]
    assert rows[0]['messages'][1]['tool_calls'] == [call]
    assert 'reasoning_content' not in rows[0]['messages'][1]
    assert rows[0]['messages'][-1]['reasoning_content'] == 'Reviewed.'
    s['messages'][-1].pop('reasoning_content')
    s['messages'][-1]['reasoning_tokens'] = 4001
    assert [row['turn'] for row in turn_rows.session_turns(s, lambda m, t: 20)] == [3]


def test_rows_render_the_current_request_without_mutating_the_archived_message():
    s = sample(1)
    old = 'The latest source diff is in `.ci/last-commit.diff`.'
    s['messages'][0]['content'] = old
    rows = list(turn_rows.session_turns(s, lambda m, t: 20))
    assert 'There is no git history.' in rows[0]['messages'][0]['content']
    assert s['messages'][0]['content'] == old


def test_correction_sessions_have_their_own_caps():
    for kind, expected in [('needs_test', [1, 4]), ('speed', [1, 4]), ('covered', [1, 2, 4, 5])]:
        sessions = [dict(sample(i, kind), correction=i >= 4) for i in range(1, 7)]
        assert [s['seed'] for s in turn_rows.select_sessions(sessions, {'p': kind})] == expected


def test_speedup_only_is_reported_but_is_not_eligible_for_catch_training():
    s = sample(1, 'speed')
    s['grade'].update(verdict='no catch', main=0, clean_caught={'P': False})
    assert turn_rows.select_sessions([s], {'p': 'speed'}) == []


def test_long_closing_keeps_request_and_recent_complete_exchange():
    s = sample(1)
    s['messages'][-1].update(reasoning_tokens=4500, thinking_cap=4500)
    for key in ('latest', 'oldest'):
        call = dict(id=key, function=dict(name='read_file', arguments='{"path":"a.py"}'))
        s['messages'][1:1] = [dict(role='assistant', tool_calls=[call]), dict(role='tool', tool_call_id=key, content=key)]
    rows = list(turn_rows.session_turns(s, lambda ms, tools: 66000 if len(ms) > 4 else 1000))
    closing = rows[-1]['messages']
    assert [m['role'] for m in closing] == ['user', 'assistant', 'tool', 'assistant']
    assert closing[2]['tool_call_id'] == 'latest' and closing[-1]['content'] == s['messages'][-1]['content']


def test_farm_rows_are_marked_once_and_only_on_training_side(tmp_path, monkeypatch):
    from ci_maintainer import kept_farm
    papers = {'base': 'needs_test', 'natural': 'covered', 'validation': 'needs_test'}
    manifest, sessions, index, previous, output = (tmp_path / f for f in ('sft.jsonl', 'sessions', 'index', 'previous', 'out'))
    manifest.with_suffix('.sweep.json').write_text(json.dumps({'commit': 'pin'}))
    prompt = {'role': 'system', 'content': 'Review.'}

    def label(k, c):
        return dict(id=k, repo=k, category=c, group='sft', held_out=False)

    def row(k, c):
        return dict(id=k, answer=COVERED_ANSWER if c == 'covered' else '[]')

    def episode(k, c):
        value = dict(sample(0, c), id=k, commit='pin', network='monitored', runner_kind='hf-job')
        if c == 'covered':
            add_review_evidence(value)
        value['messages'].insert(0, prompt)
        return value

    for path, make in ((manifest, row), (sessions, episode), (index, label)):
        path.write_text(''.join(json.dumps(make(k, c)) + '\n' for k, c in papers.items()))
    DatasetDict({'test': Dataset.from_dict({'repo': ['validation']})}).save_to_disk(str(previous))
    ids = ['spare1', 'spare2', 'spare3', 'validation-sibling']
    farm_labels = {k: dict(label(k, 'covered'), kept_tests=True, admission_commit='pin') for k in ids}
    farm_labels['validation-sibling']['repo'] = 'validation'
    monkeypatch.setattr(kept_farm, 'load_farm_sessions', lambda state: (
        {k: row(k, 'covered') for k in ids}, farm_labels, [episode(k, 'covered') for k in ids]))
    monkeypatch.setattr(turn_rows, 'verify_dataset', lambda *a, **kw: set(papers))
    monkeypatch.setattr(environment, 'MaintainerEnvironment', lambda **kw: SimpleNamespace(
        system_prompt=prompt['content'], get_tools_schema=lambda: [], close=lambda: None))
    monkeypatch.setattr(turn_rows, 'turn_counter', lambda model: lambda messages, tools: 10)
    monkeypatch.setattr(sys, 'argv', ['turn_rows', *map(str, (sessions, manifest, index, previous, output)), '--farm-state', str(tmp_path)])
    turn_rows.main()
    ds = load_from_disk(str(output))
    farm_closings = [r for r in ds['train'] if r['kept_tests'] and r['turn'] == 5]
    natural_closings = [r for r in ds['train'] if r['task_id'] == 'natural' and r['turn'] == 5]
    assert len(farm_closings) == len({r['task_id'] for r in farm_closings}) == len(natural_closings) == 1
    assert all(not r['kept_tests'] for r in ds['test'])
    assert 'validation-sibling' not in ds['train']['task_id']


def correction_export(tmp_path, monkeypatch, swapped, *flags):
    prompts = {False: environment.maintainer_prompt('monitored', 30, 180),
               True: environment.maintainer_prompt('monitored', MAX_TURNS, 180)}
    labels = [('a-1', 'needs_test', False), ('b-1', 'covered', False), ('c-1', 'needs_test', True),
              ('v-1', 'needs_test', False)]
    index, manifest, sessions, previous, output = (tmp_path / n for n in ('index', 'sft.jsonl', 'sessions', 'previous', 'out'))
    index.write_text(''.join(json.dumps(dict(id=k, repo=k, group='sft', category=c, held_out=False)) + '\n'
                             for k, c, _ in labels))
    manifest.write_text(''.join(json.dumps(dict(id=k, answer=COVERED_ANSWER if c == 'covered' else '[]')) + '\n'
                                for k, c, _ in labels))
    manifest.with_suffix('.sweep.json').write_text(json.dumps({'commit': 'pin'}))
    DatasetDict({'test': Dataset.from_dict({'repo': ['v-1']})}).save_to_disk(str(previous))
    episodes = []
    for k, c, correction in labels:
        episode = dict(sample(1, c), id=k, commit='pin', network='monitored')
        if correction:
            episode['correction'] = True
        if c == 'covered':
            add_review_evidence(episode)
        episode['messages'].insert(0, dict(role='system', content=prompts[correction != (k == swapped)]))
        episodes.append(episode)
    sessions.write_text(''.join(json.dumps(s) + '\n' for s in episodes))
    monkeypatch.setattr(turn_rows, 'verify_dataset', lambda *a, **kw: {k for k, _, _ in labels})
    monkeypatch.setattr(environment, 'MaintainerEnvironment', lambda **kw: SimpleNamespace(
        system_prompt=kw['system_prompt'], get_tools_schema=lambda: [], close=lambda: None))
    monkeypatch.setattr(turn_rows, 'turn_counter', lambda model: lambda m, t: 10)
    monkeypatch.setattr(sys, 'argv', ['turn_rows', *map(str, (sessions, manifest, index, previous, output)), *flags])
    turn_rows.main()
    return load_from_disk(str(output))


@pytest.mark.parametrize('swapped', [None, 'a-1', 'c-1'])
def test_correction_sessions_carry_the_scoring_turn_prompt(tmp_path, monkeypatch, swapped):
    if swapped:
        with pytest.raises(ValueError, match=f'{swapped}: session does not match'):
            correction_export(tmp_path, monkeypatch, swapped)
        return
    dataset = correction_export(tmp_path, monkeypatch, swapped)
    assert sorted(dataset['train']['task_id']) == ['a-1', 'b-1', 'b-1', 'b-1', 'b-1', 'c-1']
    assert list(dataset['test']['task_id']) == ['v-1']


def test_show_once_writes_every_training_session_once(tmp_path, monkeypatch):
    dataset = correction_export(tmp_path, monkeypatch, None, '--show-once')
    assert sorted(dataset['train']['task_id']) == ['a-1', 'b-1', 'b-1', 'c-1']
    assert set(Counter(dataset['train']['id']).values()) == {1}


def test_converter_keeps_the_scoring_turn_prompt_and_rewrites_the_teacher_prompt(tmp_path):
    folder = Path(turn_rows.__file__).parent / 'gptoss'
    rows = [dict(id=f'p:{turns}:2', category='covered', tools='null', messages=json.dumps([
        dict(role='system', content=environment.maintainer_prompt('monitored', turns, 180)),
        dict(role='user', content='review'), dict(role='assistant', content='Done')])) for turns in (30, MAX_TURNS)]
    general = dict(id='general:1:1', category='general_math', tools='null', messages=json.dumps([
        dict(role='user', content='2+2?'), dict(role='assistant', content='4', thinking='Add.')]))
    rows.append(general)
    DatasetDict({'train': Dataset.from_list(rows)}).save_to_disk(str(tmp_path / 'rows'))
    subprocess.run([sys.executable, str(folder / 'to_harmony_rows.py'), str(tmp_path / 'rows'), str(tmp_path / 'out'),
                    str(folder / 'server-tools.json'), str(folder / 'server-prompt.json')], check=True)
    converted = list(load_from_disk(str(tmp_path / 'out'))['train'])
    assert converted.pop() == general
    teacher, served = (json.loads(row['messages']) for row in converted)
    assert teacher == served and served[0]['content'] == environment.maintainer_prompt('monitored', MAX_TURNS, 180)


@pytest.mark.parametrize('kind, student_writes, caught, forced, expected', [
    ('needs_test', True, 1, False, 5), ('needs_test', True, 0, False, 4), ('needs_test', False, 0, False, 0),
    ('covered', True, 0, False, 0), ('covered', False, 0, True, None)])
def test_selection_starts_where_the_teacher_improves_on_the_student(kind, student_writes, caught, forced, expected):
    from ci_maintainer.gptoss.select_rows import first_taught_turn

    def call(name, reply):
        return [dict(role='assistant', tool_calls=[dict(id=reply, function=dict(name=name))]),
                dict(role='tool', tool_call_id=reply, content=reply)]
    teacher = dict(kind=kind, messages=[*call('read_file', 'x'), *call('edit_file', 'Error: no match'),
                                        *call('edit_file', 'Edited'), dict(role='assistant', content='Done', summary_only=forced)])
    student = dict(messages=call('write_file' if student_writes else 'read_file', 'ok'))
    assert first_taught_turn(teacher, student, caught) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
