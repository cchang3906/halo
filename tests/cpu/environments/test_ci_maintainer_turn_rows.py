import json

import pytest

pytestmark = pytest.mark.cpu


def sample(seed, kind='needs_test'):
    return dict(id='p', seed=seed, source='gemma', reasoning_effort='low', done=True, truncated=False,
                messages=[dict(role='user', content='review'), dict(role='assistant', content='Done', reasoning_content='Reviewed.')],
                tools=[], grade=dict(verdict={'needs_test':'catch','speed':'no catch','covered':'covered'}[kind],
                main=float(kind=='needs_test'), speed=float(kind=='speed'), reviewed_cover=kind=='covered',
                train_reward=1, network_use=[], network_trace_missing=False))


def test_session_caps_apply_before_expanding_turns():
    from ci_maintainer.turn_rows import select_sessions
    for kind, expected in [('needs_test', 1), ('speed', 2), ('covered', 2)]:
        chosen = select_sessions([sample(s,kind) for s in [9,5,1]], {'p':kind})
        assert [r['seed'] for r in chosen] == [1,5][:expected]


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
    for extra, measured in [({'truncated':True},12), ({'thinking_cap':32,'reasoning_tokens':32},12), ({},32769), ({},None)]:
        session['messages'][-1] = dict(role='assistant',content='Done',reasoning_content='Reviewed.',**extra)
        assert not list(session_turns(session, lambda messages, tools: measured))


def test_turn_after_tool_reply_may_have_no_thought_but_previous_text_and_call_excludes_it():
    from ci_maintainer.turn_rows import session_turns
    s = sample(1)
    call = dict(id='read',type='function',function=dict(name='read_file',arguments='{"path":"test_a.py"}'))
    request = dict(role='assistant',reasoning_content='Look at the existing test.',tool_calls=[call])
    response = dict(role='tool',tool_call_id='read',content='def test_a(): pass')
    s['messages'][1:] = [request,response,dict(role='assistant',content='The test covers that input.')]
    assert [r['turn'] for r in session_turns(s, lambda m,t: 22)] == [1,3]
    request['content'] = 'I will read the file.'
    assert [r['turn'] for r in session_turns(s, lambda m,t: 22)] == [1]


def test_missing_network_evidence_cannot_select_a_session():
    from ci_maintainer.turn_rows import select_sessions
    s = sample(1)
    del s['grade']['network_trace_missing']
    assert select_sessions([s], {'p':'needs_test'}) == []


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
