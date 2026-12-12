import json

import pytest

from ci_maintainer.collection.protocol import GEMMA
from ci_maintainer.gemma_turn_check import row_checker
from ci_maintainer.turn_rows import session_turns, turn_counter


def test_real_gemma_masks_only_last_turn():
    try:
        check = row_checker()
    except OSError as exc:
        pytest.skip(f"Gemma tokenizer unavailable offline: {exc}")
    measure = turn_counter(GEMMA)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]
    history = [{"role": "user", "content": "Review this change."},
               {"role": "assistant", "tool_calls": [{"id": "r", "type": "function", "function": {
                   "name": "read_file", "arguments": '{"path":"a.py"}'}}]},
               {"role": "tool", "tool_call_id": "r", "content": "def f(): pass"}]
    for last in ({"role": "assistant", "content": "Reviewed."},
                 {"role": "assistant", "content": "Reviewed.", "reasoning_content": "Check the call."},
                 history[1]):
        msgs = history + [last]
        row = dict(id="sample", reasoning_effort="low", messages=json.dumps(msgs), tools=json.dumps(tools),
                   tokens=measure(msgs, tools))
        tokens, labels = check(row)
        assert 0 < labels < tokens == row["tokens"]
        with pytest.raises(ValueError, match="length"):
            check(dict(row, tokens=tokens + 1))
    history[1]["content"] = "I will read the coverage."
    for thought in ("The case is covered.", None):
        final = dict(role="assistant", content="test_a already checks this.")
        if thought:
            final["reasoning_content"] = thought
        episode = dict(id='sample', seed=1, source='expert', tools=tools, messages=history+[final])
        closing = list(session_turns(episode, measure))[-1]
        assert closing['turn'] == len(episode['messages'])-1
        msgs = closing['messages']
        assert msgs[1]['content'] == history[1]['content'] and msgs[2]['tool_calls'] == history[1]['tool_calls']
        tokens = closing['tokens']
        assert tokens and check(dict(id="closing", reasoning_effort="low", messages=json.dumps(msgs),
                                     tools=json.dumps(tools), tokens=tokens))[1] > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
