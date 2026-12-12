import json
from io import BytesIO

import pytest
from datasets import Dataset, DatasetDict

from ci_maintainer.gptoss import add_rows, general_data


def reply(final, **fields):
    return {
        "text": f"<|channel|>analysis<|message|>Consider the request.<|end|><|start|>assistant<|channel|>final<|message|>{final}<|return|>",
        "finish_reason": "stop",
        "prompt_tokens": 30,
        "completion_tokens": 12,
        **fields,
    }


def test_prepare_keeps_the_historical_no_tools_prompt(tmp_path, monkeypatch):
    items = [
        {"id": "dolly-1", "kind": "writing", "text": "Describe a lake."},
        {"id": "dolly-2", "kind": "irrelevant_tools", "text": "Name a tree.", "tools": general_data.TOOLS[:1]},
    ]
    monkeypatch.setattr(general_data, "general_questions", lambda: items)
    output = tmp_path / "questions.json"

    general_data.prepare(output, general_data.TEMPLATE)

    plain, with_tools = json.loads(output.read_text(encoding="utf-8"))
    assert "Current date: 2026-12-11" in plain["prompt"]
    assert "Calls to these tools" not in plain["prompt"]
    assert plain["prompt"].endswith("Describe a lake.<|end|><|start|>assistant")
    assert "Calls to these tools" in with_tools["prompt"]
    assert "get_weather" in with_tools["prompt"]


def test_general_rows_keep_eligible_replies_in_prompt_order():
    tool_call = "<|channel|>commentary to=functions.get_weather<|message|>{}<|end|>"
    items = [
        {"id": "dolly-1", "kind": "irrelevant_tools", "text": "Name a tree.", "tools": general_data.TOOLS[:1]},
        {"id": "dolly-2", "kind": "irrelevant_tools", "text": "Name a tree.", "tools": general_data.TOOLS[:1]},
        {"id": "dolly-3", "kind": "constraint", "text": "Name a tree in lowercase.", "check": 0},
        {"id": "dolly-4", "kind": "writing", "text": "Name a tree."},
        {"id": "dolly-5", "kind": "writing", "text": "Name a tree."},
        {"id": "aqua-1", "kind": "math", "text": "What is 2 + 2?", "answer": "4"},
        {"id": "aqua-2", "kind": "math", "text": "What is 2 + 2?", "answer": "4"},
        {"id": "mbpp-1", "kind": "code", "text": "Define an identity function."},
        {"id": "mbpp-2", "kind": "code", "text": "Define an identity function."},
    ]
    replies = [
        reply("Oak", text=tool_call + reply("Oak")["text"]),
        reply("Oak"),
        reply("Oak"),
        reply("Oak", finish_reason="length"),
        reply("Oak", completion_tokens=1001),
        reply("2 + 2 = 5"),
        reply("2 + 2 = 4"),
        reply("def identity(x): return x", tests_passed=False),
        reply("def identity(x): return x", tests_passed=True),
    ]

    rows = general_data.build_rows(items, replies)

    assert [row["id"] for row in rows] == ["general:dolly-2", "general:aqua-2", "general:mbpp-2"]
    assert json.loads(rows[0]["tools"]) == general_data.TOOLS[:1]
    assert json.loads(rows[0]["messages"])[-1] == {
        "role": "assistant",
        "content": "Oak",
        "thinking": "Consider the request.",
    }
    assert rows[0]["tokens"] == 42


def test_complete_preserves_raw_harmony_and_records_mbpp_grade(tmp_path, monkeypatch):
    questions = tmp_path / "questions.json"
    completions = tmp_path / "completions.json"
    questions.write_text(
        json.dumps([{"kind": "code", "prompt": "prompt", "tests": "assert identity(3) == 3"}]), encoding="utf-8"
    )
    model_reply = reply("def identity(x): return x")

    def complete_locally(request, timeout):
        assert timeout == 900
        assert request.full_url == "http://localhost:8000/v1/completions"
        assert json.loads(request.data) == {
            "model": general_data.MODEL,
            "prompt": "prompt",
            "max_tokens": 8192,
            "temperature": 0,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "stop_token_ids": [200002, 200012, 199999],
        }
        response = {"choices": [model_reply], "usage": model_reply}
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(general_data.urllib.request, "urlopen", complete_locally)

    general_data.complete(questions, completions, "http://localhost:8000/", general_data.MODEL)

    assert json.loads(completions.read_text(encoding="utf-8")) == {
        "general": [{**model_reply, "stop_reason": None, "tests_passed": True}]
    }


def test_append_round_two_rows_preserves_test_split_and_train_order():
    start = DatasetDict(
        {
            "train": Dataset.from_list([{"id": "base:1", "task_id": "base"}]),
            "test": Dataset.from_list([{"id": "validation:1", "task_id": "validation"}]),
        }
    )
    stops = [{"id": "stop:1", "task_id": "stop"}]
    general = [{"id": "general:1", "task_id": "general", "target_tokens": 12}]

    result = add_rows.append_rows(start, stops, general)

    assert list(result["train"]["id"]) == ["base:1", "stop:1", "general:1"]
    assert result["train"].features == start["train"].features
    assert result["test"] is start["test"]
    with pytest.raises(ValueError, match="an added task is already in the rows"):
        add_rows.append_rows(start, [{"id": "validation:2", "task_id": "validation"}], general)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
