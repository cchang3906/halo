import json
from pathlib import Path

import pytest
import yaml

from ci_maintainer import sft_rows
from ci_maintainer.environment import MaintainerEnvironment
from ci_maintainer.session_archive import clean_trajectory
from halo.environments.episodes.messages import Message, Trajectory, engine_view
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import turn_from_chat_completion
from halo.environments.rollouts.episode_loop import step_context_from_generation
from halo.environments.rollouts.eval_runner import serialize_trajectory


@pytest.mark.parametrize(("text", "count"), [("Check the fixture.", 7), (None, 6), (None, 0), (None, None)])
def test_maintainer_saves_returned_reasoning_without_changing_engine_history(text, count):
    details = {} if count is None else {"reasoning_tokens": count}
    wire = {"choices": [{"message": {"content": "Done.", "reasoning": text}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 14, "completion_tokens_details": details}}
    gen = turn_from_chat_completion(wire, RolloutConfig())
    ctx = step_context_from_generation({}, gen)
    message = Message(role="assistant", content=gen.text, thinking=ctx.get("reasoning"),
                      reasoning_tokens=ctx.get("reasoning_tokens"))
    traj = Trajectory(messages=[message])
    row = serialize_trajectory(traj, include_reasoning=MaintainerEnvironment.save_trajectory_reasoning)["messages"][0]
    assert row["reasoning_content"] == text and row["reasoning_tokens"] == count
    assert "reasoning_content" not in serialize_trajectory(traj)["messages"][0]
    assert engine_view([message], carry_reasoning=False)[0].to_dict() == {"role": "assistant", "content": "Done."}
    episode = {"messages": [row], "info": {}, "done": True, "reasoning_effort": "low"}
    verdict = {"id": "pr", "sample_index": 0, "status": "scored", "verdict": "catch"}
    saved = clean_trajectory(episode, verdict, ("fixture",), lambda s: s)["messages"][0]
    assert saved["reasoning_content"] == (text.replace("fixture", "[REDACTED]") if text is not None else None)
    assert saved["reasoning_tokens"] == count


def test_merged_export_renders_low_before_counting_and_keeps_all_three_epoch_adapters(tmp_path):
    def write(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def count(row):
        assert row["reasoning_effort"] == "low"
        return len(row["messages"][0]["content"]) + 1

    labels = write(tmp_path / "labels", [
        {"id": i, "repo": i, "held_out": i == "test", "group": "sft" if i == "train" else "test"}
        for i in ("train", "test")
    ])

    def example(i, text):
        return {"id": i, "repo": i, "actions": ["catch"], "messages": [{"role": "assistant", "content": text}],
                "tools": [], "tokens": 88}
    path = write(tmp_path / "rows", [example("train", "longer"), example("test", "out"), example("train", "OK")])
    dest = tmp_path / "out"
    assert sft_rows.merge_training_rows([path], labels, dest, count, "gemma") == {"rows": 1, "tokens": 3}
    assert json.loads(dest.read_text()) == dict(example("train", "OK"), source="gemma", reasoning_effort="low", tokens=3)
    recipe = Path(sft_rows.__file__).resolve().parents[1] / "examples/sft/gemma4/gemma4-26b-a4b-ci-maintainer-lora.yaml"
    config = yaml.safe_load(recipe.read_text())
    assert config["reasoning_effort_field"] == "reasoning_effort"
    assert config["test_size"] is None and config["dataset"] == ["/tasks/sft-balanced"]
    assert config["save_strategy"] == "epoch" and "save_steps" not in config
    assert config["save_total_limit"] >= config["num_train_epochs"] == 3


def test_merge_keeps_the_combined_demonstration_once_alongside_a_verified_catch(tmp_path):
    labels = tmp_path / "labels"
    labels.write_text(json.dumps(dict(id="a", repo="a/r", group="sft", held_out=False)) + "\n")
    source = tmp_path / "input"
    rows = [dict(id="a", repo="a/r", source="expert", actions=actions, messages=[], tools=[], size=n)
            for n, actions in ((5, ["catch"]), (9, ["speed", "catch"]), (7, ["catch", "speed"]))]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dest = tmp_path / "merged"
    sft_rows.merge_training_rows([source], labels, dest, lambda row: row["size"], None)
    assert [(row["actions"], row["tokens"]) for row in sft_rows.jsonl(dest)] == [(["catch"], 5), (["catch", "speed"], 7)]


def test_structured_public_reasoning_keeps_only_returned_text_once():
    msg = {"content": "Answer", "reasoning_details": [
        {"type": "reasoning.text", "text": "First "}, {"type": "reasoning.summary", "summary": "A summary"},
        {"type": "reasoning.encrypted", "data": "opaque"}, {"type": "reasoning.text", "text": "second."}]}
    wire = {"choices": [{"message": msg}], "usage": {"completion_tokens": 6}}
    assert turn_from_chat_completion(wire, RolloutConfig()).reasoning == "First second."
    msg["reasoning_content"] = "Already joined."
    assert turn_from_chat_completion(wire, RolloutConfig()).reasoning == "Already joined."


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
