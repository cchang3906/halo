import gzip
import json

import pytest

from ci_maintainer import student_play as player
from ci_maintainer.collection.corrections import replay_prefix
from ci_maintainer.collection.protocol import encoded, write_json


def test_local_pin_depends_on_servable_bytes(tmp_path):
    for name in ("tokenizer_config.json", "tokenizer.json", "weights.safetensors"):
        (tmp_path / name).write_bytes(b"a")
    write_json(tmp_path / "config.json", {"model_type": "gpt_oss"})
    first = player.checkpoint(None, tmp_path)
    (tmp_path / "trainer_state.json").write_bytes(b"new")
    assert player.checkpoint(None, tmp_path) == first
    (tmp_path / "weights.safetensors").write_bytes(b"b")
    assert player.checkpoint(None, tmp_path)[1] != first[1]
    (tmp_path / "adapter_config.json").touch()
    with pytest.raises(ValueError, match="merged"):
        player.checkpoint(None, tmp_path)


def test_student_export_reenters_correction_reader(tmp_path, monkeypatch):
    key = "example-1"
    case = dict(id=key, kind="covered", archive_sha256="digest", seeds=[123])
    tasks = {"sft": [case], "reassigned": []}
    monkeypatch.setattr(player, "roster", lambda root, ids: (tasks, {key: case}, {}, {}))
    plan = dict(tasks=[case], model="student", revision="e" * 40)
    write_json(tmp_path / "plan.json", plan)
    results = tmp_path / "results"
    results.mkdir()
    info = dict(id=key, seed=123, network_trace_ok=True, network_use=[])
    write_json(results / "sft__s0__example-1.json", info)
    messages = [dict(role="assistant", truncated=False, tool_calls=[dict(
        id="r1", function=dict(name="read_file", arguments=json.dumps({"path": "foo"})))]),
        dict(role="assistant", content="done", truncated=False)]
    archive = results / "sft__s0__example-1.json.gz"
    archive.write_bytes(gzip.compress(encoded(dict(id=key, messages=messages))))
    output = tmp_path / "sessions.jsonl"
    assert player.export(None, tmp_path, output)["exported"] == 1
    schedules, prefixes = player.correction_inputs(tasks, output)
    assert prefixes[key]["turns"][0][0]["id"] == "r1"
    assert len(schedules["sft"]) == 2
    messages[-1]["truncated"] = True
    with pytest.raises(ValueError, match="incomplete student"):
        replay_prefix(messages)
    info["network_trace_ok"] = False
    write_json(results / "sft__s0__example-1.json", info)
    with pytest.raises(ValueError, match="unverified"):
        player.export(None, tmp_path, tmp_path / "second.jsonl")
