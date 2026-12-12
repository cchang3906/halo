import hashlib
import json

import pytest

from ci_maintainer import student_play as player
from ci_maintainer.collection.corrections import replay_prefix
from ci_maintainer.collection.protocol import write_json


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


def test_student_export_reads_scoring_receipts_and_skips_unusable_transcripts(tmp_path, monkeypatch):
    keys = ("usable-1", "short-2", "redacted-3", "missing-4")
    cases = {key: dict(id=key, kind="covered", archive_sha256="digest-" + key) for key in keys}
    tasks = {"sft": list(cases.values()), "reassigned": []}
    monkeypatch.setattr(player, "roster", lambda root, ids: (tasks, cases, {}, {}))
    write_json(tmp_path / "plan.json", dict(tasks=list(cases.values()), model="student", revision="e" * 40,
                                            files={"tasks.jsonl": "rows"}))

    def read(arguments):
        return dict(role="assistant", content="", tool_calls=[dict(
            id="r1", type="function", function=dict(name="read_file", arguments=arguments))])

    closing = dict(role="assistant", content="done")
    transcripts = {"usable-1": [read(json.dumps({"path": "foo"})), closing],
                   "short-2": [read(json.dumps({"path": "foo"}))],
                   "redacted-3": [read("[REDACTED]"), closing]}
    receipts = tmp_path / "results/receipts/seed-0-fixture"
    receipts.mkdir(parents=True)
    for key, messages in transcripts.items():
        name = hashlib.sha256(key.encode()).hexdigest()
        write_json(receipts / (name + ".json"), dict(id=key, messages=messages, tests={}))
        write_json(receipts / (name + ".grade.json"), dict(verdict="catch"))
    write_json(tmp_path / "results/score-seed0.json", dict(complete=False, dataset_sha256="rows"))
    output = tmp_path / "sessions.jsonl"
    result = player.export(None, tmp_path, output)
    assert result["exported"] == 1 and result["skipped"] == {
        "student transcript ends before the handoff boundary": 1, "unavailable tool call": 1, "missing receipt": 1}
    usable = tmp_path / "roster-usable.txt"
    assert result["ids"] == str(usable) and usable.read_text().splitlines() == ["usable-1"]
    schedules, prefixes = player.correction_inputs(player.roster_subset(tasks, usable), output)
    assert list(prefixes) == ["usable-1"] and prefixes["usable-1"]["turns"][0][0]["id"] == "r1"
    assert len(schedules["sft"]) == 2
    with pytest.raises(ValueError, match="incomplete student"):
        replay_prefix([dict(closing, truncated=True)])
    write_json(tmp_path / "results/score-seed0.json", dict(complete=False, dataset_sha256="other"))
    with pytest.raises(ValueError, match="another plan"):
        player.export(None, tmp_path, tmp_path / "second.jsonl")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
