import gzip
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import jinja2
import pytest

from ci_maintainer import eval as evaluation
from ci_maintainer import eval_release
from ci_maintainer.collection.protocol import digest, encoded
from ci_maintainer.gptoss import serve


def test_release_redacts_only_known_config_values_without_changing_tar_metadata(tmp_path, monkeypatch):
    value = b"fixture-test-value"
    monkeypatch.setattr(eval_release, "REDACTIONS", {"ci.yaml": hashlib.sha256(value).hexdigest()})
    source = tmp_path / "in.tgz"
    content = b"setting: unchanged-setting\nkey: " + value + b"\n"
    with tarfile.open(source, "w:gz") as archive:
        for name in ("B/app.py", "B/.github/workflows/ci.yaml", "B/test_app.py"):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    original = source.read_bytes()
    target = tmp_path / "out.tgz"
    eval_release.copy_packet(source, target)
    assert source.read_bytes() == original
    with tarfile.open(source) as archive:
        offset = archive.getmember("B/.github/workflows/ci.yaml").offset_data + content.index(value)
    expected = bytearray(gzip.decompress(original))
    expected[offset : offset + len(value)] = b"REDACTED__________"
    assert gzip.decompress(target.read_bytes()) == expected
    repeat = tmp_path / "repeat.tgz"
    eval_release.copy_packet(source, repeat)
    assert repeat.read_bytes() == target.read_bytes()
    untouched = tmp_path / "untouched.tgz"
    eval_release.copy_packet(target, untouched)
    assert untouched.read_bytes() == target.read_bytes()


def release_fixture(folder, monkeypatch):
    (folder / "tasks").mkdir()
    dataset = [{"id": "a", "prompt": "review", "answer": "[]"}, {"id": "b", "prompt": "review", "answer": "[]"}]
    labels = {
        "a": {"id": "a", "category": "speed", "verified_for_assigned_category": True},
        "b": {"id": "b", "category": "covered", "verified_for_assigned_category": True},
    }
    path = folder / eval_release.DATA
    path.write_bytes(b"".join(map(encoded, dataset)))
    fingerprints = {}
    for key, label in labels.items():
        archive = folder / "tasks" / f"{key}.tgz"
        archive.write_bytes(key.encode())
        fingerprints[key] = [label["category"], digest(archive)]
    monkeypatch.setattr(eval_release, "DATA_SHA256", digest(path))
    monkeypatch.setattr(eval_release, "TASKS_SHA256", hashlib.sha256(encoded(fingerprints)).hexdigest())
    return dataset, labels


@pytest.mark.parametrize("changed", ["answers", "packet", "category"])
def test_public_roster_rejects_substitutions(tmp_path, monkeypatch, changed):
    dataset, labels = release_fixture(tmp_path, monkeypatch)
    assert eval_release.verify_release(tmp_path, labels)[:2] == (dataset, labels)
    if changed == "category":
        labels["a"]["category"] = "covered"
    elif changed == "packet":
        (tmp_path / "tasks/b.tgz").write_bytes(b"a")
    else:
        (tmp_path / eval_release.DATA).write_bytes(encoded(dataset[0]))
    with pytest.raises(ValueError, match="frozen release"):
        eval_release.verify_release(tmp_path, labels)


@pytest.mark.skipif(os.geteuid() != 0, reason="the evaluation service runs as root")
def test_public_eval_keeps_answers_private_and_uses_frozen_data(tmp_path, monkeypatch, capsys):
    index = tmp_path / "labels.jsonl"
    monkeypatch.setattr(evaluation, "LABELS", index)

    def download(repo, *, repo_type, token, local_dir, allow_patterns, max_workers):
        assert repo == "fixture/test" and repo_type == "dataset" and token is False
        assert allow_patterns == [eval_release.DATA, "tasks/*.tgz"]
        assert local_dir.stat().st_mode & 0o077 == 0
        _, labels = release_fixture(local_dir, monkeypatch)
        index.write_bytes(b"".join(map(encoded, labels.values())))

    def build(plan, code, *, mount, output, public):
        assert len(plan["tasks"]) == 2
        assert (mount / eval_release.DATA).stat().st_mode & 0o777 == 0o600
        assert mount == output and not public.is_relative_to(mount)
        return public / "tasks"

    def run(args, dataset, labels, checksum):
        assert args.tasks_root.parent.parent == Path("/var/tmp")
        assert args.model == "fixture" and args.seed == 44
        assert checksum == eval_release.DATA_SHA256
        assert [row["id"] for row in dataset] == list(labels) == ["a", "b"]
        return 0

    monkeypatch.setattr(evaluation, "snapshot_download", download)
    monkeypatch.setattr(evaluation, "prepare_visible", build)
    monkeypatch.setattr(evaluation, "run_score", run)
    assert evaluation.score(["--release", "fixture/test", "--model", "fixture", "--seed", "44"]) == 0
    assert "turns 47 and 48" in capsys.readouterr().err


def test_server_uses_inference_template_and_recorded_options():
    for model, revision in serve.REVISIONS.items():
        cmd = serve.command(model, None, 8000)
        assert cmd[:5] == ["vllm", "serve", model, "--revision", revision]
        assert cmd[cmd.index("--chat-template") + 1] == str(serve.TEMPLATE)
        assert cmd[cmd.index("--served-model-name") + 1] == model
        assert cmd[cmd.index("--tool-call-parser") + 1] == "gpt_oss_text"
        assert cmd[cmd.index("--reasoning-parser") + 1] == "openai_gptoss"
        assert cmd[cmd.index("--max-num-seqs") + 1] == "32"
    assert "--revision" not in serve.command("/tmp/export", None, 8000)
    engine = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    engine.globals["strftime_now"] = lambda _: "2026-12-11"
    source = serve.TEMPLATE.read_text(encoding="utf-8")
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "0f25235effdfdcd0e6ee1fd5d7e24abbe30a3dce5e3210616cc5fc22ae00f7fc"
    )
    template = engine.from_string(source)
    messages = [{"role": "user", "content": "Review this change."}]
    for tools in (None, []):
        assert "# Tools" not in template.render(messages=messages, tools=tools)
    tools = json.loads((serve.TEMPLATE.parents[2] / "ci_maintainer/gptoss/server-tools.json").read_bytes())
    rendered = template.render(messages=messages, tools=tools)
    assert "# Tools" in rendered and "read_file" in rendered


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
