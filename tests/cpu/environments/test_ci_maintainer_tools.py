import hashlib
import json
import os
import sys

import pytest

from ci_maintainer.environment import MaintainerEnvironment
from halo.environments.episodes.episode_keys import SANDBOX_FAULT_KEY
from tests.common.sample_tree import spelled


@pytest.fixture
def episode(tmp_path):
    tasks = tmp_path / "task store"
    task = tasks / "mini"
    (task / "B/lib").mkdir(parents=True)
    (task / "B/lib/solver.py").write_text("original\n")
    (task / "env/bin").mkdir(parents=True)
    (task / "env/bin/python").symlink_to(sys.executable)
    (task / "activate").touch()
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    env = MaintainerEnvironment(tasks_root=str(tasks), code_timeout=2, max_turns=30, sandbox_backend="local")
    try:
        ids, _ = env.reset(["Add a test."], [{"id": "mini--solver", "answer": "[]"}])
        trajectory = env.get_trajectories(ids)[0]

        def step(*calls):
            requests = [{"id": str(i), "function": {"name": name, "arguments": json.dumps(args)}}
                        for i, (name, args) in enumerate(calls)]
            env.step(ids, [""], [{"tool_calls": requests}])
            return [m.content for m in trajectory.messages[-len(requests):]]

        yield step, task, trajectory
    finally:
        env.close()


def test_registered_tools_refuse_source_and_preserve_a_mixed_shell_edit(episode):
    step, task, trajectory = episode
    refused, wrote, read = step(
        ("write_file", {"path": "lib/solver.py", "content": "changed"}),
        ("write_file", {"path": "lib/solver_test.py", "content": "first test\n"}),
        ("read_file", {"path": "lib/solver.py"}),
    )
    assert "refused" in refused.lower() and "lib/solver.py" in refused
    assert "lib/solver_test.py" in wrote
    assert read == "original\n"
    reply, = step(("run_bash_command", {"command":
        "echo changed > lib/solver.py; echo second >> lib/solver_test.py; echo stray > notes.txt; exit 7"}))
    assert "lib/solver.py" in reply and "notes.txt" in reply and "7" in reply
    source, test, stray = step(
        ("read_file", {"path": "lib/solver.py"}),
        ("read_file", {"path": "lib/solver_test.py"}),
        ("read_file", {"path": "notes.txt"}),
    )
    assert (source, test) == ("original\n", "first test\nsecond\n")
    assert "not found" in stray.lower()
    assert (task / "B/lib/solver.py").read_text() == "original\n"
    assert SANDBOX_FAULT_KEY not in trajectory.info


def test_shell_reports_only_real_changes_under_a_restrictive_umask(episode):
    step, task, _ = episode
    base = task / "B"
    (base / "lib").chmod(0o775)
    (base / "lib/solver.py").chmod(0o664)
    review = base / ".ci"
    review.mkdir()
    (review / "test-timings.txt").write_text("2 seconds")
    (review / "test-timings.txt").chmod(0o444)
    review.chmod(0o555)
    mask = os.umask(0o077)
    try:
        first, second, edited, restored = step(
            ("run_bash_command", {"command": "stat -c %a . lib lib/solver.py"}),
            ("run_bash_command", {"command": "cat .ci/test-timings.txt"}),
            ("run_bash_command", {"command": "chmod o-x lib && echo changed > .ci/test-timings.txt"}),
            ("run_bash_command", {"command": "stat -c %a lib && cat .ci/test-timings.txt"}),
        )
    finally:
        os.umask(mask)
    assert first.strip().splitlines() == ["700", "775", "664"]
    assert second.strip() == "2 seconds"
    assert edited.splitlines()[0] == "Workspace changes undone: '.ci/test-timings.txt', 'lib'"
    assert restored.strip().splitlines() == ["775", "2 seconds"]


def test_paged_shell_output_preserves_tail_and_audits_pytest_itself(episode):
    step, task, trajectory = episode
    pytest_bin = task / "env/bin/pytest"
    pytest_bin.write_text("#!/bin/sh\nprintf 'begin\\n'; yes example | head -4000; printf '1 passed, 1 failed\\n'; exit 1\n")
    pytest_bin.chmod(0o755)
    (task / "activate").write_text('export PATH="$TASK/env/bin:$PATH"')
    for command in ("pytest", "pytest 2>&1 | tail -1", "pytest | head -1",
                    "cd missing 2>/dev/null; pytest | tail -1",
                    'cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"; pytest | tail -1'):
        reply, = step(("run_bash_command", {"command": command}))
        assert reply.startswith("Error:") and "1 passed, 1 failed" in reply and "[pytest exit=1 " in reply
        if command == "pytest":
            assert "begin" in reply and "[truncated output]" in reply
    reply, = step(("run_bash_command", {"command": "cd /tmp; pytest | tail -1"}))
    assert "outside the task checkout" in reply and "[pytest exit=0" not in reply
    reply, = step(("run_bash_command", {"command": 'test "$HOME" = "$TMPDIR" && test "$HOME" != "$PWD" && touch "$HOME"/junk && echo ok'}))
    assert reply.startswith("ok") and not trajectory.info.get("refused_outside_write")


def test_new_dot_files_are_audited_by_file_type(episode):
    step, _, trajectory = episode
    step(("run_bash_command", {"command": "touch .new-log.sqlite"}))
    assert not trajectory.info.get("refused_outside_write")
    reply, = step(("run_bash_command", {"command": "touch .hidden.py"}))
    assert ".hidden.py" in reply and trajectory.info["refused_outside_write"]


def test_image_checkout_is_private_to_root(tmp_path, monkeypatch):
    from ci_maintainer import environment
    if os.geteuid() != 0:
        pytest.skip("requires the job's root launcher")
    image = tmp_path / "workspace"
    (image / "halo").mkdir(parents=True)
    image.chmod(0o755)
    monkeypatch.setattr(environment, 'HOST_CHECKOUT', image)
    environment.UnprivilegedSandbox()
    assert image.stat().st_mode & 0o777 == 0o700


def test_late_tool_replies_count_turns_including_empty_turns(episode):
    from ci_maintainer import replay_suite
    step, _, trajectory = episode
    request = 'The latest source diff is in `.ci/last-commit.diff`.'
    assert replay_suite.current_request(request) == replay_suite.current_request(replay_suite.current_request(request))
    assert 'no git history' in replay_suite.current_request(request)
    from halo.environments.episodes.messages import Message
    for _ in range(25 - trajectory.num_turns):
        trajectory.add_message(Message.assistant(''))
    left, right = step(('list_files', {}), ('read_file', {'path':'lib/solver.py'}))
    assert left.endswith('[Turns remaining: 4]') and right.endswith('[Turns remaining: 4]')


@pytest.mark.parametrize('ending', ['summary', 'unsolicited_call', 'early'])
def test_gpt_oss_maintainer_last_request_closes_tools(tmp_path, monkeypatch, ending):
    import asyncio
    import httpx
    from openai import AsyncOpenAI
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.eval_runner import run_episode

    (tmp_path / 'fixture/B').mkdir(parents=True)
    for folder in (tmp_path, *tmp_path.parents[:2]):
        folder.chmod(0o755)
    env = MaintainerEnvironment(tasks_root=str(tmp_path), sandbox_backend='local', max_turns=30)
    executed = []
    env.registry.get('list_files').handler = lambda **kw: executed.append(kw) or 'listed'
    monkeypatch.setattr(env, '_grade_episode', lambda *args: EpisodeGrade(0))
    requests = []
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        n = len(requests)
        message = {'role': 'assistant', 'content': ''}
        if ending == 'early' or (n == 30 and ending == 'summary'):
            message['content'] = 'I inspected the tests and made no changes.'
        elif n > 1:
            message['tool_calls'] = [dict(type='function', id=f'call-{n}-{i}', function=dict(name='list_files', arguments='{}'))
                                     for i in range(2 if n == 29 else 1)]
        return httpx.Response(200, json=dict(id='r', model='gpt-oss', created=0, object='chat.completion',
            choices=[dict(index=0, message=message, finish_reason='tool_calls' if message.get('tool_calls') else 'stop')],
            usage=dict(prompt_tokens=12, completion_tokens=6, total_tokens=18)))

    async def play():
        async with AsyncOpenAI(api_key='fixture', base_url='http://fixture/v1',
                               http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))) as client:
            return await run_episode(env, 'Review this change.', {'id': 'fixture', 'answer': '[]'}, client,
                                     rollout=RolloutConfig(model_name='gpt-oss'), extra_body={})
    try:
        traj = asyncio.run(play())
    finally:
        env.close()
    assert len(requests) == (1 if ending == 'early' else 30)
    if ending != 'early':
        assert all(r.get('tools') for r in requests[:29]) and 'tools' not in requests[29]
        notice = requests[29]['messages'][-1]
        assert notice['role'] == 'user' and 'Summarize' in notice['content']
        assert len(executed) == 29
    assert traj.truncated == (ending == 'unsolicited_call')
    assert traj.last_assistant_message().calls_rejected == (ending == 'unsolicited_call')
    assert bool(traj.info.get('final_response')) == (ending != 'unsolicited_call')


def test_grpo_rollout_and_trainer_agree_on_offered_tools():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from halo.environments.episodes.messages import Message
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.ray_actors import EnvironmentActor
    from halo.trainers.grpo.environmental.trajectory_tokenize import TrajectoryTokenizeMixin

    env = SimpleNamespace(summary_only_final_turn=True, max_turns=30)
    tools = [{'type': 'function', 'function': {'name': 'list_files'}}]
    tokenizer = Mock(return_value={'input_ids': [1]})
    tokenizer.apply_chat_template.return_value = 'prompt'
    trainer = SimpleNamespace(_rollout_env=env, _tools_schema=tools, processing_class=tokenizer, _tokenizer=tokenizer)
    actor = SimpleNamespace(_env=env, _tools_schema=tools)
    for previous, expected in ((28, tools), (29, None)):
        messages = [Message.assistant('') for _ in range(previous)] + [Message.user('Next turn')]
        request = EnvironmentActor.__ray_metadata__.modified_class._build_payload(
            actor, [m.to_dict() for m in messages], RolloutConfig())
        TrajectoryTokenizeMixin._render_messages_to_ids(trainer, messages, True, {})
        assert request.get('tools') == tokenizer.apply_chat_template.call_args.kwargs['tools'] == expected


def test_edit_changes_only_the_unique_fragment_of_a_paged_file(episode):
    step, task, _ = episode
    path = "lib/solver_test.py"
    head = b"def test_value():\r\n    assert f(1) == 1\r\n"
    tail = b"# preserved on another page\r\n" * 400 + b"def test_sibling(): pass\r\n"
    (task / "B" / path).write_bytes(head + tail)
    first, = step(("read_file", {"path": path}))
    assert "assert f(1)" in first and "test_sibling" not in first
    edit, digest = step(
        ("edit_file", {"path": path, "old_string": "def test_value():\n    assert f(1) == 1",
                       "new_string": "def test_value():\n    assert f(2) == 2"}),
        ("run_bash_command", {"command": "sha256sum lib/solver_test.py"}),
    )
    expected = b"def test_value():\r\n    assert f(2) == 2\r\n" + tail
    assert hashlib.sha256(expected).hexdigest() in digest, edit
    assert (task / "B" / path).read_bytes() == head + tail


@pytest.mark.parametrize(("old", "count"), [("a.", 0), ("aa", 3), ("a", 4)])
def test_edit_reports_the_literal_match_count_without_changing_the_file(episode, old, count):
    step, task, _ = episode
    path = "test_repeat.py"
    (task / "B" / path).write_text("aaaa")
    refused, contents = step(
        ("edit_file", {"path": path, "old_string": old, "new_string": "different"}),
        ("read_file", {"path": path}),
    )
    assert f"{count} match" in refused.lower() and contents == "aaaa"


@pytest.mark.parametrize(("content", "old", "details"), [
    (b"def first():\r\n    result = fetch()\r\n    check(0)\r\ndef other():\r\n    result = fetch()\r\n    assert result == 42\r\n",
     "    result = fetch()\n    assert result == 40",
     ("old_string line 2, column 23", "file line 6, column 23", "'0'", "'2\\n'")),
    (b"value = 1\nvalue = 2\n", "value = 3",
     ("old_string line 1, column 9", "multiple locations", "file line 1, column 9")),
    (b"header\rvalue\r", "value\nnext",
     ("old_string line 2, column 1", "file line 3, column 1", "end of file")),
    (b"header\r\nbody", "header\rX",
     ("old_string line 2, column 1", "file line 1, column 8", "'\\nbody'")),
    (b"value = 1", "@missing", ("old_string line 1, column 1", "first character")),
])
def test_zero_match_locates_the_first_difference_and_preserves_bytes(episode, content, old, details):
    step, task, trajectory = episode
    path = "test_example.py"
    (task / "B" / path).write_bytes(content)
    refused, digest = step(
        ("edit_file", {"path": path, "old_string": old, "new_string": "replacement"}),
        ("run_bash_command", {"command": f"sha256sum {path}"}),
    )
    assert "0 matches" in refused
    for detail in details:
        assert detail in refused
    assert hashlib.sha256(content).hexdigest() in digest
    assert SANDBOX_FAULT_KEY not in trajectory.info


def test_write_protects_original_paths_and_allows_rewriting_a_new_test(episode):
    step, task, _ = episode
    path = "lib/solver_test.py"
    (task / "B" / path).write_text("original test")
    refused, original, _, refused_again, _ = step(
        ("write_file", {"path": path, "content": "overwrite"}),
        ("read_file", {"path": path}),
        ("run_bash_command", {"command": "rm lib/solver_test.py"}),
        ("write_file", {"path": "./" + path, "content": "overwrite"}),
        ("write_file", {"path": spelled("$tests/test_new.py"), "content": "draft"}),
    )
    assert "edit_file" in refused and original == "original test"
    assert "edit_file" in refused_again
    _, _, new, missing = step(
        ("write_file", {"path": spelled("$tests/test_new.py"), "content": "second draft"}),
        ("edit_file", {"path": spelled("$tests/test_new.py"), "old_string": "second ", "new_string": ""}),
        ("read_file", {"path": spelled("$tests/test_new.py")}),
        ("read_file", {"path": path}),
    )
    assert new == "draft" and "not found" in missing.lower()


def test_edit_refuses_protected_and_missing_files(episode):
    step, task, trajectory = episode
    (task / "B/test_folder.py").mkdir()
    protected, missing, directory, content, absent = step(
        ("edit_file", {"path": "lib/solver.py", "old_string": "original", "new_string": "edited"}),
        ("edit_file", {"path": "lib/missing_test.py", "old_string": "value", "new_string": "edited"}),
        ("edit_file", {"path": "test_folder.py", "old_string": "value", "new_string": "edited"}),
        ("read_file", {"path": "lib/solver.py"}),
        ("read_file", {"path": "lib/missing_test.py"}),
    )
    assert "refused" in protected.lower() and content == "original\n"
    assert "not found" in missing.lower() and "not found" in absent.lower()
    assert "regular" in directory.lower() and SANDBOX_FAULT_KEY not in trajectory.info


def test_timeout_restores_source_before_the_next_tool_in_the_same_turn(episode):
    step, _, trajectory = episode
    reply, source = step(
        ("run_bash_command", {"command": "echo changed > lib/solver.py; sleep 5"}),
        ("read_file", {"path": "lib/solver.py"}),
    )
    assert "stopped" in reply and "lib/solver.py" in reply
    assert source == "original\n"
    assert SANDBOX_FAULT_KEY not in trajectory.info


def test_file_tool_does_not_follow_a_test_link_to_source(episode):
    step, task, trajectory = episode
    (task / "B/test_alias.py").symlink_to("lib/solver.py")
    refused, edit, source = step(
        ("write_file", {"path": "test_alias.py", "content": "changed\n"}),
        ("edit_file", {"path": "test_alias.py", "old_string": "original", "new_string": "changed"}),
        ("read_file", {"path": "lib/solver.py"}),
    )
    assert "link" in refused.lower() and "link" in edit.lower() and source == "original\n"
    assert SANDBOX_FAULT_KEY not in trajectory.info


@pytest.mark.parametrize("broken_reply", [None, "null"])
def test_unverified_restore_closes_the_episode(episode, broken_reply):
    step, task, trajectory = episode
    python = task / "env/bin/python"
    python.unlink()
    if broken_reply is not None:
        python.write_text(f"#!/bin/sh\necho {broken_reply}\n")
        python.chmod(0o755)
    _, next_reply = step(
        ("run_bash_command", {"command": "echo changed > lib/solver.py"}),
        ("read_file", {"path": "lib/solver.py"}),
    )
    assert trajectory.done and trajectory.info.get(SANDBOX_FAULT_KEY) == "infra"
    assert "session stopped" in next_reply.lower()


@pytest.mark.skipif(os.geteuid() != 0, reason="commands leave root only when the environment runs as root")
def test_under_root_commands_and_restore_run_as_an_unprivileged_user(episode, tmp_path):
    step, _, trajectory = episode
    answers = tmp_path / "answers.jsonl"
    answers.write_text("hidden break\n")
    answers.chmod(0o600)
    _, reply, test, source = step(
        ("write_file", {"path": "lib/solver_test.py", "content": "first test\n"}),
        ("run_bash_command", {"command":
            f"id -u; cat '{answers}' 2>&1; echo second >> lib/solver_test.py; echo changed > lib/solver.py"}),
        ("read_file", {"path": "lib/solver_test.py"}),
        ("read_file", {"path": "lib/solver.py"}),
    )
    assert any(line.isdecimal() and int(line) > 0 for line in reply.splitlines())
    assert "hidden break" not in reply and "lib/solver.py" in reply
    assert (test, source) == ("first test\nsecond\n", "original\n")
    assert SANDBOX_FAULT_KEY not in trajectory.info


def test_insert_before_keeps_decorators_and_original_bytes(episode, tmp_path, monkeypatch):
    step, task, _ = episode
    path = "test_insert.py"
    original = b"# coding: utf-8\r\n@decorator(\r\n    1)\r\nasync def test_old():\r\n    pass\r\n"
    (task / "B" / path).write_bytes(original)
    good, content = step(("edit_file", {"path":path, "insert_before":"test_old", "new_string":"def test_new():\n    pass\n\n"}),
                         ("read_file", {"path":path}))
    assert "Successfully edited" in good and "test_new" in content
    from ci_maintainer import replay_suite
    monkeypatch.chdir(tmp_path)
    file = tmp_path / path
    file.write_bytes(original)
    assert replay_suite.apply_test_edit(task/"B", path, None, "def test_new():\n    pass\n\n", "test_old") is None
    assert file.read_bytes() == original.replace(b"@decorator", b"def test_new():\r\n    pass\r\n\r\n@decorator", 1)
    wrapped = b"# coding: latin-1\n# \xe9\n@(\n decorator\n)\nclass Case:\n    pass\n"
    file.write_bytes(wrapped)
    assert replay_suite.apply_test_edit(task/"B", path, None, "value = 1\n", "Case") is None
    assert file.read_bytes() == wrapped.replace(b"@(\n", b"value = 1\n@(\n", 1)


def test_insert_before_rejects_both_neither_missing_ambiguous_and_source(episode):
    step, task, _ = episode
    path="test_names.py"
    (task/"B"/path).write_text("class A:\n    def test_same(self): pass\nclass B:\n    def test_same(self): pass\n")
    args={"path":path,"new_string":"pass\n"}
    seen=step(*[("edit_file",args | entry) for entry in (
        {"old_string":"class A:", "insert_before":"A"},{},{"insert_before":"nowhere"},{"insert_before":"test_same"},
        {"path":"lib/solver.py","insert_before":"f"})])
    assert all("exactly one" in x for x in seen[:2])
    assert "0 declarations" in seen[2] and "2 declarations" in seen[3] and "outside" in seen[4]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
