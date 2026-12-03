import json
import os
import sys

import pytest

from ci_maintainer.environment import MaintainerEnvironment
from halo.environments.episodes.episode_keys import SANDBOX_FAULT_KEY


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
    env = MaintainerEnvironment(tasks_root=str(tasks), code_timeout=2, sandbox_backend="local")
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
    refused, source = step(
        ("write_file", {"path": "test_alias.py", "content": "changed\n"}),
        ("read_file", {"path": "lib/solver.py"}),
    )
    assert "link" in refused.lower() and source == "original\n"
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
