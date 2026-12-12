from collections import Counter
from types import SimpleNamespace

import pytest

from ci_maintainer import choice_report, choice_split, replay_suite, sft_rows
from ci_maintainer.train import ChoiceSampler
from ci_maintainer.train import CostCheckpoint


def test_cost_checkpoint_stops_after_second_optimizer_step(tmp_path, monkeypatch):
    import json

    callback = CostCheckpoint()
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=0, is_world_process_zero=True)
    ctrl = SimpleNamespace(should_save=False, should_training_stop=False)
    ticks = iter([0, 37, 37, 82])
    monkeypatch.setattr('ci_maintainer.train.time.monotonic', lambda: next(ticks))
    for step in (1, 2):
        callback.on_step_begin(args, state, ctrl)
        state.global_step = step
        callback.on_step_end(args, state, ctrl)
        assert ctrl.should_training_stop == ctrl.should_save == (step == 2)
    assert json.loads((tmp_path/'cost-check.json').read_text()) == [
        {'step': 1, 'seconds': 37}, {'step': 2, 'seconds': 45}]
    monkeypatch.delenv('CI_MAINTAINER_APPROVED_RESUME', raising=False)
    with pytest.raises(ValueError, match='requires approval'):
        callback.on_train_begin(args, state, ctrl)
    monkeypatch.setenv('CI_MAINTAINER_APPROVED_RESUME', '1')
    callback.on_train_begin(args, state, ctrl)


def test_sft_validation_is_by_repository_before_sampling_and_excludes_grpo_repositories():
    labels, rows = [], []
    types = (("a", ["catch"]), ("b", ["catch", "speed"]), ("c", ["no edit"]))
    for prefix, actions in types:
        for number in range(5):
            for suffix in ("x", "y"):
                task = f"{prefix}-{number}-{suffix}"
                repo = f"org/{prefix}{number}"
                labels.append(dict(id=task, repo=repo, group="sft", held_out=False, verified_speed="speed" in actions,
                                   category={"a": "needs_test", "b": "speed", "c": "covered"}[prefix]))
                rows.append(dict(id=task, repo=repo, actions=actions))
    labels.append(dict(id="later", repo="ORG/A0", group="grpo", held_out=False))
    rows.extend([dict(rows[10], actions=["catch"])])
    train, validation = sft_rows.supervised_splits(rows, labels, 13)
    assert (train, validation) == sft_rows.supervised_splits(list(reversed(rows)), labels, 13)
    kinds = Counter(choice_split.choice_kind(sft_rows.action_category(r)) for r in train)
    assert kinds["needs_test"] == kinds["covered"]
    assert {r["repo"] for r in validation}.isdisjoint({r["repo"] for r in train} | {"org/a0"})
    assert {choice_split.choice_kind(sft_rows.action_category(r)) for r in validation} == set(choice_split.CHOICE_KINDS)
    assert len(validation) == len({(r["id"], tuple(r["actions"])) for r in validation})
    assert set(r["id"] for r in rows) == set(r["id"] for r in train + validation)


def test_grpo_preserves_rollout_groups_and_balances_each_two_prompt_draws():
    categories = ["needs_test"] * 42 + ["speed"] * 10 + ["covered"] * 14
    geometry = SimpleNamespace(mini_repeat_count=8, batch_size=4, repeat_count=2)
    sampler = ChoiceSampler(categories, geometry, 0)
    def draw():
        full = list(sampler)
        assert len(full) == len(sampler)
        prompts = []
        for start in range(0, len(full), 64):
            assert full[start:start+32] == full[start+32:start+64]
            for offset in range(start, start+32, 8):
                assert len(set(full[offset:offset+8])) == 1
                prompts.append(full[offset])
        return prompts
    first = draw()
    assert Counter(choice_split.choice_kind(categories[i]) for i in first) == {kind: 52 for kind in choice_split.CHOICE_KINDS}
    for i in range(0, len(first), 2):
        assert {choice_split.choice_kind(categories[j]) for j in first[i:i+2]} == set(choice_split.CHOICE_KINDS)
    assert set(first) == set(range(66))
    assert first != draw()
    sampler.set_epoch(0)
    assert draw() == first
    with pytest.raises(ValueError, match="both task kinds"):
        choice_split.balanced_order(["speed"], 0)


def test_readonly_environment_requires_actual_readonly_mount_and_nonroot(monkeypatch, tmp_path):
    monkeypatch.setattr(replay_suite.os, "geteuid", lambda: 65534)
    monkeypatch.setattr(replay_suite.os, "statvfs", lambda path: SimpleNamespace(f_flag=0))
    replay_suite.check_runtime(tmp_path, {})
    with pytest.raises(ValueError, match="read-only"):
        replay_suite.check_runtime(tmp_path, {"requires_readonly_environment": True})
    monkeypatch.setattr(replay_suite.os, "statvfs", lambda path: SimpleNamespace(f_flag=replay_suite.os.ST_RDONLY))
    replay_suite.check_runtime(tmp_path, {"requires_readonly_environment": True})
    monkeypatch.setattr(replay_suite.os, "geteuid", lambda: 0)
    with pytest.raises(ValueError, match="unprivileged"):
        replay_suite.check_runtime(tmp_path, {"requires_readonly_environment": True})


def test_blind_stop_is_unpaid_and_sealed_speed_is_unavailable_for_development():
    assert not choice_report.paid("covered", {"verdict": "covered", "train_reward": 0, "reviewed_cover": False})
    for task in choice_split.SEALED_CHECK_SPEED:
        assert not choice_split.runnable_in_group(task, "check")


def test_choice_score_weights_prs_equally_and_exposes_missing_sessions():
    labels = {t: {"category": k, "verified_for_assigned_category": True}
              for t, k in (("a", "needs_test"), ("b", "needs_test"), ("c", "covered"), ("d", "speed"))}
    catch = {"verdict": "catch", "clean_caught": {"P": True}}
    blind = {"verdict": "covered", "reviewed_cover": False}
    speed = {"verdict": "no catch", "speed": 1,
             "guards": [{"target": "test_a.py", "lost": [], "reason": None, "seconds_before": 5, "seconds_after": 1}]}
    scores = choice_report.choice_scores({"a": [catch, catch], "b": [blind], "c": [blind], "d": [speed, None]}, labels)
    assert scores["needs_test"]["success"] == pytest.approx(1 / 3)
    assert scores["needs_test"]["unscored_sessions"] == 1 and "speed" not in scores
    assert scores["covered"]["success"] == 0
    assert scores["macro_success"] == pytest.approx(1 / 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
