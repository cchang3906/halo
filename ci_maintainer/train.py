import json
import os
import time
from functools import partial
from pathlib import Path
from transformers import TrainerCallback
from trl.trainer.utils import RepeatSampler

from ci_maintainer import environment  # noqa: F401
from ci_maintainer.choice_split import balanced_order, read_rows, runnable_in_group
from ci_maintainer.monitored_baseline import verify_admission
from ci_maintainer.network import install_strace
from ci_maintainer.sweep_admission import verify_dataset
from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.trainers.metrics.world_metrics import WorldMetrics


class ChoiceSampler:
    def __init__(self, categories, geometry, seed):
        self.categories = categories
        self.geometry = geometry
        self.seed = seed
        self.epoch = 0
        self.order = balanced_order(categories, seed, geometry.batch_size)
        self.repeats = RepeatSampler(self.order, geometry.mini_repeat_count, geometry.batch_size,
                                     geometry.repeat_count, shuffle=False)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.repeats)

    def __iter__(self):
        order = balanced_order(self.categories, self.seed + self.epoch, self.geometry.batch_size)
        self.epoch += 1
        return (order[i] for i in self.repeats)


class CostCheckpoint(TrainerCallback):
    def __init__(self):
        self.seconds = []

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step >= 2 and os.environ.get('CI_MAINTAINER_APPROVED_RESUME') != '1':
            raise ValueError('the two-step cost checkpoint requires approval to resume')

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step < 2:
            self.start = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step <= 2:
            self.seconds.append({'step': state.global_step, 'seconds': round(time.monotonic() - self.start, 2)})
            if state.is_world_process_zero:
                path = Path(args.output_dir) / 'cost-check.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self.seconds) + '\n')
                print('CI maintainer step timing', self.seconds[-1], flush=True)
        if state.global_step == 2:
            control.should_save = True
            control.should_training_stop = True
        return control


class ChoiceTraining:
    def train(self, *args, **kwargs):
        self.add_callback(CostCheckpoint())
        return super().train(*args, **kwargs)

    def _get_train_sampler(self, dataset=None):
        dataset = self.train_dataset if dataset is None else dataset
        labels = {r["id"]: r for r in read_rows(Path(__file__).parent / "tasks/choice-split.jsonl")}
        ids = list(dataset["id"])
        if len(set(ids)) != len(ids):
            raise ValueError("the GRPO manifest must contain each PR once")
        for task in ids:
            row = labels.get(task, {})
            if (row.get("group") != "grpo" or not row.get("verified_for_assigned_category")
                    or not runnable_in_group(task, "grpo")):
                raise ValueError(f"{task} is outside the verified GRPO group")
        self._verified_speed_ids = {t for t in ids if labels[t]["category"] == "speed"}
        geometry = super()._get_train_sampler(dataset)
        return ChoiceSampler([labels[t]["category"] for t in ids], geometry, self.args.seed)

    def _record_step_diagnostics(self, rollout_results, num_generations, mode, recompute_logps, advantages, loss_mask):
        super()._record_step_diagnostics(rollout_results, num_generations, mode, recompute_logps, advantages, loss_mask)
        if not self._is_tp_follower():
            speed = [result.metrics.get("outcome/speed", 0) for result in rollout_results
                     if result.trajectory is not None and result.counts_toward_baseline
                     and result.trajectory.info[CONTEXT_KEY]["id"] in self._verified_speed_ids]
            if speed:
                self._world_metrics.fraction("choice/speed_on_verified_speed_pr", sum(s > 0 for s in speed), len(speed))

    def _log_headline_rewards(self, gathered_rewards, gathered_valid, num_generations, mode):
        super()._log_headline_rewards(gathered_rewards, gathered_valid, num_generations, mode)
        if num_generations > 1 and gathered_rewards.numel() % num_generations == 0:
            rewards = gathered_rewards.reshape(-1, num_generations)
            valid = gathered_valid.reshape_as(rewards)
            eligible = valid.sum(dim=1) >= 2
            if eligible.any():
                highest = rewards.masked_fill(~valid, -float("inf")).amax(dim=1)
                lowest = rewards.masked_fill(~valid, float("inf")).amin(dim=1)
                self._metrics[mode]["choice/groups_with_different_rewards"].append(
                    (highest[eligible] > lowest[eligible]).float().mean().item())
                self._metrics[mode]["choice/groups_with_two_valid_rollouts"].append(eligible.sum().item())


class MonitoredNetworkSteps:
    def _collect_and_score_rollouts(self, inputs):
        if not self.model.training:
            raise RuntimeError("monitored CI maintainer training requires separate, isolated evaluation")
        return super()._collect_and_score_rollouts(inputs)

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        violations = missing = 0
        if not self._is_tp_follower():
            for result in rollout_results:
                grade = result.trajectory.info.get("grade") if result.trajectory is not None else None
                if (
                    not isinstance(grade, dict)
                    or grade.get("network_trace_missing") is not False
                    or not isinstance(grade.get("network_use"), list)
                ):
                    missing += 1
                elif grade["network_use"]:
                    violations += 1
        metrics = WorldMetrics()
        metrics.sum("violations", violations)
        metrics.sum("missing", missing)
        world = metrics.flush()
        if world["missing"]:
            raise RuntimeError(
                f"CI maintainer optimizer step has {world['missing']:g} episodes without a usable network trace"
            )
        if world["violations"] >= 2:
            raise RuntimeError(
                f"CI maintainer optimizer step has {world['violations']:g} episodes with outbound network use"
            )
        return super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)


def configure_trainer(base_trainer, env_config, async_config, grpo_config, *, dataset=None):
    if env_config.environment_type != "ci_maintainer":
        return base_trainer
    if env_config.environment_kwargs.get("network") != "monitored":
        sources = [dataset] if isinstance(dataset, (str, Path)) else dataset or ()
        for path in map(Path, sources):
            if path.suffix == ".jsonl" and path.is_file():
                held = [r["id"] for r in read_rows(path) if not runnable_in_group(r.get("id"), "grpo")]
                if held:
                    raise ValueError(f"GRPO guard cost hold in {path.name}: {', '.join(held)}")
        if grpo_config is None:
            return base_trainer
        class IsolatedMaintainerTrainer(ChoiceTraining, base_trainer):
            pass
        return IsolatedMaintainerTrainer
    if grpo_config.do_eval or grpo_config.eval_on_start or grpo_config.eval_strategy != "no":
        raise ValueError("monitored CI maintainer training requires separate evaluation with ci_maintainer.eval")
    if async_config.enable_prefetch:
        raise ValueError("monitored CI maintainer training requires enable_prefetch=false")
    if grpo_config.steps_per_generation != grpo_config.gradient_accumulation_steps or grpo_config.num_iterations != 1:
        raise ValueError(
            "monitored CI maintainer training requires one rollout round per optimizer step "
            "(steps_per_generation equals gradient_accumulation_steps and num_iterations=1)"
        )
    verify_admission(dataset)
    verify_dataset(dataset if isinstance(dataset, (str, Path)) else dataset[0], {'grpo'}, runner_kind='hf-job')
    install_strace()

    class MonitoredMaintainerTrainer(MonitoredNetworkSteps, ChoiceTraining, base_trainer):
        pass

    return MonitoredMaintainerTrainer


if __name__ == "__main__":
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo.environmental import main

    with_distributed_teardown(partial(main, configure_trainer=configure_trainer))()
