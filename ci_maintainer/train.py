from functools import partial

from ci_maintainer import environment  # noqa: F401
from ci_maintainer.monitored_baseline import verify_admission
from ci_maintainer.network import install_strace
from halo.trainers.metrics.world_metrics import WorldMetrics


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
    if env_config.environment_type != "ci_maintainer" or env_config.environment_kwargs.get("network") != "monitored":
        return base_trainer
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
    install_strace()

    class MonitoredMaintainerTrainer(MonitoredNetworkSteps, base_trainer):
        pass

    return MonitoredMaintainerTrainer


if __name__ == "__main__":
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo.environmental import main

    with_distributed_teardown(partial(main, configure_trainer=configure_trainer))()
