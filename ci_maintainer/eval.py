import json
from ci_maintainer.environment import MaintainerEnvironment
from halo.environments.registry import register_environment
from scripts.environments.inference.eval_env import configure_cli_logging, parse_args, run_generic_env_eval
from ci_maintainer.sweep_admission import verify_dataset


def build_eval_environment(config):
    if config.get("network", "isolated") != "isolated":
        raise SystemExit("CI maintainer evaluation requires network=isolated")
    if (config.get("sandbox_backend") or "local").lower() != "local":
        raise SystemExit("CI maintainer evaluation requires the local sandbox with unshare --net")
    if config.get("reasoning_effort", "low") != "low":
        raise SystemExit("CI maintainer evaluation requires reasoning_effort=low")
    return MaintainerEnvironment(**dict(config, sandbox_backend="local", reasoning_effort="low"))


def main():
    register_environment("ci_maintainer", build_eval_environment, override=True)
    configure_cli_logging()
    args = parse_args()
    if json.loads(args.env_kwargs).get('network', 'isolated') != 'isolated':
        raise SystemExit('CI maintainer evaluation requires network=isolated')
    verify_dataset(args.dataset, {'grpo', 'check', 'final'})
    run_generic_env_eval(args)


if __name__ == "__main__":
    main()
