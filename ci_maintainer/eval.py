import json
from ci_maintainer.environment import MaintainerEnvironment
from ci_maintainer.network import install_strace
from halo.environments.registry import register_environment
from scripts.environments.inference.eval_env import configure_cli_logging, parse_args, run_generic_env_eval
from ci_maintainer.sweep_admission import verify_dataset


def build_eval_environment(config):
    network = config.get("network", "monitored")
    if network not in ("monitored", "isolated"):
        raise SystemExit("CI maintainer evaluation requires monitored or isolated network")
    if (config.get("sandbox_backend") or "local").lower() != "local":
        raise SystemExit("CI maintainer evaluation requires the local sandbox")
    if config.get("reasoning_effort", "low") != "low":
        raise SystemExit("CI maintainer evaluation requires reasoning_effort=low")
    return MaintainerEnvironment(**dict(config, network=network, sandbox_backend="local", reasoning_effort="low"))


def main():
    register_environment("ci_maintainer", build_eval_environment, override=True)
    configure_cli_logging()
    args = parse_args()
    network = json.loads(args.env_kwargs).get('network', 'monitored')
    verify_dataset(args.dataset, {'grpo', 'check', 'final'}, network=network)
    if network == 'monitored':
        install_strace()
    run_generic_env_eval(args)


if __name__ == "__main__":
    main()
