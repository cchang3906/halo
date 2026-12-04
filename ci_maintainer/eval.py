from ci_maintainer.environment import MaintainerEnvironment
from halo.environments.registry import register_environment
from scripts.environments.inference.eval_env import main as run_environmental_eval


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
    run_environmental_eval()


if __name__ == "__main__":
    main()
