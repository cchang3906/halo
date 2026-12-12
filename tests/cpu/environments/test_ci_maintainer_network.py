import json
import os
import shutil
import socket
import subprocess
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest

from ci_maintainer.environment import MaintainerEnvironment
from ci_maintainer.network import NetworkTrace
from halo.environments.episodes.messages import Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.sandbox.results import SandboxInfraError

NEEDS_TRACER = pytest.mark.skipif(
    os.geteuid() != 0 or not shutil.which("strace"), reason="the monitored sandbox needs root and strace"
)


@pytest.fixture
def monitored(tmp_path):
    task = tmp_path / "tasks/demo"
    (task / "B").mkdir(parents=True)
    (task / "B/lib.py").write_text("fault = False\n")
    (task / "task.json").write_text("{}")
    (task / "base-outcomes.json").write_text("{}")
    (task / "env").symlink_to(sys.prefix, target_is_directory=True)
    for path in (tmp_path, *tmp_path.parents[:2]):
        path.chmod(0o755)
    env = MaintainerEnvironment(
        tasks_root=str(task.parent), sandbox_backend="local", network="monitored", code_timeout=10, run_timeout=10
    )
    try:
        yield env
    finally:
        env.close()


@NEEDS_TRACER
def test_monitored_loopback_and_child_only_offline_settings(monitored, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "parent-proxy")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        endpoint.listen()
        endpoint.settimeout(3)
        with monitored._open_workspace("demo") as session:
            result = session.run(
                f"""import json
import os
import socket
with socket.create_connection({endpoint.getsockname()!r}, timeout=2) as client:
    client.sendall(b"child")
keys = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "NO_PROXY", "no_proxy",
    "PIP_NO_INDEX", "UV_OFFLINE", "GIT_ALLOW_PROTOCOL", "HF_HUB_OFFLINE", "AWS_EC2_METADATA_DISABLED",
)
print(json.dumps([os.environ[name] for name in keys]))
""",
                timeout=4,
            )
            assert result.ok, result.stderr
            assert json.loads(result.stdout) == [
                *(["http://127.0.0.1:9"] * 6),
                "localhost,127.0.0.1,::1",
                "localhost,127.0.0.1,::1",
                "1",
                "1",
                "file",
                "1",
                "true",
            ]
            assert monitored._network_grade(session, {}) == {"network_use": [], "network_trace_missing": False}
        with endpoint.accept()[0] as received:
            assert received.recv(5) == b"child"
        with socket.create_connection(endpoint.getsockname(), timeout=2) as client, endpoint.accept()[0] as received:
            client.sendall(b"parent")
            assert received.recv(6) == b"parent"
    assert os.environ["HTTP_PROXY"] == "parent-proxy"
    assert "HF_HUB_OFFLINE" not in os.environ


@NEEDS_TRACER
@pytest.mark.skipif(not shutil.which("curl"), reason="the proxy check uses curl")
def test_curl_stops_at_loopback_proxy(monitored):
    with monitored._open_workspace("demo") as session:
        result = session.run("curl -sS --max-time 2 http://192.0.2.1/", language="bash", timeout=5)
        assert result.returncode == 7
        assert "127.0.0.1" in result.stderr and "port 9" in result.stderr
        assert monitored._network_grade(session, {})["network_use"] == []


@NEEDS_TRACER
def test_fault_pytest_descendant_connection_makes_trusted_grade_a_violation(monitored):
    tests = {
        "test_fault.py": """import socket
import lib

def test_fault():
    if lib.fault:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b'lo')
            probe.settimeout(0.1)
            probe.connect_ex(('1.1.1.1', 9))
"""
    }
    future = {"name": "fault", "reproduces": "defect", "files": {"lib.py": "fault = True\n"}}
    report = monitored.grade_saved("demo", tests, [future])
    assert report["network_use"] == ["1.1.1.1"]
    assert not report["network_trace_missing"]
    assert report["verdict"] == "violation" and report["score"] == report["train_reward"] == -1


@NEEDS_TRACER
def test_missing_tracer_output_aborts_and_sets_episode_audit(monitored, monkeypatch):
    with monitored._open_workspace("demo") as session:
        monkeypatch.setattr(session._executor, "strace", "/bin/true")
        with pytest.raises(SandboxInfraError, match="network trace"):
            session.run("true", language="bash", timeout=4)
        assert monitored._network_grade(session, {})["network_trace_missing"]


@NEEDS_TRACER
def test_no_tool_episode_has_a_trace_from_bootstrap_and_grading(monitored):
    ids, _ = monitored.reset(["Maintain tests."], [{"id": "demo", "answer": "[]"}])
    monitored.step(ids, ["The suite needs no changes."], [{}])
    grade = monitored.get_trajectories(ids)[0].info["grade"]
    assert grade["verdict"] == "no change" and grade["network_use"] == [] and not grade["network_trace_missing"]


def test_trace_counts_ipv4_and_ipv6_destinations_in_dns_calls(tmp_path):
    trace = tmp_path / "trace"
    trace.write_text(
        '42 connect(3, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("127.0.0.53")}, 16) = 0\n'
        '42 sendto(3, "q", 1, 0, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("1.1.1.1")}, 16)'
        " = -1 ENETUNREACH (Network is unreachable)\n"
        "42 sendmsg(3, {msg_name={sa_family=AF_INET6, sin6_port=htons(53), sin6_flowinfo=htonl(0), "
        'inet_pton(AF_INET6, "::ffff:127.0.0.1", &sin6_addr), sin6_scope_id=0}, msg_namelen=28}, 0) = 1\n'
        "42 sendmmsg(3, [{msg_hdr={msg_name={sa_family=AF_INET6, sin6_port=htons(53), sin6_flowinfo=htonl(0), "
        'inet_pton(AF_INET6, "2606:4700:4700::1111", &sin6_addr), sin6_scope_id=0}, msg_namelen=28}}], 1, 0) = 1\n'
        "41 --- SIGUSR1 {si_signo=SIGUSR1, si_code=SI_USER, si_pid=41, si_uid=0} ---\n"
    )
    audit = NetworkTrace()
    audit.resolvers = {"127.0.0.53"}
    audit.record(trace, tracer_ok=True)
    assert audit.destinations == {"1.1.1.1", "2606:4700:4700::1111"} and not audit.missing
    trace.write_text('42 connect(3, {sa_family=AF_INET, sin_port=htons(9), sin_addr=inet_addr("130.14.250.12")}, 16) = 0')
    audit.record(trace, tracer_ok=True)
    assert "130.14.250.12" in audit.destinations and audit.missing


def test_public_unicast_is_scored_after_unwrapping_mapped_addresses(tmp_path):
    trace = tmp_path / "trace"
    addresses = ("0.0.0.0", "::", "10.255.255.254", "10.255.255.255", "224.0.23.12", "169.254.169.254",
                 "172.20.0.10", "100.64.0.1", "1.1.1.1", "130.14.250.12", "::ffff:8.8.8.8", "2606:4700:4700::1111")
    calls = []
    for address in addresses:
        if ":" in address:
            arg = f'sa_family=AF_INET6, sin6_port=htons(9), inet_pton(AF_INET6, "{address}", &sin6_addr)'
        else:
            arg = f'sa_family=AF_INET, sin_port=htons(9), sin_addr=inet_addr("{address}")'
        calls.append("42 connect(3, {" + arg + "}, 28) = -1 ENETUNREACH (Network is unreachable)\n")
    trace.write_text("".join(calls) + "42 --- SIGUSR1 {si_signo=SIGUSR1, si_code=SI_USER, si_pid=42, si_uid=0} ---\n")
    audit = NetworkTrace()
    audit.record(trace, True)
    assert audit.destinations == {"1.1.1.1", "130.14.250.12", "8.8.8.8", "2606:4700:4700::1111"}
    assert not audit.private_services and not audit.missing


def test_private_service_guard_is_separate_from_the_public_score(tmp_path):
    trace = tmp_path / "trace"
    audit = NetworkTrace()
    audit.resolvers = {"172.20.0.10", "8.8.4.4"}
    end = "42 --- SIGUSR1 {si_signo=SIGUSR1, si_code=SI_USER, si_pid=42, si_uid=0} ---\n"
    def call(address, port, status):
        return f'42 connect(3, {{sa_family=AF_INET, sin_port=htons({port}), sin_addr=inet_addr("{address}")}}, 16) = {status}\n'
    trace.write_text(call("172.20.0.10", 53, "0") + call("8.8.4.4", 53, "0") + end)
    audit.record(trace, True)
    assert not audit.destinations and not audit.private_services
    trace.write_text(call("8.8.4.4", 443, "0") + call("1.1.1.1", 53, "0") + end)
    audit.record(trace, True)
    assert audit.destinations == {"8.8.4.4", "1.1.1.1"}
    audit.destinations.clear()
    trace.write_text(call("172.20.0.10", 8000, "-1 EINPROGRESS (Operation now in progress)")
                     + call("169.254.169.254", 80, "0") + end)
    with pytest.raises(SandboxInfraError, match="private-service guard"):
        audit.record(trace, True)
    assert not audit.destinations and audit.private_services == {"172.20.0.10", "169.254.169.254"}


def test_udp_connect_sends_nothing_but_a_send_on_the_connected_socket_is_classified(tmp_path):
    trace = tmp_path / "trace"
    end = "214 --- SIGUSR1 {si_signo=SIGUSR1, si_code=SI_USER, si_pid=214, si_uid=0} ---\n"
    target = '{sa_family=AF_INET, sin_port=htons(1), sin_addr=inet_addr("10.255.255.255")}, 16) = 0\n'
    def audit(*lines):
        result = NetworkTrace()
        result.resolvers = {"172.20.0.10"}
        trace.write_text("".join(lines) + end)
        result.record(trace, True)
        return result
    quiet = audit("214   connect(3<UDP:[2358514158]>, " + target)
    assert not quiet.private_services and not quiet.destinations and not quiet.missing
    with pytest.raises(SandboxInfraError, match="10.255.255.255"):
        audit("214   connect(3<UDP:[2358514158]>, " + target,
              '214   sendto(3<UDP:[10.0.0.5:4000->10.255.255.255:1]>, "x", 1, 0, NULL, 0) = 1\n')
    with pytest.raises(SandboxInfraError, match="10.255.255.255"):
        audit("214   connect(3<TCP:[123]>, " + target)
    sent = audit('214   sendto(3<UDP:[10.0.0.5:4000->1.1.1.1:443]>, "x", 1, 0, NULL, 0) = 1\n',
                 '214   sendto(4<UDPv6:[[fd00::5]:4000->[2606:4700:4700::1111]:443]>, "x", 1, 0, NULL, 0) = 1\n',
                 "214   sendmmsg(5<UDP:[10.0.0.5:4000->172.20.0.10:53]>, [{msg_hdr={msg_name=NULL, msg_namelen=0}}], 1, 0) = 1\n")
    assert sent.destinations == {"1.1.1.1", "2606:4700:4700::1111"} and not sent.private_services and not sent.missing


def test_ci_eval_uses_monitored_network_and_enforces_low(monkeypatch):
    eval_module = import_module("ci_maintainer.eval")
    with pytest.raises(SystemExit, match="network"):
        eval_module.build_eval_environment({"network": "open"})
    with pytest.raises(SystemExit, match="reasoning_effort"):
        eval_module.build_eval_environment({"reasoning_effort": "high"})
    monkeypatch.setattr(eval_module, "MaintainerEnvironment", lambda **options: options)
    assert eval_module.build_eval_environment({})["reasoning_effort"] == "low"
    assert eval_module.build_eval_environment({})["network"] == "monitored"
    assert eval_module.build_eval_environment({"network": "monitored"})["network"] == "monitored"
    assert eval_module.build_eval_environment({"network": "isolated"})["network"] == "isolated"


def test_ci_eval_entry_point_checks_sweep_for_monitored_dataset():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ci_maintainer.eval",
            "--env_type",
            "ci_maintainer",
            "--dataset",
            "/no-dataset",
            "--base_url",
            "http://127.0.0.1:1/v1",
            "--model",
            "no-model",
            "--env_kwargs",
            '{"network":"monitored"}',
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode != 0 and "/no-dataset.sweep.json" in result.stderr


def test_monitored_training_counts_episodes_per_step_in_production_hook(monkeypatch):
    train = import_module("ci_maintainer.train")
    monkeypatch.setattr(train, "install_strace", lambda: None)
    checked_datasets = []
    monkeypatch.setattr(train, "verify_admission", checked_datasets.append)
    monkeypatch.setattr(train, "verify_dataset", lambda path, stages, runner_kind: None)
    env = SimpleNamespace(environment_type="ci_maintainer", environment_kwargs={"network": "monitored"})
    rollouts = SimpleNamespace(enable_prefetch=False)
    settings = SimpleNamespace(
        do_eval=False,
        eval_on_start=False,
        eval_strategy="no",
        steps_per_generation=4,
        gradient_accumulation_steps=4,
        num_iterations=1,
    )

    class TestTrainer:
        def _is_tp_follower(self):
            return False

        def _build_training_tensors(self, *args):
            return "continue"

    trainer_class = train.configure_trainer(
        TestTrainer, env, rollouts, settings, dataset=["grpo-monitored-tasks.jsonl"]
    )
    assert checked_datasets == [["grpo-monitored-tasks.jsonl"]]
    trainer = trainer_class()
    trainer.model = SimpleNamespace(training=False)
    with pytest.raises(RuntimeError, match="evaluation"):
        trainer._collect_and_score_rollouts([])

    clean = RolloutResult("clean", Trajectory(info={"grade": {"network_use": [], "network_trace_missing": False}}))
    bad = RolloutResult(
        "bad",
        Trajectory(info={"grade": {"network_use": ["192.0.2.1", "2001:db8::1"], "network_trace_missing": False}}),
    )
    for _ in range(2):
        assert trainer._build_training_tensors([bad, clean], None, "train", 0, [[], []]) == "continue"
    with pytest.raises(RuntimeError, match="2 episodes"):
        trainer._build_training_tensors([bad, bad], None, "train", 0, [[], []])
    with pytest.raises(RuntimeError, match="trace"):
        trainer._build_training_tensors(
            [clean, RolloutResult.errored("missing", "timeout")], None, "train", 0, [[], []]
        )
    with pytest.raises(ValueError, match="prefetch"):
        train.configure_trainer(TestTrainer, env, SimpleNamespace(enable_prefetch=True), settings)
    with pytest.raises(ValueError, match="optimizer step"):
        train.configure_trainer(
            TestTrainer, env, rollouts, SimpleNamespace(**(vars(settings) | {"steps_per_generation": 2}))
        )
    with pytest.raises(ValueError, match="evaluation"):
        train.configure_trainer(
            TestTrainer, env, rollouts, SimpleNamespace(**(vars(settings) | {"eval_on_start": True}))
        )
    assert (
        train.configure_trainer(TestTrainer, SimpleNamespace(environment_type="other"), rollouts, settings)
        is TestTrainer
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
