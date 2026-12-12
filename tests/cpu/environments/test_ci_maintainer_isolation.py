import json
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from types import SimpleNamespace

import pytest
from openai import OpenAI

from ci_maintainer import environment as maintainer
from ci_maintainer.environment import MaintainerEnvironment

needs_root = pytest.mark.skipif(os.geteuid() != 0, reason="session UIDs apply to a privileged Linux worker")


@pytest.fixture
def environment(tmp_path):
    task = tmp_path / "tasks/demo"
    (task / "B").mkdir(parents=True)
    (task / "B/lib.py").write_text("value = 1\n")
    (task / "activate").touch()
    (task / "env").symlink_to(sys.prefix, target_is_directory=True)
    for path in (tmp_path, *tmp_path.parents[:2]):
        path.chmod(0o755)
    env = MaintainerEnvironment(tasks_root=str(task.parent), code_timeout=8, sandbox_backend="local")
    try:
        yield env
    finally:
        env.close()


def test_session_and_grader_have_only_loopback_while_model_client_stays_online(environment, tmp_path):
    task = tmp_path / "tasks/demo"
    (task / "task.json").write_text("{}")
    (task / "base-outcomes.json").write_text("{}")
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1/models").write_text('{"object":"list","data":[{"id":"local-model","object":"model"}]}')
    with HTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=tmp_path)) as endpoint:
        port = endpoint.server_port
        code = f"""import errno
import os
import socket

def test_network():
    assert not any(key.lower() in ('http_proxy', 'https_proxy', 'all_proxy') for key in os.environ)
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    assert os.environ['AWS_EC2_METADATA_DISABLED'] == 'true'
    assert [name for _, name in socket.if_nameindex()] == ['lo']
    for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
        with socket.socket(type=kind) as outside:
            outside.settimeout(1)
            assert outside.connect_ex(('192.0.2.1', 9)) == errno.ENETUNREACH
    with socket.socket() as host:
        assert host.connect_ex(('127.0.0.1', {port})) == errno.ECONNREFUSED
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen()
        with socket.create_connection(server.getsockname(), timeout=2) as client, server.accept()[0] as peer:
            client.sendall(b'local')
            assert peer.recv(5) == b'local'
"""
        with environment._open_workspace("demo") as session:
            result = session.run(code + "\ntest_network()", language="python", timeout=5)
            assert result.ok, (result.stdout, result.stderr)
        grade = environment.grade_saved("demo", {"test_network.py": code}, [])
        assert grade["verdict"] == "no catch" and grade["red_at_base"] == []
        endpoint.timeout = 5
        responder = threading.Thread(target=endpoint.handle_request)
        responder.start()
        try:
            with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local-test", max_retries=0, timeout=3) as client:
                assert client.models.list().data[0].id == "local-model"
        finally:
            responder.join()


def test_session_refuses_a_backend_with_unverified_network_access():
    with pytest.raises(ValueError, match="network isolation"):
        MaintainerEnvironment(sandbox_backend="remote", sandbox_url="http://127.0.0.1:1")


@needs_root
def test_concurrent_sessions_are_private_and_have_working_tools(environment):
    a = environment._open_workspace("demo")
    b = environment._open_workspace("demo")
    try:
        uid_a = os.stat(a.workdir).st_uid
        uid_b = os.stat(b.workdir).st_uid
        assert uid_a != uid_b and uid_a > 0 and uid_b > 0
        assert os.stat(a.workdir).st_mode & 0o777 == os.stat(b.workdir).st_mode & 0o777 == 0o700
        test = ("import getpass, json, os, pwd\n"
                "try:\n    pwd.getpwuid(os.getuid()); registered=True\nexcept KeyError:\n    registered=False\n"
                f"print(json.dumps([os.getuid(), registered, getpass.getuser(), os.access({b.workdir!r}+'/lib.py', os.R_OK)]))")
        result = a.run(test, language="python", timeout=8)
        assert result.ok, result.stderr
        uid, has_passwd, user, other_readable = json.loads(result.stdout)
        assert uid == uid_a and has_passwd and user and not other_readable
        a.write_file("test_identity.py", "import getpass\n\ndef test_user():\n    assert getpass.getuser()\n")
        command = ("set -e\ngit init -q\ngit status --short\ngit commit --allow-empty -qm first\n"
                   "git log -1 --format='%an <%ae> | %cn <%ce>'\n"
                   "git config user.name Fixture\ngit config user.email fixture@example.invalid\n"
                   "git commit --allow-empty -qm second\ngit log -1 --format='%an <%ae> | %cn <%ce>'\n"
                   f"{shlex.quote(sys.executable)} -m pytest -p no:cacheprovider -q test_identity.py")
        result = a.run(command, language="bash", timeout=15)
        assert result.ok and "1 passed" in result.stdout, (result.stdout, result.stderr)
        assert "CI Maintainer <ci@example.invalid> | CI Maintainer <ci@example.invalid>" in result.stdout
        assert "Fixture <fixture@example.invalid> | Fixture <fixture@example.invalid>" in result.stdout
    finally:
        a.close()
        b.close()


@needs_root
def test_uid_lease_is_shared_between_workers_and_released(monkeypatch, tmp_path):
    leases = tmp_path / "leases"
    monkeypatch.setattr(maintainer, "UID_LEASES", leases)
    program = ("import sys\nfrom pathlib import Path\nfrom ci_maintainer import environment as m\n"
               "m.UID_LEASES = Path(sys.argv[1])\nowner, lease = m.lease_uid()\nprint(owner.uid)\nlease.close()\n")

    def in_worker():
        return int(subprocess.check_output([sys.executable, "-B", "-c", program, str(leases)]))

    owner, lease = maintainer.lease_uid()
    try:
        assert in_worker() != owner.uid
    finally:
        lease.close()
    assert in_worker() == owner.uid


def test_leased_uid_gets_one_passwd_entry_and_stays_leasable(monkeypatch, tmp_path):
    passwd = tmp_path / "passwd"
    passwd.write_text("root:x:0:0:root:/root:/bin/bash\n")
    monkeypatch.setattr(maintainer, "UID_LEASES", tmp_path / "leases")
    monkeypatch.setattr(maintainer, "PASSWD", passwd)
    monkeypatch.setattr(maintainer.pwd, "getpwall", lambda: [SimpleNamespace(pw_name=f[0], pw_uid=int(f[2]))
                                                           for f in (s.split(":") for s in passwd.read_text().splitlines())])
    owner, lease = maintainer.lease_uid()
    lease.close()
    entry = f"ci-{owner.uid}:x:{owner.uid}:{owner.uid}::/nonexistent:/usr/sbin/nologin"
    assert passwd.read_text().splitlines()[1:] == [entry]
    again, lease = maintainer.lease_uid()
    lease.close()
    assert again.uid == owner.uid and passwd.read_text().splitlines()[1:] == [entry]


@needs_root
def test_session_processes_end_before_snapshot_and_on_close(environment, monkeypatch):
    a = environment._open_workspace("demo")
    b = environment._open_workspace("demo")

    def child(session):
        result = session.run("import subprocess\nprint(subprocess.Popen(['sleep','40'], start_new_session=True,"
                             "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)",
                             language="python", timeout=5)
        assert result.ok, result.stderr
        return os.pidfd_open(int(result.stdout.strip()))

    def exited(fd):
        watch = select.poll()
        watch.register(fd, select.POLLIN)
        return bool(watch.poll(0))

    fds = []
    try:
        fds.extend([child(a), child(b)])
        assert not any(exited(fd) for fd in fds)

        def snapshot(session, spec, timeout):
            assert exited(fds[0]) and not exited(fds[1])
            return {"verdict": "no change", "score": 0.0}

        monkeypatch.setattr(environment, "_run_grader", snapshot)
        assert environment._grade(a, "demo", [], {})["verdict"] == "no change"
        b.close()
        assert exited(fds[1])
    finally:
        for fd in fds:
            if not exited(fd):
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            os.close(fd)
        a.close()
        b.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
