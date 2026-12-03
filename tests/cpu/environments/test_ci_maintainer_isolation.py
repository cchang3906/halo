import json
import os
import select
import shlex
import signal
import subprocess
import sys

import pytest

from ci_maintainer import environment as maintainer
from ci_maintainer.environment import MaintainerEnvironment

pytestmark = pytest.mark.skipif(os.geteuid() != 0, reason="session UIDs apply to a privileged Linux worker")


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
        assert uid == uid_a and not has_passwd and user and not other_readable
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
