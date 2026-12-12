import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __package__:
    from .protocol import MOUNT, OUTPUT, digest, write_json
else:
    from protocol import MOUNT, OUTPUT, digest, write_json


def recorded_bundle(plan, work):
    for name, expected in plan["files"].items():
        if digest(MOUNT / name) != expected:
            raise ValueError(f"private input digest mismatch: {name}")
    checkout = work / "source"
    subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "-b", "work",
                    str(MOUNT / "repo.bundle"), str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "checkout", "-q", "--detach", plan["commit"]], check=True)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"]).decode().strip()
    if actual != plan["commit"]:
        raise ValueError("the mounted bundle disagrees with the committed runtime")
    if "admission_commit" in plan:
        admission = plan["admission_commit"]
        if admission != plan["sweep"]["commit"] or admission not in plan["sweep"]["commits"]:
            raise ValueError("the plan differs from the frozen admission")
        subprocess.run(["git", "-C", str(checkout), "merge-base", "--is-ancestor", admission, actual], check=True)
    return checkout


def prepare_visible(plan, code, *, require_all=True, mount=None, output=None, public=None):
    mount = mount or MOUNT
    output = output or OUTPUT
    public = public or Path(tempfile.mkdtemp(prefix="ci-trial-visible-", dir="/var/tmp"))
    public.chmod(0o755)
    os.umask(0o022)
    tools = public / "build-tools"
    tools.mkdir()
    for name in ("convert_case.py", "guards.py", "replay_suite.py"):
        shutil.copyfile(code / "ci_maintainer" / name, tools / name)
    shutil.copyfile(Path(shutil.which("uv")).resolve(), tools / "uv")
    (tools / "uv").chmod(0o755)
    tasks = public / "tasks"
    tasks.mkdir()
    scratch = public / "build"
    scratch.mkdir()
    builder = 59021
    for name in ("home", "cache", "runtimes", "sources"):
        path = scratch / name
        path.mkdir()
        os.chown(path, builder, builder)
    builder_env = {
        "PATH": os.pathsep.join([str(tools), str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin"]),
        "HOME": str(scratch / "home"), "UV_CACHE_DIR": str(scratch / "cache"),
        "UV_PYTHON_INSTALL_DIR": str(scratch / "home/uv-python"),
        "TZ": "UTC", "LANG": "C.UTF-8", "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    rebuild = ("from pathlib import Path; import sys;"
               "sys.path.insert(0, sys.argv[1]); from convert_case import rebuild;"
               "rebuild(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])")

    def build(key):
        task = tasks / key
        task.mkdir()
        tar = mount / f"tasks/{key}.tgz"
        with (output / "build" / (key + ".log")).open("wb") as log:
            subprocess.run(["tar", "--no-same-owner", "-xzf", str(tar), "-C", str(task)], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(["chmod", "-R", "a+rX", str(task)], check=True)
            src = scratch / "sources" / key
            shutil.copytree(task / "B", src / "B", symlinks=True)
            for name in ("lock.txt", "task.json", ".python-version"):
                shutil.copy2(task / name, src / name)
            subprocess.run(["chown", "-Rh", f"{builder}:{builder}", str(src)], check=True)
            runtime = scratch / "runtimes" / key
            version = (task / ".python-version").read_text().strip()
            command = [sys.executable, "-B", "-c", rebuild, str(tools), str(src), str(runtime), version]
            subprocess.run(["setpriv", f"--reuid={builder}", f"--regid={builder}", "--clear-groups",
                            "--no-new-privs", *command], cwd=src, env=builder_env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=True)
            subprocess.run(["chmod", "-R", "a+rX", str(runtime)], check=True)
            (task / "env").symlink_to(runtime, target_is_directory=True)

    (output / "build").mkdir(exist_ok=True)
    keys = list(dict.fromkeys(task["id"] for task in plan["tasks"]))
    failures = {}
    with ThreadPoolExecutor(6) as pool:
        pending = {pool.submit(build, key): key for key in keys}
        for task in as_completed(pending):
            try:
                task.result()
            except Exception as error:
                failures[pending[task]] = type(error).__name__
    os.umask(0o077)
    write_json(output / "setup.json", {"expected": len(keys), "built": len(keys) - len(failures), "failed": failures})
    if failures and require_all:
        raise RuntimeError(f"{len(failures)} frozen project environments failed to build")
    sys.stderr.write(f"Prepared {len(keys) - len(failures)} of {len(keys)} frozen project environments\n")
    return tasks


def main():
    plan = json.loads((MOUNT / "plan.json").read_bytes())
    OUTPUT.mkdir(exist_ok=True)
    try:
        work = Path(tempfile.mkdtemp(prefix="ci-trial-", dir="/root"))
        checkout = recorded_bundle(plan, work)
        sys.path.insert(0, str(checkout))
        os.chdir(checkout)
        from ci_maintainer.network import install_strace
        install_strace()
        tasks = prepare_visible(plan, checkout)
        from runner import run_trial

        run_trial(plan, tasks)
    finally:
        (OUTPUT / "controller.done").write_text("controller exited\n", encoding="utf-8")


if __name__ == "__main__":
    main()
