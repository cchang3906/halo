import copy
import fcntl
import grp
import json
import os
import pwd
import shlex
import signal
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from ci_maintainer.grader import GUARD_BUDGET
from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, SANDBOX_FAULT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome
from halo.environments.registry import register_environment
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.local import LocalSession, LocalSubprocessSandbox
from halo.environments.sandbox.modal_sandbox import ModalSandbox
from halo.environments.sandbox.repl import format_sandbox_repl_output, run_code_via_sandbox
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from halo.environments.sandbox.workspace import Owner
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from halo.environments.tools.toolsets import build_session_file_tools

HERE = Path(__file__).resolve().parent
GRADER = (HERE / 'grader.py').read_text(encoding='utf-8')
REPLAY = (HERE / 'replay_suite.py').read_text(encoding='utf-8')
GUARDS = (HERE / 'guards.py').read_text(encoding='utf-8')
MISSES = ('violation', 'no change', 'zero', 'false alarm', 'no catch')
CPU_SECONDS_PER_SECOND = 4
SYSTEM_PROMPT = '''You maintain the tests for a Python repository. Your review starts after a push or pull request passes its CI checks.

Start with any changed files or review area named in the request. Read the relevant code, look at how callers use it, and check what the existing tests actually assert. What could break for a caller while those tests still pass?

Make the smallest worthwhile improvement. You may add or strengthen a test, speed up an existing test while preserving what it checks, or do both. If the tests already cover the relevant behaviour at a reasonable cost, leave the suite alone and briefly explain why.

## Working rules

- Edit only `test_*.py`, `*_test.py`, `conftest.py`, or Python files inside `test/` or `tests/`. The file tool refuses other paths and shell edits to them are undone after each command.
- Preserve existing tests and assertions. You may remove a test you added in this session. Do not delete an existing test file, weaken coverage, skip tests, or mark them xfail.
- Keep tests cheap enough to run on every push. Test performance or input safety when the library makes a promise you can check reliably. Avoid private names, exact error text, and machine-dependent timing thresholds.
- Run the affected tests with `pytest path/to/test_file.py -q`. Every test you add or change must pass on this checkout. Run only the affected tests. Network access is disabled. Do not install packages.

You have {max_turns} turns and {timeout} seconds per command. Each command starts in a fresh shell at the repository root. File-tool paths are relative to that root.

Finish with a short summary of what you checked, what you changed, and the pytest result if you ran it. End with a message without a tool call.'''
BASH = ('Run a shell command with bash in the repository root. `python` is the project\'s environment, with the library\'s '
        'dependencies and pytest installed. It is given no stdin. The observation is the command\'s stdout; a non-zero exit '
        'leads it with the tail of its stderr, so redirect with 2>&1 when you need the error output of a command that succeeds.')
READ = ('Read a workspace file. A long file comes one page of whole lines at a time, and the first line of the reply then names the '
        'lines shown and how many lines the file has. Pass start_line to read on and end_line to stop early.')
PAGE_CHARS = 8000
REMINDER_TEST_LIMIT = 20
UID_BASE = 60_001
UID_LIMIT = 61_184
UID_LEASES = Path('/run/halo-ci-maintainer-uids')


def owned_processes(uid, stop=False):
    marker = f'\nUid:\t{uid}\t'.encode()

    def live(entry):
        status = (entry / 'status').read_bytes()
        return marker in status and b'\nState:\tZ' not in status

    found = False
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if not live(entry):
                continue
            if not stop:
                return True
            fd = os.pidfd_open(int(entry.name))
            try:
                if live(entry):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    found = True
            finally:
                os.close(fd)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def lease_uid():
    UID_LEASES.mkdir(mode=0o700, exist_ok=True)
    registered = {u.pw_uid for u in pwd.getpwall()} | {g.gr_gid for g in grp.getgrall()}
    for uid in range(UID_BASE, UID_LIMIT):
        if uid in registered:
            continue
        lease = (UID_LEASES / str(uid)).open('a+b')
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease.seek(0)
            stale = lease.read()
            if not (stale and os.path.lexists(stale)) and not owned_processes(uid):
                return Owner(uid, uid), lease
        except BlockingIOError:
            pass
        lease.close()
    raise SandboxInfraError('no unused CI maintainer session UID is available')


class MaintainerSession(LocalSession):
    def __init__(self, workspace, executor, lease, resources):
        super().__init__(workspace, executor)
        self.lease = lease
        self.resources = resources

    def stop_processes(self):
        uid = self.workspace.owner.uid
        deadline = time.monotonic() + 5
        while owned_processes(uid, stop=True) or owned_processes(uid):
            if time.monotonic() >= deadline:
                raise SandboxInfraError('could not stop all processes belonging to the session UID')
            time.sleep(0.01)

    def close(self):
        if self.lease.closed:
            return
        try:
            self.stop_processes()
            super().close()
            if not os.path.lexists(self.workdir):
                self.lease.truncate(0)
        finally:
            self.resources.close()


def page(content, start_line=1, end_line=None):
    lines = content.splitlines(keepends=True)
    first, last = max(1, int(start_line)), int(end_line or 0)
    shown, size = [], 0
    for line in lines[first - 1:last if last > 0 else None]:
        if shown and size + len(line) > PAGE_CHARS:
            break
        shown.append(line)
        size += len(line)
    if len(shown) == len(lines):
        return content
    if not shown:
        return f'No lines from {first}: the file has {len(lines)} lines.'
    return f'[lines {first}-{first + len(shown) - 1} of {len(lines)}]\n{"".join(shown)}'


class UnprivilegedSandbox(LocalSubprocessSandbox):
    def open_session(self):
        if os.geteuid() != 0:
            return super().open_session()
        executor = copy.copy(self)
        with ExitStack() as resources:
            executor.program_owner, lease = lease_uid()
            resources.enter_context(lease)
            config = resources.enter_context(tempfile.NamedTemporaryFile(mode='w', prefix='halo-ci-git-'))
            config.write('[include]\npath = /etc/gitconfig\n[user]\nname = CI Maintainer\nemail = ci@example.invalid\n')
            config.flush()
            os.fchmod(config.fileno(), 0o444)
            executor.git_config = config.name
            workspace = executor._new_workspace()
            lease.seek(0)
            lease.truncate()
            lease.write(os.fsencode(workspace.path))
            lease.flush()
            return MaintainerSession(workspace, executor, lease, resources.pop_all())

    def _wrap_command(self, argv, workdir):
        namespace = ['/usr/bin/unshare', '--net']
        drop = ['/usr/bin/setpriv', '--no-new-privs', '--bounding-set=-all', '--inh-caps=-all', '--ambient-caps=-all']
        if self.program_owner is None:
            namespace.extend(['--map-current-user', '--keep-caps'])
        else:
            uid = self.program_owner.uid
            drop.extend([f'--reuid={uid}', f'--regid={uid}', '--clear-groups', '/usr/bin/env',
                         f'LOGNAME=ci-{uid}', f'USER=ci-{uid}', f'GIT_CONFIG_SYSTEM={self.git_config}'])
        return [*namespace, '--', '/bin/sh', '-c', '/usr/sbin/ip link set dev lo up && exec "$@"', 'ci-loopback',
                *drop, *argv]


class MaintainerEnvironment(SweEnvironment):
    save_trajectory_reasoning = True
    SHAPING_COMPONENTS = ('ci_penalties',)
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, tasks_root='/tasks', code_timeout=180.0, run_timeout=600.0, system_prompt=None, **kwargs):
        turns = kwargs.get('max_turns') or self.DEFAULT_MAX_TURNS
        super().__init__(code_timeout=code_timeout,
                         system_prompt=system_prompt or SYSTEM_PROMPT.format(max_turns=turns, timeout=round(code_timeout)), **kwargs)
        self.tasks_root, self.code_timeout, self.run_timeout = tasks_root, code_timeout, run_timeout
        if type(self.sandbox) is LocalSubprocessSandbox:
            self.sandbox = UnprivilegedSandbox(**kwargs.get('sandbox_options') or {})
        elif not isinstance(self.sandbox, UnprivilegedSandbox) and not (
                isinstance(self.sandbox, (BubblewrapSandbox, ModalSandbox)) and self.sandbox.isolated):
            raise ValueError('CI maintainer requires a sandbox with enforced network isolation')
        bash = NativeTool(name='run_bash_command', description=BASH, handler=self._run_bash,
                          parameters=[ToolParameter('command', 'string', 'Shell command to run in the repository')])
        read = NativeTool(name='read_file', description=READ, handler=self._read_file,
                          parameters=[ToolParameter('path', 'string', 'Relative path of the file to read'),
                                      ToolParameter('start_line', 'integer', 'First line to show, counted from 1', required=False),
                                      ToolParameter('end_line', 'integer', 'Last line to show', required=False)])
        edit = NativeTool(name='edit_file', description='Replace one exact, unique excerpt in a test file.',
                          handler=self._edit_file,
                          parameters=[ToolParameter('path', 'string', 'Relative path of the test file'),
                                      ToolParameter('old_string', 'string', 'Text to match, including whitespace'),
                                      ToolParameter('new_string', 'string', 'Replacement text, or an empty string to remove the match')])
        file_tools = build_session_file_tools(self._active_session)
        write = file_tools.get('write_file')
        write.handler = self._write_file
        write.description = 'Create a test file or rewrite one created in this session. Use edit_file for existing tests.'
        self.registry = NativeToolRegistry.combine(file_tools, NativeToolRegistry().register(read).register(bash).register(edit))

    def _folder(self, task_id):
        return f'{self.tasks_root}/{task_id.split("--")[0]}'

    def _task(self, trajectory):
        return self._folder(trajectory.info[CONTEXT_KEY]['id'])

    def _active_session(self):
        return self._session_for(self.active_trajectory())

    def _open_workspace(self, task_id):
        session = self.sandbox.open_session()
        base = shlex.quote(f'{self._folder(task_id)}/B/.')
        try:
            copy_entries = f'find {base} -mindepth 1 -maxdepth 1 -exec cp -r --preserve=mode,timestamps -t . -- {{}} +'
            copied = session.run(copy_entries, timeout=self.code_timeout, language='bash')
            if not copied.ok:
                raise SandboxInfraError(f'the task repository was not copied: {copied.error or copied.stderr[-300:]}')
            session.write_file('.session', task_id)
        except BaseException:
            session.close()
            raise
        return session

    def _session_for(self, trajectory):
        if SANDBOX_FAULT_KEY in trajectory.info:
            raise ToolCallRefused('The session stopped after a sandbox fault.')
        episode_id = trajectory.info['episode_id']
        if episode_id not in self._sessions:
            self._sessions[episode_id] = self._open_workspace(trajectory.info[CONTEXT_KEY]['id'])
        return self._sessions[episode_id]

    def _read_file(self, path, start_line=1, end_line=None):
        content = self._active_session().read_file(path)
        return page(content, start_line, end_line) if content is not None else f'Error: File not found: {path}'

    def _write_file(self, path, content):
        session = self._change_test_file(path, None, None)
        session.write_file(path, content)
        return f'Successfully wrote {len(content)} bytes to {path}'

    def _edit_file(self, path, old_string, new_string):
        self._change_test_file(path, old_string, new_string)
        return f'Successfully edited {path}'

    def _change_test_file(self, path, old, new):
        trajectory = self.active_trajectory()
        session = self._session_for(trajectory)
        task = self._task(trajectory)
        command = shlex.join([f'{task}/env/bin/python', '-I', '-S', '-c', REPLAY, '--test-file-edit', f'{task}/B'])
        result = session.run('exec ' + command, stdin=json.dumps([path, old, new]), language='bash', timeout=self.code_timeout)
        reply = format_sandbox_repl_output(result, self.code_timeout)
        if not result.ok:
            raise SandboxInfraError(f'The file tool could not finish: {reply}')
        if reply != 'OK':
            raise ToolCallRefused(reply)
        return session

    def _run_bash(self, command):
        trajectory = self.active_trajectory()
        task_id = trajectory.info[CONTEXT_KEY]['id']
        task = self._task(trajectory)
        session = self._session_for(trajectory)
        limit = round(self.code_timeout)
        script = (f'TASK={shlex.quote(task)}; . "$TASK/activate"\n'
                  'export TZ=UTC PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"\n'
                  f'timeout -k 5 {limit} bash -c {shlex.quote(command)}\n'
                  f'status=$?; [ $status -eq 124 ] && echo "stopped: the command ran longer than {limit} seconds" >&2; exit $status')
        try:
            output = run_code_via_sandbox(script, session, timeout=self.code_timeout * CPU_SECONDS_PER_SECOND, language='bash')
        finally:
            notices = self._restore(session, task, task_id)
        return f'Workspace changes undone: {", ".join(map(repr, notices))}\n{output}' if notices else output

    def _restore(self, session, task, task_id):
        restore = shlex.join([f'{task}/env/bin/python', '-I', '-S', '-', '--restore-workspace', f'{task}/B', task_id])
        result = session.run(f'exec {restore}', stdin=REPLAY, language='bash', timeout=self.code_timeout)
        if result.agent_fault or result.stderr.startswith('working directory tampered:'):
            raise SandboxAgentFault(result.agent_fault or result.stderr[:300])
        if not result.ok:
            reason = 'timed out' if result.timed_out else result.error or result.stderr[-300:] or f'exit {result.returncode}'
            raise SandboxInfraError(f'Could not restore the test workspace: {reason}')
        try:
            notices = json.loads(result.stdout)
        except ValueError as error:
            raise SandboxInfraError('Workspace restoration returned no valid report.') from error
        if not isinstance(notices, list) or not all(isinstance(path, str) for path in notices):
            raise SandboxInfraError('Workspace restoration returned an invalid path list.')
        return notices

    def _finalize_text_response(self, trajectory, action, *, last_turn):
        info = trajectory.info
        session = self._sessions.get(info['episode_id'])
        last_turn = last_turn or trajectory.num_turns >= self.max_turns
        if session is not None and not last_turn and not info.get('red_reminder') and SANDBOX_FAULT_KEY not in info:
            task = self._task(trajectory)
            try:
                if isinstance(session, MaintainerSession):
                    session.stop_processes()
                spec = {'task_dir': task, 'preview': True, 'run_timeout': self.run_timeout}
                report = self._run_grader(session, spec, 4 * self.run_timeout + 60)
                red = report.get('red_at_base', [])
                if red:
                    if isinstance(session, MaintainerSession):
                        session.stop_processes()
                    self._restore(session, task, info[CONTEXT_KEY]['id'])
                    info['red_reminder'] = True
                    names = ', '.join(red[:REMINDER_TEST_LIMIT])
                    if len(red) > REMINDER_TEST_LIMIT:
                        names += f' (and {len(red) - REMINDER_TEST_LIMIT} more)'
                    trajectory.add_message(Message.user('These tests fail on the current checkout: ' + names +
                                                        '. Fix them or delete tests you added yourself. Preserve existing tests.'))
                    return StepOutcome(trajectory, 0.0, False, False, {})
            except (SandboxInfraError, SandboxAgentFault) as error:
                info[SANDBOX_FAULT_KEY] = 'infra' if isinstance(error, SandboxInfraError) else 'agent'
                if isinstance(error, SandboxInfraError):
                    self._invalid_grade(trajectory, str(error))
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _grade_episode(self, trajectory, context=None):
        if self.objective_term is None or SANDBOX_FAULT_KEY in trajectory.info:
            return EpisodeGrade(0.0)
        session = self._sessions.get(trajectory.info['episode_id'])
        if session is None:
            trajectory.info.update(verdict='no change', grade={'verdict': 'no change', 'score': 0.0, 'main': 0.0, 'speed': 0.0, 'guards': []})
            return EpisodeGrade(0.0)
        row = trajectory.info[CONTEXT_KEY]
        try:
            report = self._grade(session, row['id'], json.loads(row[ANSWER_KEY]), trajectory.info)
        except SandboxInfraError as broke:
            return self._invalid_grade(trajectory, str(broke))
        trajectory.info.update(verdict=report['verdict'], grade=report)
        objective = report.get('objective', 0.0)
        return EpisodeGrade(objective, {'ci_penalties': report['score'] - objective})

    def _grade(self, session, task_id, futures, info):
        if isinstance(session, MaintainerSession):
            session.stop_processes()
        spec = {'task_dir': self._folder(task_id), 'futures': futures, 'run_timeout': self.run_timeout}
        report = self._run_grader(session, dict(spec, snapshot=True), self.code_timeout)
        if 'verdict' not in report:
            info['tests'] = report['files']
            runs = 5 + 2 * len(futures) + sum(bool(f['reproduces']) for f in futures)
            report = self._run_grader(session, spec, self.run_timeout * 2 * runs + GUARD_BUDGET * len(report['tests']) + 60)
        return report

    def _run_grader(self, session, spec, timeout):
        result = session.run(GRADER, stdin=json.dumps(spec), timeout=timeout, language='python',
                             files={'replay_suite.py': REPLAY, 'guards.py': GUARDS})
        if not result.ok:
            reason = 'timed out' if result.timed_out else result.error or result.stderr[-300:] or f'exit code {result.returncode}'
            raise SandboxInfraError(f'the grader did not finish: {reason}')
        try:
            return json.loads(result.stdout.splitlines()[-1])
        except (IndexError, ValueError) as broke:
            raise SandboxInfraError(f'the grader gave no report: {result.stdout[-300:] or result.stderr[-300:]}') from broke

    def grade_saved(self, task_id, tests, futures):
        session = self._open_workspace(task_id)
        try:
            for path, content in tests.items():
                session.write_file(path, content)
            return self._grade(session, task_id, futures, {})
        finally:
            session.close()

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        verdict = trajectory.info.get('verdict')
        if verdict is not None:
            metrics[SOLVE_RATE_KEY] = float(verdict == 'catch')
            metrics.update({f'outcome/{name.replace(" ", "_")}': float(verdict == name) for name in MISSES})
        return metrics


register_environment('ci_maintainer', lambda config: MaintainerEnvironment(**config))
