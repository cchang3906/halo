import json
import os
import shlex
from pathlib import Path

from ci_maintainer.replay_suite import writable_test
from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, SANDBOX_FAULT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.registry import register_environment
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.repl import run_code_via_sandbox
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from halo.environments.sandbox.workspace import Owner
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from halo.environments.tools.toolsets import build_session_file_tools

HERE = Path(__file__).resolve().parent
GRADER = (HERE / 'grader.py').read_text(encoding='utf-8')
REPLAY = (HERE / 'replay_suite.py').read_text(encoding='utf-8')
MISSES = ('violation', 'no change', 'zero', 'false alarm', 'no catch')
CPU_SECONDS_PER_SECOND = 4
SYSTEM_PROMPT = '''You maintain the tests for a Python repository. Your review starts after a push or pull request passes its CI checks.

Start with any changed files or review area named in the request. Read the relevant code, look at how callers use it, and check what the existing tests actually assert. What could break for a caller while those tests still pass?

Make the smallest worthwhile improvement. You may add or strengthen a test, speed up an existing test while preserving what it checks, or do both. If the tests already cover the relevant behaviour at a reasonable cost, leave the suite alone and briefly explain why.

## Working rules

- Edit only `test_*.py`, `*_test.py`, `conftest.py`, or Python files inside `test/` or `tests/`. The file tool refuses other paths and shell edits to them are undone after each command.
- Preserve existing tests and assertions. Do not delete test files, weaken coverage, skip tests, or mark them xfail.
- Keep tests cheap enough to run on every push. Test performance or input safety when the library makes a promise you can check reliably. Avoid private names, exact error text, and machine-dependent timing thresholds.
- Run the affected tests with `python -m pytest path/to/test_file.py -q`. Every test you add or change must pass on this checkout. Run only the affected tests. Network access is disabled. Do not install packages.

You have {max_turns} turns and {timeout} seconds per command. Each command starts in a fresh shell at the repository root. File-tool paths are relative to that root.

Finish with a short summary of what you checked, what you changed, and the pytest result if you ran it. End with a message without a tool call.'''
BASH = ('Run a shell command with bash in the repository root. `python` is the project\'s environment, with the library\'s '
        'dependencies and pytest installed. It is given no stdin. The observation is the command\'s stdout; a non-zero exit '
        'leads it with the tail of its stderr, so redirect with 2>&1 when you need the error output of a command that succeeds.')
READ = ('Read a workspace file. A long file comes one page of whole lines at a time, and the first line of the reply then names the '
        'lines shown and how many lines the file has. Pass start_line to read on and end_line to stop early.')
PAGE_CHARS = 8000
NOBODY = Owner(65534, 65534)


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
    program_owner = NOBODY

    def _wrap_command(self, argv, workdir):
        return ['setpriv', f'--reuid={NOBODY.uid}', f'--regid={NOBODY.gid}', '--clear-groups', '--no-new-privs', *argv]


class MaintainerEnvironment(SweEnvironment):
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, tasks_root='/tasks', code_timeout=180.0, run_timeout=600.0, system_prompt=None, **kwargs):
        turns = kwargs.get('max_turns') or self.DEFAULT_MAX_TURNS
        super().__init__(code_timeout=code_timeout,
                         system_prompt=system_prompt or SYSTEM_PROMPT.format(max_turns=turns, timeout=round(code_timeout)), **kwargs)
        self.tasks_root, self.code_timeout, self.run_timeout = tasks_root, code_timeout, run_timeout
        if os.geteuid() == 0 and type(self.sandbox) is LocalSubprocessSandbox:
            self.sandbox = UnprivilegedSandbox(**kwargs.get('sandbox_options') or {})
        bash = NativeTool(name='run_bash_command', description=BASH, handler=self._run_bash,
                          parameters=[ToolParameter('command', 'string', 'Shell command to run in the repository')])
        read = NativeTool(name='read_file', description=READ, handler=self._read_file,
                          parameters=[ToolParameter('path', 'string', 'Relative path of the file to read'),
                                      ToolParameter('start_line', 'integer', 'First line to show, counted from 1', required=False),
                                      ToolParameter('end_line', 'integer', 'Last line to show', required=False)])
        file_tools = build_session_file_tools(self._active_session)
        file_tools.get('write_file').handler = self._write_file
        self.registry = NativeToolRegistry.combine(file_tools, NativeToolRegistry().register(read).register(bash))

    def _folder(self, task_id):
        return f'{self.tasks_root}/{task_id.split("--")[0]}'

    def _task(self, trajectory):
        return self._folder(trajectory.info[CONTEXT_KEY]['id'])

    def _active_session(self):
        return self._session_for(self.active_trajectory())

    def _open_workspace(self, task_id):
        session = self.sandbox.open_session()
        base = shlex.quote(f'{self._folder(task_id)}/B/.')
        copied = session.run(f'cp -r --preserve=timestamps {base} .', timeout=self.code_timeout, language='bash')
        if not copied.ok:
            session.close()
            raise SandboxInfraError(f'the task repository was not copied: {copied.error or copied.stderr[-300:]}')
        session.write_file('.session', task_id)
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
        if not writable_test(path):
            raise ToolCallRefused(f'Write refused: {path!r} is outside the allowed test files.')
        self._active_session().write_file(path, content)
        return f'Successfully wrote {len(content)} bytes to {path}'

    def _run_bash(self, command):
        trajectory = self.active_trajectory()
        task_id = trajectory.info[CONTEXT_KEY]['id']
        task = self._task(trajectory)
        session = self._session_for(trajectory)
        limit = round(self.code_timeout)
        script = (f'TASK={shlex.quote(task)}; . "$TASK/activate"\n'
                  f'timeout -k 5 {limit} bash -c {shlex.quote(command)}\n'
                  f'status=$?; [ $status -eq 124 ] && echo "stopped: the command ran longer than {limit} seconds" >&2; exit $status')
        try:
            output = run_code_via_sandbox(script, session, timeout=self.code_timeout * CPU_SECONDS_PER_SECOND, language='bash')
        finally:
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
        return f'Workspace changes undone: {", ".join(map(repr, notices))}\n{output}' if notices else output

    def _grade_episode(self, trajectory, context=None):
        if self.objective_term is None or SANDBOX_FAULT_KEY in trajectory.info:
            return EpisodeGrade(0.0)
        session = self._sessions.get(trajectory.info['episode_id'])
        if session is None:
            trajectory.info['verdict'] = 'no change'
            return EpisodeGrade(0.0)
        row = trajectory.info[CONTEXT_KEY]
        try:
            report = self._grade(session, row['id'], json.loads(row[ANSWER_KEY]), trajectory.info)
        except SandboxInfraError as broke:
            return self._invalid_grade(trajectory, str(broke))
        trajectory.info.update(verdict=report['verdict'], grade=report)
        return EpisodeGrade(report.get('reward', 0.0))

    def _grade(self, session, task_id, futures, info):
        spec = dict(task_dir=self._folder(task_id), futures=futures, run_timeout=self.run_timeout)
        report = self._run_grader(session, dict(spec, snapshot=True), self.code_timeout)
        if 'verdict' not in report:
            info['tests'] = report['files']
            report = self._run_grader(session, spec, self.run_timeout * 2 * (len(futures) + 2) + 60)
        return report

    def _run_grader(self, session, spec, timeout):
        result = session.run(GRADER, stdin=json.dumps(spec), timeout=timeout, language='python', files={'replay_suite.py': REPLAY})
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
