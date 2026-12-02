import json
import shlex
from pathlib import Path

from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, SANDBOX_FAULT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.registry import register_environment
from halo.environments.sandbox.repl import run_code_via_sandbox
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import build_session_file_tools

HERE = Path(__file__).resolve().parent
GRADER = (HERE / 'grader.py').read_text(encoding='utf-8')
REPLAY = (HERE / 'replay_suite.py').read_text(encoding='utf-8')
MISSES = ('violation', 'no change', 'zero', 'false alarm', 'no catch')
CPU_SECONDS_PER_SECOND = 4
SYSTEM_PROMPT = '''You maintain the test suite of a Python library built on JAX. You work on tests only and never change the library's source.

The repository is your workspace and its test suite passes today. A later change to the source can break behaviour that users depend on while every existing test still passes. Close such gaps: add tests, or strengthen existing ones, so that the suite fails if that behaviour breaks.

## Rules

- Change test files only: `test_*.py`, `*_test.py`, `conftest.py` and Python files inside a `tests` or `test` folder. Never edit any other file, and add no file of another kind: only your test files are scored.
- Do not delete tests or test files. Do not skip or xfail anything.
- Every test you add or change must pass on the current code. Run it before you finish: `python -m pytest path/to/the_test.py -q`.
- Test what a user of the public API relies on: results, shapes, dtypes, supported arguments, and working under `jax.jit`, `jax.vmap` and `jax.grad`. Do not pin private names, exact error text or internal structure, because such tests fail on harmless refactors.
- There is no network access. Do not install packages.

## How your work is scored

Your test files are run on the current source and on later versions of the source that you cannot see. You score when a test passes now and fails on a later version that broke real behaviour. You score nothing if your tests fail on a later version that is correct, or if a rule above is broken.

## Budget

You have {max_turns} turns. A single command is stopped after {timeout} seconds, so run only the tests you touched, never the whole suite.

## Working

Every command runs in a new shell that starts in the repository root, so directory and environment changes do not persist. Paths given to the file tools are relative to the repository root. When your tests are written and pass, reply with a short summary and no tool call: that ends the session.'''
BASH = ('Run a shell command with bash in the repository root. `python` is the project\'s environment, with the library\'s '
        'dependencies and pytest installed. It is given no stdin. The observation is the command\'s stdout; a non-zero exit '
        'leads it with the tail of its stderr, so redirect with 2>&1 when you need the error output of a command that succeeds.')
READ = ('Read a workspace file. A long file comes one page of whole lines at a time, and the first line of the reply then names the '
        'lines shown and how many lines the file has. Pass start_line to read on and end_line to stop early.')
PAGE_CHARS = 8000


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


class MaintainerEnvironment(SweEnvironment):
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, tasks_root='/tasks', code_timeout=180.0, run_timeout=600.0, system_prompt=None, **kwargs):
        turns = kwargs.get('max_turns') or self.DEFAULT_MAX_TURNS
        super().__init__(code_timeout=code_timeout,
                         system_prompt=system_prompt or SYSTEM_PROMPT.format(max_turns=turns, timeout=round(code_timeout)), **kwargs)
        self.tasks_root, self.code_timeout, self.run_timeout = tasks_root, code_timeout, run_timeout
        bash = NativeTool(name='run_bash_command', description=BASH, handler=self._run_bash,
                          parameters=[ToolParameter('command', 'string', 'Shell command to run in the repository')])
        read = NativeTool(name='read_file', description=READ, handler=self._read_file,
                          parameters=[ToolParameter('path', 'string', 'Relative path of the file to read'),
                                      ToolParameter('start_line', 'integer', 'First line to show, counted from 1', required=False),
                                      ToolParameter('end_line', 'integer', 'Last line to show', required=False)])
        self.registry = NativeToolRegistry.combine(build_session_file_tools(self._active_session),
                                                   NativeToolRegistry().register(read).register(bash))

    def _folder(self, task_id):
        return f'{self.tasks_root}/{task_id.split("--")[0]}'

    def _task(self, trajectory):
        return self._folder(trajectory.info[CONTEXT_KEY]['id'])

    def _active_session(self):
        return self._session_for(self.active_trajectory())

    def _open_workspace(self, task_id):
        session = self.sandbox.open_session()
        copied = session.run(f'cp -r {self._folder(task_id)}/B/. .', timeout=self.code_timeout, language='bash')
        if not copied.ok:
            session.close()
            raise SandboxInfraError(f'the task repository was not copied: {copied.error or copied.stderr[-300:]}')
        session.write_file('.session', task_id)
        return session

    def _session_for(self, trajectory):
        episode_id = trajectory.info['episode_id']
        if episode_id not in self._sessions:
            self._sessions[episode_id] = self._open_workspace(trajectory.info[CONTEXT_KEY]['id'])
        return self._sessions[episode_id]

    def _read_file(self, path, start_line=1, end_line=None):
        content = self._active_session().read_file(path)
        return page(content, start_line, end_line) if content is not None else f'Error: File not found: {path}'

    def _run_bash(self, command):
        trajectory = self.active_trajectory()
        limit = round(self.code_timeout)
        script = (f'TASK={self._task(trajectory)}; . "$TASK/activate"\n'
                  f'timeout -k 5 {limit} bash -c {shlex.quote(command)}\n'
                  f'status=$?; [ $status -eq 124 ] && echo "stopped: the command ran longer than {limit} seconds" >&2; exit $status')
        return run_code_via_sandbox(script, self._session_for(trajectory), timeout=self.code_timeout * CPU_SECONDS_PER_SECOND,
                                    language='bash')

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
