import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ci_maintainer.environment import MaintainerEnvironment, successful_grade
from ci_maintainer.sft_rows import actions, cover_evidence
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY


def play(row, probe, root, timeout, network='isolated'):
    calls = probe['calls']
    prefix = probe.get('prefix', [])
    turns = probe.get('max_turns', len(prefix) + len(calls) + 1)
    if len(prefix) + len(calls) + 1 > turns:
        raise ValueError('demonstration exceeds the session turn budget')
    env = MaintainerEnvironment(tasks_root=str(root), sandbox_backend='local', run_timeout=timeout,
                                max_turns=turns, sandbox_options={'memory_limit_mb': 0}, reasoning_effort='low', network=network)
    try:
        ids, _ = env.reset([row['prompt']], [{'id': row['id'], 'answer': row['answer']}])
        traj = env.get_trajectories(ids)[0]
        replies = []
        for assistant in prefix:
            env.step(ids, [assistant.get('content') or ''], [{'tool_calls': assistant['tool_calls']}])
            if traj.done:
                raise ValueError('the recorded Gemma prefix ended before its speed edit')
        for i, call in enumerate(calls):
            fn = {'name': call['name'], 'arguments': json.dumps(call['arguments'])}
            env.step(ids, [''], [{'tool_calls': [{'id': str(i), 'function': fn}]}])
            reply = traj.messages[-1].content or ''
            if traj.messages[-1].role != 'tool' or call['reply_contains'] not in reply:
                raise ValueError(f"{call['name']} did not produce the expected observation: {reply[:400]}")
            replies.append(reply)
        env.step(ids, [probe.get('summary', 'Finished.')], [{}])
        grade = traj.info.get('grade')
        if not traj.done or grade is None:
            raise RuntimeError(traj.info.get('episode_invalid_reason') or 'scripted session did not grade')
        metrics = env.rollout_metrics(traj)
        if not math.isclose(traj.total_reward, grade['train_reward'], abs_tol=1e-9):
            raise RuntimeError('episode reward differs from train_reward')
        if metrics[SOLVE_RATE_KEY] != float(successful_grade(grade)):
            raise RuntimeError('rollout success differs from the grade')
        result = {'grade': grade, 'trainer_reward': traj.total_reward, 'success': metrics[SOLVE_RATE_KEY],
                  'tool_replies': replies}
        if prefix:
            result['gemma_prefix_turns'] = len(prefix)
        if probe.get('record_trajectory'):
            result.update(messages=[m.to_dict() for m in traj.messages], tools=env.get_tools_schema())
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sessions', type=Path)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--task-root', type=Path, action='append', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--run-timeout', type=float, default=180)
    args = parser.parse_args()
    probes = [json.loads(line) for line in args.sessions.read_text(encoding='utf-8').splitlines() if line]
    tasks = {r['id']: r for r in map(json.loads, args.tasks.read_text(encoding='utf-8').splitlines())}
    if len({(p['id'], p['action']) for p in probes}) != len(probes):
        raise ValueError('a PR/action pair appears twice')
    args.output.mkdir(parents=True, exist_ok=True)

    def check(probe):
        task_id, action = probe['id'], probe['action']
        if any(Path(part).name != part or part in ('.', '..') for part in (task_id, action)):
            raise ValueError('invalid task or action name')
        result = {'id': task_id, 'action': action, 'group': probe['group']}
        try:
            root = next(p for p in args.task_root if (p / task_id / 'env/bin/python').is_file())
            result.update(play(tasks[task_id], probe, root.resolve(), args.run_timeout))
            if 'expected_actions' in probe:
                futures = json.loads(tasks[task_id]['answer'])
                breaks = [f for f in futures if f['reproduces']]
                covered = bool(breaks) and all(f.get('caught_by_suite') for f in breaks)
                result['demonstrated_actions'] = actions(result['grade'], {'kind': 'covered' if covered else 'strengthen'},
                                                         result['messages'], cover_evidence(futures))
                if result['demonstrated_actions'] != probe['expected_actions']:
                    result['error'] = f"expected {probe['expected_actions']}, observed {result['demonstrated_actions']}"
        except (OSError, RuntimeError, ValueError, StopIteration) as error:
            result.update(grade=None, error=f'{type(error).__name__}: {error}')
        folder = args.output / task_id
        folder.mkdir(exist_ok=True)
        (folder / (action + '.json')).write_text(json.dumps(result, ensure_ascii=False) + '\n', encoding='utf-8')
        sys.stdout.write(f"{task_id} {action} {result.get('trainer_reward')} {result.get('error', '')}\n")
        sys.stdout.flush()
        return result['grade'] is not None and 'error' not in result

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        passed = list(workers.map(check, probes))
    return 0 if all(passed) else 1


if __name__ == '__main__':
    sys.exit(main())
