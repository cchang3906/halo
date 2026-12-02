import json
import shlex
import shutil
import sys
from pathlib import Path

import replay_suite as rs

RESERVED = ('main.py', 'main.sh', 'replay_suite.py', '.session', '.grade')
PROMPT = 'You are in the repository of `{package}`.'
RECENT = '\n\nFiles changed by the most recent commit, where gaps are most likely:\n{files}'
ACTIVATE = 'export PATH="$TASK/env/bin:$PATH" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PAGER=cat TQDM_DISABLE=1 PYTHONPATH="$PWD/{source_dir}"{extra}\n'


def overlay(base, future):
    base_files, future_files = set(rs.files(base)), set(rs.files(future))
    changed = [r for r in future_files if not rs.is_test_file(r) and (r not in base_files or rs.sha(future / r) != rs.sha(base / r))]
    gone = [r for r in base_files - future_files if not rs.is_test_file(r)]
    return {**{r.as_posix(): (future / r).read_text(encoding='utf-8') for r in changed}, **{r.as_posix(): None for r in gone}}


def pack(case, out, python):
    spec = json.loads((case / 'task.json').read_text(encoding='utf-8'))
    clash = [name for name in RESERVED if (case / 'B' / name).exists()]
    if clash:
        raise SystemExit(f'{case.name}: the repository root already holds {clash}')
    task = out / 'tasks' / case.name
    shutil.copytree(case / 'B', task / 'B', symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('base-outcomes.json', 'lock.txt'):
        shutil.copy2(case / name, task / name)
    (task / 'task.json').write_text(json.dumps({k: spec[k] for k in ('package', 'source_dir', 'env') if k in spec}), encoding='utf-8')
    (task / '.python-version').write_text(python + '\n', encoding='utf-8')
    extra = ''.join(f' {k}={shlex.quote(v)}' for k, v in spec.get('env', {}).items())
    (task / 'activate').write_text(ACTIVATE.format(source_dir=spec.get('source_dir', ''), extra=extra), encoding='utf-8')
    groups = [[group] if isinstance(group, str) else group for group in spec['breaking']]
    futures = [dict(name=name, reproduces=group[0], files=overlay(case / 'B', case / name)) for group in groups for name in group]
    futures += [dict(name=name, reproduces=None, files=overlay(case / 'B', case / name)) for name in spec['harmless']]
    prompt = PROMPT.format(package=spec['package'])
    if spec.get('recent_changes'):
        prompt += RECENT.format(files='\n'.join(f'- {f}' for f in spec['recent_changes']))
    return dict(id=case.name, prompt=prompt, answer=json.dumps(futures))


def main():
    cases = {c['id']: c for c in map(json.loads, Path(sys.argv[1]).read_text(encoding='utf-8').splitlines())}
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'tasks.jsonl', 'a', encoding='utf-8') as rows:
        for case in map(Path, sys.argv[3:]):
            row = pack(case.resolve(), out, cases.get(case.name, {}).get('python') or '3.12')
            rows.write(json.dumps(row) + '\n')
            print(row['id'], len(row['answer']))


if __name__ == '__main__':
    main()
