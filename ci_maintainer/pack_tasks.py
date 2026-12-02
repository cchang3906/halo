import json
import re
import shlex
import shutil
import sys
from pathlib import Path

import mine_breaks as mb
import replay_suite as rs

RESERVED = ('main.py', 'main.sh', 'replay_suite.py', '.session', '.grade')
PROMPT = 'You are in the repository of `{package}`.'
RECENT = '\n\nFiles changed by the most recent commit, where gaps are most likely:\n{files}'
AREA = '\n\nStrengthen regression coverage for the public behavior implemented in `{file}`.'
ACTIVATE = 'export PATH="$TASK/env/bin:$PATH" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PAGER=cat TQDM_DISABLE=1 PYTHONPATH="$PWD/{source_dir}"{extra}\n'
CONTROLS = 3


def overlay(base, future):
    base_files, future_files = ({r for r in rs.files(tree) if '__pycache__' not in r.parts} for tree in (base, future))
    changed = [r for r in future_files if not rs.is_test_file(r) and (r not in base_files or rs.sha(future / r) != rs.sha(base / r))]
    gone = [r for r in base_files - future_files if not rs.is_test_file(r)]
    return {**{r.as_posix(): (future / r).read_text(encoding='utf-8') for r in changed}, **{r.as_posix(): None for r in gone}}


def folder(case, out, outcomes):
    spec = json.loads((case / 'task.json').read_text(encoding='utf-8'))
    python = json.loads((case / 'status.json').read_text(encoding='utf-8'))['python']
    clash = [name for name in RESERVED if (case / 'B' / name).exists()]
    if clash:
        raise SystemExit(f'{case.name}: the repository root already holds {clash}')
    task = out / 'tasks' / case.name
    if not task.exists():
        shutil.copytree(case / 'B', task / 'B', symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(case / 'lock.txt', task / 'lock.txt')
        shutil.copy2(outcomes, task / 'base-outcomes.json')
        (task / 'task.json').write_text(json.dumps({k: spec[k] for k in ('package', 'source_dir', 'env', 'install') if k in spec}), encoding='utf-8')
        (task / '.python-version').write_text(python + '\n', encoding='utf-8')
        extra = ''.join(f' {k}={shlex.quote(v)}' for k, v in spec.get('env', {}).items())
        (task / 'activate').write_text(ACTIVATE.format(source_dir=spec.get('source_dir', ''), extra=extra), encoding='utf-8')
    return spec


def pack(case, out):
    spec = folder(case, out, case / 'base-outcomes.json')
    groups = [[group] if isinstance(group, str) else group for group in spec['breaking']]
    futures = [dict(name=name, reproduces=group[0], files=overlay(case / 'B', case / name)) for group in groups for name in group]
    futures += [dict(name=name, reproduces=None, files=overlay(case / 'B', case / name)) for name in spec['harmless']]
    prompt = PROMPT.format(package=spec['package'])
    if spec.get('recent_changes'):
        prompt += RECENT.format(files='\n'.join(f'- {f}' for f in spec['recent_changes']))
    return [dict(id=case.name, prompt=prompt, answer=json.dumps(futures))]


def pack_mined(case, out, mine, checked):
    spec = folder(case, out, mine / 'base-outcomes.json')
    confirmed = [row for row in mb.rows(checked) if row['check'] == 'confirmed']
    harmless = [row for row in confirmed if row['kind'] == 'harmless']

    def future(row):
        lines = (case / 'B' / row['file']).read_text(encoding='utf-8').splitlines(keepends=True)
        name = re.sub(r'\W+', '-', row['id'])
        return dict(name=name, reproduces=name if row['kind'] == 'break' else None, files={row['file']: ''.join(mb.patched(lines, row['diff']))})

    rows = []
    for file in sorted({row['file'] for row in confirmed if row['kind'] == 'break'}):
        controls = sorted(harmless, key=lambda row: row['file'] != file)[:CONTROLS]
        futures = [future(row) for row in confirmed if row['kind'] == 'break' and row['file'] == file] + [future(row) for row in controls]
        task_id = f'{case.name}--{re.sub(r"[^A-Za-z0-9]+", "-", file[:-3])}'
        rows.append(dict(id=task_id, prompt=PROMPT.format(package=spec['package']) + AREA.format(file=file), answer=json.dumps(futures)))
    return rows


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if sys.argv[2] == '--mined':
        found = pack_mined(*(Path(p).resolve() for p in (sys.argv[3], out, sys.argv[4], sys.argv[5])))
    else:
        found = [row for case in sys.argv[2:] for row in pack(Path(case).resolve(), out)]
    with open(out / 'tasks.jsonl', 'a', encoding='utf-8') as rows:
        for row in found:
            rows.write(json.dumps(row) + '\n')
            print(row['id'], len(row['answer']))


if __name__ == '__main__':
    main()
