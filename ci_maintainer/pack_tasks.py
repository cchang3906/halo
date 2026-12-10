import json
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

import convert_case as cc
import covered_faults
import mine_breaks as mb
import replay_suite as rs

PROMPT = 'You are in the repository of `{package}`.'
RECENT = '\n\nFiles changed in the most recent commit\n{files}'
PR_REVIEW = '\n\nThe latest source diff is in `.ci/last-commit.diff`, and visible test timings are in `.ci/test-timings.txt`.'
AREA = '\n\nReview the tests for the public behaviour implemented in `{file}`.'
ACTIVATE = 'export PATH="$TASK/env/bin:$PATH" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PAGER=cat TQDM_DISABLE=1 PYTHONPATH="$PWD/{source_dir}"{extra}\n'
CONTROLS = 3


def overlay(base, future, paths=None, exclude=()):
    if not future.is_dir():
        raise ValueError(f'missing future checkout: {future.name}')
    if paths is None:
        base_files, future_files = ({r for r in rs.files(tree) if '__pycache__' not in r.parts} for tree in (base, future))
    else:
        base_files, future_files = ({r for r in paths if (tree / r).is_file()} for tree in (base, future))
    base_files.difference_update(exclude)
    future_files.difference_update(exclude)
    changed = [r for r in sorted(future_files) if not rs.is_test_file(r) and (r not in base_files or rs.sha(future / r) != rs.sha(base / r))]
    gone = [r for r in sorted(base_files - future_files) if not rs.is_test_file(r)]
    return {**{r.as_posix(): (future / r).read_text(encoding='utf-8') for r in changed}, **{r.as_posix(): None for r in gone}}


def folder(case, out, outcomes, spec, *, ordinary_task=None):
    cc.check_checkout(case / 'B')
    python = json.loads((case / 'status.json').read_text(encoding='utf-8'))['python']
    task = out / 'tasks' / case.name
    if not task.exists():
        task.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=task.parent, prefix='.pack-') as private:
            staged = Path(private) / task.name
            ignore = shutil.ignore_patterns('__pycache__') if ordinary_task is None else None
            shutil.copytree(case / 'B', staged / 'B', symlinks=True, ignore=ignore)
            if ordinary_task is not None:
                for name in ('lock.txt', 'base-outcomes.json', 'task.json', '.python-version', 'activate'):
                    shutil.copy2(ordinary_task / name, staged / name)
            else:
                shutil.copy2(case / 'lock.txt', staged / 'lock.txt')
                shutil.copy2(outcomes, staged / 'base-outcomes.json')
                fields = ('package', 'source_dir', 'env', 'install', 'suite_seconds', 'requires_readonly_environment', 'collect_at_build', 'use_locked_backend')
                (staged / 'task.json').write_text(json.dumps({k: spec[k] for k in fields if k in spec}), encoding='utf-8')
                (staged / '.python-version').write_text(python + '\n', encoding='utf-8')
                extra = ''.join(f' {k}={shlex.quote(v)}' for k, v in spec.get('env', {}).items())
                (staged / 'activate').write_text(ACTIVATE.format(source_dir=spec.get('source_dir', ''), extra=extra), encoding='utf-8')
            staged.rename(task)


def pack(case, out, *, ordinary=None):
    spec = json.loads((case / 'task.json').read_text(encoding='utf-8'))
    paths = list(map(Path, spec['recent_changes'])) if spec.get('cut_pr') else None
    groups = [[group] if isinstance(group, str) else group for group in spec['breaking']]
    futures = [
        {'name': name, 'reproduces': group[0], 'files': overlay(case / 'B', case / name, paths)}
        for group in groups for name in group
    ]
    for future in futures:
        if future['name'] in spec.get('caught_by_suite', ()):
            future['caught_by_suite'] = True
            future['suite_catches'] = spec.get('suite_catches', {}).get(future['name'], [])
            if 'benchmark_scope' in spec:
                future['benchmark_scope'] = spec['benchmark_scope']
            future['fault_bank'] = covered_faults.manifest(case / 'B', future['files'])
    excluded = cc.REVIEW_FILES if spec.get('cut_pr') else ()
    futures += [dict(name=name, reproduces=None, files=overlay(case / 'B', case / name, exclude=excluded)) for name in spec['harmless']]
    prompt = PROMPT.format(package=spec['package'])
    if spec.get('cut_pr'):
        if all((case / 'B' / rel).is_file() for rel in cc.REVIEW_FILES):
            prompt = rs.current_request(prompt + PR_REVIEW)
    elif spec.get('recent_changes'):
        prompt += RECENT.format(files='\n'.join(f'- {f}' for f in spec['recent_changes']))
    measurements = spec.get('kept_test_measurements')
    original_task = None
    if measurements is not None:
        if ordinary is None:
            raise ValueError('kept-tests packing requires the matching ordinary task and prompt')
        original_task, original_row = ordinary
        future, = futures
        rs.compare_visible(original_task / 'B', case / 'B', rs.current_request(original_row['prompt']),
                           rs.current_request(prompt), measurements['pr_test_paths'])
        prompt = original_row['prompt']
        future['kept_tests'] = True
        future['kept_test_measurements'] = measurements
    folder(case, out, case / 'base-outcomes.json', spec, ordinary_task=original_task)
    return [dict(id=case.name, prompt=prompt, answer=json.dumps(futures))]


def pack_mined(case, out, mine, checked):
    spec = json.loads((case / 'task.json').read_text(encoding='utf-8'))
    folder(case, out, mine / 'base-outcomes.json', spec)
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
        found = []
        for name in sys.argv[2:]:
            case = Path(name).resolve()
            try:
                found.extend(pack(case, out))
            except Exception as error:
                sys.stderr.write(f'{case.name}: {error}\n')
        if not found:
            sys.exit(1)
    with open(out / 'tasks.jsonl', 'a', encoding='utf-8') as rows:
        for row in found:
            rows.write(json.dumps(row) + '\n')
            print(row['id'], len(row['answer']))


if __name__ == '__main__':
    main()
