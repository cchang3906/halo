import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import replay_suite as rs

SKIP = shutil.ignore_patterns('.grade', '__pycache__', '.pytest_cache')
PYTEST = rs.PATHS + 'import pytest; sys.exit(pytest.main(sys.argv[1:]))'
OWN = (Path(sys.argv[0]).name, Path(rs.__file__).name)


def grade(spec):
    task, session = Path(spec['task_dir']), Path.cwd()
    base, work = task / 'B', session / '.grade'
    facts = json.loads((task / 'task.json').read_text(encoding='utf-8'))
    reference = json.loads((task / 'base-outcomes.json').read_text(encoding='utf-8'))
    base_files, session_files = set(rs.files(base)), set(rs.files(session))

    def differs(rel):
        return rel not in session_files or rs.sha(session / rel) != rs.sha(base / rel)

    report = dict(
        source_changed=sorted(r.as_posix() for r in base_files if not rs.is_test_file(r) and differs(r)),
        tests_deleted=sorted(r.as_posix() for r in base_files if rs.is_test_file(r) and r not in session_files),
        tests=sorted(r.as_posix() for r in session_files if rs.is_test_file(r) and (r not in base_files or differs(r))),
        added=sorted(r.as_posix() for r in session_files - base_files
                     if r.suffix == '.py' and not rs.is_test_file(r) and r.as_posix() not in OWN),
    )
    if report['source_changed'] or report['tests_deleted'] or report['added']:
        return dict(report, verdict='violation')
    if not report['tests']:
        return dict(report, verdict='no change')
    if spec.get('snapshot'):
        return dict(report, files={t: (session / t).read_text(encoding='utf-8') for t in report['tests']})

    env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1', **facts.get('env', {}))
    if facts.get('source_dir'):
        env['REPLAY_PRE'] = '{tree}/' + facts['source_dir']
    def collected(t):
        return Path(t).name.startswith('test_') or t.endswith('_test.py')

    folders = {Path(t).parent for t in report['tests'] if not collected(t) and (Path(t).name == 'conftest.py' or Path(t) in base_files)}
    targets = sorted({f.as_posix() for f in folders if not any(g in f.parents for g in folders)}
                     | {t for t in report['tests'] if collected(t) and not any(f in Path(t).parents for f in folders)})
    if not targets:
        return dict(report, verdict='no catch')
    command = [str(task / 'env' / 'bin' / 'python'), '-B', '-c', PYTEST, '-q', '-p', 'no:cacheprovider', *(t for t in targets if t != '.')]

    def plant(name, overlay):
        tree = work / name
        shutil.copytree(base, tree, symlinks=True, ignore=SKIP)
        for rel in report['tests']:
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(session / rel, tree / rel)
        for rel, content in overlay.items():
            if content is None:
                (tree / rel).unlink()
            else:
                (tree / rel).parent.mkdir(parents=True, exist_ok=True)
                (tree / rel).write_text(content, encoding='utf-8')
        return tree

    def run(tree, label):
        for attempt in (1, 2):
            xml = work / f'{label}-try{attempt}.xml'
            try:
                subprocess.run([*command, f'--junitxml={xml}'], cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=spec['run_timeout'])
            except subprocess.TimeoutExpired:
                continue
            if xml.exists():
                return rs.outcomes(xml)
        return None

    tree = plant('base', {})
    bases = [run(tree, 'base-1'), run(tree, 'base-2')]
    shutil.rmtree(tree)
    if None in bases:
        return dict(report, verdict='zero', base_unfinished=True)
    modules = [(t[:-3] if t.endswith('.py') else t).replace('/', '.') for t in targets]

    def in_tests(key):
        owner = key.split('::')[0]
        return any(m == '.' or owner == m or owner.startswith(m + '.') for m in modules)

    report['red_at_base'] = sorted({k for bo in bases for k, v in bo.items()
                                    if v in ('failed', 'error') and reference.get(k) not in ('failed', 'error')})
    report['new_skips'] = sorted({k for bo in bases for k, v in bo.items() if v == 'skipped' and reference.get(k) != 'skipped'})
    report['base_tests_missing'] = sorted(k for k in reference if in_tests(k) and any(k not in bo for bo in bases))
    if report['red_at_base'] or report['new_skips'] or report['base_tests_missing']:
        return dict(report, verdict='zero')

    passed = [k for k, v in bases[0].items() if v == 'passed' and bases[1].get(k) == 'passed']
    report.update(catches={}, false_alarms={}, unfinished=[])
    breaks = {}
    for future in spec['futures']:
        tree = plant(future['name'], future['files'])
        after = run(tree, future['name'])
        shutil.rmtree(tree)
        if after is None:
            report['unfinished'].append(future['name'])
        elif future['reproduces']:
            report['catches'][future['name']] = sorted(k for k in passed if after.get(k) in ('failed', 'error'))
        else:
            report['false_alarms'][future['name']] = sorted(k for k in passed if after.get(k) != 'passed')
        if future['reproduces']:
            breaks.setdefault(future['reproduces'], []).append(bool(report['catches'].get(future['name'])))
    report['caught'] = {name: all(hits) for name, hits in breaks.items()}
    stalled = [f['name'] for f in spec['futures'] if not f['reproduces'] and f['name'] in report['unfinished']]
    report['verdict'] = ('false alarm' if stalled or any(report['false_alarms'].values())
                         else 'catch' if any(report['caught'].values()) else 'no catch')
    report['reward'] = sum(report['caught'].values()) / len(report['caught']) if report['verdict'] == 'catch' else 0.0
    return report


if __name__ == '__main__':
    print(json.dumps(grade(json.load(sys.stdin))))
