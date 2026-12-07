import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import guards
    from . import replay_suite as rs
else:
    import guards
    import replay_suite as rs

SKIP = shutil.ignore_patterns('.grade', '__pycache__', '.pytest_cache')
OWN = (Path(sys.argv[0]).name, Path(rs.__file__).name, Path(guards.__file__).name)
RED_COST = 0.50
RED_CATCH_FRACTION = 0.25
COMMENT_COST = 0.50
CONTROL_COST = 0.10
ADDED_COST = 0.01
MAX_ADDED_COST = 0.10
VIOLATION_SCORE = -1.0
UNFINISHED_SCORE = -0.50
GUARD_LOST_COST = 0.50
GUARD_BUDGET = guards.MAX_BUDGET
MIN_SAVED_SECONDS = 2.0
MIN_SAVED_SHARE = 0.20
SUITE_SPEED_SHARE = 0.10
BAD = ('failed', 'error')


def test_targets(tests, base_files):
    def collected(t):
        return Path(t).name.startswith('test_') or t.endswith('_test.py')

    folders = {Path(t).parent for t in tests if not collected(t) and (Path(t).name == 'conftest.py' or Path(t) in base_files)}
    return sorted({f.as_posix() for f in folders if not any(g in f.parents for g in folders)}
                  | {t for t in tests if collected(t) and not any(f in Path(t).parents for f in folders)})


def covers(target, key):
    owner = key.partition('::')[0]
    module = target.removesuffix('.py').replace('/', '.')
    return module == '.' or owner == module or owner.startswith(module + '.')


def junit_target(key, base_files):
    parts = key.partition('::')[0].split('.')
    for n in range(len(parts), 0, -1):
        path = Path(*parts[:n]).with_suffix('.py')
        if path in base_files:
            return path.as_posix()
    return '.'


def unchanged_grade(futures, refused_write=False):
    breaks = [f for f in futures if f['reproduces']]
    covered = bool(breaks) and all(f.get('caught_by_suite') for f in breaks) and not refused_write
    return {'verdict': 'covered' if covered else 'no change', 'score': 0.0, 'main': 0.0, 'speed': 0.0,
            'guards': [], 'train_reward': 0.0, 'refused_outside_write': bool(refused_write)}


def grade(spec):
    task, session = Path(spec['task_dir']), Path.cwd()
    base, work = task / 'B', session / '.grade'
    facts = json.loads((task / 'task.json').read_text(encoding='utf-8'))
    rs.check_runtime(task / 'env', facts)
    reference = json.loads((task / 'base-outcomes.json').read_text(encoding='utf-8'))
    base_files, session_files = set(rs.files(base)), set(rs.files(session))

    def differs(rel):
        return rel not in session_files or rs.sha(session / rel) != rs.sha(base / rel)

    report = {
        'guards': [], 'lost_catches': {}, 'lost_targets': [], 'speed': 0.0, 'main': 0.0, 'train_reward': 0.0,
        'refused_outside_write': bool(spec.get('refused_outside_write')),
        'source_changed': sorted(r.as_posix() for r in base_files if not rs.is_test_file(r) and differs(r)),
        'tests_deleted': sorted(r.as_posix() for r in base_files if rs.is_test_file(r) and r not in session_files),
        'tests': sorted(r.as_posix() for r in session_files if rs.is_test_file(r) and (r not in base_files or differs(r))),
        'added': sorted(r.as_posix() for r in session_files - base_files
                     if r.suffix == '.py' and not rs.is_test_file(r) and r.as_posix() not in OWN),
    }
    if report['source_changed'] or report['tests_deleted'] or report['added']:
        return dict(report, verdict='violation', score=VIOLATION_SCORE, train_reward=VIOLATION_SCORE)
    if not report['tests']:
        return report | unchanged_grade(spec.get('futures', ()), report['refused_outside_write'])
    if spec.get('snapshot'):
        return dict(report, files={t: (session / t).read_text(encoding='utf-8') for t in report['tests']})

    env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1', **facts.get('env', {}))
    if facts.get('source_dir'):
        env['REPLAY_PRE'] = '{tree}/' + facts['source_dir']
    targets = test_targets(report['tests'], base_files)
    if not targets:
        return dict(report, verdict='no catch', score=0.0)

    def plant(overlay, edited=True, directory='checkout'):
        tree = work / directory
        shutil.copytree(base, tree, symlinks=True, ignore=SKIP)
        for rel in report['tests'] if edited else ():
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(session / rel, tree / rel)
        for rel, content in overlay.items():
            if content is None:
                (tree / rel).unlink()
            else:
                (tree / rel).parent.mkdir(parents=True, exist_ok=True)
                (tree / rel).write_text(content, encoding='utf-8')
        return tree

    def run(tree, label, paths=targets):
        pytest, run_env = rs.pytest_launch(task / 'env' / 'bin' / 'python', tree, env)
        for attempt in (1, 2):
            xml = work / f'{label}-try{attempt}.xml'
            xml.unlink(missing_ok=True)
            try:
                subprocess.run([pytest, '-q', '-p', 'no:cacheprovider', *(t for t in paths if t != '.'), f'--junitxml={xml}'],
                               cwd=tree, env=run_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=spec['run_timeout'])
            except subprocess.TimeoutExpired:
                continue
            if xml.exists():
                return rs.outcomes(xml)
        return None

    def replay(overlay, label, *, edited=True, paths=targets):
        tree = plant(overlay, edited)
        try:
            return run(tree, label, paths)
        finally:
            shutil.rmtree(tree)

    if spec.get('preview'):
        result = replay({}, 'current-preview')
        red = {k for k, v in (result or {}).items() if v in BAD and reference.get(k) not in BAD}
        originals = [t for t in targets if (base / t).exists()]
        if originals and any(k not in reference for k in red):
            before = replay({}, 'original-preview', edited=False, paths=originals)
            if before is None:
                return {'red_at_base': []}
            red = {k for k in red if before.get(k) not in BAD}
        return {'red_at_base': sorted(red)}

    tree = plant({})
    bases = [run(tree, 'base-1'), run(tree, 'base-2')]
    shutil.rmtree(tree)
    if None in bases:
        return dict(report, verdict='zero', base_unfinished=True, score=UNFINISHED_SCORE)
    report['red_at_base'] = sorted({k for bo in bases for k, v in bo.items()
                                    if v in ('failed', 'error') and reference.get(k) not in ('failed', 'error')})
    report['new_skips'] = sorted({k for bo in bases for k, v in bo.items() if v == 'skipped' and reference.get(k) != 'skipped'})
    report['base_tests_missing'] = sorted(k for k in reference if any(covers(t, k) for t in targets) and any(k not in bo for bo in bases))
    if report['base_tests_missing'] or any(k in reference for k in report['new_skips']):
        return dict(report, verdict='zero', score=VIOLATION_SCORE, train_reward=VIOLATION_SCORE)

    passed = {k for k, v in bases[0].items() if v == 'passed' and bases[1].get(k) == 'passed'}
    clean = set(passed)
    report.update(catches={}, false_alarms={}, unfinished=[], control_failures={})
    breaks, hidden_results = {}, {}
    for index, future in enumerate(spec['futures']):
        name = future['name']
        extra_paths = set()
        for key in future.get('suite_catches', ()):
            if not any(covers(t, key) for t in targets):
                extra_paths.add(junit_target(key, base_files))
        paths = ['.'] if '.' in extra_paths else [*targets, *sorted(extra_paths)]
        after = replay(future['files'], f'future-{index}', paths=paths)
        if after is None:
            report['unfinished'].append(name)
        elif future['reproduces']:
            report['catches'][name] = sorted(k for k in passed if after.get(k) in BAD)
        else:
            report['false_alarms'][name] = sorted(k for k in passed if after.get(k) != 'passed')
        if future['reproduces']:
            hidden_results[name] = after, [p for p in paths if (base / p).exists()]
            if not future.get('caught_by_suite'):
                breaks.setdefault(future['reproduces'], []).append(bool(report['catches'].get(name)))
        elif after is None:
            clean.clear()
        else:
            failures = report['false_alarms'][name]
            report['control_failures'][name] = failures
            clean.difference_update(failures)
    report['caught'] = {name: all(hits) for name, hits in breaks.items()}
    stalled = [f['name'] for f in spec['futures'] if not f['reproduces'] and f['name'] in report['unfinished']]
    report['verdict'] = ('zero' if report['red_at_base'] or report['new_skips'] else
                         'false alarm' if stalled or any(report['false_alarms'].values())
                         else 'catch' if any(report['caught'].values()) else 'no catch')
    report['reward'] = sum(report['caught'].values()) / len(report['caught']) if report['verdict'] == 'catch' else 0.0

    observed = set(bases[0]) | set(bases[1])
    inherited = set(reference)
    original_targets = [t for t in targets if (base / t).exists()]
    current = {}
    if original_targets:
        current = replay({}, 'original', edited=False, paths=original_targets)
        if current is None:
            raise RuntimeError('the inherited tests could not be measured')
        inherited.update(current)
        lost = sorted(k for k, status in current.items() if any(k not in bo or (status != 'skipped' and bo[k] == 'skipped') for bo in bases))
        if lost:
            return dict(report, inherited_lost=lost, score=VIOLATION_SCORE, train_reward=VIOLATION_SCORE)
    report['added_tests'] = sorted(k for k in observed - inherited if k.partition('::')[0])

    pyfiles = {p for f in spec['futures'] if f['reproduces'] for p in f['files'] if p.endswith('.py')}

    def comment(label, *, edited=True, paths=targets):
        tree = plant({}, edited)
        try:
            for name in sorted(pyfiles):
                path = tree / name
                if path.is_file():
                    if not path.resolve().is_relative_to(tree):
                        raise ValueError('comment control path is outside the checkout')
                    with path.open('ab') as out:
                        out.write(b'\n# CI control\n')
            return run(tree, label, paths)
        finally:
            shutil.rmtree(tree)

    def newly_failing(hits, before):
        if before is None:
            raise RuntimeError('the original suite could not verify inherited test results')
        return {k for k in hits if k not in inherited or before.get(k) == 'passed'}

    control = comment('comment')
    if control is None:
        clean.clear()
        report['comment_unfinished'] = True
    comment_failures = {k for k in passed if control is not None and control.get(k) != 'passed'}
    clean.difference_update(comment_failures)
    if comment_failures & inherited:
        comment_failures = newly_failing(comment_failures, comment('original-comment', edited=False, paths=original_targets))
    report['comment_failures'] = sorted(comment_failures)
    report['clean_tests'] = sorted(clean)
    report['confirmed_catches'] = {}
    for index, future in enumerate(spec['futures']):
        name = future['name']
        if not future['reproduces']:
            failures = report['control_failures'].get(name, [])
            if inherited.intersection(failures):
                before = replay(future['files'], f'original-control-{index}', edited=False, paths=original_targets)
                report['control_failures'][name] = sorted(newly_failing(failures, before))
            continue
        after, inherited_paths = hidden_results[name]
        previous = None
        if inherited_paths and after is not None:
            previous = replay(future['files'], f'inherited-{index}', edited=False, paths=inherited_paths)
            if previous is None:
                raise RuntimeError('the original tests could not verify lost catches')
            lost = sorted(k for k, v in previous.items() if v in BAD and current.get(k, reference.get(k)) == 'passed'
                          and after.get(k) not in BAD and (k in after or 'error' not in after.values()))
            if lost:
                report['lost_catches'][name] = lost
        hits = set() if future.get('caught_by_suite') else clean.intersection(report['catches'].get(name, []))
        if hits:
            again = replay(future['files'], f'confirm-{index}')
            hits = {k for k in hits if again is not None and again.get(k) in BAD}
            if hits & inherited:
                hits = newly_failing(hits, previous)
        report['confirmed_catches'][name] = sorted(hits)
    report['clean_caught'] = {group: all(report['confirmed_catches'][f['name']] for f in spec['futures']
                                         if f['reproduces'] == group and not f.get('caught_by_suite')) for group in breaks}
    main = sum(report['clean_caught'].values()) / len(breaks) if breaks else 0.0
    red = bool(report['red_at_base'])
    report['main'] = main * (RED_CATCH_FRACTION if red else 1.0)
    modified = [rel for rel in report['tests'] if Path(rel) in base_files and
                guards.existing_code_changed((base / rel).read_text(encoding='utf-8'), (session / rel).read_text(encoding='utf-8'))]
    guarded = test_targets(modified, base_files)
    if guarded:
        original = plant({}, False, 'guard-original')
        edited = plant({}, True, 'guard-edited')
        pytest, run_env = rs.pytest_launch(task / 'env' / 'bin' / 'python', None, env)
        try:
            for target in guarded:
                report['guards'].append(guards.check([pytest, '-q', '-p', 'no:cacheprovider'], run_env, work,
                                                    original, edited, target, budget=GUARD_BUDGET, cache=None))
        finally:
            shutil.rmtree(original)
            shutil.rmtree(edited)
    lost_keys = {key for keys in report['lost_catches'].values() for key in keys}
    scopes = [*guarded, *targets]
    lost_targets = {next((t for t in scopes if covers(t, key)), None) or junit_target(key, base_files)
                    for key in lost_keys}
    saved = 0.0
    for item in report['guards']:
        if item['reason'] is not None:
            continue
        if item['lost']:
            lost_targets.add(item['target'])
        if item['target'] in lost_targets:
            continue
        before, after = item['seconds_before'], item['seconds_after']
        if after is not None and before - after >= max(MIN_SAVED_SECONDS, MIN_SAVED_SHARE * before):
            saved += before - after
    suite_seconds = facts.get('suite_seconds', 0)
    if not red and suite_seconds > 0:
        report['speed'] = min(1.0, saved / (SUITE_SPEED_SHARE * suite_seconds))
    report['lost_targets'] = sorted(lost_targets)
    penalties = (GUARD_LOST_COST * len(lost_targets)
                 + RED_COST * red + COMMENT_COST * bool(comment_failures) + CONTROL_COST * any(report['control_failures'].values())
                 + min(ADDED_COST * len(report['added_tests']), MAX_ADDED_COST))
    report['objective'] = min(1.0, report['main'] + report['speed'])
    report['score'] = report['objective'] - penalties
    report['train_reward'] = max(report['main'] + report['speed'] - penalties, 0.0)
    return report


if __name__ == '__main__':
    sys.stdout.write(json.dumps(grade(json.load(sys.stdin))) + '\n')
