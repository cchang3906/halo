import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import grade_collection
    from . import guards
    from . import replay_suite as rs
else:
    import grade_collection
    import guards
    import replay_suite as rs

SKIP = shutil.ignore_patterns('.grade', '__pycache__', '.pytest_cache')
OWN = (Path(sys.argv[0]).name, Path(rs.__file__).name, Path(guards.__file__).name, Path(grade_collection.__file__).name)
SET_ASIDE_COST = 0.10
RESTORED_COST = 0.50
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
    with tempfile.TemporaryDirectory(prefix='ci-pytest-') as plugins:
        return _grade(spec, Path(plugins))


def _grade(spec, plugins):
    task, session = Path(spec['task_dir']), Path.cwd()
    base, work = task / 'B', session / '.grade'
    facts = json.loads((task / 'task.json').read_text(encoding='utf-8'))
    rs.check_runtime(task / 'env', facts)
    kept = next((f['kept_test_measurements'] for f in spec.get('futures', ()) if f.get('kept_tests') is True), None)
    reference = (kept['base_outcomes'] if kept is not None
                 else json.loads((task / 'base-outcomes.json').read_text(encoding='utf-8')))
    base_files, session_files = set(rs.files(base)), set(rs.files(session))

    def differs(rel):
        return rel not in session_files or rs.sha(session / rel) != rs.sha(base / rel)

    report = {
        'restored_files': [], 'set_aside_functions': [], 'unloadable_new_files': [], 'existing_red_before': [],
        'renumbered_cases': {}, 'changed_cases': {},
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

    work.mkdir(exist_ok=True)
    shutil.copyfile(grade_collection.__file__, plugins / 'ci_grade_items.py')
    restored, shadows, unloadable, excluded = {}, {}, set(), set()
    case_map, observations, excluded_cases = {}, {}, set()

    def restore_file(rel, original_items):
        path = Path(rel)
        shadow = path.with_name('_ci_edited_' + path.name)
        while shadow in base_files or shadow in session_files or shadow.as_posix() in shadows:
            shadow = shadow.with_name('_' + shadow.name)
        restored[rel] = shadow.as_posix()
        names = {v[1].partition('::')[2] for v in original_items.values() if v[0] == rel}
        shadows[shadow.as_posix()] = {'original': rel, 'inherited': sorted(names)}

    def selection_env(run_env, edited):
        return dict(run_env, PYTHONPATH=os.pathsep.join((str(plugins), run_env.get('PYTHONPATH', ''))),
                    CI_GRADE_SELECTION=json.dumps({'functions': sorted(excluded), 'cases': sorted(excluded_cases),
                                                   'shadows': shadows} if edited else {}))

    def plant(overlay, edited=True, directory='checkout'):
        tree = work / directory
        shutil.copytree(base, tree, symlinks=True, ignore=SKIP)
        for rel in report['tests'] if edited else ():
            if rel not in unloadable:
                target = tree / restored.get(rel, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(session / rel, target)
        for rel, content in overlay.items():
            if content is None:
                (tree / rel).unlink()
            else:
                (tree / rel).parent.mkdir(parents=True, exist_ok=True)
                (tree / rel).write_text(content, encoding='utf-8')
        return tree

    def run(tree, label, paths=targets, edited=True):
        pytest, run_env = rs.pytest_launch(task / 'env' / 'bin' / 'python', tree, env)
        run_env = selection_env(run_env, edited)
        metadata = work / f'{label}-items.json'
        run_env['CI_GRADE_ITEMS'] = str(metadata)
        paths = [p for p in paths if not edited or p not in unloadable]
        if edited:
            paths.extend(shadow for shadow in shadows if shadow not in paths)
        if not paths:
            observations[label] = {}
            return {}
        for attempt in (1, 2):
            xml = work / f'{label}-try{attempt}.xml'
            xml.unlink(missing_ok=True)
            metadata.unlink(missing_ok=True)
            try:
                proc = subprocess.run([pytest, '--rootdir=.', '-q', '-p', 'no:cacheprovider', '-p', 'ci_grade_items',
                                       '--continue-on-collection-errors', '--maxfail=0', *paths, f'--junitxml={xml}'],
                                      cwd=tree, env=run_env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                      timeout=spec['run_timeout'])
            except subprocess.TimeoutExpired:
                continue
            if xml.exists():
                raw = rs.outcomes(xml)
                items = json.loads(metadata.read_bytes()) if metadata.exists() else {}
                observations[label] = items
                result = {}
                for key, status in raw.items():
                    logical = items[key][3] if key in items else key
                    if edited:
                        logical = case_map.get(logical, logical)
                    result[logical] = status
                return result
            error = re.search(rb"ImportError while loading conftest ['\"]([^'\"]+)['\"]", proc.stderr)
            if edited and error:
                path = (tree / os.fsdecode(error[1])).resolve()
                if path.is_relative_to(tree):
                    rel = path.relative_to(tree).as_posix()
                    if rel in report['tests'] and rel not in unloadable and rel not in restored:
                        if Path(rel) in base_files:
                            restore_file(rel, observations.get('original', {}))
                            path.rename(tree / restored[rel])
                            shutil.copy2(base / rel, path)
                        else:
                            unloadable.add(rel)
                            path.unlink()
                        return run(tree, label, paths, edited)
        return None

    def replay(overlay, label, *, edited=True, paths=targets):
        tree = plant(overlay, edited)
        try:
            return run(tree, label, paths, edited)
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

    original_targets = [t for t in targets if (base / t).exists()]
    current = replay({}, 'original', edited=False, paths=original_targets) if original_targets else {}
    if current is None:
        raise RuntimeError('the inherited tests could not be measured')
    original_items = observations.get('original', {})
    inherited = set(reference) | set(current)
    expected = {k for k in reference if any(covers(t, k) for t in targets if t not in original_targets)} | set(current)
    before = {**reference, **current}
    report['existing_red_before'] = sorted(k for k in expected if before[k] in BAD)

    def base_pair(prefix):
        tree = plant({})
        try:
            return [run(tree, prefix + '-1'), run(tree, prefix + '-2')]
        finally:
            shutil.rmtree(tree)

    bases = base_pair('base')
    if None in bases:
        return dict(report, verdict='zero', base_unfinished=True, score=UNFINISHED_SCORE)
    edited_items = {}
    for i, bo in enumerate(bases):
        items = observations['base-' + str(i + 1)]
        aliases, changed = grade_collection.aliases(original_items, items)
        report['renumbered_cases'].update({k: v for k, v in aliases.items() if k not in changed and v in original_items})
        report['changed_cases'].update(changed)
        case_map.update(aliases)
        bases[i] = {aliases.get(k, k): v for k, v in bo.items()}
        edited_items.update({aliases.get(k, k): m for k, m in items.items()})

    def collection_owner(key):
        if key.startswith('::'):
            return next((p for p in report['tests'] if key[2:] == p[:-3].replace('/', '.')), None)

    damaged = {k for k in expected if any(k not in bo or
               (bo[k] == 'skipped' and before[k] != 'skipped') or
               (bo[k] in BAD and before[k] == 'passed') for bo in bases)}
    original_functions = {v[1] for v in original_items.values()}
    charged_functions = set()
    for bo in bases:
        for key, status in bo.items():
            if status not in BAD or before.get(key) in BAD:
                continue
            owner = collection_owner(key)
            if owner:
                if Path(owner) in base_files:
                    damaged.add(key)
                else:
                    unloadable.add(owner)
            elif key not in inherited and key in edited_items:
                fn = edited_items[key][1]
                charged_functions.add(fn)
                if fn in original_functions:
                    excluded_cases.add(edited_items[key][3])
                else:
                    excluded.add(fn)

    for key in sorted(damaged):
        owner = original_items[key][0] if key in original_items else collection_owner(key) or junit_target(key, base_files)
        if owner not in report['tests']:
            owner = next((p for p in sorted(report['tests'], key=len, reverse=True) if Path(p).name == 'conftest.py'
                          and Path(p).parent in Path(owner).parents and Path(p) in base_files), None)
        if owner is None or owner in restored or Path(owner) not in base_files:
            continue
        restore_file(owner, original_items)
    for path, function, _, _ in edited_items.values():
        if path in restored and function.partition('::')[2] in shadows[restored[path]]['inherited']:
            charged_functions.discard(function)
            excluded.discard(function)
    report['restored_files'] = sorted(restored)
    report['set_aside_functions'] = sorted(charged_functions)
    report['unloadable_new_files'] = sorted(unloadable)
    if restored or unloadable or charged_functions:
        case_map = {k: v for k, v in case_map.items() if edited_items[v][0] not in restored}
        bases = base_pair('scored-base')
        if None in bases:
            return dict(report, verdict='zero', base_unfinished=True, score=UNFINISHED_SCORE,
                        train_reward=max(-1.0, -RESTORED_COST * len(restored)))
    for bo in bases:
        for shadow in shadows:
            bo.pop('::' + shadow[:-3].replace('/', '.'), None)
    report['red_at_base'] = sorted({k for bo in bases for k, v in bo.items() if v in BAD and before.get(k) not in BAD})
    report['new_skips'] = sorted({k for bo in bases for k, v in bo.items() if v == 'skipped' and before.get(k) != 'skipped'})
    report['base_tests_missing'] = sorted(k for k in expected if any(k not in bo for bo in bases))
    if report['red_at_base'] or report['base_tests_missing'] or any(k in inherited for k in report['new_skips']):
        return dict(report, verdict='zero', score=max(-1.0, -RESTORED_COST * len(restored)),
                    train_reward=max(-1.0, -RESTORED_COST * len(restored)))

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
    report['verdict'] = ('zero' if restored or report['new_skips'] else
                         'false alarm' if stalled or any(report['false_alarms'].values())
                         else 'catch' if any(report['caught'].values()) else 'no catch')
    report['reward'] = sum(report['caught'].values()) / len(report['caught']) if report['verdict'] == 'catch' else 0.0

    observed = set(bases[0]) | set(bases[1])
    report['added_tests'] = sorted(k for k in observed - inherited if k.partition('::')[0])
    if (not passed and (charged_functions or unloadable)) and report['verdict'] == 'no catch':
        report['verdict'] = 'zero'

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
            return run(tree, label, paths, edited)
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
    report['main'] = main
    changed_case_files = {edited_items[prior][0] for prior in report['changed_cases'].values()}
    modified = [rel for rel in report['tests'] if Path(rel) in base_files and rel not in restored and
                (rel in changed_case_files or
                 guards.existing_code_changed((base / rel).read_text(encoding='utf-8'), (session / rel).read_text(encoding='utf-8')))]
    guarded = test_targets(set(modified) | (changed_case_files - restored.keys()), base_files)
    if guarded:
        original = plant({}, False, 'guard-original')
        edited = plant({}, True, 'guard-edited')
        pytest, run_env = rs.pytest_launch(task / 'env' / 'bin' / 'python', None, env)
        try:
            for target in guarded:
                options = {'aliases': case_map} if case_map else {}
                report['guards'].append(guards.check([pytest, '--rootdir=.', '-q', '-p', 'no:cacheprovider', '-p', 'ci_grade_items'],
                                                    dict(selection_env(run_env, True), CI_GRADE_EDIT_TREE=str(edited)), work, original, edited, target,
                                                    budget=GUARD_BUDGET, cache=None, **options))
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
    if suite_seconds > 0:
        report['speed'] = min(1.0, saved / (SUITE_SPEED_SHARE * suite_seconds))
    report['lost_targets'] = sorted(lost_targets)
    penalties = (GUARD_LOST_COST * len(lost_targets)
                 + SET_ASIDE_COST * (len(charged_functions) + len(unloadable))
                 + COMMENT_COST * bool(comment_failures) + CONTROL_COST * any(report['control_failures'].values())
                 + min(ADDED_COST * len(report['added_tests']), MAX_ADDED_COST))
    report['objective'] = min(1.0, report['main'] + report['speed'])
    restore_cost = RESTORED_COST * len(restored)
    score = report['objective'] - penalties
    report['score'] = max(-1.0, max(score, 0.0) - restore_cost) if restored else score
    report['train_reward'] = max(-1.0, max(report['main'] + report['speed'] - penalties, 0.0) - restore_cost)
    return report


if __name__ == '__main__':
    sys.stdout.write(json.dumps(grade(json.load(sys.stdin))) + '\n')
