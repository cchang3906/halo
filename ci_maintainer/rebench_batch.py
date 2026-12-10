import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import choice_report
import convert_case as cc
import guards
import pack_tasks as pt
import rebench_cases as rc
import replay_suite as rs

HERE = Path(__file__).resolve().parent
PORTABLE_FILES = ('.python-version', 'activate', 'base-outcomes.json', 'lock.txt', 'task.json')
MANIFESTS = ('tasks.jsonl', 'train-tasks.jsonl', 'held-out-tasks.jsonl', 'labels.jsonl', 'statuses.jsonl')


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run_script(name, args, deadline, **options):
    remaining = deadline - time.monotonic()
    if remaining < 0.001:
        raise TimeoutError('case time limit reached')
    command = ['timeout', '-k', '5', f'{remaining:.3f}', sys.executable, '-B', HERE / name, *args]
    result = subprocess.run(command, capture_output=True, text=True, errors='replace', **options)
    if result.returncode in (124, 137):
        raise TimeoutError('case time limit reached')
    if result.returncode:
        raise RuntimeError(f'{name} exited with code {result.returncode}')
    return result.stdout


def grade(task, futures, test_patch, deadline, run_timeout):
    with tempfile.TemporaryDirectory(prefix='ci-rebench-grade-') as private:
        work = Path(private) / 'workspace'
        shutil.copytree(task / 'B', work, symlinks=True)
        if test_patch is None:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=work, prefix='test_ci_gate_', suffix='.py', delete=False) as gate:
                gate.write('def test_noop():\n    assert True\n')
        else:
            cc.apply_patch(work, test_patch, 'private PR test patch', timeout=max(0, deadline - time.monotonic()))
        spec = {'task_dir': str(task), 'futures': futures, 'run_timeout': run_timeout}
        output = run_script('grader.py', [], deadline, cwd=work, input=json.dumps(spec))
        try:
            return json.loads(output.splitlines()[-1])
        except (IndexError, ValueError) as error:
            raise RuntimeError('grader returned no report') from error


def validate_case(row, case, task, deadline, run_timeout):
    futures = json.loads(row['answer'])
    if any(f.get('kept_tests') for f in futures):
        return True, 'kept-tests fixed and historical controls recorded in the packed answer'
    if not (task / 'env' / 'bin' / 'python').is_file():
        raise ValueError('packed environment is missing')
    baseline = grade(task, futures, None, deadline, run_timeout)
    gold = grade(task, futures, case['test_patch'], deadline, run_timeout)
    if baseline['verdict'] != 'no catch':
        return False, f'no-op graded {baseline["verdict"]}, expected no catch'
    breaks = [f for f in futures if f['reproduces']]
    if breaks and all(f.get('caught_by_suite') for f in breaks):
        if baseline.get('main') != 0 or gold.get('main') != 0 or gold['verdict'] != 'no catch':
            return False, 'covered version did not give both controls zero main with clean verdicts'
        return True, 'covered: no-op and PR tests both scored zero main'
    if gold['verdict'] != 'catch':
        return False, f'PR tests graded {gold["verdict"]}, expected catch'
    if 'clean_caught' in gold:
        clean = gold['clean_caught']
        if not isinstance(clean, dict) or not any(clean.get(future['reproduces']) is True for future in futures):
            return False, 'PR tests did not catch on a clean repeat'
        return True, 'no-op: no catch, PR tests: catch on a clean repeat'
    return True, 'no-op: no catch, PR tests: catch'


def write_ids(path, accepted):
    path.write_text(''.join(f'{name}\n' for name in accepted), encoding='utf-8', newline='\n')


def write_rows(path, rows):
    path.touch(mode=0o600, exist_ok=False)
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')


def task_label(case, row, task, status, work, deadline):
    future, = (f for f in json.loads(row['answer']) if f['reproduces'])
    covered = bool(future.get('caught_by_suite'))
    executed, changed = set(), set()
    if not covered:
        with tempfile.TemporaryDirectory(dir=work, prefix='label-') as private:
            tree = Path(private) / 'checkout'
            shutil.copytree(task / 'B', tree, symlinks=True)
            facts = json.loads((task / 'task.json').read_text(encoding='utf-8'))
            env = dict(os.environ, JAX_PLATFORMS='cpu', **facts['env'])
            if facts.get('source_dir'):
                env['REPLAY_PRE'] = '{tree}/' + facts['source_dir']
            pytest, env = rs.pytest_launch(task / 'env' / 'bin' / 'python', tree, env)
            for name, old in future['files'].items():
                path = tree / name
                if path.is_file():
                    changed.update((name, line) for line in choice_report.changed_functions(path.read_text(encoding='utf-8'), old or ''))
            paths = status['suite'][len(cc.PYTEST_OPTIONS):]
            executed = guards.executed_functions([pytest, *cc.PYTEST_OPTIONS], env, tree, paths, Path(private),
                                                 watch=set(future['files']), timeout=max(0, deadline - time.monotonic()))
            if executed is None:
                raise RuntimeError('visible suite function trace did not complete')
    return {'id': case['id'], 'repo': case['repo'], 'held_out': rc.held_out(case['repo']),
            'kind': choice_report.kind(covered, executed, changed), 'suite_seconds': status['suite_seconds'],
            'collected': status['collected'], 'visible_not_passed': status['visible_not_passed'], 'green': status['green']}


def portable_paths(task):
    base = task / 'B'
    if not base.is_dir() or base.is_symlink():
        raise ValueError('expected a checkout directory at B')
    files = [task / name for name in PORTABLE_FILES]
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'expected a regular file at {path.name}')
    return [base, *files]


def write_archive(out, accepted, scratch):
    staged = scratch / 'tasks.tar.gz'
    staged.touch(mode=0o600, exist_ok=False)
    with tarfile.open(staged, 'w:gz', dereference=False) as archive:
        for name in (*MANIFESTS, 'validated-ids.txt', 'tasks'):
            archive.add(out / name, arcname=name, recursive=False)
        for name in accepted:
            task = out / 'tasks' / name
            archive.add(task, arcname=task.relative_to(out).as_posix(), recursive=False)
            for path in portable_paths(task):
                archive.add(path, arcname=path.relative_to(out).as_posix(), recursive=path.name == 'B')
    return staged.rename(out / staged.name)


def validate(args):
    cases = {case['id']: case for case in read_jsonl(args.cases)}
    store = args.store.resolve()
    index = store / 'tasks.jsonl'
    if args.accepted.resolve() in (args.cases.resolve(), index.resolve()):
        raise ValueError('accepted IDs output must differ from the input files')
    rows = read_jsonl(index)

    def check(row):
        name = row['id']
        try:
            if name != rc.folder_id(name) or name not in cases:
                return False, 'no matching private PR case'
            deadline = time.monotonic() + args.case_timeout
            return validate_case(row, cases[name], store / 'tasks' / name, deadline, args.run_timeout)
        except Exception as error:
            return False, f'validation failed: {error}'

    accepted = []
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        for row, (ok, status) in zip(rows, workers.map(check, rows), strict=True):
            name = row['id']
            sys.stderr.write(f'{name}: {status}\n')
            if ok:
                accepted.append(name)
    write_ids(args.accepted, accepted)
    return {'accepted': len(accepted), 'rejected': len(rows) - len(accepted)}


def select_ranked(args, case_list):
    cohort = rc.ranked_training_pool(args.rank_pool, args.split_index)[:args.limit]
    keys = {row['instance_id']: row for row in cohort}
    ids = {row['id'] for row in cohort}
    allowed = {rc.LICENSE_BY_NAME.get(name.casefold(), name.casefold()) for name in args.licenses}
    cases = {}
    for row in rc.read_rows(args.rows, case_list):
        if row.get('instance_id') in keys:
            try:
                case = rc.as_case(row, args, allowed)
                rc.check_patch(case['patch'], args)
            except (TypeError, ValueError) as error:
                member = keys[row['instance_id']]
                case = dict(id=member['id'], repo=member['repo'], selection_error=str(error))
        elif row.get('id') in ids and 'test_patch' in row:
            case = row
        else:
            continue
        if case['id'] in cases:
            raise ValueError(f"duplicate source row for {case['id']}")
        cases[case['id']] = case
    ordered = []
    for key in cohort:
        name = key['id']
        if name not in cases or rc.repository_key(cases[name]['repo']) != rc.repository_key(key['repo']):
            ordered.append(dict(id=name, repo=key['repo'], selection_error='no matching training source row'))
        else:
            ordered.append(cases[name])
    write_rows(case_list, ordered)
    return {'selected': len(ordered), 'written': sum('selection_error' not in c for c in ordered),
            'repositories': len({rc.repository_key(c['repo']) for c in ordered})}


def batch(args):
    out = args.output.resolve()
    if out.exists():
        raise ValueError('batch output must be a new directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.ci-rebench-') as private:
        scratch = Path(private)
        case_list = scratch / 'cases.jsonl'
        keep_tests = getattr(args, 'keep_tests', False)
        selection = select_ranked(args, case_list) if getattr(args, 'rank_pool', None) else rc.select(args, case_list)
        cases = read_jsonl(case_list)
        ordinary_rows = {}
        if keep_tests:
            ordinary_store = args.ordinary_store.resolve()
            ordinary_rows = rc.by_id(read_jsonl(ordinary_store / 'tasks.jsonl'))
        (out / 'tasks').mkdir(parents=True)

        def prepare(case):
            name = case['id']
            work = scratch / name
            converted, stage = work / 'converted', 'conversion'
            deadline = time.monotonic() + args.case_timeout
            counts = {}
            try:
                if 'selection_error' in case:
                    return None, None, f"selection: {case['selection_error']}", counts
                command = [case_list, converted, name]
                if keep_tests:
                    if name not in ordinary_rows:
                        raise ValueError('matching ordinary task is unavailable')
                    command = ['--keep-tests', *command, ordinary_store, args.rank_pool, args.split_index,
                               '--case-timeout', str(args.case_timeout), '--run-timeout', str(args.run_timeout)]
                run_script('convert_case.py', command, deadline)
                folder = converted / name
                conversion = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
                counts = {k: conversion[k] for k in ('collected', 'visible_not_passed', 'green', 'suite_seconds') if k in conversion}
                if conversion['status'] != 'task ready':
                    return None, None, f'conversion: {conversion["status"]}', counts
                stage, store = 'packing', work / 'store'
                if keep_tests:
                    ordinary = ordinary_store / 'tasks' / name, ordinary_rows[name]
                    counts['kept_test_measurements'] = conversion['kept_test_measurements']
                    row, = pt.pack(folder, store, ordinary=ordinary)
                else:
                    row, = pt.pack(folder, store)
                    stage = 'environment build'
                    run_script('build_envs.py', [store / 'tasks'], deadline, env=dict(os.environ, UV_VENV_RELOCATABLE='1'))
                stage, task = 'validation', store / 'tasks' / name
                accepted, status = validate_case(row, case, task, deadline, args.run_timeout)
                if not accepted:
                    return None, None, f'validation: {status}', counts
                stage = 'labelling'
                if time.monotonic() >= deadline:
                    raise TimeoutError('case time limit reached')
                if keep_tests:
                    label = dict(id=name, repo=case['repo'], held_out=False, kind='covered', kept_tests=True, category='covered',
                                 **{k: v for k, v in counts.items() if k != 'kept_test_measurements'})
                else:
                    label = task_label(case, row, task, conversion, work, deadline)
                stage = 'portable pack'
                portable_paths(task)
                stage = 'publishing'
                task.rename(out / 'tasks' / name)
                return row, label, status, counts
            except Exception as error:
                return None, None, f'{stage} failed: {error}', counts

        rows, labels = [], []
        ledger = out / 'statuses.jsonl'
        ledger.touch(mode=0o600, exist_ok=False)
        with ledger.open('w', encoding='utf-8', newline='\n') as statuses, ThreadPoolExecutor(max_workers=args.jobs) as workers:
            for case, (row, label, status, counts) in zip(cases, workers.map(prepare, cases), strict=True):
                sys.stderr.write(f'{case["id"]}: {status}\n')
                statuses.write(json.dumps(dict(id=case['id'], repo=case['repo'], accepted=row is not None, status=status, **counts)) + '\n')
                statuses.flush()
                if row is not None:
                    rows.append(row)
                    labels.append(label)
        write_rows(out / 'tasks.jsonl', rows)
        write_rows(out / 'labels.jsonl', labels)
        for held_out, filename in ((False, 'train-tasks.jsonl'), (True, 'held-out-tasks.jsonl')):
            write_rows(out / filename, (row for row, label in zip(rows, labels, strict=True) if label['held_out'] == held_out))
        accepted = [row['id'] for row in rows]
        write_ids(out / 'validated-ids.txt', accepted)
        archive = write_archive(out, accepted, scratch)
        return {'selection': selection, 'accepted': len(rows), 'rejected': len(cases) - len(rows), 'archive': str(archive)}


def main():
    parser = argparse.ArgumentParser(description='Prepare or validate SWE-rebench CI maintainer tasks.')
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser(
        'batch', help='select, convert and publish validated tasks and a portable archive',
        epilog='Package selection prefers the candidate with the most changed production Python files, then the '
               'repository-name match. Ties favor packages over flat modules, root over src, then alphabetical order.',
    )
    prepare.add_argument('rows', type=Path)
    prepare.add_argument('output', type=Path)
    rc.add_selection_arguments(prepare)
    prepare.add_argument('--keep-tests', action='store_true')
    prepare.add_argument('--rank-pool', type=Path)
    prepare.add_argument('--split-index', type=Path)
    prepare.add_argument('--ordinary-store', type=Path)
    prepare.add_argument('--dry-run', action='store_true')
    check = commands.add_parser('validate', help='record the accepted IDs from a packed store with built environments')
    check.add_argument('cases', type=Path, help='private case list from rebench_cases.py')
    check.add_argument('store', type=Path)
    check.add_argument('accepted', type=Path, help='output file with one accepted ID per line')
    for command in (prepare, check):
        command.add_argument('--jobs', type=int, default=4)
        command.add_argument('--case-timeout', type=int, default=2700)
        command.add_argument('--run-timeout', type=int, default=900)
    args = parser.parse_args()
    if min(args.jobs, args.case_timeout, args.run_timeout) < 1:
        parser.error('jobs and timeouts must be positive')
    if args.command == 'batch':
        if (args.keep_tests or args.dry_run or args.rank_pool or args.split_index) and not (
                args.rank_pool and args.split_index and args.limit > 0):
            parser.error('ranked preparation requires a positive limit, --rank-pool, and --split-index')
        if args.keep_tests and not (args.dry_run or args.ordinary_store):
            parser.error('--keep-tests requires --ordinary-store for replay')
    try:
        if args.command == 'batch' and args.dry_run:
            selected = rc.ranked_training_pool(args.rank_pool, args.split_index)[:args.limit]
            print(json.dumps({'selected': len(selected), 'ids': [row['id'] for row in selected]}))
            return
        stats = batch(args) if args.command == 'batch' else validate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(stats) + '\n')


if __name__ == '__main__':
    main()
