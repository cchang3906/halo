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

import convert_case as cc
import pack_tasks as pt
import rebench_cases as rc

HERE = Path(__file__).resolve().parent
PORTABLE_FILES = ('.python-version', 'activate', 'base-outcomes.json', 'lock.txt', 'task.json')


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
    if not (task / 'env' / 'bin' / 'python').is_file():
        raise ValueError('packed environment is missing')
    futures = json.loads(row['answer'])
    baseline = grade(task, futures, None, deadline, run_timeout)
    gold = grade(task, futures, case['test_patch'], deadline, run_timeout)
    if baseline['verdict'] != 'no catch':
        return False, f'no-op graded {baseline["verdict"]}, expected no catch'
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
        for name in ('tasks.jsonl', 'validated-ids.txt', 'tasks'):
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


def batch(args):
    out = args.output.resolve()
    if out.exists():
        raise ValueError('batch output must be a new directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.ci-rebench-') as private:
        scratch = Path(private)
        case_list = scratch / 'cases.jsonl'
        selection = rc.select(args, case_list)
        cases = read_jsonl(case_list)
        (out / 'tasks').mkdir(parents=True)

        def prepare(case):
            name = case['id']
            work = scratch / name
            converted, stage = work / 'converted', 'conversion'
            deadline = time.monotonic() + args.case_timeout
            try:
                run_script('convert_case.py', [case_list, converted, name], deadline)
                folder = converted / name
                status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))['status']
                if status != 'task ready':
                    return None, f'conversion: {status}'
                stage, store = 'packing', work / 'store'
                row, = pt.pack(folder, store)
                stage = 'environment build'
                run_script('build_envs.py', [store / 'tasks'], deadline, env=dict(os.environ, UV_VENV_RELOCATABLE='1'))
                stage, task = 'validation', store / 'tasks' / name
                accepted, status = validate_case(row, case, task, deadline, args.run_timeout)
                if not accepted:
                    return None, f'validation: {status}'
                stage = 'portable pack'
                portable_paths(task)
                stage = 'publishing'
                task.rename(out / 'tasks' / name)
                return row, status
            except Exception as error:
                return None, f'{stage} failed: {error}'

        rows = []
        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            for case, (row, status) in zip(cases, workers.map(prepare, cases), strict=True):
                sys.stderr.write(f'{case["id"]}: {status}\n')
                if row is not None:
                    rows.append(row)
        index = out / 'tasks.jsonl'
        index.touch(mode=0o600, exist_ok=False)
        index.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8', newline='\n')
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
    try:
        stats = batch(args) if args.command == 'batch' else validate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(stats) + '\n')


if __name__ == '__main__':
    main()
