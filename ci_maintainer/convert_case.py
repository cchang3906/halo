import ast
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import replay_suite as rs

LARGE = 3000
WITHHELD = 12
NOT_PACKAGES = ('tests', 'test', 'docs', 'doc', 'examples', 'benchmarks', 'scripts', 'tools')
ENV = {'JAX_PLATFORMS': 'cpu', 'MPLBACKEND': 'Agg', 'PYTEST_ADDOPTS': '-o addopts='}


def sh(*command, **options):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, errors='replace', **options)
    if done.returncode:
        raise RuntimeError(f'{command[0]} {command[1]}: {done.stderr.strip()[-400:]}')
    return done.stdout


def fetch(case, out):
    git = out / 'repo.git'
    sh('git', 'init', '--bare', git)
    for role in ('B', 'P'):
        sh('git', '-C', git, 'fetch', '--depth', '2', f'https://github.com/{case["repo"]}', case[role])
        sh('git', '-C', git, 'archive', '-o', out / f'{role}.tar', case[role])
        shutil.unpack_archive(out / f'{role}.tar', out / role)
        (out / f'{role}.tar').unlink()
        if role == 'B':
            changed = sh('git', '-C', git, 'diff', '--name-only', f'{case["B"]}~1', case['B']).split()
    cutoff = case.get('cutoff') or sh('git', '-C', git, 'show', '-s', '--format=%cI', case['P']).strip()
    shutil.rmtree(git)
    return changed, cutoff


def package_of(tree, repo):
    want = repo.split('/')[-1].lower().replace('-', '_')
    for source_dir in ('', 'src'):
        names = sorted(p.parent.name for p in (tree / source_dir).glob('*/__init__.py') if p.parent.name not in NOT_PACKAGES)
        if names:
            return (want if want in names else names[0]), source_dir
    raise RuntimeError('no package directory found')


def build(case, out, cutoff, extra):
    env = out / 'env'
    sh('uv', 'venv', '--python', case.get('python') or '3.12', env)
    python = env / 'bin' / 'python'
    mode = 'pins'
    try:
        if not case.get('pins'):
            raise RuntimeError('no pins recorded')
        (out / 'pins.txt').write_text('\n'.join(case['pins']) + '\n', encoding='utf-8')
        sh('uv', 'pip', 'install', '--python', python, '-r', out / 'pins.txt', *extra)
    except RuntimeError:
        mode = 'cutoff'
        projects = [x for role in ('B', 'P') for x in ('-r', out / role / 'pyproject.toml')]
        sh('uv', 'pip', 'install', '--python', python, '--exclude-newer', cutoff, *projects, 'pytest', *extra)
    (out / 'lock.txt').write_text(sh('uv', 'pip', 'freeze', '--python', python), encoding='utf-8')
    return str(python), mode


def scope(case, python, tree):
    files = sorted({case['broken'].split('::')[0], case['preserved'].split('::')[0]} & {p.as_posix() for p in rs.files(tree)})
    top = case['broken'].split('/')[0] if case['broken_is_test'] else next((d for d in ('tests', 'test') if (tree / d).is_dir()), None)
    if top is None or not (tree / top).exists():
        raise RuntimeError('no test directory found')
    listing = subprocess.run([python, '-B', '-c', rs.PATHS + 'import pytest; sys.exit(pytest.main(sys.argv[1:]))', '--collect-only', '-q',
                              '-p', 'no:cacheprovider', top], cwd=tree, capture_output=True, text=True, errors='replace').stdout
    count = sum('::' in line for line in listing.splitlines())
    return ([top] if count <= LARGE or not files else files), count


def is_node(key, node):
    path, *names = node.split('::')
    owner, name = key.split('::', 1)
    return owner.startswith(path[:-3].replace('/', '.')) and name.split('[')[0] == names[-1].split('[')[0]


def withhold(tree, catching):
    wanted = collections.defaultdict(set)
    for key in catching:
        owner, name = key.split('::', 1)
        parts = owner.split('.')
        cut = next(n for n in range(len(parts), 0, -1) if (tree / Path(*parts[:n])).with_suffix('.py').is_file())
        wanted[Path(*parts[:cut]).with_suffix('.py')].add((tuple(parts[cut:]), name.split('[')[0]))
    removed = []
    for rel, targets in wanted.items():
        lines = (tree / rel).read_text(encoding='utf-8').splitlines(keepends=True)
        found, chosen = [], {}

        def visit(node, classes):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, classes + (child.name,))
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found.append((classes, child))

        visit(ast.parse(''.join(lines)), ())
        for classes, name in targets:
            matches = [d for c, d in found if c == classes and name.startswith(d.name)]
            if matches:
                chosen[max(matches, key=lambda d: len(d.name)).lineno] = max(matches, key=lambda d: len(d.name))
        for d in sorted(chosen.values(), key=lambda d: d.lineno, reverse=True):
            start = min([d.lineno, *(x.lineno for x in d.decorator_list)]) - 1
            removed.append(dict(file=rel.as_posix(), name=d.name, source=''.join(lines[start:d.end_lineno])))
            lines[start:d.end_lineno] = [' ' * d.col_offset + 'pass\n']
        (tree / rel).write_text(''.join(lines), encoding='utf-8')
    return removed


def convert(case, out, extra):
    changed, cutoff = fetch(case, out)
    package, source_dir = package_of(out / 'B', case['repo'])
    python, mode = build(case, out, cutoff, extra)
    os.environ.update(ENV)
    if source_dir:
        os.environ['REPLAY_PRE'] = '{tree}/' + source_dir
    args, count = scope(case, python, out / 'B')
    args = ['-q', '-p', 'no:cacheprovider', *args]
    status = dict(package=package, environment=mode, collected=count, suite=args)
    summary, base = rs.main(out / 'B', out / 'P', python, out / 'replay-1', package, args)
    catching = sorted(summary['passed_at_base_not_at_patch'])
    status.update(base=dict(summary['base_counts']), patched=dict(summary['patched_counts']), catching=len(catching),
                  patched_log=(out / 'replay-1' / 'patched.log').read_text(encoding='utf-8', errors='replace')[-700:])
    if not summary['base_counts'].get('passed'):
        return dict(status, status='the base suite does not run')
    if not case['broken_is_test']:
        return dict(status, status='lead: the suite catches the break' if catching else 'lead: the suite misses the break, caller needed')
    if not any(is_node(key, case['broken']) for key in catching):
        return dict(status, status='the label did not reproduce', broken_at_base={k: v for k, v in base.items() if is_node(k, case['broken'])})
    removed = withhold(out / 'B', catching)
    status['withheld'] = len(removed)
    if len(removed) > WITHHELD:
        return dict(status, status='the suite catches the break broadly')
    summary, base = rs.main(out / 'B', out / 'P', python, out / 'replay-2', package, args)
    if summary['passed_at_base_not_at_patch']:
        return dict(status, status='still caught after withholding', still=sorted(summary['passed_at_base_not_at_patch'])[:10])
    (out / 'withheld.json').write_text(json.dumps(removed, indent=1), encoding='utf-8')
    (out / 'base-outcomes.json').write_text(json.dumps(base, indent=1), encoding='utf-8')
    task = dict(package=package, breaking=['P'], harmless=[], env={k: v for k, v in ENV.items() if k != 'JAX_PLATFORMS'}, recent_changes=changed)
    if source_dir:
        task['source_dir'] = source_dir
    (out / 'task.json').write_text(json.dumps(task), encoding='utf-8')
    return dict(status, status='task ready')


def main():
    cases = {c['id']: c for c in map(json.loads, Path(sys.argv[1]).read_text(encoding='utf-8').splitlines())}
    case, out = cases[sys.argv[3]], Path(sys.argv[2]).resolve() / sys.argv[3]
    out.mkdir(parents=True)
    start = time.monotonic()
    try:
        status = convert(case, out, sys.argv[4:])
    except Exception as error:
        status = dict(status=f'failed: {error}'[:600])
    kept = status['status'] in ('task ready', 'lead: the suite misses the break, caller needed')
    for name in ('env', 'replay-1', 'replay-2', 'repo.git') + (() if kept else ('B', 'P')):
        shutil.rmtree(out / name, ignore_errors=True)
    status = dict(id=case['id'], repo=case['repo'], seconds=round(time.monotonic() - start), **status)
    (out / 'status.json').write_text(json.dumps(status, indent=1), encoding='utf-8')
    print(json.dumps(status))


if __name__ == '__main__':
    main()
