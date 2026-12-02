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
SUITE_SECONDS = 3600
NOT_PACKAGES = ('tests', 'test', 'docs', 'doc', 'examples', 'benchmarks', 'scripts', 'tools')
TEST_EXTRAS = 'test,tests,testing,dev'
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
    found = [(name, source_dir) for source_dir in ('', 'src')
             for name in sorted(p.parent.name for p in (tree / source_dir).glob('*/__init__.py') if p.parent.name not in NOT_PACKAGES)]
    if not found:
        raise RuntimeError('no package directory found')
    return next((f for f in found if f[0] == want), found[0])


def install(python, tree, source_dir, *how):
    spots = {tree, tree / source_dir}
    before = {p for spot in spots for p in spot.iterdir()}
    try:
        sh('uv', 'pip', 'install', '--python', python, *(how or ('--no-deps', tree)), env=dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION='0.0.0'))
    except RuntimeError as error:
        return str(error)[-300:]
    finally:
        for p in {p for spot in spots for p in spot.iterdir()} - before:
            if p.name == 'build' or p.name.endswith('.egg-info'):
                shutil.rmtree(p)


def declared(tree):
    found = [p for p in (tree / 'pyproject.toml', tree / 'setup.py') if p.exists()]
    if not found:
        raise RuntimeError('the repository has no pyproject.toml and no setup.py')
    return found[0]


def build(case, out, cutoff, version, source_dir, extra):
    env = out / 'env'
    sh('uv', 'venv', '--python', version, env)
    python = env / 'bin' / 'python'
    mode = 'pins'
    try:
        if not case.get('pins'):
            raise RuntimeError('no pins recorded')
        (out / 'pins.txt').write_text('\n'.join(case['pins']) + '\n', encoding='utf-8')
        try:
            sh('uv', 'pip', 'install', '--python', python, '-r', out / 'pins.txt', 'pytest', *extra)
        except RuntimeError:
            mode = 'pins as recorded'
            sh('uv', 'pip', 'install', '--python', python, '--no-deps', '-r', out / 'pins.txt')
            sh('uv', 'pip', 'install', '--python', python, 'pytest', *extra)
    except RuntimeError:
        mode = 'cutoff'
        projects = [x for role in ('B', 'P') for x in ('-r', declared(out / role))]
        sh('uv', 'pip', 'install', '--python', python, '--exclude-newer', cutoff, *projects, 'pytest', 'setuptools', *extra)
        if install(python, out / 'B', source_dir, '--exclude-newer', cutoff, f'{out / "B"}[{TEST_EXTRAS}]'):
            mode = 'cutoff without test extras'
    frozen = sh('uv', 'pip', 'freeze', '--color', 'never', '--python', python).splitlines()
    (out / 'lock.txt').write_text(''.join(line + '\n' for line in frozen if ' @ file:' not in line), encoding='utf-8')
    return str(python), mode


def rebuild(folder, env, version):
    spec = json.loads((folder / 'task.json').read_text(encoding='utf-8'))
    sh('uv', 'venv', '--python', version, env)
    python = env / 'bin' / 'python'
    sh('uv', 'pip', 'install', '--python', python, '--no-deps', '-r', folder / 'lock.txt')
    problem = install(python, folder / 'B', spec.get('source_dir', '')) if spec.get('install') else None
    if problem:
        raise RuntimeError(problem)


def located(tree, label):
    path, rest = label.split('::', 1) if '::' in label else (label, None)
    found = [p.as_posix() for p in rs.files(tree) if p.name == path]
    return label if rest is None or '/' in path or len(found) != 1 else f'{found[0]}::{rest}'


def scope(case, python, tree, inside):
    files = sorted({case['broken'].split('::')[0], case['preserved'].split('::')[0]} & {p.as_posix() for p in rs.files(tree)})
    top = case['broken'].split('/')[0] if case['broken_is_test'] else next((d for d in ('tests', 'test', inside) if (tree / d).is_dir()), None)
    if top is None or not (tree / top).exists():
        raise RuntimeError('no test directory found')
    listing = subprocess.run([python, '-B', '-c', rs.PATHS + 'import pytest; sys.exit(pytest.main(sys.argv[1:]))', '--collect-only', '-q',
                              '-p', 'no:cacheprovider', top], cwd=tree, capture_output=True, text=True, errors='replace', timeout=SUITE_SECONDS).stdout
    count = sum('::' in line for line in listing.splitlines())
    return ([top] if count <= LARGE or not files else files), count


def is_node(key, node):
    path, *names = node.split('::')
    owner, name = key.split('::', 1)
    return owner.startswith(path[:-3].replace('/', '.')) and name.split('[')[0] == names[-1].split('[')[0].split('.')[-1]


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
    case = dict(case, broken=located(out / 'B', case['broken']), preserved=located(out / 'B', case['preserved']))
    package, source_dir = package_of(out / 'B', case['repo'])
    version = case.get('python') or f'3.{int(cutoff[:4]) - (cutoff[5:7] < "10") - 2012}'
    python, mode = build(case, out, cutoff, version, source_dir, extra)
    not_installed = [install(python, out / role, source_dir) for role in ('P', 'B')][1]
    os.environ.update(ENV)
    if source_dir:
        os.environ['REPLAY_PRE'] = '{tree}/' + source_dir
    args, count = scope(case, python, out / 'B', (Path(source_dir) / package).as_posix())
    whole = count <= LARGE and len(args) == 1
    args = ['-q', '-p', 'no:cacheprovider', '--continue-on-collection-errors', *args]
    status = dict(package=package, python=version, environment=mode, not_installed=not_installed, collected=count, whole=whole, suite=args)
    summary, base = rs.main(out / 'B', out / 'P', python, out / 'replay-1', package, args, SUITE_SECONDS)
    catching = sorted(summary['passed_at_base_not_at_patch'])
    status.update(base=dict(summary['base_counts']), patched=dict(summary['patched_counts']), catching=len(catching),
                  base_seconds=summary['base']['seconds'])
    if not summary['base_counts'].get('passed'):
        return dict(status, status='the base suite does not run')
    task = dict(package=package, breaking=[], harmless=[], env={k: v for k, v in ENV.items() if k != 'JAX_PLATFORMS'}, recent_changes=changed,
                install=not not_installed)
    if source_dir:
        task['source_dir'] = source_dir
    (out / 'task.json').write_text(json.dumps(task), encoding='utf-8')
    if not case['broken_is_test']:
        return dict(status, status='lead: the suite catches the break' if catching else 'lead: the suite misses the break, caller needed')
    if not any(is_node(key, case['broken']) for key in catching):
        return dict(status, status='the label did not reproduce', broken_at_base={k: v for k, v in base.items() if is_node(k, case['broken'])})
    removed = withhold(out / 'B', catching)
    status['withheld'] = len(removed)
    if len(removed) > WITHHELD:
        return dict(status, status='the suite catches the break broadly')
    summary, base = rs.main(out / 'B', out / 'P', python, out / 'replay-2', package, args, SUITE_SECONDS)
    if summary['passed_at_base_not_at_patch']:
        return dict(status, status='still caught after withholding', still=sorted(summary['passed_at_base_not_at_patch'])[:10])
    (out / 'withheld.json').write_text(json.dumps(removed, indent=1), encoding='utf-8')
    (out / 'base-outcomes.json').write_text(json.dumps(base, indent=1), encoding='utf-8')
    (out / 'task.json').write_text(json.dumps(dict(task, breaking=['P'])), encoding='utf-8')
    return dict(status, status='task ready')


def main():
    cases = {c['id']: c for c in map(json.loads, Path(sys.argv[1]).read_text(encoding='utf-8').splitlines())}
    case, out = cases[sys.argv[3]], Path(sys.argv[2]).resolve() / sys.argv[3]
    out.mkdir(parents=True)
    start = time.monotonic()
    try:
        status = convert(case, out, sys.argv[4:])
    except Exception as error:
        status = dict(status=f'failed: {error}'[:1600])
    kept = status['status'] in ('task ready', 'lead: the suite misses the break, caller needed')
    minable = (out / 'task.json').exists() and status.get('whole')
    for run in ('replay-1', 'replay-2'):
        for log in (out / run).glob('*.log'):
            shutil.copy2(log, out / f'{run}-{log.name}')
    for name in ('replay-1', 'replay-2', 'repo.git') + (() if minable else ('env',)) + (() if kept or minable else ('B',)) + (() if kept else ('P',)):
        shutil.rmtree(out / name, ignore_errors=True)
    if not (kept or minable):
        (out / 'task.json').unlink(missing_ok=True)
    status = dict(id=case['id'], repo=case['repo'], seconds=round(time.monotonic() - start), **status)
    (out / 'status.json').write_text(json.dumps(status, indent=1), encoding='utf-8')
    print(json.dumps(status))


if __name__ == '__main__':
    main()
