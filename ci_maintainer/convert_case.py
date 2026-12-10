import ast
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import guards, replay_suite as rs
else:
    import guards
    import replay_suite as rs

LARGE = 3000
WITHHELD = 12
SUITE_SECONDS = 3600
NOT_PACKAGES = ('tests', 'test', 'docs', 'doc', 'examples', 'benchmarks', 'scripts', 'tools')
NOT_MODULES = (*NOT_PACKAGES, '__init__', 'setup', 'noxfile', 'conftest')
TEST_EXTRAS = 'test,tests,testing,dev'
ENV = {'JAX_PLATFORMS': 'cpu', 'MPLBACKEND': 'Agg', 'PYTEST_ADDOPTS': '-o addopts='}
PYTEST_OPTIONS = ('-q', '-p', 'no:cacheprovider', '--continue-on-collection-errors')
MAX_VISIBLE_RED_SHARE = 0.25
REVIEW_FILES = (Path('.ci/last-commit.diff'), Path('.ci/test-timings.txt'))


def sh(*command, **options):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, errors='replace', **options)
    if done.returncode:
        raise RuntimeError(f'{command[0]} {command[1]}: {done.stderr.strip()[-400:]}')
    return done.stdout


def checkout_index(git, tree):
    tree.mkdir()
    sh('git', '-C', tree, f'--git-dir={git}', '--work-tree=.', 'checkout-index', '--all')


def apply_patch(tree, patch, label, cached=False, *, timeout=None):
    result = subprocess.run(['git', '-C', tree, 'apply', '--whitespace=nowarn', *(['--cached'] if cached else []), '-'],
                            input=patch.encode('utf-8') if isinstance(patch, str) else patch, capture_output=True, timeout=timeout,
                            env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(tree.parent.resolve())))
    if result.returncode:
        raise RuntimeError(f'{label} does not apply')


def check_checkout(tree):
    clashes = [name for name in rs.RESERVED if (tree / name).exists() or (tree / name).is_symlink()]
    if clashes:
        raise ValueError(f'reserved checkout root: {", ".join(clashes)}')


def literal_version_assignment(node):
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return False
    if not isinstance(node.value, ast.Constant) or not isinstance(node.value.value, str):
        return False
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return all(isinstance(target, ast.Name) and target.id.strip('_').lower() == 'version' for target in targets)


def version_only(before, fixed):
    try:
        old, new = ast.parse(before or ''), ast.parse(fixed or '')
    except SyntaxError:
        return False
    old_code, new_code = ([ast.dump(node) for node in tree.body if not literal_version_assignment(node)] for tree in (old, new))
    return ast.dump(old) != ast.dump(new) and old_code == new_code


def cut_paths(git, revision):
    delta = sh('git', '-C', git, 'diff', '--cached', '--no-renames', '--name-status', '-z', revision)
    entries = delta.removesuffix('\0').split('\0') if delta else []
    paths = []
    for kind, name in zip(entries[::2], entries[1::2], strict=True):
        path = Path(name)
        if rs.is_test_file(path):
            raise RuntimeError('production patch includes tests')
        if path.suffix != '.py':
            continue
        before = None if kind == 'A' else sh('git', '-C', git, 'show', f'{revision}:{name}')
        fixed = None if kind == 'D' else sh('git', '-C', git, 'show', f':{name}')
        if before != fixed and not version_only(before, fixed):
            paths.append(name)
    if not paths:
        raise RuntimeError('production patch has no eligible Python source changes')
    return paths


def fetch(case, out):
    git = out / 'repo.git'
    sh('git', 'init', '--bare', git)
    url = f'https://github.com/{case["repo"]}'
    diff = None
    if 'patch' in case:
        revision = case['base_commit']
        sh('git', '-C', git, 'fetch', '--depth', '1', url, revision)
        sh('git', '-C', git, 'read-tree', revision)
        apply_patch(git, case['patch'], 'production patch', cached=True)
        changed = cut_paths(git, revision)
        diff = sh('git', '-C', git, '--literal-pathspecs', 'diff', '--cached', '--no-renames', '--no-ext-diff',
                  '--no-textconv', revision, '--', *changed)
        checkout_index(git, out / 'B')
        sh('git', '-C', out / 'B', f'--git-dir={git}', '--work-tree=.', '--literal-pathspecs',
           'restore', '--staged', f'--source={revision}', '--', *changed)
        checkout_index(git, out / 'P')
    else:
        for role in ('B', 'P'):
            revision = case[role]
            sh('git', '-C', git, 'fetch', '--depth', '2', url, revision)
            sh('git', '-C', git, 'archive', '-o', out / f'{role}.tar', revision)
            shutil.unpack_archive(out / f'{role}.tar', out / role)
            (out / f'{role}.tar').unlink()
            if role == 'B':
                changed = sh('git', '-C', git, 'diff', '--name-only', f'{revision}~1', revision).split()
    cutoff = case.get('cutoff') or sh('git', '-C', git, 'show', '-s', '--format=%cI', revision).strip()
    shutil.rmtree(git)
    return changed, cutoff, diff


@contextmanager
def witness_trees(case, out):
    if 'patch' not in case:
        yield out / 'B', out / 'P', out / 'replay-1'
        return
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.rebench-witness-') as private:
        stage = Path(private)
        for role in ('B', 'P'):
            tree = stage / role
            shutil.copytree(out / role, tree, symlinks=True)
            apply_patch(tree, case['test_patch'], f'test_patch on {role}')
        try:
            yield stage / 'B', stage / 'P', stage / 'results'
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(f'PR witness replay failed ({type(error).__name__})') from error


def package_of(tree, repo, recent_changes=()):
    want = repo.split('/')[-1].lower().replace('-', '_')
    found = [(name, source_dir) for source_dir in ('', 'src')
             for name in sorted(p.parent.name for p in (tree / source_dir).glob('*/__init__.py') if p.parent.name not in NOT_PACKAGES)]
    found += [(p.stem, source_dir) for source_dir in ('', 'src') for p in sorted((tree / source_dir).glob('*.py'))
              if p.is_file() and p.stem.isidentifier() and p.stem not in NOT_MODULES and not rs.is_test_file(p)]
    if not found:
        raise RuntimeError('no Python package or module found')
    changed = [path for name in recent_changes if (path := Path(name)).suffix == '.py' and not rs.is_test_file(path)]

    def priority(candidate):
        package, source_dir = candidate
        prefix = Path(source_dir) / package
        match = sum(prefix in path.parents or path == prefix.with_suffix('.py') for path in changed)
        return match, package == want

    return max(found, key=priority)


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
        tools = ['pytest', *(['setuptools<81'] if 'patch' in case else []), *extra]
        try:
            sh('uv', 'pip', 'install', '--python', python, '-r', out / 'pins.txt', *tools)
        except RuntimeError:
            mode = 'pins as recorded'
            sh('uv', 'pip', 'install', '--python', python, '--no-deps', '-r', out / 'pins.txt')
            sh('uv', 'pip', 'install', '--python', python, *tools)
    except RuntimeError:
        mode = 'cutoff'
        projects = [x for role in ('B', 'P') for x in ('-r', declared(out / role))]
        sh('uv', 'pip', 'install', '--python', python, '--exclude-newer', cutoff, *projects, 'pytest', 'setuptools', *extra)
        if install(python, out / 'B', source_dir, '--exclude-newer', cutoff, f'{out / "B"}[{TEST_EXTRAS}]'):
            mode = 'cutoff without test extras'
    frozen = sh('uv', 'pip', 'freeze', '--color', 'never', '--python', python).splitlines()
    (out / 'lock.txt').write_text(''.join(line + '\n' for line in frozen if ' @ file:' not in line), encoding='utf-8')
    return str(python), mode


def locked_python(lock, env, version):
    sh('uv', 'venv', '--python', version, env)
    python = env / 'bin' / 'python'
    sh('uv', 'pip', 'install', '--python', python, '--no-deps', '-r', lock)
    return python


def rebuild(folder, env, version):
    spec = json.loads((folder / 'task.json').read_text(encoding='utf-8'))
    python = locked_python(folder / 'lock.txt', env, version)
    how = ('--no-deps', '--no-build-isolation', folder / 'B') if spec.get('use_locked_backend') else ()
    problem = install(python, folder / 'B', spec.get('source_dir', ''), *how) if spec.get('install') else None
    if problem:
        raise RuntimeError(problem)
    if spec.get('collect_at_build'):
        pytest, run_env = rs.pytest_launch(python, folder / 'B', {**os.environ, **spec.get('env', {})})
        subprocess.run([pytest, '--collect-only', '-q', '-p', 'no:cacheprovider'], cwd=folder / 'B', env=run_env,
                       capture_output=True, timeout=SUITE_SECONDS)


def located(tree, label):
    path, rest = label.split('::', 1) if '::' in label else (label, None)
    found = [p.as_posix() for p in rs.files(tree) if p.name == path]
    return label if rest is None or '/' in path or len(found) != 1 else f'{found[0]}::{rest}'


def scope(case, python, tree, inside):
    files = sorted({case['broken'].split('::')[0], case['preserved'].split('::')[0]} & {p.as_posix() for p in rs.files(tree)})
    top = case['broken'].split('/')[0] if case['broken_is_test'] else next((d for d in ('tests', 'test', inside) if (tree / d).is_dir()), None)
    if 'patch' in case and '/' not in case['broken'].partition('::')[0]:
        top = '.'
    if top is None or not (tree / top).exists():
        raise RuntimeError('no test directory found')
    pytest, env = rs.pytest_launch(python, tree, os.environ)
    listing = subprocess.run([pytest, '--collect-only', '-q', '-p', 'no:cacheprovider', top], cwd=tree, env=env,
                             capture_output=True, text=True, errors='replace', timeout=SUITE_SECONDS).stdout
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
    changed, cutoff, diff = fetch(case, out)
    check_checkout(out / 'B')
    if diff is not None:
        ci = out / 'B' / '.ci'
        if ci.is_symlink() or (ci.exists() and not ci.is_dir()) or any(os.path.lexists(out / 'B' / p) for p in REVIEW_FILES):
            raise ValueError('review context conflicts with a repository path')
    if 'patch' not in case:
        case = dict(case, broken=located(out / 'B', case['broken']), preserved=located(out / 'B', case['preserved']))
    package, source_dir = package_of(out / 'B', case['repo'], changed)
    version = case.get('python') or f'3.{int(cutoff[:4]) - (cutoff[5:7] < "10") - 2012}'
    python, mode = build(case, out, cutoff, version, source_dir, extra)
    not_installed = [install(python, out / role, source_dir) for role in ('P', 'B')][1]
    os.environ.update(ENV)
    if source_dir:
        os.environ['REPLAY_PRE'] = '{tree}/' + source_dir
    options = PYTEST_OPTIONS
    with witness_trees(case, out) as (fixed, before, results):
        targets, count = scope(case, python, fixed, (Path(source_dir) / package).as_posix())
        whole = count <= LARGE and len(targets) == 1
        if 'patch' in case:
            preserved = Path(case['preserved'].partition('::')[0])
            if not any(Path(t) == preserved or Path(t) in preserved.parents for t in targets):
                targets.append(preserved.as_posix())
        summary, base = rs.main(fixed, before, python, results, package, [*options, *targets], SUITE_SECONDS)
    if 'patch' in case:
        targets = [t for t in targets if (out / 'B' / t).exists()]
    args = [*options, *targets]
    status = dict(package=package, python=version, environment=mode, not_installed=not_installed, collected=count, whole=whole, suite=args)
    catching = sorted(summary['passed_at_base_not_at_patch'])
    status.update(base=dict(summary['base_counts']), patched=dict(summary['patched_counts']), catching=len(catching),
                  base_seconds=summary['base']['seconds'])
    if not summary['base_counts'].get('passed'):
        return dict(status, status='the base suite does not run')
    task = dict(package=package, breaking=[], harmless=[], env={k: v for k, v in ENV.items() if k != 'JAX_PLATFORMS'}, recent_changes=changed,
                install=not not_installed)
    if source_dir:
        task['source_dir'] = source_dir
    if 'patch' in case:
        task['cut_pr'] = True
    if 'patch' not in case:
        (out / 'task.json').write_text(json.dumps(task), encoding='utf-8')
    if not case['broken_is_test']:
        return dict(status, status='lead: the suite catches the break' if catching else 'lead: the suite misses the break, caller needed')
    if 'patch' in case:
        if not any(v[1] in ('failed', 'error') for v in summary['passed_at_base_not_at_patch'].values()):
            return dict(status, status='the PR test did not reproduce the break')
        if not (out / 'B' / preserved).is_file():
            return dict(status, status='the preserved test is absent without the PR tests')
        status['pr_tests_withheld'] = True
    else:
        if not any(is_node(key, case['broken']) for key in catching):
            return dict(status, status='the label did not reproduce', broken_at_base={k: v for k, v in base.items() if is_node(k, case['broken'])})
        removed = withhold(out / 'B', catching)
        status['withheld'] = len(removed)
        if len(removed) > WITHHELD:
            return dict(status, status='the suite catches the break broadly')
    summary, base = rs.main(out / 'B', out / 'P', python, out / 'replay-2', package, args, SUITE_SECONDS)
    visible_changes = summary['passed_at_base_not_at_patch']
    suite_seconds = summary['base']['seconds']
    visible_not_passed = sum(v in ('failed', 'error') for v in base.values())
    status.update(collected=len(base), visible_not_passed=visible_not_passed, green=visible_not_passed == 0,
                  suite_seconds=suite_seconds)
    if 'patch' in case:
        if not summary['base_counts'].get('passed'):
            return dict(status, status='no visible test passes without the PR tests')
        if (summary['other_changes'] or summary['only_in_patched']
                or any(after not in ('failed', 'error') for _, after in visible_changes.values())):
            return dict(status, status='the visible suite differs between the revisions')
        if visible_changes:
            task['caught_by_suite'] = ['P']
            task['suite_catches'] = {'P': sorted(visible_changes)}
    elif visible_changes:
        return dict(status, status='still caught after withholding', still=sorted(visible_changes)[:10])
    else:
        (out / 'withheld.json').write_text(json.dumps(removed, indent=1), encoding='utf-8')
    if visible_not_passed > len(base) * MAX_VISIBLE_RED_SHARE:
        return dict(status, status='visible suite exceeds red share limit')
    if diff is not None:
        times = guards.durations(out / 'replay-2' / 'base.xml')
        slowest = sorted(times.items(), key=lambda pair: (-pair[1], pair[0]))[:20]
        timings = f'Visible suite: {suite_seconds:.1f} seconds\n' + ''.join(f'{seconds:.3f}s  {key}\n' for key, seconds in slowest)
        for role in ('B', 'P'):
            (out / role / '.ci').mkdir(exist_ok=True)
            for rel, content in zip(REVIEW_FILES, (diff, timings), strict=True):
                path = out / role / rel
                with path.open('x', encoding='utf-8', newline='\n') as stream:
                    stream.write(content)
                path.chmod(0o444)
    (out / 'base-outcomes.json').write_text(json.dumps(base, indent=1), encoding='utf-8')
    (out / 'task.json').write_text(json.dumps(dict(task, breaking=['P'], suite_seconds=suite_seconds)), encoding='utf-8')
    return dict(status, status='task ready')


def main():
    if sys.argv[1:2] == ['--keep-tests']:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from ci_maintainer import kept_tests
        return kept_tests.main(sys.argv[2:])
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
