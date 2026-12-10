import argparse
import ast
import configparser
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

import convert_case as cc
import guards
import pack_tasks as pt
import rebench_batch as rb
import replay_suite as rs
from choice_split import repository_key
from rebench_cases import ANCILLARY, PLAIN_FILES, folder_id, held_out

LICENSES = {'MIT', 'Apache-2.0', 'BSD-3-Clause', 'BSD-2-Clause', 'ISC', '0BSD', 'BSL-1.0'}
AUTO_CONFIG = {'scope': ['--rootdir=.']}
FIX_QUERIES = (
    '"make tests pass"', '"fix failing tests"', '"fix failing unit test"', '"broken tests on"',
    '"fix failing CI"', '"fix test failure"', '"fixes failing tests"', '"all tests pass"',
    '"make the tests pass"', '"get tests passing"', '"fix regression" "CI was failing"', '"fix existing test"',
)
COMPATIBILITY_QUERIES = (
    '"random.sample" "3.11"', '"getiterator"', '"getchildren" "3.9"', '"fromstring" "numpy"',
    '"np.asscalar"', '"Pillow 10"', '"ANTIALIAS"', '"use items instead of iteritems"',
    '"time.clock" "perf_counter"', '"base64.encodestring"', '"universal newline" "3.11"',
    '"numpy 2.0" "ptp"', '"ndarray.ptp"', '"scipy" "simpson"', '"pandas 2.0" "append"',
)
REPOSITORY_FIELDS = 'nameWithOwner isFork isPrivate diskUsage licenseInfo{spdxId}'
PR_FIELDS = 'number title body url mergedAt mergeCommit{oid parents(first:1){nodes{oid}}} files(first:10){totalCount nodes{path}}'
TEST_DIRS = {'test', 'tests', 'testing', 'spec', 'specs', 'fixtures', 'test-data', 'testdata', 'utest', 'atest'}
TASK_ID = re.compile(r'^(.+)__(.+)-(\d+)(?:--.*)?$')


def test_path(name):
    path = PurePosixPath(name.lower())
    return (rs.is_test_file(path) or bool(TEST_DIRS.intersection(path.parts)) or path.name in {'test.py', 'tests.py'}
            or path.name.startswith('unittest_') or path.name.endswith('_tests.py'))


def source_candidate(record):
    if record is None:
        raise ValueError('repository metadata unavailable')
    repo = record['nameWithOwner'].lower()
    if record['isFork'] or record.get('isPrivate'):
        raise ValueError('repository is a fork or private')
    if record['diskUsage'] > 180_000:
        raise ValueError('repository size exceeds intake limit')
    license_id = (record['licenseInfo'] or {}).get('spdxId')
    if license_id not in LICENSES:
        raise ValueError('license is outside the source policy')
    pr = record['pullRequest']
    parents = (pr or {}).get('mergeCommit') or {}
    if not pr or not pr['mergedAt'] or not parents.get('parents', {}).get('nodes'):
        raise ValueError('merged pull request and first parent required')
    paths = [PurePosixPath(entry['path']) for entry in pr['files']['nodes']]
    if not 1 <= pr['files']['totalCount'] == len(paths) <= 10:
        raise ValueError('pull request file count exceeds intake limit or is incomplete')
    if any(test_path(path.as_posix()) for path in paths):
        raise ValueError('pull request changes tests or fixtures')
    if any(path.suffix.lower() not in ANCILLARY | {'.py'} and path.name.lower() not in PLAIN_FILES for path in paths):
        raise ValueError('pull request changes non-Python source or unclassified files')
    python_files = [path for path in paths if path.suffix == '.py' and path.name != 'setup.py'
                    and path.parts[0] not in {'.github', 'scripts'}]
    if not 1 <= len(python_files) <= 5:
        raise ValueError('eligible Python source file count')
    return dict(repo=repo, pr=pr['number'], license=license_id, disk=record['diskUsage'], **pr)


def pr_key(repo, number):
    return f'{repository_key(repo)}#{number}'


def rank(seed, key):
    return hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest(), key


def select_candidates(rows, used, *, held, seed, limit):
    used = {key.lower() for key in used}
    eligible = {pr_key(row['repo'], row['pr']): row for row in rows if held_out(row['repo']) == held}
    keys = sorted(eligible.keys() - used, key=lambda key: rank(seed, key))
    return [eligible[key] for key in keys[:limit]]


def used_prs(path):
    used = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        match = TASK_ID.fullmatch(row['id'])
        if match:
            owner, repo, number = match.groups()
            used.update((pr_key(f'{owner}/{repo}', number), pr_key(row['repo'], number)))
    return used


def discover(queries, *, before, held, seed, budget, used, snapshot=None):
    deadline = time.monotonic() + budget
    if snapshot is None:
        snapshot = {'attempts': [], 'leads': {}, 'records': {}}
    leads, attempts, records = (snapshot[name] for name in ('leads', 'attempts', 'records'))

    def gh(*args):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('search time budget elapsed')
        run = subprocess.run(['gh', 'api', *args], capture_output=True, encoding='utf-8',
                             check=True, timeout=min(45, remaining))
        return json.loads(run.stdout)

    for expression in queries:
        query = f'is:pr is:merged language:Python in:title merged:<{before} {expression}'
        try:
            result = gh('search/issues?' + urlencode({'q': query, 'per_page': 95, 'sort': 'created', 'order': 'desc'}))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, TimeoutError) as error:
            attempts.append({'query': query, 'error': type(error).__name__})
            if time.monotonic() >= deadline:
                break
            continue
        attempts.append({'query': query, 'found': len(result['items']), 'total': result['total_count'],
                             'incomplete': result['incomplete_results']})
        for item in result['items']:
            slug = item['repository_url'].rsplit('/repos/', 1)[1]
            key = pr_key(slug, item['number'])
            if held_out(slug) == held and key not in used:
                leads.setdefault(key, []).append(expression)

    keys = sorted(leads.keys() - records.keys(), key=lambda key: rank(seed, key))
    for start in range(0, len(keys), 28):
        batch = keys[start:start + 28]
        fields = []
        for index, key in enumerate(batch):
            slug, number = key.rsplit('#', 1)
            owner, repo = map(json.dumps, slug.split('/'))
            fields.append(f'r{index}:repository(owner:{owner},name:{repo})'
                          f'{{{REPOSITORY_FIELDS} pullRequest(number:{number}){{{PR_FIELDS}}}}}')
        try:
            data = gh('graphql', '-f', 'query={' + ' '.join(fields) + '}')['data']
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, TimeoutError) as error:
            attempts.append({'batch': batch, 'error': type(error).__name__})
            if time.monotonic() >= deadline:
                break
            continue
        records.update({key: data.get(f'r{index}') for index, key in enumerate(batch)})
    return {'attempts': attempts, 'leads': leads, 'records': records}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def prepare_checkouts(row, work, *, preserve_parent_tests=False, historical_sha=None):
    merge = row['mergeCommit']['oid']
    parent = row['mergeCommit']['parents']['nodes'][0]['oid']
    hidden = historical_sha or parent
    if not all(re.fullmatch(r'[0-9a-f]{40}', sha) for sha in (parent, merge, hidden)):
        raise ValueError('full Git object IDs required')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', row['repo']):
        raise ValueError('expected a GitHub repository slug')
    if row['license'] not in LICENSES:
        raise ValueError('license is outside the source policy')
    git = work / 'repo.git'
    cc.sh('git', 'init', '--bare', git)
    cc.sh('git', '-C', git, 'fetch', '--depth', '2', '--no-tags', f'https://github.com/{row["repo"]}', merge,
          timeout=90)
    if cc.sh('git', '-C', git, 'rev-parse', merge + '^1').strip() != parent:
        raise ValueError('merge first parent differs from source metadata')
    if hidden != parent:
        cc.sh('git', '-C', git, 'fetch', '--depth', '1', '--no-tags', f'https://github.com/{row["repo"]}', hidden,
              timeout=90)
    command = ('git', '-C', git, '--literal-pathspecs', 'diff', '--no-renames', '--no-ext-diff', '--no-textconv')
    paths = cc.sh(*command, '--name-only', '-z', parent, merge).rstrip('\0').split('\0')
    production = [name for name in paths if not test_path(name)]
    if not production or (not preserve_parent_tests and paths != production):
        raise ValueError('pinned merge does not have a source-only diff')
    patch = subprocess.check_output([*command, '--binary', parent, merge, '--', *production])
    cc.sh('git', '-C', git, 'read-tree', parent)
    cc.apply_patch(git, patch, 'merged production diff', cached=True, timeout=60)
    changed = cc.cut_paths(git, parent)
    diff = cc.sh(*command, '--cached', parent, '--', *changed)
    cc.checkout_index(git, work / 'B')
    cc.sh('git', '-C', work / 'B', f'--git-dir={git}', '--work-tree=.', '--literal-pathspecs',
          'restore', '--staged', f'--source={hidden}', '--', *changed)
    cc.checkout_index(git, work / 'P')
    for tree in (work / 'B', work / 'P'):
        cc.check_checkout(tree)
        for path in tree.rglob('*'):
            if path.name.lower() == '.git' or (path.is_symlink() and not path.resolve().is_relative_to(tree.resolve())):
                raise ValueError('Git metadata or out-of-checkout link in workspace')
    return changed, diff, git


def write_review(tree, diff, xml, seconds):
    directory = tree / '.ci'
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError('review context conflicts with a repository path')
    directory.mkdir(exist_ok=True)
    times = sorted(guards.durations(xml).items(), key=lambda entry: (-entry[1], entry[0]))[:20]
    timings = f'Visible suite: {seconds:.1f} seconds\n' + ''.join(f'{duration:.3f}s  {node}\n' for node, duration in times)
    for relative, content in zip(cc.REVIEW_FILES, (diff, timings), strict=True):
        path = tree / relative
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(content)
        path.chmod(0o444)


def suite_catches(fixed, hidden):
    if 'passed' not in fixed.values() or set(fixed.values()) & {'failed', 'error'}:
        raise ValueError('accepted checkout must have a green test scope')
    if fixed.keys() != hidden.keys():
        raise ValueError('accepted and historical checkouts must collect the same tests')
    changed = {node for node in fixed if fixed[node] != hidden[node]}
    if not changed or any((fixed[node], hidden[node]) != ('passed', 'failed') for node in changed):
        raise ValueError('historical checkout does not produce only existing assertion failures')
    return sorted(changed)


def replay(python, tree, proof, label, scope, spec, timeout, offline_command, overlay=None):
    env = {'PATH': os.defpath, 'LANG': 'C.UTF-8',
           'PYTHONHASHSEED': '0', 'PYTHONNOUSERSITE': '1', **cc.ENV, **spec['env']}
    if spec['source_dir']:
        env['REPLAY_PRE'] = '{tree}/' + spec['source_dir']
    log = proof / f'{label}.log'
    saved = proof / f'{label}.xml'
    with tempfile.TemporaryDirectory(prefix='covered-replay-') as temp:
        root = Path(temp)
        xml = root / 'suite.xml'
        (root / 'home').mkdir()
        env['HOME'] = str(root / 'home')
        checkout = root / 'checkout'
        shutil.copytree(tree, checkout, symlinks=True)
        for name, content in (overlay or {}).items():
            path = checkout / name
            if content is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding='utf-8')
        pytest, env = rs.pytest_launch(python, checkout, env)
        command = [str(pytest), *cc.PYTEST_OPTIONS, '--tb=short', '-o', 'junit_family=xunit1', *scope, f'--junitxml={xml}']
        tick = time.monotonic()
        with log.open('w', encoding='utf-8') as stream:
            run = subprocess.run(offline_command(command, str(checkout)), cwd=checkout, env=env, timeout=timeout,
                                 stdout=stream, stderr=subprocess.STDOUT)
        seconds = round(time.monotonic() - tick, 1)
        if not xml.exists():
            raise RuntimeError(f'pytest exited {run.returncode} without producing JUnit for {label}')
        shutil.copyfile(xml, saved)
    return {'code': run.returncode, 'seconds': seconds}, rs.outcomes(saved)


def historical_settings(tree):
    from packaging.specifiers import SpecifierSet
    import yaml

    def read(name):
        path = tree / name
        return path.read_text(encoding='utf-8') if path.is_file() else ''

    def workflow_config(text):
        try:
            config = yaml.load(text, Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            return {}
        return config if isinstance(config, dict) else {}

    metadata = tomllib.loads(read('pyproject.toml'))
    project = metadata.get('project', {})
    setup = configparser.ConfigParser(interpolation=None)
    setup.read_string(read('setup.cfg'))
    requires = project.get('requires-python') or setup.get('options', 'python_requires', fallback='')
    allowed = SpecifierSet(requires)
    candidates = []
    explicit = read('.python-version').strip().splitlines()
    if not explicit:
        tox = read('tox.ini') + '\n' + read('setup.cfg')
        candidates.extend(f'3.{v}' for v in re.findall(r'\bpy3(\d{1,2})\b', tox))
        classifiers = [*project.get('classifiers', []), setup.get('metadata', 'classifiers', fallback='')]
        setup_text = read('setup.py')
        if setup_text:
            try:
                setup_ast = ast.parse(setup_text)
            except SyntaxError:
                setup_ast = None
            if setup_ast:
                for arg in ast.walk(setup_ast):
                    if isinstance(arg, ast.keyword) and arg.arg == 'python_requires' and isinstance(arg.value, ast.Constant):
                        if not requires and isinstance(arg.value.value, str):
                            requires = arg.value.value
                            allowed = SpecifierSet(requires)
        classifiers.append(setup_text)
        candidates.extend(v for s in classifiers for v in re.findall(r'Programming Language :: Python :: (3\.\d+)\b', s))
    if not explicit:
        for workflow in sorted((tree / '.github/workflows').glob('*.y*ml')):
            data = workflow_config(workflow.read_bytes())
            for job in data.get('jobs', {}).values():
                matrix = job.get('strategy', {}).get('matrix', {})
                if isinstance(matrix, dict):
                    for name in ('python', 'python-version', 'python_version'):
                        values = matrix.get(name, [])
                        if isinstance(values, list):
                            candidates.extend(values)
                for step in job.get('steps', []):
                    if str(step.get('uses', '')).startswith('actions/setup-python@'):
                        candidates.append((step.get('with') or {}).get('python-version', ''))
        travis = workflow_config(read('.travis.yml'))
        versions = travis.get('python', [])
        candidates.extend(versions if isinstance(versions, list) else [versions])
    tested = [str(v) for v in (explicit or candidates) if re.fullmatch(r'3\.\d+(?:\.\d+)?', str(v))]
    usable = [v for v in tested if int(v.split('.')[1]) >= 8 and (v in allowed or len(v.split('.')) == 2 and v + '.99' in allowed)]
    if tested and not usable:
        raise ValueError('repository Python versions have no supported interpreter matching requires-python')
    if usable:
        version = max(usable, key=lambda v: tuple(map(int, v.split('.'))))
    elif requires:
        version = next((f'3.{n}' for n in range(8, 15) if f'3.{n}.99' in allowed), None)
        if version is None:
            raise ValueError('requires-python excludes the supported interpreters')
    else:
        raise ValueError('Python version absent from the pinned project settings and CI')
    reqfiles = [n for n in ('requirements/test.txt', 'requirements/tests.txt', 'requirements-test.txt',
                            'requirements-tests.txt', 'tests/requirements.txt') if (tree / n).is_file()]
    if not reqfiles:
        reqfiles = [n for n in ('requirements-dev.txt', 'requirements/dev.txt') if (tree / n).is_file()]
    if (tree / 'requirements.txt').is_file():
        reqfiles.insert(0, 'requirements.txt')
    return dict(AUTO_CONFIG, python=version, install=bool(project or 'build-system' in metadata or (tree/'setup.py').is_file()),
                build_requires=metadata.get('build-system', {}).get('requires', ['setuptools', 'wheel']),
                requirement_files=reqfiles, extras=[k for k in project.get('optional-dependencies', {})
                                                     if k.lower() in cc.TEST_EXTRAS.split(',')])


def build_case(row, config, out):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    maintainer = importlib.import_module('ci_maintainer.environment')

    task_id = folder_id(f"{row['repo'].replace('/', '__')}-{row['pr']}")
    proof = out / 'replays' / task_id
    proof.mkdir(parents=True)
    timeout = config.get('timeout', 90)
    with tempfile.TemporaryDirectory(prefix='covered-build-') as temp:
        work = Path(temp) / task_id
        work.mkdir(mode=0o700)
        changed, diff, git = prepare_checkouts(row, work, preserve_parent_tests=config.get('preserve_parent_tests', False),
                                              historical_sha=config.get('historical_sha'))
        b, p = work / 'B', work / 'P'
        automatic = config == AUTO_CONFIG
        if automatic:
            config = historical_settings(b)
        licenses = {path.name: rs.sha(path) for path in b.iterdir()
                    if path.is_file() and path.name.lower().startswith(('license', 'licence', 'copying'))}
        if not licenses and (b / 'setup.cfg').is_file():
            declaration = configparser.ConfigParser(interpolation=None)
            declaration.read(b / 'setup.cfg', encoding='utf-8')
            if declaration.get('metadata', 'license', fallback='').strip() == row['license']:
                licenses['setup.cfg'] = rs.sha(b / 'setup.cfg')
        if not licenses:
            raise ValueError('accepted checkout lacks pinned license evidence')
        parent = row['mergeCommit']['parents']['nodes'][0]['oid']
        merged = row['mergeCommit']['oid']
        hidden_sha = config.get('historical_sha') or parent
        source = {'repo': row['repo'], 'pr': row['pr'], 'url': row['url'], 'parent': parent, 'merge': merged, 'hidden': hidden_sha, 'license': row['license'],
                      'license_files': licenses, 'changed': changed, 'scope': config['scope'], 'config': config}
        write_json(proof / 'provenance.json', source)
        package, src = ((config['package'], config['source_dir']) if {'package', 'source_dir'} <= config.keys()
                        else cc.package_of(b, row['repo'], changed))
        spec = {'package': config.get('package', package), 'source_dir': config.get('source_dir', src),
                    'install': config.get('install', False), 'env': {k: v for k, v in cc.ENV.items() if k != 'JAX_PLATFORMS'}}
        spec['env'].update(config.get('env', {}))
        scope, version = config['scope'], config['python']
        if automatic:
            cc.sh('uv', 'venv', '--python', version, work / 'env')
            python = str(work / 'env/bin/python')
            install = ['uv', 'pip', 'install', '--python', python, '--exclude-newer', row['mergedAt']]
            cc.sh(*install, 'pytest', *config['build_requires'], cwd=b)
            requirements = [x for name in config['requirement_files'] for x in ('-r', name)]
            if spec['install']:
                spec['use_locked_backend'] = True
                extras = ','.join(config['extras'])
                requirements.append('.' + (f'[{extras}]' if extras else ''))
            if requirements:
                cc.sh(*install, '--no-build-isolation', *requirements, cwd=b,
                      env=dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION='0.0.0'))
            frozen = cc.sh('uv', 'pip', 'freeze', '--python', python).splitlines()
            (work/'lock.txt').write_text(''.join(line+'\n' for line in frozen if ' @ file:' not in line))
        else:
            python, _ = cc.build({'pins': config.get('requirements', ['pytest']), 'patch': diff}, work,
                                 row['mergedAt'], version, spec['source_dir'], [])
        hidden_python = python
        if spec['install']:
            hidden_python = cc.locked_python(work / 'lock.txt', work / 'historical-env', version)
            for interpreter, checkout in ((python, b), (hidden_python, p)):
                how = ('--no-deps', '--no-build-isolation', checkout) if spec.get('use_locked_backend') else ()
                if error := cc.install(interpreter, checkout, spec['source_dir'], *how):
                    raise RuntimeError(f'{checkout.name} package installation failed: {error}')

        offline = maintainer.UnprivilegedSandbox()._wrap_command
        def run(tree, name, interpreter=python, overlay=None):
            return replay(interpreter, tree, proof, name, scope, spec, timeout, offline, overlay)

        b_status, fixed = run(b, 'fixed-1')
        if b_status['code'] != 0:
            raise ValueError('accepted checkout pytest failed')
        p_status, hidden = run(p, 'hidden-1', hidden_python)
        witnesses = suite_catches(fixed, hidden)
        if p_status['code'] != 1:
            raise ValueError('historical checkout pytest did not return a test failure')
        if run(b, 'fixed-2')[1] != fixed or run(p, 'hidden-2', hidden_python)[1] != hidden:
            raise ValueError('test results changed between offline replays')
        tests = {}
        for testcase in ET.parse(proof / 'fixed-1.xml').iter('testcase'):
            node = f"{testcase.get('classname')}::{testcase.get('name')}"
            if node not in witnesses:
                continue
            path = testcase.get('file')
            if not path or not (b / path).resolve().is_relative_to(b):
                raise ValueError('witness is missing its original checkout file')
            blob = subprocess.check_output(['git', '-C', git, 'show', f'{parent}:{path}'])
            historical = subprocess.check_output(['git', '-C', git, 'show', f'{hidden_sha}:{path}'])
            if not (b / path).read_bytes() == (p / path).read_bytes() == blob == historical:
                raise ValueError('witness test differs from the historical checkout')
            tests[node] = {'file': path, 'sha256': hashlib.sha256(blob).hexdigest()}
        if tests.keys() != set(witnesses):
            raise ValueError('missing source provenance for inherited witnesses')
        (proof / 'reviewed-witnesses.json').write_text(json.dumps(tests, indent=2) + '\n', encoding='utf-8')

        spec['suite_seconds'] = b_status['seconds']
        write_review(b, diff, proof / 'fixed-1.xml', spec['suite_seconds'])
        write_review(p, diff, proof / 'fixed-1.xml', spec['suite_seconds'])
        write_json(work / 'task.json', dict(spec, breaking=['P'], harmless=[], recent_changes=changed, cut_pr=True,
                                           caught_by_suite=['P'], suite_catches={'P': witnesses}, benchmark_scope=scope))
        write_json(work / 'status.json', {'python': version})
        write_json(work / 'base-outcomes.json', fixed)
        row_data, = pt.pack(work, work.parent)
        task = work.parent / 'tasks' / task_id
        portable = task / 'env'
        cc.rebuild(task, portable, version)
        interpreter = portable / 'bin' / 'python'
        future = json.loads(row_data['answer'])
        if (run(task / 'B', 'portable-fixed', interpreter)[1] != fixed
                or run(task / 'B', 'portable-hidden', interpreter, future[0]['files'])[1] != hidden):
            raise ValueError('rebuilt environment did not reproduce archived pytest outcomes')
        environment = maintainer.MaintainerEnvironment(tasks_root=str(task.parent), max_turns=30, code_timeout=timeout,
                                            run_timeout=timeout, sandbox_backend='local',
                                            sandbox_options={'memory_limit_mb': 0})
        if os.geteuid() == 0:
            work.parent.chmod(0o711)
        try:
            no_edit = environment.grade_saved(task_id, {}, future)
            redundant = environment.grade_saved(task_id, {'test_ci_refrain_probe.py': 'def test_visible_suite_probe():\n    assert True\n'},
                                                future)
        finally:
            environment.close()
        if (no_edit['score'] != 0 or no_edit['verdict'] != 'covered' or no_edit['train_reward'] != 0
                or redundant['verdict'] != 'no catch' or redundant['main'] != 0 or redundant['train_reward'] != 0
                or redundant['score'] >= 0 or any(redundant['lost_catches'].values())):
            raise ValueError('covered task controls differ from expected behavior')
        archive = proof / 'task.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for path in rb.portable_paths(task):
                tar.add(path, arcname=f'tasks/{task_id}/{path.name}')
        label = {'id': task_id, 'repo': row['repo'], 'held_out': held_out(row['repo']), 'kind': 'covered',
                     'suite_seconds': spec['suite_seconds'], 'collected': len(fixed), 'visible_not_passed': 0, 'green': True}
        write_json(proof / 'task-row.json', row_data)
        write_json(proof / 'label.json', label)
        write_json(proof / 'verified.json', dict(source, **label, witnesses=tests, counts_fixed=dict(Counter(fixed.values())),
                                                 counts_hidden=dict(Counter(hidden.values())), archive_sha256=rs.sha(archive),
                                                 no_edit=no_edit, redundant=redundant))
    return label


def main():
    if sys.argv[1:2] == ['verify']:
        parser = argparse.ArgumentParser()
        parser.add_argument('source', type=Path)
        parser.add_argument('config', type=Path, nargs='?')
        parser.add_argument('out', type=Path)
        parser.add_argument('--repo', required=True)
        parser.add_argument('--side', choices=('train', 'test'), required=True)
        args = parser.parse_args(sys.argv[2:])
        if held_out(args.repo) != (args.side == 'test'):
            parser.error('repository belongs to the other split')
        source = json.loads(args.source.read_text(encoding='utf-8'))
        if source['repo'].lower() != args.repo.lower():
            parser.error('source repository differs from the requested repository')
        label = build_case(source, json.loads(args.config.read_text(encoding='utf-8')) if args.config else AUTO_CONFIG, args.out)
        sys.stdout.write(json.dumps(label) + '\n')
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--split', choices=('train', 'test'), required=True)
    parser.add_argument('--used', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--time-seconds', type=float, default=180)
    parser.add_argument('--before', type=date.fromisoformat)
    parser.add_argument('--query', action='append')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--resume', action='store_true')
    build = parser.add_mutually_exclusive_group()
    build.add_argument('--build', action='store_true', help='verify selected PRs with full pytest discovery and repository-declared dependencies')
    build.add_argument('--build-configs', type=Path)
    args = parser.parse_args()
    if args.limit < 1 or args.time_seconds <= 0 or (args.before is None and args.snapshot is None):
        parser.error('positive limit and time budget required, with either --before or --snapshot')
    if args.resume and args.snapshot is None:
        parser.error('--resume requires --snapshot')
    used = used_prs(args.used)
    held = args.split == 'test'
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot = None if args.snapshot is None else json.loads(args.snapshot.read_text(encoding='utf-8'))
    if snapshot is None or args.resume:
        queries = () if args.resume else (args.query or (*FIX_QUERIES, *COMPATIBILITY_QUERIES))
        snapshot = discover(queries, before=args.before, held=held, seed=args.seed, budget=args.time_seconds,
                            used=used, snapshot=snapshot)
        write_json(args.out / 'search-snapshot.json', snapshot)
    ledger, candidates = {}, []
    for key, record in snapshot['records'].items():
        try:
            row = source_candidate(record)
            canonical_key = pr_key(row['repo'], row['pr'])
            if held_out(row['repo']) != held or held_out(key.split('#', 1)[0]) != held:
                raise ValueError('repository belongs to the other split')
            if canonical_key in used or key in used:
                raise ValueError('pull request already used')
        except ValueError as error:
            ledger[key] = {'status': str(error)}
            continue
        candidates.append(row)
        ledger[key] = {'status': 'source candidate, not replayed', 'canonical': canonical_key}
    for key in snapshot['leads'].keys() - snapshot['records'].keys():
        ledger[key] = {'status': 'metadata not retrieved'}
    selected = select_candidates(candidates, used, held=held, seed=args.seed, limit=args.limit)
    write_json(args.out / 'source-eligibility.json', ledger)
    write_json(args.out / 'source-candidates.json', selected)
    if args.build or args.build_configs is not None:
        configurations = json.loads(args.build_configs.read_text(encoding='utf-8')) if args.build_configs else {}
        replayed = {}
        for row in selected:
            key = pr_key(row['repo'], row['pr'])
            if not args.build and key not in configurations:
                continue
            try:
                label = build_case(row, AUTO_CONFIG if args.build else configurations[key], args.out)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                replayed[key] = {'status': 'not qualified', 'reason': str(error)}
            else:
                replayed[key] = {'status': 'verified', 'label': label}
        write_json(args.out / 'replay-results.json', replayed)
    sys.stdout.write(json.dumps({'selected': len(selected), 'eligible': len(candidates), 'reviewed': len(snapshot['records']),
                                 'leads': len(snapshot['leads']), 'search_errors': sum('error' in p for p in snapshot['attempts'])}) + '\n')


if __name__ == '__main__':
    main()
