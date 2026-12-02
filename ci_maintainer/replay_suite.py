import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

RANK = {'passed': 0, 'skipped': 1, 'failed': 2, 'error': 3}
CONFIG_NAMES = ('pyproject.toml', 'pytest.ini', 'tox.ini', 'setup.cfg', 'noxfile.py')
PATHS = ('import os, sys; '
         'sys.path[1:1] = [p.replace("{tree}", os.getcwd()) for p in os.environ.get("REPLAY_PRE", "").split(os.pathsep) if p]; '
         'sys.path += [p for p in os.environ.get("REPLAY_POST", "").split(os.pathsep) if p]; ')


def is_test_file(rel):
    name = rel.name
    in_test_dir = 'tests' in rel.parts[:-1] or 'test' in rel.parts[:-1]
    return name.endswith('.py') and (name.startswith('test_') or name.endswith('_test.py') or name == 'conftest.py' or in_test_dir)


def files(root):
    return sorted(p.relative_to(root) for p in root.rglob('*') if p.is_file())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcomes(xml):
    result = {}
    for el in ET.parse(xml).getroot().iter('testcase'):
        key = f"{el.get('classname')}::{el.get('name')}"
        kinds = {child.tag for child in el}
        kind = 'error' if 'error' in kinds else 'failed' if 'failure' in kinds else 'skipped' if 'skipped' in kinds else 'passed'
        if key not in result or RANK[kind] > RANK[result[key]]:
            result[key] = kind
    return result


def main(base_src, patch_src, python, out, package, pytest_args, timeout=None):
    def run(tree, label):
        paths = [p.replace('{tree}', str(tree)) for p in os.environ.get('REPLAY_PRE', '').split(os.pathsep) if p] + [str(tree)]
        env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join(paths))
        where = subprocess.run([python, '-B', '-c', PATHS + f'import {package}; print({package}.__file__)'],
                               cwd=tree, env=env, capture_output=True, text=True)
        xml = out / f'{label}.xml'
        start = time.monotonic()
        with open(out / f'{label}.log', 'w', encoding='utf-8') as log:
            code = subprocess.run([python, '-B', '-c', PATHS + 'import pytest; sys.exit(pytest.main(sys.argv[1:]))', *pytest_args, f'--junitxml={xml}'],
                                  cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        if not xml.exists():
            tail = (out / f'{label}.log').read_text(encoding='utf-8', errors='replace')[-800:]
            raise RuntimeError(f'pytest exit {code} at {label} wrote no results: {where.stderr.strip()[-300:]} | {tail}')
        return dict(package_file=where.stdout.strip(), exit_code=code, seconds=round(time.monotonic() - start, 1)), outcomes(xml)

    base, patched = out / 'base', out / 'patched'
    shutil.copytree(base_src, base, symlinks=True)
    shutil.copytree(patch_src, patched, symlinks=True)
    for rel in files(patched):
        if is_test_file(rel):
            (patched / rel).unlink()
    base_tests = [rel for rel in files(base) if is_test_file(rel)]
    for rel in base_tests:
        (patched / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / rel, patched / rel)

    frozen = dict(
        tests={rel.as_posix(): sha(base / rel) for rel in base_tests},
        ci={rel.as_posix(): sha(base / rel) for rel in files(base)
            if rel.parts[:2] == ('.github', 'workflows') or rel.name in CONFIG_NAMES},
        tests_changed_by_patch=sorted(rel.as_posix() for rel in base_tests
                                      if not (patch_src / rel).exists() or sha(patch_src / rel) != sha(base / rel)),
        tests_added_by_patch=sorted(rel.as_posix() for rel in files(patch_src)
                                    if is_test_file(rel) and not (base_src / rel).exists()),
    )
    (out / 'frozen.json').write_text(json.dumps(frozen, indent=1), encoding='utf-8')

    b, bo = run(base, 'base')
    p, po = run(patched, 'patched')
    changed = {k: [bo[k], po.get(k, 'missing')] for k in bo if po.get(k, 'missing') != bo[k]}
    summary = dict(
        pytest_args=pytest_args,
        base=b, patched=p,
        base_counts=Counter(bo.values()), patched_counts=Counter(po.values()),
        passed_at_base_not_at_patch={k: v for k, v in changed.items() if v[0] == 'passed'},
        other_changes={k: v for k, v in changed.items() if v[0] != 'passed'},
        only_in_patched=sorted(set(po) - set(bo)),
    )
    (out / 'base-outcomes.json').write_text(json.dumps(bo, indent=1), encoding='utf-8')
    (out / 'patched-outcomes.json').write_text(json.dumps(po, indent=1), encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('base', 'patched', 'base_counts', 'patched_counts')}, indent=1))
    print('passed at base, not at patch:', len(summary['passed_at_base_not_at_patch']))
    print('other changes:', len(summary['other_changes']), '| only in patched:', len(summary['only_in_patched']))
    print('tests changed by patch:', len(frozen['tests_changed_by_patch']), '| added by patch:', len(frozen['tests_added_by_patch']))
    return summary, bo


if __name__ == '__main__':
    case = Path(sys.argv[1])
    main(case / 'B', case / 'P', sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5:])
