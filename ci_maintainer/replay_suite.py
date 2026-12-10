import ast
import filecmp
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tokenize
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import NamedTuple

RANK = {'passed': 0, 'skipped': 1, 'failed': 2, 'error': 3}
LINE_ENDING = r'(?:\r\n|(?<!\r)\n|\r(?!\n))'
CONFIG_NAMES = ('pyproject.toml', 'pytest.ini', 'tox.ini', 'setup.cfg', 'noxfile.py')
RESERVED = ('main.py', 'main.sh', 'replay_suite.py', 'guards.py', 'grade_collection.py', '.session', '.grade')
PATHS = ('import os, sys; '
         'sys.path[1:1] = [p.replace("{tree}", os.getcwd()) for p in os.environ.get("REPLAY_PRE", "").split(os.pathsep) if p]; '
         'sys.path += [p for p in os.environ.get("REPLAY_POST", "").split(os.pathsep) if p]; ')


def is_test_file(rel):
    name = rel.name
    in_test_dir = 'tests' in rel.parts[:-1] or 'test' in rel.parts[:-1]
    return name.endswith('.py') and (name.startswith('test_') or name.endswith('_test.py') or name == 'conftest.py' or in_test_dir)


def writable_test(name):
    rel = PurePosixPath(name)
    return (is_test_file(rel) and not rel.is_absolute() and not PureWindowsPath(name).drive
            and '\\' not in name and '\0' not in name and '..' not in rel.parts
            and '.git' not in rel.parts and rel.parts[0] not in RESERVED)


def current_request(text):
    original = 'The latest source diff is in `.ci/last-commit.diff`'
    return text.replace(original, 'There is no git history. The only record of the change is `.ci/last-commit.diff`')


class PytestRun(NamedTuple):
    directory: str
    argv: list
    display: list
    targets: list
    selected: bool
    quiet_cd: bool = False
    continue_on_cd_failure: bool = False
    git_root: bool = False
    show_directory: bool = False
    keyword: str = ""

    def shell(self):
        display = shlex.join(self.display) if self.display else 'cat'
        summary = 'tail -n 1 "$TMPDIR/pytest-output"; ' if self.display[:1] == ['head'] else ''
        target = '"$(git rev-parse --show-toplevel 2>/dev/null || echo .)"' if self.git_root else shlex.quote(self.directory)
        redirect = ' 2>/dev/null' if self.quiet_cd else ''
        on_error = 'cd_failed=1' if self.continue_on_cd_failure else 'exit 1'
        show_directory = 'printf "%s\\n" "$here"; ' if self.show_directory else ''
        return (
            'root=$(pwd -P); cd_failed=0; '
            f'cd -- {target}{redirect} || {on_error}; here=$(pwd -P) || exit 1; '
            'case "$here/" in "$root/"*) ;; *) echo "Error: pytest directory is outside the task checkout" >&2; exit 1;; esac; '
            f'{show_directory}env {shlex.join(self.argv)} >"$TMPDIR/pytest-output" 2>&1; status=$?; '
            f'{display} "$TMPDIR/pytest-output"; {summary}'
            'if [ "$cd_failed" = 1 ]; then printf "\\n[pytest cd stayed at root]\\n"; fi; '
            'printf "\\n[pytest exit=%s root=%s cwd=%s]\\n" "$status" "$root" "${here#"$root"}"; exit "$status"'
        )


def pytest_command(command):
    if not isinstance(command, str):
        return None
    command = command.strip()
    if '\n' in command or '\r' in command:
        return None
    cd = re.match(r'''cd\s+("[^"]*"|'[^']*'|[\w./-]+|\$\(pwd\)|\$PWD)\s*(2>\s*/dev/null\s*)?(&&|;)\s*''', command)
    directory = shlex.split(cd[1])[0] if cd else '.'
    git_root = bool(cd and cd[1] == '"$(git rev-parse --show-toplevel 2>/dev/null || echo .)"')
    if git_root or directory in ('$PWD', '$(pwd)'):
        directory = '.'
    if not re.fullmatch(r'[\w./ -]+', directory) or '..' in PurePosixPath(directory).parts:
        return None
    command = command[cd.end():] if cd else command
    pwd = re.match(r'pwd\s*(&&|;)\s*', command)
    command = command[pwd.end():] if pwd else command
    pipe = re.search(r'\s*\|\s*(tail|head)\s+(-\d+|-n\s+\d+)\s*$', command)
    display = [pipe[1], *pipe[2].split()] if pipe else []
    command = (command[:pipe.start()] if pipe else command).rstrip().removesuffix('2>&1').rstrip()
    if not command or re.search(r'[\n\r;&|<>$`\\]', command):
        return None
    try:
        args = shlex.split(command)
    except ValueError:
        return None
    argv = args.copy()
    targets = []
    selected = marker = False
    keyword = ''
    while args and (re.fullmatch(r'DJANGO_SETTINGS_MODULE=[\w.]+', args[0]) or
                    (re.fullmatch(r'PYTHONPATH=[\w./:]+', args[0]) and
                     all(p and not p.startswith('/') and '..' not in PurePosixPath(p).parts
                         for p in args[0][11:].split(':')))):
        args.pop(0)
    if len(args) >= 3 and args[0] == 'timeout' and re.fullmatch(r'[1-9]\d*s?', args[1]):
        args = args[2:]
    if args[:3] in (['python', '-m', 'pytest'], ['python3', '-m', 'pytest']):
        args = args[2:]
    if not args or args.pop(0) != 'pytest':
        return None
    while args:
        arg = args.pop(0)
        if arg in ('-q', '-v', '-vv', '-s', '-x', '--verbose', '--disable-warnings', '--collect-only', '--tb=short'):
            continue
        if arg in ('-k', '-m') and args and re.fullmatch(r'[\w .()-]+', args[0]):
            selected = True
            expression = args.pop(0)
            if arg == '-k':
                keyword = expression
            else:
                marker = True
            continue
        if (arg.startswith(('/', '-')) or '..' in PurePosixPath(arg).parts
                or not re.fullmatch(r'[\w./:\[\],-]+', arg)):
            return None
        targets.append(arg)
    return PytestRun(directory, argv, display, targets, selected, bool(cd and cd[2]),
                     bool(cd and cd[3] == ';'), git_root, bool(pwd), '' if marker else keyword)


def plain_pytest(command):
    return pytest_command(command) is not None


def edit_mismatch(text, old):
    def location(value, offset):
        line, start = 1, 0
        for ending in re.finditer(LINE_ENDING, value):
            if ending.end() > offset:
                break
            line += 1
            start = ending.end()
        return f'line {line}, column {offset - start + 1}'

    if '\r' not in old and '\r' in text:
        text = re.sub(LINE_ENDING, '\n', text)
    matched, limit = 0, min(len(old), len(text))
    while matched < limit:
        size = (matched + limit + 1) // 2
        if old[:size] in text:
            matched = size
        else:
            limit = size - 1
    width = 32
    detail = f'First difference at old_string {location(old, matched)}. Expected {old[matched:matched + width]!r}.'
    if not matched:
        return detail + ' The first character does not occur in the file. Re-read the file for an exact excerpt.'
    prefix = old[:matched]
    start = text.index(prefix)
    offset = start + matched
    found = repr(text[offset:offset + width]) if offset < len(text) else 'end of file'
    if text.find(prefix, start + 1) >= 0:
        detail += ' The prefix matches multiple locations. This is the first occurrence.'
    return f'{detail} At file {location(text, offset)}, found {found}.'


def apply_test_edit(base, name, old, new, insert_before=None):
    if not writable_test(name):
        path = PurePosixPath(name)
        if (not path.is_absolute() and '..' not in path.parts and path.suffix != '.py'
                and (base / path).resolve().is_relative_to(base.resolve()) and not os.path.lexists(base / path)):
            return f'Write refused: {name!r} is a new non-test artifact.'
        return f'Write refused: {name!r} is outside the allowed test files.'
    path = Path(name)
    if old is None and insert_before is None:
        original = base / path
        if os.path.lexists(original):
            entry = 'a link' if original.is_symlink() else 'already present'
            return f'Write refused: {name!r} is {entry} in the base checkout. Use edit_file to change an existing test.'
        return None
    if path.resolve() != Path.cwd() / path:
        return f'Edit refused: {name!r} is a link or passes through one.'
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, NotADirectoryError):
        return f'File not found: {name!r} (0 matches).'
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        return f'Edit refused: {name!r} must be a regular file with a single link.'
    with os.fdopen(fd, 'rb') as source:
        text = source.read().decode('utf-8', errors='surrogateescape')
    if insert_before is not None:
        if old is not None:
            return 'Supply exactly one of old_string or insert_before.'
        encoded = text.encode('utf-8', errors='surrogateescape')
        try:
            tree = ast.parse(encoded)
        except (SyntaxError, ValueError, UnicodeError):
            return f'Edit refused: {name!r} cannot be parsed to locate insert_before.'
        matches = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                   and n.name == insert_before]
        if len(matches) != 1:
            return f'Edit refused: {name!r} has {len(matches)} declarations named {insert_before!r}.'
        node = matches[0]
        line = node.lineno
        if node.decorator_list:
            first = node.decorator_list[0].lineno
            start_of_statement = True
            for token in tokenize.tokenize(io.BytesIO(encoded.replace(b'\r\n', b'\n').replace(b'\r', b'\n')).readline):
                if token.start[0] > first:
                    break
                if start_of_statement and token.string == '@':
                    line = token.start[0]
                if token.type == tokenize.NEWLINE:
                    start_of_statement = True
                elif token.type not in (tokenize.ENCODING, tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.COMMENT):
                    start_of_statement = False
        offsets = [int(text.startswith('\ufeff')), *(m.end() for m in re.finditer(LINE_ENDING, text))]
        start = end = offsets[line - 1]
    else:
        needle = re.escape(old) if '\r' in old else LINE_ENDING.join(map(re.escape, old.split('\n')))
        matches = re.finditer('(?=(' + needle + '))', text)
        first = next(matches, None)
        count = int(first is not None) + sum(1 for _ in matches)
        if count == 0:
            return f'Edit refused: {name!r} has 0 matches for old_string. {edit_mismatch(text, old)}'
        if count != 1:
            return f'Edit refused: {name!r} has {count} matches for old_string. Supply a unique excerpt.'
        start, end = first.span(1)
    if '\n' in new and '\r' not in new:
        ending = re.search(LINE_ENDING, text[start:end]) or re.search(LINE_ENDING, text)
        if ending:
            new = new.replace('\n', ending[0])
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        updated = Path(tmp) / 'replacement'
        updated.write_bytes((text[:start] + new + text[end:]).encode('utf-8', errors='surrogateescape'))
        updated.chmod(stat.S_IMODE(info.st_mode))
        updated.replace(path)
    return None


def restore_workspace(base, work, task_id, refused_paths=None):
    if not base.is_dir() or base == work or base in work.parents or work in base.parents:
        raise ValueError('workspace restoration requires a separate, existing base checkout')
    changed = []

    def kind(info):
        if info is None:
            return None
        return stat.S_IFLNK if getattr(info, 'st_reparse_tag', 0) else stat.S_IFMT(info.st_mode)

    def remove(path, info):
        if info is not None:
            if stat.S_ISDIR(info.st_mode) and kind(info) == stat.S_IFLNK:
                path.rmdir()
            elif stat.S_ISDIR(info.st_mode):
                shutil.rmtree(path)
            else:
                path.unlink()

    def visit(relative, originals):
        directory = work / relative
        current = {p.name: p.lstat() for p in directory.iterdir()}
        names = originals.keys() | current.keys()
        if relative == Path():
            names.add('.session')
        for name in sorted(names):
            rel = relative / name
            src, dst = base / rel, work / rel
            old, new = originals.get(name), current.get(name)
            before, after = kind(old), kind(new)
            if rel == Path('main.sh'):
                remove(dst, new)
                continue
            if rel == Path('.session'):
                marker = task_id.encode()
                if after == stat.S_IFREG and new.st_nlink == 1 and new.st_size == len(marker) and dst.read_bytes() == marker:
                    continue
                remove(dst, new)
                dst.write_bytes(marker)
                changed.append(rel.as_posix())
                continue
            if before == stat.S_IFDIR or (before is None and after == stat.S_IFDIR):
                if after != stat.S_IFDIR:
                    remove(dst, new)
                    dst.mkdir()
                    changed.append(rel.as_posix())
                mode = stat.S_IMODE(old.st_mode if old else new.st_mode)
                live_mode = stat.S_IMODE(dst.stat().st_mode)
                if live_mode & 0o700 != 0o700:
                    dst.chmod(live_mode | 0o700)
                visit(rel, {p.name: p.lstat() for p in src.iterdir()} if old else {})
                if old is None and not any(dst.iterdir()):
                    dst.rmdir()
                    changed.append(rel.as_posix())
                else:
                    if old and after == stat.S_IFDIR and live_mode not in (mode, mode | 0o700):
                        changed.append(rel.as_posix())
                    if stat.S_IMODE(dst.stat().st_mode) != mode:
                        dst.chmod(mode)
                continue
            if (before in (None, stat.S_IFREG) and writable_test(rel.as_posix())
                and (after is None or (after == stat.S_IFREG and new.st_nlink == 1))):
                continue
            if before == after == stat.S_IFLNK and os.readlink(src) == os.readlink(dst):
                continue
            if (before == after == stat.S_IFREG and new.st_nlink == 1 and new.st_mode in (old.st_mode, old.st_mode | 0o600)
                and old.st_mtime_ns == new.st_mtime_ns and filecmp.cmp(src, dst, shallow=False)):
                if new.st_mode != old.st_mode:
                    dst.chmod(stat.S_IMODE(old.st_mode))
                continue
            remove(dst, new)
            if old:
                shutil.copy2(src, dst, follow_symlinks=False)
            if refused_paths is not None and not writable_test(rel.as_posix()) and (old or rel.suffix == '.py'):
                refused_paths.add(rel.as_posix())
            changed.append(rel.as_posix())

    visit(Path(), {p.name: p.lstat() for p in base.iterdir()})
    return changed


def files(root):
    return sorted(p.relative_to(root) for p in root.rglob('*') if p.is_file())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_visible(ordinary, kept, ordinary_prompt, kept_prompt, test_paths):
    if ordinary_prompt != kept_prompt:
        raise ValueError("kept-tests prompt differs")
    before, after = ({p.relative_to(tree) for p in tree.rglob("*")} for tree in (ordinary, kept))
    test_parents = {p for name in test_paths for p in Path(name).parents}
    for rel in sorted(before | after):
        left, right = ordinary / rel, kept / rel
        if rel in test_parents and rel not in before & after:
            directory = right if rel not in before else left
            if directory.is_dir() and not directory.is_symlink():
                continue
        if rel.as_posix() in test_paths and not (left.is_symlink() or right.is_symlink()):
            if (rel not in before or rel not in after
                    or stat.S_IMODE(left.stat().st_mode) == stat.S_IMODE(right.stat().st_mode)):
                continue
        if rel in before and rel in after and left.is_symlink() == right.is_symlink():
            if left.is_symlink() and os.readlink(left) == os.readlink(right):
                continue
            if not left.is_symlink() and left.is_dir() == right.is_dir():
                if stat.S_IMODE(left.stat().st_mode) == stat.S_IMODE(right.stat().st_mode):
                    if left.is_dir() or sha(left) == sha(right):
                        continue
        raise ValueError(f"kept-tests workspace differs at {rel.as_posix()}")


def outcomes(xml):
    result = {}
    for el in ET.parse(xml).getroot().iter('testcase'):
        key = f"{el.get('classname')}::{el.get('name')}"
        kinds = {child.tag for child in el}
        kind = 'error' if 'error' in kinds else 'failed' if 'failure' in kinds else 'skipped' if 'skipped' in kinds else 'passed'
        if key not in result or RANK[kind] > RANK[result[key]]:
            result[key] = kind
    return result


def check_runtime(environment, facts):
    if facts.get('requires_readonly_environment'):
        if os.name != 'posix' or os.geteuid() == 0 or not (os.statvfs(environment).f_flag & os.ST_RDONLY):
            raise ValueError('this task requires an unprivileged process and a read-only environment mount')


def pytest_launch(python, tree, env):
    bindir = Path(shutil.which(os.fspath(python), path=env.get('PATH')) or python).absolute().parent
    root = str(tree.absolute()) if tree is not None else '.'
    pre = [p.replace('{tree}', root) for p in env.get('REPLAY_PRE', '').split(os.pathsep) if p]
    post = [p for p in env.get('REPLAY_POST', '').split(os.pathsep) if p]
    return bindir / 'pytest', dict(env, TZ='UTC', PATH=os.pathsep.join((str(bindir), env.get('PATH', os.defpath))),
                                  PYTHONPATH=os.pathsep.join([*pre, root, *post]), PYTHONDONTWRITEBYTECODE='1')


def main(base_src, patch_src, python, out, package, pytest_args, timeout=None):
    def run(tree, label):
        pytest, env = pytest_launch(python, tree, dict(os.environ, JAX_PLATFORMS='cpu'))
        where = subprocess.run([python, '-B', '-c', PATHS + f'import {package}; print({package}.__file__)'],
                               cwd=tree, env=env, capture_output=True, text=True)
        xml = out / f'{label}.xml'
        start = time.monotonic()
        with open(out / f'{label}.log', 'w', encoding='utf-8') as log:
            code = subprocess.run([pytest, *pytest_args, f'--junitxml={xml}'],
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
    if sys.argv[1:2] == ['--test-file-edit']:
        issue = apply_test_edit(Path(sys.argv[2]), *json.load(sys.stdin))
        print(issue or 'OK')
        sys.exit(0)
    if sys.argv[1:2] == ['--restore-workspace']:
        if sys.argv[0] != '-' or not sys.flags.isolated:
            sys.exit('Workspace restoration runs only through the isolated sandbox input.')
        base = Path(sys.argv[2]).resolve(strict=True)
        refused_paths = set()
        paths = restore_workspace(base, Path.cwd(), sys.argv[3], refused_paths)
        restored = [p for p in paths
                    if p in refused_paths or not p.startswith('.') or (base / p.split('/')[0]).exists()]
        notices = restored[:8] + ([f'({len(restored) - 8} more)'] if len(restored) > 8 else [])
        if '--write-audit' in sys.argv[4:]:
            response = {'notices': notices, 'refused_outside_write': bool(refused_paths)}
        else:
            response = notices
        sys.stdout.write(json.dumps(response) + '\n')
        sys.exit(0)
    case = Path(sys.argv[1])
    main(case / 'B', case / 'P', sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5:])
