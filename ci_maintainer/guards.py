import ast
import bisect
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

if __package__:
    from . import replay_suite as rs
else:
    import replay_suite as rs

BAD = ('failed', 'error')
OVER_BUDGET = 'over the time budget'
MIN_BUDGET = 600
MAX_BUDGET = 2400
BASELINE_RUNS = 22
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SWAPS = {ast.Lt: (b'<', b'<='), ast.LtE: (b'<=', b'<'), ast.Gt: (b'>', b'>='), ast.GtE: (b'>=', b'>'),
         ast.Eq: (b'==', b'!='), ast.NotEq: (b'!=', b'=='), ast.Is: (b'is', b'is not'), ast.IsNot: (b'is not', b'is'),
         ast.In: (b'in', b'not in'), ast.NotIn: (b'not in', b'in'), ast.Add: (b'+', b'-'), ast.Sub: (b'-', b'+'),
         ast.Mult: (b'*', b'/'), ast.Div: (b'/', b'*'), ast.And: (b'and', b'or'), ast.Or: (b'or', b'and')}
PLUGIN_NAME = 'ci_guard_calls'
TRACE = '''import inspect
import json
import os
import sys
import threading

seen = set()


def record(frame, event, arg):
    seen.add(frame.f_code)


def start():
    sys.settrace(record)
    threading.settrace(record)


def stop():
    sys.settrace(None)
    threading.settrace(None)


def save(destination):
    found = set()
    for code in list(seen):
        path = os.path.realpath(code.co_filename)
        if code.co_flags & inspect.CO_OPTIMIZED and path.startswith(ROOT + os.sep) and path.endswith('.py'):
            found.add((path[len(ROOT) + 1:].replace(os.sep, '/'), code.co_firstlineno))
    with open(destination, 'w') as out:
        json.dump(sorted(found), out)
'''

PLUGIN = '''
def pytest_unconfigure(config):
    stop()
    save(OUT)
'''

TEST_CALLS = '''import pytest


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    previous = os.environ.get('PYTHONPATH', '')
    os.environ['PYTHONPATH'] = os.pathsep.join(part for part in (previous, CHILD_DIR) if part)
    start()
    try:
        yield
    finally:
        stop()
        os.environ['PYTHONPATH'] = previous
'''


def existing_code_changed(base_source, edited_source):
    try:
        edited = ast.parse(edited_source).body
    except (SyntaxError, ValueError):
        return True
    kept = {ast.dump(node) for node in edited}

    def only_gained_methods(node):
        old = {ast.dump(child) for child in node.body}
        return any(isinstance(other, ast.ClassDef) and ast.dump(node) == ast.dump(ast.ClassDef(**dict(
            ast.iter_fields(other), body=[s for s in other.body if not isinstance(s, FUNCTIONS) or ast.dump(s) in old])))
            for other in edited)

    return not all(ast.dump(node) in kept or (isinstance(node, ast.ClassDef) and only_gained_methods(node))
                   for node in ast.parse(base_source).body)


def durations(xml_path):
    result = {}
    for el in ET.parse(xml_path).getroot().iter('testcase'):
        key = f"{el.get('classname')}::{el.get('name')}"
        result[key] = result.get(key, 0.0) + float(el.get('time', 0))
    return result


def finished(command, env, tree, args, timeout):
    try:
        run = subprocess.run([*command, *args], cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return run.returncode in (0, 1)


def measure(command, env, tree, paths, xml, timeout):
    xml.unlink(missing_ok=True)
    start = time.monotonic()
    if not finished(command, env, tree, [*paths, f'--junitxml={xml}'], timeout) or not xml.exists():
        return None
    try:
        return rs.outcomes(xml), durations(xml), time.monotonic() - start
    except ET.ParseError:
        return None


def executed_functions(command, env, tree, paths, work, watch=None, timeout=None, *, test_calls=False):
    with tempfile.TemporaryDirectory(dir=Path(work).absolute()) as directory:
        folder = Path(directory)
        out = folder / 'parent.json'
        header = f'ROOT = {os.path.realpath(tree)!r}\n'
        plugin = header + f'OUT = {str(out)!r}\n' + TRACE + PLUGIN
        if test_calls:
            child = folder / 'children'
            child.mkdir()
            hook = "\nimport atexit\natexit.register(lambda: save(os.path.join(CHILD_DIR, f'{os.getpid()}.json')))\nstart()\n"
            child_dir = f'CHILD_DIR = {str(child)!r}\n'
            (child / 'sitecustomize.py').write_text(header + child_dir + TRACE + hook, encoding='utf-8')
            plugin += child_dir + TEST_CALLS
        else:
            plugin += '\nstart()\n'
        (folder / f'{PLUGIN_NAME}.py').write_text(plugin, encoding='utf-8')
        env = dict(env, PYTHONPATH=os.pathsep.join(p for p in (env.get('PYTHONPATH'), directory) if p))
        if not finished(command, env, tree, ['-p', PLUGIN_NAME, *paths], timeout) or not out.exists():
            return None
        reports = [out, *(folder / 'children').glob('*.json')]
        return {(rel, line) for report in reports for rel, line in json.loads(report.read_bytes())
                if not rs.is_test_file(PurePosixPath(rel)) and (watch is None or rel in watch)}


def owned(function):
    stack = list(function.body)
    while stack:
        node = stack.pop()
        if not isinstance(node, (*FUNCTIONS, ast.Lambda)):
            yield node
            stack.extend(ast.iter_child_nodes(node))


def seeded_faults(source, first_lines, seed, limit):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    data = source.encode()
    starts = [0]
    for line in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))

    def offset(line, col):
        return starts[line - 1] + col

    def swap(op, left, right):
        a, b = offset(left.end_lineno, left.end_col_offset), offset(right.lineno, right.col_offset)
        gap = re.sub(rb'#[^\r\n]*', lambda m: b' ' * len(m[0]), data[a:b])
        found = re.fullmatch(rb'[\s()\\]*(.*?)[\s()\\]*', gap, re.S)
        old, new = SWAPS[type(op)]
        return [(a + found.start(1), a + found.end(1), new)] if b' '.join(found[1].split()) == old else []

    edits = []
    for function in ast.walk(tree):
        if not isinstance(function, FUNCTIONS) or min(n.lineno for n in [*function.decorator_list, function]) not in first_lines:
            continue
        for node in owned(function):
            if isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                for index, op in enumerate(node.ops):
                    edits += swap(op, operands[index], operands[index + 1])
            elif isinstance(node, ast.BinOp) and type(node.op) in SWAPS:
                edits += swap(node.op, node.left, node.right)
            elif isinstance(node, ast.BoolOp):
                for index in range(1, len(node.values)):
                    edits += swap(node.op, node.values[index - 1], node.values[index])
            elif isinstance(node, ast.Constant) and type(node.value) in (bool, int):
                new = not node.value if type(node.value) is bool else node.value + 1
                edits.append((offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset),
                              str(new).encode()))
    faults = []
    for a, b, new in edits:
        line = bisect.bisect_right(starts, a)
        faults.append({'id': f'{line}:{a - starts[line - 1] + 1} {data[a:b].decode()} -> {new.decode()}',
                       'text': (data[:a] + new + data[b:]).decode()})
    random.Random(seed).shuffle(faults)
    return faults[:limit]


def fingerprint(tree, rels):
    return hashlib.sha256(''.join(f'{rel.as_posix()} {rs.sha(tree / rel)}\n' for rel in rels).encode()).hexdigest()


def check(command, env, work, original, edited, target, limit=12, enough=5, budget=MAX_BUDGET, cache=None, aliases=None):
    work, original, edited = Path(work).absolute(), Path(original), Path(edited)
    env = dict(env, PYTHONDONTWRITEBYTECODE='1')
    paths = [target] if target != '.' else []
    started = time.monotonic()
    deadline = started + min(MIN_BUDGET, budget)

    def scale(original_wall):
        nonlocal deadline
        deadline = started + min(budget, MAX_BUDGET, max(MIN_BUDGET, BASELINE_RUNS * original_wall))

    def over():
        return time.monotonic() >= deadline

    def canonical(tree, outcomes):
        return {aliases.get(k, k): v for k, v in outcomes.items()} if aliases and tree == edited else outcomes

    def clean(tree, label):
        runs = []
        for attempt in (1, 2):
            run = not over() and measure(command, env, tree, paths, work / f'{label}-{attempt}.xml', deadline - time.monotonic())
            if not run:
                return None
            runs.append(run)
            if tree == original:
                scale(min(item[2] for item in runs))
        passed = {k for k, v in runs[0][0].items() if v == 'passed' and runs[1][0].get(k) == 'passed'}
        return set(canonical(tree, dict.fromkeys(passed))), min(sum(r[1].values()) for r in runs), min(r[2] for r in runs)

    def caught(tree, fault, passed, wall):
        path = tree / fault['file']
        data = path.read_bytes()
        try:
            path.write_bytes(fault['text'].encode())
            timeout = min(max(10, 3 * wall + 5), deadline - time.monotonic())
            after = measure(command, env, tree, paths, work / 'fault.xml', timeout) if timeout > 0 else None
        finally:
            path.write_bytes(data)
        if after is None:
            return None
        outcomes = canonical(tree, after[0])
        failures = sorted(k for k in passed if outcomes.get(k) in BAD)
        if failures or all(outcomes.get(k) == 'passed' for k in passed):
            return failures
        return None

    tests = [rel for rel in rs.files(original) if rs.is_test_file(rel)]
    seed = fingerprint(original, [rel for rel in tests if rel == Path(target) or Path(target) in rel.parents])

    def before():
        side = {'sources': {}, 'tried': 0, 'caught': [], 'seconds': None, 'wall_seconds': None, 'reason': None}
        base = clean(original, 'original')
        if not base or not base[0]:
            side['reason'] = OVER_BUDGET if over() else 'original tests did not pass'
            return side
        passed, side['seconds'], side['wall_seconds'] = base
        executed = executed_functions(command, env, original, paths, work, timeout=deadline - time.monotonic(),
                                      test_calls=True)
        if not executed:
            side['reason'] = OVER_BUDGET if over() else 'no source function executed'
            return side
        lines = {}
        for rel, line in executed:
            lines.setdefault(rel, set()).add(line)
        side['sources'] = {rel: rs.sha(original / rel) for rel in lines}
        faults = [dict(fault, file=rel, name=f"{rel}:{fault['id']}") for rel in sorted(lines)
                  for fault in seeded_faults((original / rel).read_bytes().decode(), lines[rel], seed, limit)]
        random.Random(seed).shuffle(faults)
        for fault in faults[:limit]:
            if over():
                side['reason'] = OVER_BUDGET
                return side
            side['tried'] += 1
            witnesses = caught(original, fault, passed, side['wall_seconds'])
            if witnesses:
                side['caught'].append(dict(fault, witnesses=witnesses))
                if len(side['caught']) == enough:
                    break
        if not side['caught']:
            side['reason'] = 'no seeded fault caught'
        return side

    entry = Path(cache) / f'call-phase-{hashlib.sha256((target + fingerprint(original, tests)).encode()).hexdigest()}.json' if cache else None
    side = json.loads(entry.read_text(encoding='utf-8')) if entry and entry.exists() else None
    if side is None or 'wall_seconds' not in side or any(not (original / rel).is_file() or rs.sha(original / rel) != digest
                           for rel, digest in side['sources'].items()):
        side = before()
        if entry and side['reason'] != OVER_BUDGET:
            temporary = entry.with_suffix(f'.{os.getpid()}')
            temporary.write_text(json.dumps(side), encoding='utf-8')
            os.replace(temporary, entry)
    if side['wall_seconds'] is not None:
        scale(side['wall_seconds'])

    report = {'target': target, 'tried': side['tried'], 'caught_before': [f['name'] for f in side['caught']],
              'lost': [], 'seconds_before': side['seconds'], 'seconds_after': None, 'reason': side['reason'],
              'budget_seconds': deadline - started}
    if report['reason']:
        return report
    after = clean(edited, 'edited')
    if not after or not after[0]:
        return dict(report, reason=OVER_BUDGET if over() else 'edited tests produced no comparable passes')
    passed, report['seconds_after'], edited_wall = after
    inconclusive = False
    for fault in side['caught']:
        if over():
            return report if report['lost'] else dict(report, reason=OVER_BUDGET)
        witnesses = caught(edited, fault, passed, edited_wall)
        if witnesses is None or (not witnesses and not passed.issuperset(fault['witnesses'])):
            inconclusive = True
        elif not witnesses:
            report['lost'].append(fault['name'])
    if inconclusive and not report['lost']:
        report['reason'] = 'edited fault replay was inconclusive'
    return report
