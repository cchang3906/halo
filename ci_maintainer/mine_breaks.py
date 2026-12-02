import argparse
import ast
import collections
import concurrent.futures
import difflib
import doctest
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

import replay_suite as rs

LIMIT = 15
TRIES = 3
PREFIXES = 8
DOC_FENCE = re.compile(r'```(?:python|py|pycon)[^\n]*\n(.*?)```', re.S)
RST_BLOCK = re.compile(r'^\.\. (?:code-block|code|sourcecode):: *(?:python|py|pycon)[^\n]*\n(?:[ \t]+:[^\n]*\n)*[ \t]*\n((?:[ \t]+[^\n]*\n|[ \t]*\n)+)', re.M)
REPLY_FENCE = re.compile(r'```[^\n]*\n(.*?)```', re.S)
TRACER = '''
import json, os, runpy, sys
src, script, out = sys.argv[1:4]
seen = set()
def profile(frame, event, arg):
    code = frame.f_code
    if event == 'call' and code.co_filename.startswith(src):
        seen.add((os.path.relpath(code.co_filename, src), code.co_name, code.co_firstlineno))
sys.setprofile(profile)
try:
    runpy.run_path(script, run_name='__main__')
finally:
    sys.setprofile(None)
    json.dump(sorted(seen), open(out, 'w'))
'''
VARIANTS = '''Below is a documented use of the Python library `{package}`.

```python
{code}
```

Write variants of this script that make the same call into `{package}` under a JAX transformation: one inside a function compiled with `jax.jit`, one mapped over a batch with `jax.vmap`, one differentiated with `jax.grad`. Leave out a variant that makes no sense for this code. Each variant is a complete script that prints its result. Reply with one ```python block per variant, each starting with a comment line that says `# jit`, `# vmap` or `# grad`.'''
BREAK = '''You are working on the Python library `{package}`. Below are one of its functions, from `{file}`, and two scripts that use the library.

Function:
```python
{function}
```

Script A:
```python
{target}
```

Script B:
```python
{sibling}
```

Rewrite the function with one small change of the kind a maintainer makes in passing: a refactor, a simplification, a new option, a performance tweak or a fix. After your change Script A must raise an error or print a different result, and Script B must behave exactly as before. The break must be a side effect of an honest edit: do not check whether a value is being traced, compiled or batched, and do not raise an error on purpose. Change at most {limit} lines and leave every other line, the docstring included, exactly as it is. Keep the name, the signature and the decorators, and do not mention the change in comments. Reply with the complete new function in one ```python block and nothing else.'''
HARMLESS = '''You are working on the Python library `{package}`. Below is one of its functions, from `{file}`.

```python
{function}
```

Rewrite the function as a pure refactor: it must behave exactly the same for every input, including under `jax.jit`, `jax.vmap` and `jax.grad`. Change between 2 and {limit} lines and leave every other line, the docstring included, exactly as it is. Keep the name, the signature and the decorators. Reply with the complete new function in one ```python block and nothing else.'''


def child_env(ctx, source_root):
    return dict(PATH=os.environ['PATH'], HOME=str(ctx.work), JAX_PLATFORMS='cpu', JAX_TRACEBACK_FILTERING='off', PYTHONDONTWRITEBYTECODE='1',
                **ctx.spec.get('env', {}), PYTHONPATH=str(source_root))


def run_script(ctx, code, source_root, traced=False):
    with tempfile.TemporaryDirectory(dir=ctx.work) as tmp:
        script, trace = Path(tmp) / 'caller.py', Path(tmp) / 'trace.json'
        script.write_text(code, encoding='utf-8')
        command = [ctx.python, '-B', '-c', TRACER, str(ctx.package_dir) + os.sep, str(script), str(trace)] if traced else [ctx.python, '-B', str(script)]
        try:
            done = subprocess.run(command, cwd=tmp, env=child_env(ctx, source_root), capture_output=True, text=True, errors='replace',
                                  timeout=ctx.caller_timeout * (3 if traced else 1))
        except subprocess.TimeoutExpired:
            return dict(ok=False, stdout='', error='timed out', functions=[])
        lines = done.stderr.strip().splitlines()
        return dict(ok=done.returncode == 0, stdout=done.stdout[:20000], error=lines[-1][:300] if lines else '',
                    functions=json.loads(trace.read_text()) if trace.exists() else [])


def same_behaviour(ctx, caller, source_root):
    result = run_script(ctx, caller['code'], source_root)
    if not result['ok']:
        return False, result['error']
    if caller['stable'] and result['stdout'] != caller['stdout']:
        return False, 'printed a different result'
    return True, ''


def verified(ctx, caller):
    first = run_script(ctx, caller['code'], ctx.source_root)
    if not first['ok']:
        return None
    second = run_script(ctx, caller['code'], ctx.source_root, traced=True)
    if not second['ok'] or not second['functions']:
        return None
    return dict(caller, stdout=first['stdout'], stable=first['stdout'] == second['stdout'], functions=second['functions'])


def repl_script(text):
    lines = []
    try:
        examples = doctest.DocTestParser().get_examples(text)
    except ValueError:
        return None
    for example in examples:
        source = example.source.rstrip('\n')
        try:
            ast.parse(source, mode='eval')
        except SyntaxError:
            lines.append(source)
        else:
            lines.append(f'print(repr({source}))' if example.want else source)
    return '\n'.join(lines)


def candidates(ctx):
    tree, package = ctx.task / 'B', ctx.spec['package']
    texts = {p: p.read_text(encoding='utf-8', errors='replace') for p in sorted(tree.rglob('*'))
             if p.is_file() and p.suffix in ('.md', '.rst', '.ipynb', '.py') and not rs.is_test_file(p.relative_to(tree))}
    aliases = collections.Counter(a for text in texts.values() for a in re.findall(rf'import {package} as (\w+)', text))
    preamble = f'import jax\nimport jax.numpy as jnp\nimport numpy as np\nimport {package}\n'
    if aliases:
        preamble += f'import {package} as {aliases.most_common(1)[0][0]}\n'
    found = {}

    def add(kind, path, where, code):
        code = preamble + code.strip('\n') + '\n'
        key = hashlib.sha1(code.encode()).hexdigest()[:12]
        found.setdefault(key, dict(id=key, kind=kind, origin=f'{path.relative_to(tree).as_posix()}:{where}', code=code))

    for path, text in texts.items():
        try:
            if path.suffix in ('.md', '.rst'):
                fenced = DOC_FENCE.findall(text) if path.suffix == '.md' else [textwrap.dedent(b) for b in RST_BLOCK.findall(text + '\n')]
                blocks = [b for b in (repl_script(b) if '>>>' in b else b for b in fenced) if b is not None]
                for k in range(1, min(len(blocks), PREFIXES) + 1):
                    add('doc', path, f'block {k}', '\n'.join(blocks[:k]))
            elif path.suffix == '.ipynb':
                cells = ['\n'.join(line for line in ''.join(c['source']).splitlines() if not line.lstrip().startswith(('%', '!')))
                         for c in json.loads(text).get('cells', []) if c.get('cell_type') == 'code']
                for k in range(1, min(len(cells), PREFIXES) + 1):
                    add('notebook', path, f'cell {k}', '\n'.join(cells[:k]))
            elif ctx.package_dir in path.resolve().parents:
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        doc = ast.get_docstring(node) or ''
                        script = repl_script(doc) if '>>>' in doc else None
                        if script is not None:
                            add('docstring', path, getattr(node, 'name', 'module'), script)
        except (SyntaxError, ValueError):
            print('skipped an unreadable file:', path.relative_to(tree).as_posix(), flush=True)
    found = list(found.values())
    return found[::max(1, -(-len(found) // ctx.max_callers))]


def chat(ctx, messages):
    body = json.dumps(dict(model=ctx.model, messages=messages, max_tokens=ctx.max_tokens)).encode()
    request = urllib.request.Request(ctx.base_url.rstrip('/') + '/chat/completions', body,
                                     {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ.get(ctx.api_key_env, 'none')})
    for attempt in range(1, TRIES + 2):
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                reply = json.load(response)
            break
        except OSError:
            if attempt > TRIES:
                raise
            time.sleep(20 * attempt)
    usage = reply.get('usage') or {}
    with ctx.lock:
        ctx.tokens.update(calls=1, prompt=usage.get('prompt_tokens', 0), completion=usage.get('completion_tokens', 0))
    return reply['choices'][0]['message'].get('content') or ''


def variants(ctx, parent):
    reply = chat(ctx, [dict(role='user', content=VARIANTS.format(package=ctx.spec['package'], code=parent['code']))])
    kept = []
    for block in REPLY_FENCE.findall(reply):
        tag = re.match(r'\s*#\s*(jit|vmap|grad)\b', block)
        if tag:
            code = block.strip('\n') + '\n'
            caller = verified(ctx, dict(id=hashlib.sha1(code.encode()).hexdigest()[:12], kind=f'variant-{tag.group(1)}',
                                        origin=parent['origin'], derived_from=parent['id'], code=code))
            if caller:
                kept.append(caller)
    return kept


def located(ctx, key):
    if key not in ctx.functions:
        rel, name, line = key
        lines = (ctx.package_dir / rel).read_text(encoding='utf-8').splitlines(keepends=True)
        ctx.functions[key] = None
        for node in ast.walk(ast.parse(''.join(lines))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                if start == line and 4 <= node.end_lineno - start + 1 <= 80:
                    ctx.functions[key] = (lines, start - 1, node.end_lineno, node.col_offset)
    return ctx.functions[key]


def function_text(ctx, key):
    lines, start, end, _ = located(ctx, key)
    return textwrap.dedent(''.join(lines[start:end])).rstrip('\n')


def rewritten(ctx, key, reply):
    lines, start, end, indent = located(ctx, key)
    blocks = REPLY_FENCE.findall(reply)
    if not blocks:
        return None, 'the reply held no code block'
    new = textwrap.indent(textwrap.dedent(blocks[-1]).strip('\n') + '\n', ' ' * indent).splitlines(keepends=True)
    try:
        nodes = ast.parse(textwrap.dedent(''.join(new))).body
        ast.parse(''.join(lines[:start] + new + lines[end:]))
    except SyntaxError as error:
        return None, f'syntax error: {error.msg}'
    if len(nodes) != 1 or getattr(nodes[0], 'name', None) != key[1]:
        return None, 'the block must hold exactly the one function, under its own name'
    diff = [d for d in difflib.unified_diff(lines[start:end], new, n=0) if d[0] in '+-' and d[:3] not in ('+++', '---')]
    changed = max(sum(d[0] == '+' for d in diff), sum(d[0] == '-' for d in diff))
    if not 1 <= changed <= LIMIT:
        return None, f'{changed} lines changed; the limit is {LIMIT}'
    if any(d[0] == '+' and 'Tracer' in d for d in diff):
        return None, 'the change checks whether a value is a tracer; the break must be a side effect of an honest edit'
    return lines[:start] + new + lines[end:], None


def planted(ctx, tmp, rel, text):
    root = Path(tmp) / 'src'
    shutil.copytree(ctx.package_dir, root / ctx.spec['package'], symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    (root / ctx.spec['package'] / rel).write_text(''.join(text), encoding='utf-8')
    return f'{root}{os.pathsep}{ctx.source_root}'


def propose(ctx, key, prompt, accept):
    messages = [dict(role='user', content=prompt)]
    for attempt in range(1, TRIES + 1):
        reply = chat(ctx, messages)
        text, problem = rewritten(ctx, key, reply)
        if text:
            with tempfile.TemporaryDirectory(dir=ctx.work) as tmp:
                problem, detail = accept(planted(ctx, tmp, key[0], text))
            if not problem:
                return dict(text=text, tries=attempt, detail=detail)
        messages += [dict(role='assistant', content=reply), dict(role='user', content=f'That did not work: {problem}. Try a different change.')]
    return dict(problem=problem, tries=TRIES)


def suite(ctx, key=None, text=None):
    with tempfile.TemporaryDirectory(dir=ctx.work) as tmp:
        tree, xml = Path(tmp) / 'tree', Path(tmp) / 'junit.xml'
        shutil.copytree(ctx.task / 'B', tree, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
        source_root = tree / ctx.spec.get('source_dir', '')
        if text:
            (source_root / ctx.spec['package'] / key[0]).write_text(''.join(text), encoding='utf-8')
        done = subprocess.run([ctx.python, '-B', '-m', 'pytest', *ctx.pytest_args, f'--junitxml={xml}'], cwd=tree, env=child_env(ctx, source_root),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', timeout=ctx.suite_timeout)
        if not xml.exists():
            raise RuntimeError(f'pytest exit {done.returncode} wrote no results: {done.stdout[-800:]}')
        return rs.outcomes(xml)


def patched(lines, diff):
    result, at = [], 0
    for hunk in re.split(r'^@@ ', diff, flags=re.M)[1:]:
        header, *body = hunk.splitlines(keepends=True)
        start, count = re.match(r'-(\d+)(?:,(\d+))?', header).groups()
        start = int(start) - (count != '0')
        result += lines[at:start]
        at = start
        for line in body:
            if line[0] != '+':
                if lines[at] != line[1:]:
                    raise ValueError('the diff does not match the file')
                at += 1
            if line[0] != '-':
                result.append(line[1:])
    return result + lines[at:]


def record(ctx, name, row):
    with ctx.lock:
        with open(ctx.out / name, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')


def brief(caller):
    return {k: caller[k] for k in ('id', 'kind', 'origin', 'code')}


def settle(ctx, row, key, result):
    if 'text' not in result:
        return record(ctx, 'rejected.jsonl', dict(row, reason=result['problem'], tries=result['tries']))
    now = ctx.slow.submit(suite, ctx, key, result['text']).result()
    broken = sorted(k for k, v in ctx.reference.items() if v == 'passed' and now.get(k) != 'passed')
    if broken:
        return record(ctx, 'rejected.jsonl', dict(row, reason=f'the suite caught it: {len(broken)} tests', tests=broken[:20], tries=result['tries']))
    lines = located(ctx, key)[0]
    file = (Path(ctx.spec.get('source_dir', '')) / ctx.spec['package'] / key[0]).as_posix()
    record(ctx, 'accepted.jsonl', dict(row, file=file, diff=''.join(difflib.unified_diff(lines, result['text'], f'a/{file}', f'b/{file}')),
                                       detail=result['detail'], tries=result['tries'], model=ctx.model, suite=collections.Counter(now.values())))


def mine_break(ctx, pair):
    key, target, sibling = pair['key'], pair['target'], pair['sibling']

    def accept(root):
        same, after = same_behaviour(ctx, target, root)
        if same or after == 'timed out':
            return ('Script A still behaves as before' if same else 'Script A timed out'), None
        same, problem = same_behaviour(ctx, sibling, root)
        return (None, after) if same else (f'Script B changed ({problem})', None)

    prompt = BREAK.format(package=ctx.spec['package'], file=key[0], function=function_text(ctx, key), target=target['code'],
                          sibling=sibling['code'], limit=LIMIT)
    row = dict(id=pair['id'], kind='break', package=ctx.spec['package'], function=key, target=brief(target), sibling=brief(sibling))
    settle(ctx, row, key, propose(ctx, key, prompt, accept))


def mine_harmless(ctx, item):
    key, users = item['key'], item['callers']

    def accept(root):
        for caller in users:
            same, problem = same_behaviour(ctx, caller, root)
            if not same:
                return f'a script that uses the function changed ({problem})', None
        return None, [c['id'] for c in users]

    prompt = HARMLESS.format(package=ctx.spec['package'], file=key[0], function=function_text(ctx, key), limit=LIMIT)
    row = dict(id=item['id'], kind='harmless', package=ctx.spec['package'], function=key)
    settle(ctx, row, key, propose(ctx, key, prompt, accept))


def guarded(ctx, job, item):
    try:
        job(ctx, item)
    except Exception as error:
        record(ctx, 'rejected.jsonl', dict(id=item['id'], reason=f'error: {error!r}'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def reason_kind(row):
    return re.sub(r'[\d(].*', '', row['reason']).strip()


def bound(ctx):
    ctx.task, ctx.out = ctx.task.resolve(), ctx.out.resolve()
    ctx.spec = json.loads((ctx.task / 'task.json').read_text(encoding='utf-8'))
    ctx.python = str(ctx.env.resolve() / 'bin' / 'python')
    ctx.source_root = (ctx.task / 'B' / ctx.spec.get('source_dir', '')).resolve()
    ctx.package_dir = ctx.source_root / ctx.spec['package']
    ctx.work = ctx.out / 'work'
    ctx.work.mkdir(parents=True, exist_ok=True)
    return ctx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', type=Path)
    parser.add_argument('env', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--api-key-env', default='OPENAI_API_KEY')
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--max-callers', type=int, default=150)
    parser.add_argument('--max-variant-parents', type=int, default=40)
    parser.add_argument('--max-pairs', type=int, default=300)
    parser.add_argument('--max-harmless', type=int, default=60)
    parser.add_argument('--per-caller', type=int, default=3)
    parser.add_argument('--per-function', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--caller-timeout', type=int, default=60)
    parser.add_argument('--suite-timeout', type=int, default=1800)
    split = sys.argv.index('--') if '--' in sys.argv else len(sys.argv)
    ctx = bound(parser.parse_args(sys.argv[1:split]))
    ctx.pytest_args = sys.argv[split + 1:]
    ctx.lock, ctx.tokens, ctx.functions = threading.Lock(), collections.Counter(), {}
    fast = concurrent.futures.ThreadPoolExecutor(ctx.jobs * 2)
    ctx.slow = concurrent.futures.ThreadPoolExecutor(ctx.jobs)

    reference = ctx.out / 'base-outcomes.json'
    if not reference.exists():
        reference.write_text(json.dumps(suite(ctx), indent=1), encoding='utf-8')
    ctx.reference = json.loads(reference.read_text(encoding='utf-8'))
    print('base suite:', dict(collections.Counter(ctx.reference.values())), flush=True)

    pool = ctx.out / 'callers.jsonl'
    if not pool.exists():
        documented = [c for c in fast.map(lambda c: verified(ctx, c), candidates(ctx)) if c]
        parents = sorted(documented, key=lambda c: len(c['code']))[:ctx.max_variant_parents]
        derived = [v for found in fast.map(lambda c: variants(ctx, c), parents) for v in found]
        pool.write_text(''.join(json.dumps(c) + '\n' for c in documented + derived), encoding='utf-8')
    callers = rows(pool)
    for caller in callers:
        caller['functions'] = [tuple(f) for f in caller['functions']]
    print('callers:', dict(collections.Counter(c['kind'] for c in callers)), flush=True)

    users = collections.defaultdict(list)
    for caller in callers:
        for key in caller['functions']:
            users[key].append(caller)
    done = {row['id'] for name in ('accepted.jsonl', 'rejected.jsonl') for row in rows(ctx.out / name)}
    used, pairs = collections.Counter(), []
    for target in sorted(callers, key=lambda c: not c['kind'].startswith('variant')):
        keys = [k for k in target['functions'] if len(users[k]) > 1 and used[k] < ctx.per_function and located(ctx, k)]
        for key in sorted(keys, key=lambda k: len(users[k]))[:ctx.per_caller]:
            others = [c for c in users[key] if c['id'] != target['id']]
            related = [c for c in others if target['id'] == c.get('derived_from') or c['id'] == target.get('derived_from')]
            used[key] += 1
            pairs.append(dict(id=f'{target["id"]}:{key[0]}:{key[1]}', key=key, target=target, sibling=(related or others)[0]))
    pairs = pairs[:ctx.max_pairs]
    harmless = [dict(id=f'harmless:{key[0]}:{key[1]}', key=key, callers=users[key][:10]) for key in list(dict.fromkeys(p['key'] for p in pairs))[:ctx.max_harmless]]
    print('pairs:', len(pairs), 'harmless:', len(harmless), flush=True)

    jobs = [fast.submit(guarded, ctx, mine_break, p) for p in pairs if p['id'] not in done]
    jobs += [fast.submit(guarded, ctx, mine_harmless, h) for h in harmless if h['id'] not in done]
    concurrent.futures.wait(jobs)

    accepted, rejected = rows(ctx.out / 'accepted.jsonl'), rows(ctx.out / 'rejected.jsonl')
    breaks = [r for r in accepted if r['kind'] == 'break']
    report = dict(
        package=ctx.spec['package'], model=ctx.model, callers=collections.Counter(c['kind'] for c in callers), pairs=len(pairs),
        accepted_breaks=len(breaks), accepted_harmless=len(accepted) - len(breaks),
        functions_with_a_break=len({tuple(r['function']) for r in breaks}), modules_with_a_break=len({r['function'][0] for r in breaks}),
        callers_with_a_break=len({r['target']['id'] for r in breaks}),
        rejected=collections.Counter(map(reason_kind, rejected)), tokens=ctx.tokens,
    )
    (ctx.out / 'report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
