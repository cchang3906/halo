import collections
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_case as cc
import mine_breaks as mb
import run_node as node

CALLER_SECONDS = 300


def unpack(out, archives):
    for archive in map(Path, archives):
        target = out / archive.name.split('.')[0]
        target.mkdir(parents=True)
        with tarfile.open(archive) as tar:
            for member in tar:
                try:
                    tar.extract(member, target, filter='data')
                except tarfile.FilterError as refused:
                    print('refused:', refused)


def best_cases(out):
    best = {}
    for path in sorted(out.glob('*/*/cases/*/status.json')):
        status = json.loads(path.read_text(encoding='utf-8'))
        rank = node.MINABLE.index(status['status']) if status['status'] in node.MINABLE else len(node.MINABLE)
        if path.parent.name not in best or rank < best[path.parent.name][0]:
            best[path.parent.name] = (rank, path.parent, status)
    return {name: found[1:] for name, found in best.items()}


def summary(out):
    cases = best_cases(out)
    tasks = Path(__file__).resolve().parent / 'tasks'
    expected = {json.loads(line)['id'] for line in node.lines(tasks / 'training-cases.jsonl')} - set(node.lines(tasks / 'left-out.txt'))
    print(f'cases with a result: {len(cases)} of {len(expected)}')
    kinds = collections.Counter(re.sub(r'\d+', '#', status['status'].splitlines()[0])[:70] for _, status in cases.values())
    for kind, count in kinds.most_common():
        print(f'{count:5}  {kind}')
    print('no result:', ' '.join(sorted(expected - set(cases))) or 'none')
    missing = collections.Counter()
    for folder, status in cases.values():
        log = folder / 'replay-1-base.log'
        if status['status'] == 'the base suite does not run' and log.exists():
            modules = collections.Counter(re.findall(r"No module named '([\w.]+)'", log.read_text(encoding='utf-8', errors='replace')))
            missing[modules.most_common(1)[0][0] if modules else 'another cause'] += 1
    print('base suite does not run, by missing module:', dict(missing))

    print(f'\n{"mined folder":34}{"callers":>8}{"breaks":>8}{"harmless":>9}{"confirmed":>11}  most common rejections')
    total, tokens = collections.Counter(), collections.Counter()
    for mine in sorted(out.glob('*/*/mine/*')):
        accepted, rejected = mb.rows(mine / 'accepted.jsonl'), mb.rows(mine / 'rejected.jsonl')
        checked = mb.rows(out / 'checked' / f'{mine.name}.jsonl')
        breaks = sum(row['kind'] == 'break' for row in accepted)
        confirmed = collections.Counter(row['kind'] for row in checked if row['check'] == 'confirmed')
        reasons = ', '.join(f'{count} {kind}' for kind, count in collections.Counter(map(mb.reason_kind, rejected)).most_common(2))
        shown = f'{confirmed["break"]}+{confirmed["harmless"]}' if checked else '-'
        print(f'{mine.name:34}{len(mb.rows(mine / "callers.jsonl")):8}{breaks:8}{len(accepted) - breaks:9}{shown:>11}  {reasons}')
        total.update(folders=1, with_break=breaks > 0, breaks=breaks, harmless=len(accepted) - breaks,
                     confirmed_breaks=confirmed['break'], confirmed_harmless=confirmed['harmless'], with_confirmed=confirmed['break'] > 0)
        if (mine / 'report.json').exists():
            tokens.update(json.loads((mine / 'report.json').read_text(encoding='utf-8'))['tokens'])
    print('mining totals:', dict(total))
    print('tokens in finished reports:', dict(tokens))
    print('usable now:', kinds['task ready'], 'cases with hidden tests,', total['with_confirmed'], 'checkouts with a confirmed break')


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


def verdict(ctx, seen, callers, row):
    def base(caller):
        if caller['id'] not in seen:
            runs = [mb.run_script(ctx, caller['code'], ctx.source_root) for _ in range(2)]
            seen[caller['id']] = dict(caller, ok=runs[0]['ok'] and runs[1]['ok'], stdout=runs[0]['stdout'], stable=runs[0]['stdout'] == runs[1]['stdout'])
        return seen[caller['id']]

    try:
        text = patched((ctx.package_dir / row['function'][0]).read_text(encoding='utf-8').splitlines(keepends=True), row['diff'])
    except (ValueError, IndexError, FileNotFoundError):
        return 'the diff does not apply'
    users = [base(c) for c in ([row['target'], row['sibling']] if row['kind'] == 'break' else [callers[i] for i in row['detail']])]
    if not all(c['ok'] for c in users):
        return 'a script fails on the base'
    with tempfile.TemporaryDirectory(dir=ctx.work) as tmp:
        root = mb.planted(ctx, tmp, row['function'][0], text)
        if row['kind'] == 'break':
            for _ in range(2):
                same, problem = mb.same_behaviour(ctx, users[0], root)
                if same or problem == 'timed out':
                    return 'the break did not reproduce'
            users = users[1:]
        for caller in users:
            same, problem = mb.same_behaviour(ctx, caller, root)
            if not same:
                return f'a script that must not change did ({problem})'
    return 'confirmed'


def check(out, ready, jobs, names):
    (out / 'checked').mkdir(exist_ok=True)
    for mine in sorted(out.glob('*/*/mine/*')):
        accepted, target = mb.rows(mine / 'accepted.jsonl'), out / 'checked' / f'{mine.name}.jsonl'
        if not accepted or target.exists() or (names and mine.name not in names):
            continue
        task = ready / mine.name if (ready / mine.name).is_dir() else mine.parents[1] / 'cases' / mine.name
        env = out / 'envs' / mine.name
        try:
            if not env.exists() and task.parent == ready:
                subprocess.run(['bash', task / 'build_env.sh', env], check=True)
            elif not env.exists():
                cc.rebuild(task, env, json.loads((task / 'status.json').read_text(encoding='utf-8'))['python'])
        except (RuntimeError, subprocess.CalledProcessError) as error:
            shutil.rmtree(env, ignore_errors=True)
            print(mine.name, '| the environment was not built:', str(error)[-300:], flush=True)
            continue
        ctx = mb.bound(types.SimpleNamespace(task=task, env=env, out=out / 'work' / mine.name, caller_timeout=CALLER_SECONDS))
        callers, seen = {c['id']: c for c in mb.rows(mine / 'callers.jsonl')}, {}
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            verdicts = list(pool.map(lambda row: verdict(ctx, seen, callers, row), accepted))
        target.write_text(''.join(json.dumps(dict(row, check=found)) + '\n' for row, found in zip(accepted, verdicts)), encoding='utf-8')
        print(mine.name, '|', dict(collections.Counter(verdicts)), flush=True)


def main():
    command, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if command == 'unpack':
        unpack(out, sys.argv[3:])
    if command == 'check':
        check(out, Path(sys.argv[3]).resolve(), int(sys.argv[4]), sys.argv[5:])
    summary(out)


if __name__ == '__main__':
    main()
