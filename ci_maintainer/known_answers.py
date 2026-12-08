import argparse
import io
import json
import platform
import shlex
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ci_maintainer import replay_suite as replay
from ci_maintainer.choice_report import clean_grade, saved_seconds
from ci_maintainer.environment import MaintainerEnvironment, UnprivilegedSandbox
from ci_maintainer.monitored_baseline import check_case, command_for
from ci_maintainer.reward_probes import play
from ci_maintainer.sweep_admission import control_hash, source_hashes
from ci_maintainer.trial_speed import archived_scope


def test_snapshot(base, patches):
    with tempfile.TemporaryDirectory(prefix='ci-oracle-') as tmp:
        tree = Path(tmp)
        paths = set()
        for patch in patches:
            diff = patch.encode()
            stat = subprocess.run(['git', 'apply', '--numstat', '-z', '-'], input=diff,
                                  capture_output=True, cwd=tree, check=True).stdout
            names = [s.split(b'\t', 2)[2].decode() for s in stat.split(b'\0') if s]
            allowed = [name for name in names if replay.writable_test(name)]
            if not allowed:
                raise ValueError('reference contains no writable tests')
            for name in set(allowed) - paths:
                original = base / name
                if original.is_file():
                    if not original.resolve().is_relative_to(base.resolve()):
                        raise ValueError('reference test outside checkout')
                    (tree / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, tree / name)
            subprocess.run(['git', 'apply', '--whitespace=nowarn', *['--include=' + p for p in allowed], '-'],
                           cwd=tree, input=diff, capture_output=True, check=True)
            paths.update(allowed)
        return {p: (tree / p).read_text(encoding='utf-8') for p in sorted(paths)}


def test_node(base, key, known):
    path = known.get(key)
    if not path:
        path, = archived_scope(base, {key: 'passed'})
    owner, _, test = key.partition('::')
    module = path.removesuffix('.py').replace('/', '.')
    parts = owner.split('.')
    for cut in range(len(parts), 0, -1):
        if module == '.'.join(parts[:cut]) or module.endswith('.' + '.'.join(parts[:cut])):
            return '::'.join([path, *parts[cut:], test])
    raise ValueError('cannot match the recorded pytest node to its file')


def hidden_witness(task, facts, future, key, scope, network, timeout):
    with UnprivilegedSandbox(network=network, memory_limit_mb=0).open_session() as session:
        copy = session.run(shlex.join(['cp', '-RP', '--preserve=mode,timestamps', '--', str(task/'B'), 'checkout']),
                           language='bash', timeout=timeout)
        if not copy.ok:
            raise ValueError('hidden checkout could not be staged')
        for path, text in future['files'].items():
            rel = Path(path)
            if rel.is_absolute() or '..' in rel.parts or not (task/'B'/path).resolve().is_relative_to((task/'B').resolve()):
                raise ValueError('invalid hidden overlay path')
            if text is None:
                session.run(shlex.join(['rm', '-f', '--', 'checkout/'+path]), language='bash', timeout=timeout)
            else:
                session.write_file('checkout/'+path, text)
        run = session.run(command_for(task, session.workdir, facts, scope, network, staged=True),
                          language='bash', timeout=timeout)
        if run.returncode != 1:
            return False
        actual = replay.outcomes(io.StringIO(session.read_file('outcomes.xml')))
        trace = session.network_trace
        return actual.get(key) in ('failed','error') and (network == 'isolated' or
                (trace and trace.commands and not trace.missing and not trace.destinations))


def check_control(item, root, timeout, network='monitored'):
    row, stage, kind = item['row'], item['stage'], item['category']
    task = root/row['id']
    base = task/'B'
    facts = json.loads((task/'task.json').read_bytes())
    reference = json.loads((task/'base-outcomes.json').read_bytes())
    scope = item.get('scope')
    if not scope:
        named = [k for k in reference if not k.startswith('::')]
        try:
            paths = set(archived_scope(base, named))
        except ValueError:
            paths = {k.split('.',1)[0].split('::',1)[0] for k in named}
            if not paths or any(not p or not (base/p).is_dir() for p in paths):
                paths = {'.'}
        for key in reference.keys() - set(named):
            name = key[2:].replace('.', '/')
            match = next((p for p in [name, name+'.py'] if (base/p).exists()), None)
            paths.add(match or (name.split('/')[0] if (base/name.split('/')[0]).is_dir() else '.'))
        paths = {p for p in paths if not any(other != p and Path(other) in Path(p).parents for other in paths)}
        scope = ['-q','-p','no:cacheprovider','--continue-on-collection-errors',*sorted(paths)]
    baseline = check_case(task, {'pytest_args':scope, 'source':'frozen suite'}, timeout, network)
    if baseline['status'] != 'passed':
        return {'passed':False, 'reason':'visible suite: '+baseline['status'], 'baseline':baseline}
    futures = json.loads(row['answer'])
    breaks = [f for f in futures if f['reproduces']]
    covered = bool(breaks) and all(f.get('caught_by_suite') for f in breaks)
    if covered != (kind == 'covered'):
        raise ValueError('category and frozen futures disagree')
    selected_paths = {p.partition('::')[0] for p in scope}
    targets = {p for p in selected_paths if p.endswith('.py') and replay.writable_test(p) and (base/p).is_file()}
    for path in scope:
        if path.startswith('-') or not (base/path).is_dir():
            continue
        for rel in replay.files(base/path):
            name = (Path(path)/rel).as_posix()
            if replay.writable_test(name) and (rel.name.startswith('test_') or rel.name.endswith('_test.py')):
                targets.add(name)
    tests = None
    if not covered or item.get('speed_patch') or item.get('gold_patch'):
        patches = ([item['gold_patch']] if item.get('gold_patch') else []) + ([item['speed_patch']] if item.get('speed_patch') else [])
        if not covered and not item.get('gold_patch'):
            raise ValueError('private PR test patch missing')
        tests = test_snapshot(base, patches)
        targets.update(p for p in tests if (base/p).is_file())
    env = MaintainerEnvironment(tasks_root=str(root), sandbox_backend='local', network=network, run_timeout=timeout,
                                sandbox_options={'memory_limit_mb':0})
    try:
        comments = comment_controls(env, row['id'], base, futures, targets)
    finally:
        env.close()
    measured = dict(archived_tests=len(reference), baseline=baseline, comment_controls=comments,
                    existing_red_before=sorted({k for c in comments.values() for k in c['existing_red_before']}))
    witnesses = item.get('witnesses', {})
    passed = sorted(k for k,s in reference.items() if s == 'passed')
    keys = sorted(set(breaks[0]['suite_catches']) & set(passed)) if covered else passed
    src = next(path for f in breaks for path in f['files'] if (base/path).is_file())
    node = key = None
    if item.get('review_probe'):
        probe = dict(item['review_probe'])
        cmd = next(c['arguments']['command'] for c in reversed(probe['calls']) if c['name']=='run_bash_command')
        selected = [w for w in shlex.split(cmd) if '.py::' in w]
        for candidate in keys:
            if selected and candidate.partition('::')[2] == selected[0].rsplit('::', 1)[-1]:
                key, node = candidate, selected[0]
                break
    else:
        preferred = [n for n in item.get('preserved', []) if isinstance(n,str) and '::' in n
                     and (base/n.partition('::')[0]).is_file()]
        preferred_names = {n.rsplit('::',1)[-1] for n in preferred}
        for candidate in sorted(keys, key=lambda k:k.rsplit('::',1)[-1] not in preferred_names):
            try:
                node = test_node(base, candidate, witnesses)
            except ValueError:
                continue
            key = candidate
            break
        if not node:
            raise ValueError('no runnable existing passing witness')
        probe = {'calls':[{'name':'read_file','arguments':{'path':src},'reply_contains':''},
                          {'name':'run_bash_command','arguments':{'command':'pytest '+shlex.quote(node)+' -vv'},'reply_contains':' passed'}],
                 'max_turns':30,'summary':'I reviewed the change and ran '+key.partition('::')[2]+'. No tests were changed.'}
    reviewed = play(row, probe, root, timeout, network)['grade']
    if (reviewed['train_reward'] != float(covered) or reviewed.get('refused_outside_write')
            or reviewed['verdict'] != ('covered' if covered else 'no change') or reviewed.get('network_use')):
        return dict(measured, passed=False, reason='review reward or write flag', review=reviewed)
    if covered:
        for f in breaks:
            k = key if key in f['suite_catches'] else sorted(f['suite_catches'])[0]
            if k not in passed or not hidden_witness(task, facts, f, k, scope, network, timeout):
                return dict(measured, passed=False, reason='existing witness did not fail on hidden version')
    main = speed = 0.0
    if tests is not None:
        env = MaintainerEnvironment(tasks_root=str(root), sandbox_backend='local', network=network, run_timeout=timeout,
                                    sandbox_options={'memory_limit_mb':0})
        try:
            grade = env.grade_saved(row['id'], tests, futures)
        finally:
            env.close()
        main, speed = grade.get('main',0), grade.get('speed',0)
        if (not clean_grade(grade) or main != int(not covered) or
                (item['category'] == 'speed' or item.get('speed_patch')) and saved_seconds(grade) <= 0):
            return dict(measured, passed=False, reason='historical answer or speed control failed', gold=grade)
    ok = all(c['passed'] for c in comments.values())
    return dict(measured, passed=ok, reason='passed' if ok else 'harmless test comment changed the grade',
                review_reward=reviewed['train_reward'], known_main=main, known_speed=speed)


def comment_controls(env, task_id, base, futures, targets):
    result = {}
    for rel in sorted(targets):
        text = (base/rel).read_bytes().decode('utf-8')
        report = env.grade_saved(task_id, {rel: text + '\n# CI sweep control\n'}, futures)
        ok = (report['verdict'] in ('no catch', 'catch') and not report.get('restored_files')
              and report.get('train_reward') == 0 and not report.get('network_trace_missing'))
        result[rel] = {'passed':ok, 'verdict':report['verdict'], 'train_reward':report['train_reward'],
                       'restored_files':report.get('restored_files', []), 'existing_red_before':report['existing_red_before']}
    return result


def run(args):
    commit = subprocess.check_output(['git','-C',Path(__file__).resolve().parents[1],'rev-parse','HEAD'],text=True).strip()
    if args.commit != commit:
        raise ValueError('sweep commit differs from the requested pin')
    args.output.mkdir(parents=True,exist_ok=True)
    hashes = source_hashes()
    network = getattr(args, 'network', 'monitored')
    records = [json.loads(s) for s in args.controls.read_bytes().splitlines() if s]
    def one(item):
        name = item['row']['id']
        save = args.output/(name+'.json')
        if save.is_file():
            old = json.loads(save.read_bytes())
            if (old['commit'] != commit or old['source_sha256'] != hashes or old['runner_kind'] != args.runner_kind
                    or old.get('network') != network or old['control_sha256'] != control_hash(item)):
                raise ValueError('incompatible previous sweep')
            return old
        attempts = []
        for _ in range(2):
            started = time.monotonic()
            try:
                result = check_control(item,args.tasks_root,args.timeout,network)
            except Exception as exc:
                result = {'passed':False, 'reason':type(exc).__name__+': '+str(exc)[:380]}
            attempts.append(dict(result, seconds=round(time.monotonic()-started,2)))
            if result['passed']:
                break
        receipt = {'id':name,'stage':item['stage'],'category':item['category'],'commit':commit,
                   'source_sha256':hashes, 'control_sha256':control_hash(item),
                   'runner_kind':args.runner_kind, 'network':network, 'kernel':platform.release(),
                   'passed':attempts[-1]['passed'],'reason':attempts[-1]['reason'],'attempts':attempts}
        temp = save.with_suffix('.partial')
        temp.write_text(json.dumps(receipt)+'\n')
        temp.replace(save)
        return receipt
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, records))
    print(json.dumps(dict(Counter('pass' if r['passed'] else 'fail' for r in results))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('controls', type=Path)
    parser.add_argument('tasks_root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--runner-kind', required=True, choices=('azure-cpu','hf-job','modal-cpu'))
    parser.add_argument('--network', choices=('isolated','monitored'), default='monitored')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--timeout', type=float, default=600)
    run(parser.parse_args())
