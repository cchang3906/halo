import argparse
import hashlib
import json
from pathlib import Path

from ci_maintainer import replay_suite


def control_hash(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_hashes():
    directory = Path(__file__).parent
    return {name: hashlib.sha256((directory/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for name in (
        'grader.py', 'grade_collection.py', 'environment.py', 'replay_suite.py', 'guards.py', 'network.py', 'sft_rows.py',
        'known_answers.py', 'reward_probes.py', 'choice_report.py', 'monitored_baseline.py')}


def freeze(controls, receipts, output, commit):
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    hosts = {}
    networks = {}
    monitored = []
    drops = []
    seen = set()
    for line in controls.read_bytes().splitlines():
        item = json.loads(line)
        row, stage = item['row'], item['stage']
        key = row['id']
        if key in seen:
            raise ValueError('duplicate PR '+key)
        seen.add(key)
        result = json.loads((receipts/(key+'.json')).read_bytes())
        if (result['id'], result['stage'], result['category'], result['commit']) != (key, stage, item['category'], commit):
            raise ValueError('receipt identity mismatch '+key)
        if (result['control_sha256'] != control_hash(item) or result['source_sha256'] != source_hashes()
                or hosts.setdefault(stage, result['runner_kind']) != result['runner_kind']
                or networks.setdefault(stage, result['network']) != result['network']):
            raise ValueError('source differs from the sweep '+key)
        if result['passed']:
            if not result['attempts'][-1]['passed']:
                raise ValueError('admission lacks a passing control '+key)
            groups.setdefault(stage, []).append(row)
            if stage == 'grpo':
                monitored.append(result['attempts'][-1]['baseline'])
        else:
            if len(result['attempts']) != 2 or any(a['passed'] for a in result['attempts']):
                raise ValueError('drop lacks two failed controls '+key)
            drops.append(dict(id=key, stage=stage, reason=result['reason']))
    hashes = source_hashes()
    for stage, rows in groups.items():
        name = 'grpo-monitored-tasks.jsonl' if stage == 'grpo' else stage+'-tasks.jsonl'
        path = output/name
        lines = [(r['id'], json.dumps(r,ensure_ascii=False).encode()) for r in rows]
        if stage == 'grpo':
            from ci_maintainer.monitored_baseline import write_admission
            write_admission(output, lines, monitored)
        else:
            path.write_bytes(b''.join(line+b'\n' for _,line in lines))
        manifest = dict(stage=stage, commit=commit, ids=[r['id'] for r in rows],
                        runner_kind=hosts[stage], network=networks[stage], source_sha256=hashes, dataset_sha256=replay_suite.sha(path))
        path.with_suffix('.sweep.json').write_text(json.dumps(manifest)+'\n')
    (output/'drops.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in drops))
    return {stage:len(rows) for stage,rows in groups.items()}


def verify_dataset(path, stages, runner_kind=None, *, network=None):
    path = Path(path)
    doc = json.loads(path.with_suffix('.sweep.json').read_bytes())
    if (doc['stage'] not in stages or not doc['ids'] or doc['source_sha256'] != source_hashes()
            or (runner_kind and doc['runner_kind'] != runner_kind)
            or (network is not None and doc.get('network') != network)
            or replay_suite.sha(path) != doc['dataset_sha256']
            or doc['ids'] != [json.loads(line)['id'] for line in path.read_bytes().splitlines()]):
        raise ValueError('dataset or grader differs from its known-answer sweep')
    return set(doc['ids'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('controls','receipts','output'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    print(freeze(args.controls, args.receipts, args.output, args.commit))
