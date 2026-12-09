import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ci_maintainer import replay_suite

EVALUATION_RELEASE = Path(__file__).with_name("tasks") / "training-release.json"


def verify_evaluation_roster(manifest, kinds):
    expected = json.loads(EVALUATION_RELEASE.read_bytes())["groups"][manifest["stage"]]
    ids = manifest["ids"]
    if (manifest["dataset_sha256"] != expected["dataset_sha256"] or manifest["network"] != "monitored"
            or manifest["runner_kind"] != expected["runner_kind"] or len(ids) != expected["admitted"]
            or hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != expected["ids_sha256"]
            or Counter(kinds) != expected["kinds"]):
        raise ValueError("Evaluation roster differs from the versioned release")


def control_hash(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def freeze(controls, receipts, output, commit):
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    hosts = {}
    networks = {}
    commits = {}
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
        if (result['id'], result['stage'], result['category']) != (key, stage, item['category']):
            raise ValueError('receipt identity mismatch '+key)
        if (result['control_sha256'] != control_hash(item)
                or hosts.setdefault(stage, result['runner_kind']) != result['runner_kind']
                or networks.setdefault(stage, result['network']) != result['network']):
            raise ValueError('source differs from the sweep '+key)
        if result['passed']:
            if not result['attempts'][-1]['passed']:
                raise ValueError('admission lacks a passing control '+key)
            groups.setdefault(stage, []).append(row)
            commits.setdefault(stage, set()).add(result['commit'])
            if stage == 'grpo':
                monitored.append(result['attempts'][-1]['baseline'])
        else:
            if len(result['attempts']) != 2 or any(a['passed'] for a in result['attempts']):
                raise ValueError('drop lacks two failed controls '+key)
            drops.append(dict(id=key, stage=stage, reason=result['reason']))
    for stage, rows in groups.items():
        name = 'grpo-monitored-tasks.jsonl' if stage == 'grpo' else stage+'-tasks.jsonl'
        path = output/name
        lines = [(r['id'], json.dumps(r,ensure_ascii=False).encode()) for r in rows]
        ids = [key for key, _ in lines]
        if stage == 'grpo':
            from ci_maintainer.monitored_baseline import write_admission
            ids = write_admission(output, lines, monitored)
        else:
            path.write_bytes(b''.join(line+b'\n' for _,line in lines))
        manifest = dict(stage=stage, commit=commit, commits=sorted(commits[stage]), ids=ids,
                        runner_kind=hosts[stage], network=networks[stage], dataset_sha256=replay_suite.sha(path))
        path.with_suffix('.sweep.json').write_text(json.dumps(manifest)+'\n')
    (output/'drops.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in drops))
    return {stage:len(rows) for stage,rows in groups.items()}


def verify_dataset(path, stages, runner_kind=None, *, network=None):
    path = Path(path)
    doc = json.loads(path.with_suffix('.sweep.json').read_bytes())
    if (doc['stage'] not in stages or not doc['ids']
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
