import json
import sys
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

from ci_maintainer.sft_rows import jsonl

REMOVED_TEST_TURNS = {'jonathanhaigh__multiconfparse-95:1076175419': range(29, 44)}


def write_turns(session):
    replies = {m['tool_call_id']: m.get('content') or '' for m in session['messages'] if m['role'] == 'tool'}
    return [(i, not replies.get(call['id'], '').lstrip().startswith(('Error:', 'Tool call refused')))
            for i, message in enumerate(session['messages']) for call in message.get('tool_calls') or []
            if call['function']['name'] in ('write_file', 'edit_file')]


def first_taught_turn(teacher, student, caught):
    if teacher['kind'] != 'needs_test':
        return None if teacher['messages'][-1].get('summary_only') else 0
    if not write_turns(student):
        return 0
    return next(i for i, landed in write_turns(teacher) if landed) + bool(caught)


def main():
    source, teachers, output, *folders = map(Path, sys.argv[1:])
    data = load_from_disk(str(source))
    students = {s['id']: s for folder in folders for s in jsonl(folder / 'student-sessions.jsonl')}
    scores = {k: v for folder in folders
              for k, v in json.loads((folder / 'results/score-seed0.json').read_bytes())['per_pr'].items()}
    keys = [f'{task}:{seed}' for task, seed in zip(data['train']['task_id'], data['train']['seed'])]
    first = {key: first_taught_turn(s, students[s['id']], scores[s['id']]['clean_catches'])
             for s in jsonl(teachers) if (key := f"{s['id']}:{s['seed']}") in keys}
    kept = [i for i, (key, turn) in enumerate(zip(keys, data['train']['turn']))
            if first.get(key, 0) is not None and turn >= first.get(key, 0) and turn not in REMOVED_TEST_TURNS.get(key, ())]
    before = Counter(data['train']['category'])
    data['train'] = data['train'].select(kept)
    data.save_to_disk(str(output))
    print(json.dumps({'before': before, 'kept': Counter(data['train']['category']), 'train': len(kept), 'test': len(data['test'])}))


if __name__ == '__main__':
    main()
