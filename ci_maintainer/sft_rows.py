import argparse
import ast
import json
import re
import shlex
import sys
import tarfile
from collections import Counter
from pathlib import Path

if __package__:
    from .choice_report import clean_grade, saved_seconds
    from .replay_suite import writable_test
else:
    from choice_report import clean_grade, saved_seconds
    from replay_suite import writable_test


def jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def archive_rows(path):
    if path.name.endswith(('.tar.gz', '.tgz')):
        with tarfile.open(path, 'r:gz') as archive, archive.extractfile('trajectories.jsonl') as stream:
            yield from map(json.loads, stream)
    else:
        yield from jsonl(path)


def indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result:
            raise ValueError(f'duplicate key {key} in {fields}')
        result[key] = row
    return result


def usable_tool_calls(messages, tool_names):
    for m in messages:
        for call in m.get('tool_calls', []):
            fn = call['function']
            if fn['name'] not in tool_names:
                return False
            try:
                args = json.loads(fn['arguments'])
            except (TypeError, ValueError):
                return False
            if not isinstance(args, dict):
                return False
    return True


def attempted_source_write(messages):
    shell_calls = set()
    for m in messages:
        for call in m.get('tool_calls', ()):
            fn = call['function']
            if fn['name'] == 'run_bash_command' and call.get('id'):
                shell_calls.add(call['id'])
            if fn['name'] in ('write_file', 'edit_file'):
                args = fn.get('arguments')
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    continue
                if isinstance(args, dict) and isinstance(args.get('path'), str) and not writable_test(args['path']):
                    return True
        if m.get('role') == 'tool' and m.get('tool_call_id') in shell_calls:
            first = (m.get('content') or '').partition('\n')[0]
            prefix = 'Workspace changes undone: '
            if first.startswith(prefix):
                try:
                    paths = ast.literal_eval('(' + first[len(prefix):] + ',)')
                except (ValueError, SyntaxError):
                    continue
                if any(isinstance(p, str) and Path(p).suffix == '.py' and not writable_test(p) for p in paths):
                    return True
    return False


def pytest_witness(words, content, key):
    if words[:3] == ['python', '-m', 'pytest']:
        words = words[2:]
    if not words or words[0] != 'pytest' or not re.search(r'\b[1-9]\d* passed\b', content):
        return False
    args = [w for w in words[1:] if w not in ('-q', '-v', '-vv', '-s', '--verbose', '--disable-warnings', '2>&1')]
    if not args or any(not re.fullmatch(r'[^\s;&|`$<>]+\.py(?:::[^;&|`$<>]+)?', arg) for arg in args):
        return False
    owner, _, test = key.partition('::')
    for arg in args:
        path, _, selected = arg.removeprefix('./').partition('::')
        module = path[:-3].replace('/', '.')
        if owner != module and not owner.startswith(module + '.'):
            continue
        node = '::'.join([*owner[len(module):].strip('.').split('.'), test]).lstrip(':')
        pattern = rf'(?m)^\s*(?:\./)?{re.escape(path)}::{re.escape(node)}\s+PASSED\b'
        if re.search(pattern, content):
            return True
        if selected in (node, node.partition('[')[0]) and not re.search(
                r'\b\d+ (?:skipped|failed|errors?|xfailed|xpassed|deselected)\b', content):
            return True
    return False


def reviewed_cover(messages, changed, catches):
    calls = {call['id']: call['function'] for m in messages if m['role'] == 'assistant'
             for call in m.get('tool_calls', []) if call.get('id')}
    reviewed_change = ran_test = False
    for m in messages:
        if m['role'] != 'tool' or not (call := calls.get(m.get('tool_call_id'))):
            continue
        content = (m.get('content') or '').strip()
        if not content or content.startswith(('Error:', 'No lines from ', 'Tool call refused')):
            continue
        args = json.loads(call['arguments'])
        words = []
        if call['name'] == 'read_file':
            paths = [args.get('path', '')]
            reads_contents = True
        elif call['name'] == 'run_bash_command':
            try:
                words = shlex.split(args.get('command', ''))
            except ValueError:
                continue
            if not words or words[0] not in {'cat', 'head', 'tail', 'sed', 'rg', 'grep', 'pytest', 'python', 'git'}:
                continue
            paths = [word.partition('::')[0] for word in words[1:]]
            reads_contents = words[0] in {'cat', 'head', 'tail', 'sed'}
        else:
            continue
        paths = {Path(path).as_posix().removeprefix('./') for path in paths}
        reviewed_change |= ((reads_contents and bool(paths & changed))
                            or ('\n@@' in content and any(f'diff --git a/{p} b/{p}' in content for p in changed)))
        for key in catches:
            _, _, node = key.partition('::')
            name = node.partition('[')[0]
            if not name or not re.search(rf'(?<!\w){re.escape(name)}(?!\w)', messages[-1]['content']):
                continue
            if pytest_witness(words, content, key):
                ran_test = True
    return reviewed_change and ran_test


def actions(grade, label, messages, evidence):
    if not clean_grade(grade):
        return []
    if grade['verdict'] in ('no change', 'covered'):
        confirmed = (label['kind'] == 'covered' and not grade.get('refused_outside_write')
                     and not attempted_source_write(messages) and reviewed_cover(messages, *evidence))
        return ['no edit'] if confirmed else []
    found = []
    if grade['verdict'] == 'catch' and any(grade.get('clean_caught', {}).values()):
        found.append('catch')
    if saved_seconds(grade) > 0:
        found.append('speed')
    return found


def token_counter(model):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.chat_render import tokenize_training_conversation
    from halo.data.turn_markers import resolve_eos_token_ids

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    template = Path(__file__).resolve().parents[1] / 'jinja-templates/gemma4/gemma4-reasoning-effort.jinja'
    tokenizer.chat_template = template.read_text(encoding='utf-8')
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(model, local_files_only=True),
                                GenerationConfig.from_pretrained(model, local_files_only=True))

    def count(row):
        encoded = tokenize_training_conversation(tokenizer, row['messages'], row, eos,
                                                  conversation_field='messages', tools_field='tools',
                                                  reasoning_effort_field='reasoning_effort')
        return len(encoded['input_ids'])

    return count


def row_source(header, episode, requested=None):
    sources = {s for s in (header.get('source'), episode.get('source'), requested) if s is not None}
    if not sources and 'gemma' in header.get('model', '').lower():
        return 'gemma'
    if len(sources) != 1 or not sources <= {'expert', 'gemma'}:
        raise ValueError('demonstration provenance must identify one source: expert or gemma')
    return sources.pop()


def supervised(label):
    group = label.get('group')
    if group not in {'sft', 'grpo', 'check', 'not_used', 'test'} or (group == 'test') != label['held_out']:
        raise ValueError(f"{label['id']}: supply the frozen group index")
    return group == 'sft'


def merge_training_rows(paths, labels, output, count_tokens, source):
    eligible = {row['id']: row['repo'] for row in jsonl(labels) if supervised(row)}
    kept = {}
    for path in paths:
        for row in jsonl(path):
            task = row['id']
            if task not in eligible:
                continue
            if row['repo'].lower() != eligible[task].lower():
                raise ValueError(f'{task}: repository differs from training split')
            row['source'] = row_source({}, row, source)
            row['reasoning_effort'] = 'low'
            row['tokens'] = count_tokens(row)
            if row['tokens'] <= 32768 and (task not in kept or row['tokens'] < kept[task]['tokens']):
                kept[task] = row
    with output.open('w', encoding='utf-8') as stream:
        for task in sorted(kept):
            stream.write(json.dumps(kept[task]) + '\n')
    return {'rows': len(kept), 'tokens': sum(row['tokens'] for row in kept.values())}


def export_gate(archive, labels, rescore, tasks, output, tools_from, count_tokens, max_length, source=None):
    labels = indexed(jsonl(labels), ('id',))
    grades = indexed(jsonl(rescore), ('id', 'sample_index'))
    training = {}
    for r in jsonl(tasks):
        if supervised(labels[(r['id'],)]):
            futures = json.loads(r['answer'])
            training[r['id']] = ({p for f in futures if f['reproduces'] for p in f['files']},
                                 {k for f in futures if f.get('caught_by_suite') for k in f['suite_catches']})
    episodes = archive_rows(archive)
    header = next(episodes)
    donor = next(jsonl(tools_from)) if tools_from else header
    if header['type'] != 'meta' or donor['type'] != 'meta' or not donor.get('tools'):
        raise ValueError('supply --tools-from with the original eval trajectory header for this run')
    for field in ('model', 'system_prompt', 'max_turns', 'tools'):
        if field in header and header[field] != donor.get(field):
            raise ValueError(f'original tool header differs from the archive in {field}')
    tools = donor['tools']
    tool_names = {tool['function']['name'] for tool in tools}
    reasons = Counter()
    kept = {}
    seen = set()
    for ep in episodes:
        task, sample = ep['id'], ep['sample_index']
        key = (task, sample)
        if key in seen:
            raise ValueError(f'duplicate episode {key}')
        seen.add(key)
        label = labels[(task,)]
        if not supervised(label):
            reasons['outside SFT'] += 1
            continue
        if task not in training:
            raise ValueError(f'{task} missing from training task manifest')
        messages = ep['messages']
        if (ep.get('status') != 'scored' or not ep.get('done') or ep.get('truncated')
                or not messages or messages[-1]['role'] != 'assistant' or not messages[-1].get('content')
                or messages[-1].get('tool_calls') or ep['info'].get('snapshot_redacted')
                or any(m.get('cut_tool_calls') for m in messages) or '[REDACTED]' in json.dumps(messages)
                or not usable_tool_calls(messages, tool_names)):
            reasons['incomplete or redacted'] += 1
            continue
        grade = grades[key]['grade']
        found = actions(grade, label, messages, training[task])
        if not found:
            reasons['no verified action'] += 1
            continue
        row = dict(id=task, sample_index=sample, repo=label['repo'], source=row_source(header, ep, source),
                   reasoning_effort='low', actions=found, messages=messages, tools=tools)
        row['tokens'] = count_tokens(row)
        if row['tokens'] > max_length:
            reasons['over token limit'] += 1
            continue
        group = (task, tuple(found))
        rank = (grade['score'], -row['tokens'], -sample)
        if group in kept:
            reasons['same PR and action'] += 1
            if kept[group][0] >= rank:
                continue
        kept[group] = (rank, row)
    rows = [row for _, row in kept.values()]
    with output.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    return {'sessions': len(seen), 'rows': len(rows), 'tasks': len({r['id'] for r in rows}),
            'repos': len({r['repo'].lower() for r in rows}),
            'actions': dict(Counter(a for r in rows for a in r['actions'])), 'excluded': dict(reasons)}


def main():
    if sys.argv[1:2] == ['merge']:
        parser = argparse.ArgumentParser()
        parser.add_argument('labels', type=Path)
        parser.add_argument('out', type=Path)
        parser.add_argument('exports', type=Path, nargs='+')
        parser.add_argument('--source', choices=('expert', 'gemma'))
        parser.add_argument('--tokenizer', default='google/gemma-4-26B-A4B-it')
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(merge_training_rows(args.exports, args.labels, args.out, token_counter(args.tokenizer), args.source)))
        return
    if sys.argv[1:2] == ['gate']:
        parser = argparse.ArgumentParser()
        for name in ('archive', 'labels', 'rescore', 'tasks', 'out'):
            parser.add_argument(name, type=Path)
        parser.add_argument('--tools-from', type=Path, help='Original eval JSONL containing the tool definitions')
        parser.add_argument('--source', choices=('expert', 'gemma'))
        parser.add_argument('--tokenizer', default='google/gemma-4-26B-A4B-it', help='Cached Gemma model ID or directory')
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(export_gate(args.archive, args.labels, args.rescore, args.tasks, args.out,
                                     args.tools_from, token_counter(args.tokenizer), 32768, args.source)))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('threshold', type=float)
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--labels', required=True, type=Path)
    args = parser.parse_args()
    eligible = {label['id'] for label in jsonl(args.labels) if supervised(label)}
    kept = seen = 0
    with args.out.open('w', encoding='utf-8') as rows:
        for path in args.archives:
            lines = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            header = next(line for line in lines if line['type'] == 'meta')
            tools = header['tools']
            for episode in (line for line in lines if line['type'] == 'episode'):
                grade = episode['info'].get('grade') or {}
                seen += 1
                reward = grade.get('train_reward', grade.get('reward'))
                if (episode['id'] in eligible and grade.get('verdict') == 'catch' and not grade.get('network_use')
                        and reward is not None and reward >= args.threshold):
                    kept += 1
                    rows.write(json.dumps(dict(id=episode['id'], source=row_source(header, episode),
                                               reasoning_effort='low', reward=reward,
                                               messages=episode['messages'], tools=tools)) + '\n')
    print('kept', kept, 'of', seen, 'sessions')


if __name__ == '__main__':
    main()
