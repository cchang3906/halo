import argparse
import ast
import hashlib
import json
import math
import re
import shlex
import sys
import tarfile
from collections import Counter
from pathlib import Path

if __package__:
    from .choice_split import CATEGORIES, balanced_order, rank, repository_key
    from .choice_report import clean_grade, saved_seconds
    from .replay_suite import plain_pytest, writable_test
else:
    from choice_split import CATEGORIES, balanced_order, rank, repository_key
    from choice_report import clean_grade, saved_seconds
    from replay_suite import plain_pytest, writable_test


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
    shell_calls = {}
    for m in messages:
        for call in m.get('tool_calls', ()):
            fn = call['function']
            if fn['name'] == 'run_bash_command' and call.get('id'):
                args = fn.get('arguments')
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    args = None
                shell_calls[call['id']] = isinstance(args, dict) and plain_pytest(args.get('command') or '')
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
                if any(isinstance(p, str) and Path(p).suffix == '.py' and not writable_test(p)
                       and not (shell_calls[m['tool_call_id']] and re.match(r'^pytest-of-[^/]+/pytest-\d+/', p))
                       for p in paths):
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
        if (not selected or selected in (node, node.partition('[')[0])) and not re.search(
                r'\b\d+ (?:skipped|failed|errors?|xfailed|xpassed|deselected)\b|^\s*(?:FAILED|ERROR)\s', content, re.M):
            return True
    return False


def reviewed_cover(messages, changed, catches):
    if not messages or messages[-1].get('role') != 'assistant' or not messages[-1].get('content') or messages[-1].get('tool_calls'):
        return False
    calls = {call['id']: call['function'] for m in messages if m['role'] == 'assistant'
             for call in m.get('tool_calls', []) if call.get('id')}
    reviewed_change = ran_test = False
    for m in messages:
        if m['role'] != 'tool' or not (call := calls.get(m.get('tool_call_id'))):
            continue
        content = (m.get('content') or '').strip()
        if not content or content.startswith(('Error:', 'No lines from ', 'Tool call refused')):
            continue
        try:
            args = json.loads(call['arguments']) if isinstance(call.get('arguments'), str) else call.get('arguments')
        except ValueError:
            continue
        if not isinstance(args, dict):
            continue
        words = []
        if call['name'] == 'read_file':
            paths = [args.get('path', '')]
            reads_contents = True
        elif call['name'] == 'run_bash_command':
            try:
                words = shlex.split(args.get('command', ''))
            except ValueError:
                continue
            while words and re.fullmatch(r'(?:DJANGO_SETTINGS_MODULE=[\w.]+|PYTHONPATH=[\w./:]+)', words[0]):
                words = words[1:]
            if not words or words[0] not in {'cat', 'head', 'tail', 'sed', 'rg', 'grep', 'pytest', 'python', 'git'}:
                continue
            paths = [word.partition('::')[0] for word in words[1:]]
            reads_contents = words[0] in {'cat', 'head', 'tail', 'sed'}
        else:
            continue
        paths = {Path(path).as_posix().removeprefix('./') for path in paths}
        paged_diff = (call['name'] == 'read_file' and paths == {'.ci/last-commit.diff'} and
                      re.search(r'(?m)^(?:\+(?!\+\+)|-(?!--))[^\n]*\S', content))
        reviewed_change |= ((reads_contents and bool(paths & changed))
                            or bool(paged_diff)
                            or ('\n@@' in content and any(f'diff --git a/{p} b/{p}' in content for p in changed)))
        for key in catches:
            _, _, node = key.partition('::')
            name = node.partition('[')[0]
            if not name or not re.search(rf'(?<!\w){re.escape(name)}(?!\w)', messages[-1]['content']):
                continue
            if pytest_witness(words, content, key):
                ran_test = True
    return reviewed_change and ran_test


def cover_evidence(futures):
    return ({p for f in futures if f['reproduces'] for p in f['files']},
            {k for f in futures if f.get('caught_by_suite') for k in f.get('suite_catches', ())})


def settle_covered_review(report, messages, futures):
    if report.get('verdict') == 'covered':
        reviewed = (not report.get('refused_outside_write') and not attempted_source_write(messages)
                    and reviewed_cover(messages, *cover_evidence(futures)))
        report.update(reviewed_cover=reviewed, train_reward=float(reviewed))
    return report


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
    return group == 'sft' and label.get('verified_for_assigned_category', True)


def merge_training_rows(paths, labels, output, count_tokens, source):
    eligible = {row['id']: row['repo'] for row in jsonl(labels) if supervised(row)}
    kept = {}
    for path in paths:
        for row in jsonl(path):
            task = row['id']
            if task not in eligible or attempted_source_write(row['messages']):
                continue
            if row['repo'].lower() != eligible[task].lower():
                raise ValueError(f'{task}: repository differs from training split')
            row['source'] = row_source({}, row, source)
            row['reasoning_effort'] = 'low'
            row['tokens'] = count_tokens(row)
            key = (task, tuple(sorted(set(row['actions']))))
            if key[1] not in (('catch',), ('speed',), ('catch', 'speed'), ('no edit',)):
                raise ValueError(f'{task}: invalid demonstrated actions {key[1]}')
            if row['tokens'] <= 32768 and (key not in kept or row['tokens'] < kept[key]['tokens']):
                kept[key] = row
    with output.open('w', encoding='utf-8') as stream:
        for task in sorted(kept):
            stream.write(json.dumps(kept[task]) + '\n')
    return {'rows': len(kept), 'tokens': sum(row['tokens'] for row in kept.values())}


def action_category(row):
    actions = frozenset(row['actions'])
    return {frozenset(['catch']): 'needs_test', frozenset(['speed']): 'speed',
            frozenset(['catch', 'speed']): 'speed', frozenset(['no edit']): 'covered'}[actions]


def supervised_splits(rows, labels, seed=0, validation_fraction=0.05):
    labels = {r['id']: r for r in labels}
    grpo_repos = {repository_key(r['repo']) for r in labels.values() if r['group'] == 'grpo'}
    unique = {}
    for row in rows:
        label = labels[row['id']]
        if not supervised(label) or repository_key(row['repo']) != repository_key(label['repo']):
            raise ValueError(f"invalid SFT demonstration: {row['id']}")
        if attempted_source_write(row.get('messages', [])):
            continue
        kind = action_category(row)
        if kind == 'speed' and not label.get('verified_speed'):
            raise ValueError(f"{row['id']} lacks a verified speed reference")
        if kind != label['category']:
            continue
        if row['id'] in unique:
            raise ValueError(f"duplicate SFT demonstration: {row['id']}")
        unique[row['id']] = row
    ordered = [unique[k] for k in sorted(unique)]
    by_repo = {}
    for label in labels.values():
        if label['group'] == 'sft' and label.get('verified_for_assigned_category', True):
            by_repo.setdefault(repository_key(label['repo']), set()).add(label['category'])
    eligible = sorted(set(by_repo) - grpo_repos, key=lambda r: rank(f'{seed}:{r}'))
    size = max(1, math.ceil(len(by_repo) * validation_fraction))
    held = set()
    for kind in CATEGORIES:
        if any(kind in by_repo[r] for r in held):
            continue
        match = next((r for r in eligible if kind in by_repo[r]), None)
        if match is None:
            raise ValueError(f"no SFT-only validation repository for {kind}")
        held.add(match)
    for repo in eligible:
        if len(held) >= size:
            break
        held.add(repo)
    training = [r for r in ordered if repository_key(r['repo']) not in held]
    validation = [r for r in ordered if repository_key(r['repo']) in held]
    if not validation:
        raise ValueError("the prespecified validation repositories have no graded demonstrations")
    order = balanced_order([action_category(r) for r in training], seed)
    return [training[i] for i in order], validation


def write_supervised_splits(rows, labels, output, seed, admission=None):
    from datasets import Dataset, DatasetDict

    candidates = list(jsonl(rows))
    if admission is not None:
        from ci_maintainer.sweep_admission import verify_dataset
        allowed = verify_dataset(admission, {'sft'})
        candidates = [r for r in candidates if r['id'] in allowed]
    train, validation = supervised_splits(candidates, jsonl(labels), seed)
    splits = {'train': train, 'test': validation}
    dataset = DatasetDict({name: Dataset.from_list([
        dict(row, tools=json.dumps(row['tools'], ensure_ascii=False)) for row in part
    ]) for name, part in splits.items()})
    dataset.save_to_disk(str(output))
    return {name: dict(Counter(action_category(r) for r in part)) for name, part in splits.items()}


def export_experts(probes, results, labels, tasks, output, count_tokens):
    from ci_maintainer.environment import SYSTEM_PROMPT

    labels = indexed(jsonl(labels), ('id',))
    tasks = indexed(jsonl(tasks), ('id',))
    expected = {'catch-and-speed': ['catch', 'speed'], 'inspected-no-edit': ['no edit']}
    requests = indexed(jsonl(probes), ('id', 'action'))
    accepted = []
    rejected = {}
    for (task, action), request in requests.items():
        if not supervised(labels[(task,)]) or request.get('max_turns') != 30:
            raise ValueError(f'{task}: expert replay must use an SFT PR and the ordinary 30 turns')
        path = results / task / (action + '.json')
        if not path.is_file():
            rejected[task] = 'no replay'
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        grade, messages, tools = result.get('grade'), result.get('messages') or [], result.get('tools') or []
        if not grade:
            rejected[task] = result.get('error') or 'unscored replay'
            continue
        source = tasks[(task,)]
        if (result['id'] != task or result['action'] != action or len(messages) < 3
                or messages[0].get('role') != 'system' or messages[0].get('content') != SYSTEM_PROMPT.format(max_turns=30, timeout=180)
                or messages[1].get('role') != 'user' or messages[1].get('content') != source['prompt']
                or messages[-1].get('role') != 'assistant' or not messages[-1].get('content') or messages[-1].get('tool_calls')
                or not tools or not usable_tool_calls(messages, {t['function']['name'] for t in tools})
                or attempted_source_write(messages) or not result.get('success')):
            rejected[task] = 'ordinary prompt, clean tool use or successful final response missing'
            continue
        found = actions(grade, labels[(task,)], messages, cover_evidence(json.loads(source['answer'])))
        if grade.get('network_use') or found != expected[action] or (action == 'inspected-no-edit' and grade.get('reviewed_cover') is not True):
            rejected[task] = f'expected {expected[action]}, grade supports {found}'
            continue
        row = dict(id=task, repo=labels[(task,)]['repo'], sample_index=0, source='expert', reasoning_effort='low',
                   actions=found, messages=messages, tools=tools)
        if request.get('prefix'):
            if result.get('gemma_prefix_turns') != len(request['prefix']):
                rejected[task] = 'original model prefix could not be verified'
                continue
            row['gemma_prefix_turns'] = len(request['prefix'])
            row['gemma_prefix_sha256'] = hashlib.sha256(json.dumps(request['prefix'], sort_keys=True).encode()).hexdigest()
        row['tokens'] = count_tokens(row)
        if row['tokens'] > 32768:
            rejected[task] = f"{row['tokens']} tokens"
            continue
        accepted.append(row)
    with output.open('w', encoding='utf-8', newline='\n') as stream:
        for row in accepted:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'rows': len(accepted), 'rejected': rejected}


def export_gate(archive, labels, rescore, tasks, output, tools_from, count_tokens, max_length, source=None):
    labels = indexed(jsonl(labels), ('id',))
    grades = indexed(jsonl(rescore), ('id', 'sample_index'))
    training = {}
    for r in jsonl(tasks):
        if supervised(labels[(r['id'],)]):
            futures = json.loads(r['answer'])
            training[r['id']] = cover_evidence(futures)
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
        if attempted_source_write(messages):
            reasons['outside test write'] += 1
            continue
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
    if sys.argv[1:2] == ['experts']:
        parser = argparse.ArgumentParser()
        for name in ('probes', 'results', 'labels', 'tasks', 'out'):
            parser.add_argument(name, type=Path)
        parser.add_argument('--tokenizer', default='google/gemma-4-26B-A4B-it')
        args = parser.parse_args(sys.argv[2:])
        result = export_experts(args.probes, args.results, args.labels, args.tasks, args.out, token_counter(args.tokenizer))
        print(json.dumps(result))
        sys.exit(bool(result['rejected']))
    if sys.argv[1:2] == ['balance']:
        parser = argparse.ArgumentParser()
        for name in ('rows', 'labels', 'out'):
            parser.add_argument(name, type=Path)
        parser.add_argument('--seed', type=int, default=0)
        parser.add_argument('--admission', type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(write_supervised_splits(args.rows, args.labels, args.out, args.seed, args.admission)))
        return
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
                        and not attempted_source_write(episode['messages'])
                        and reward is not None and reward >= args.threshold):
                    kept += 1
                    rows.write(json.dumps(dict(id=episode['id'], source=row_source(header, episode),
                                               reasoning_effort='low', reward=reward,
                                               messages=episode['messages'], tools=tools)) + '\n')
    print('kept', kept, 'of', seen, 'sessions')


if __name__ == '__main__':
    main()
