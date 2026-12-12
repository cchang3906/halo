import json
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

MAX_LOSS = 0.02


def harmony_messages(messages, row_id):
    last = messages[-1]
    reasoning = last.pop('reasoning_content', None)
    if reasoning and last.get('tool_calls'):
        last['content'] = reasoning + '\n\n' + last['content'] if last.get('content') else reasoning
    elif not last.get('tool_calls'):
        last['thinking'] = reasoning or ''
    if any(len(m.get('tool_calls') or []) > 1 for m in messages):
        raise ValueError(f'{row_id}: harmony renders only the first tool call of a turn')
    return messages


def parsed(messages):
    return json.loads(messages) if isinstance(messages, str) else messages


def session(row):
    return row['id'].rsplit(':', 1)[0]


def results_by_call(messages):
    return {m['tool_call_id']: m for m in messages if m.get('role') == 'tool' and m.get('tool_call_id')}


def later_call(call):
    return {'role': 'assistant', 'content': '', 'tool_calls': [call]}


def single_calls(messages):
    out, i = [], 0
    while i < len(messages):
        message = messages[i]
        calls = message.get('tool_calls') or []
        if len(calls) < 2:
            out.append(message)
            i += 1
            continue
        results = results_by_call(messages[i + 1:i + 1 + len(calls)])
        if len(results) != len(calls) or any(call['id'] not in results for call in calls):
            return None
        for step, call in enumerate(calls):
            out += [later_call(call) if step else dict(message, tool_calls=[call]), results[call['id']]]
        i += 1 + len(calls)
    return out


def merged_turns(messages):
    out = []
    for message in messages:
        first = out[-1] if out else {}
        if (first.get('role') == message.get('role') == 'assistant' and first.get('content') and not first.get('tool_calls')
                and message.get('tool_calls') and not message.get('content')):
            out[-1] = dict(message, content=first['content'])
        else:
            out.append(message)
    return out


def harmony_rows(row, later):
    messages = parsed(row['messages'])
    head = single_calls(merged_turns(messages[:-1]))
    if head is None:
        return
    last = messages[-1]
    calls = last.get('tool_calls') or []
    steps = [dict(last, tool_calls=calls[:1])] if calls else [last]
    for done, call in zip(calls, calls[1:]):
        if done['id'] not in later:
            break
        steps += [later[done['id']], later_call(call)]
    for j in range(0, len(steps), 2):
        part = head + steps[:j + 1]
        part[-1] = dict(part[-1])
        if j:
            part[len(head)] = {k: v for k, v in steps[0].items() if k != 'reasoning_content'}
        row_id = f"{row['id']}.{j // 2 + 1}" if j else row['id']
        part = harmony_messages(part, row_id)
        yield dict(row, id=row_id, messages=json.dumps(part, ensure_ascii=False) if isinstance(row['messages'], str) else part)


def merges_text(row):
    last = parsed(row['messages'])[-1]
    return bool(last.get('reasoning_content') and last.get('tool_calls') and last.get('content'))


def later_calls(row):
    return max(0, len(parsed(row['messages'])[-1].get('tool_calls') or []) - 1)


def server_tools(row, tools):
    held = json.loads(row['tools'])
    if held and held != json.loads(tools):
        raise ValueError(f"{row['id']}: the row's tools differ from the server's")
    return dict(row, tools=tools) if held else row


def server_prompt(row, prompts):
    messages = parsed(row['messages'])
    if messages[0].get('role') == 'system' and messages[0].get('content') == prompts['served']:
        return row
    if messages[0].get('role') != 'system' or messages[0].get('content') != prompts['teacher']:
        raise ValueError(f"{row['id']}: the row's system prompt is not the 30-turn prompt")
    return dict(row, messages=json.dumps([dict(messages[0], content=prompts['served']), *messages[1:]], ensure_ascii=False))


source, output, tools, prompts, *report = sys.argv[1:]
tools = Path(tools).read_text(encoding='utf-8').strip()
prompts = json.loads(Path(prompts).read_text(encoding='utf-8'))
data = load_from_disk(source, keep_in_memory=True)
counts, converted = {}, {}
for split, rows in data.items():
    results = {}
    for row in rows:
        results.setdefault(session(row), {}).update(results_by_call(parsed(row['messages'])))
    made = [[row] if row['category'].startswith('general_') else
            list(harmony_rows(server_prompt(server_tools(row, tools), prompts), results[session(row)])) for row in rows]
    later = list(map(later_calls, rows))
    counts[split] = {'rows': len(rows), 'rows_written': sum(map(len, made)),
                     'reasoning_and_visible_text_merged': sum(map(merges_text, rows)),
                     'turns_with_several_calls': sum(map(bool, later)),
                     'rows_dropped_unpaired_results': sum(not new for new in made),
                     'later_calls_without_results': sum(n - (len(new) - 1) for n, new in zip(later, made) if new)}
    converted[split] = rows.features, [row for new in made for row in new]
print(json.dumps(counts))
if report:
    Path(report[0]).write_text(json.dumps(counts, indent=2) + '\n', encoding='utf-8')
lost = sum(c['rows_dropped_unpaired_results'] + c['later_calls_without_results'] for c in counts.values())
if lost > MAX_LOSS * sum(c['rows'] for c in counts.values()):
    raise SystemExit(f'{lost} rows or later calls could not be converted, over the {MAX_LOSS:.0%} limit; nothing written')
DatasetDict({split: Dataset.from_dict({name: [row[name] for row in written] for name in features}, features=features)
             for split, (features, written) in converted.items()}).save_to_disk(output)
