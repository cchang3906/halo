import io
import json
import math
import tarfile
from pathlib import PurePosixPath


VERDICTS = {'catch', 'covered', 'no catch', 'no change', 'false alarm', 'violation', 'zero'}
TOOL_ARGUMENTS = {
    'list_files': {'directory': str},
    'read_file': {'path': str, 'start_line': int, 'end_line': int},
    'write_file': {'path': str, 'content': str},
    'edit_file': {'path': str, 'old_string': str, 'insert_before': str, 'new_string': str},
    'run_bash_command': {'command': str},
}
STATS = {'generations': int, 'tool_calls': int, 'completion_tokens': int, 'length_capped': bool, 'empty_turns': int}


def object_or_empty(value):
    return value if isinstance(value, dict) else {}


def typed_fields(record, fields, redact):
    return {
        name: redact(record[name]) if kind is str else record[name]
        for name, kind in fields.items()
        if type(record.get(name)) is kind
    }


def clean_call(call, redact):
    function = object_or_empty(call.get('function'))
    name = function.get('name')
    if not isinstance(name, str):
        return None
    try:
        arguments = json.loads(function.get('arguments', ''))
    except (TypeError, ValueError):
        arguments = None
    return {
        **typed_fields(call, {'id': str, 'type': str}, redact),
        'function': {
            'name': redact(name),
            'arguments': (None if not isinstance(arguments, dict)
                          else json.dumps(typed_fields(arguments, TOOL_ARGUMENTS.get(name, {}), redact))),
        },
    }


def clean_messages(messages, redact):
    for message in messages:
        if not isinstance(message, dict) or message.get('role') not in ('system', 'user', 'assistant', 'tool'):
            continue
        record = typed_fields(message, {
            'role': str, 'content': str, 'name': str, 'tool_call_id': str, 'thinking_cap': int, 'reasoning_tokens': int,
            'truncated': bool, 'calls_rejected': bool, 'finish_reason': str,
        }, redact)
        if message['role'] == 'assistant':
            record.update(typed_fields(message, {'reasoning_content': str}, redact))
            for field in ('reasoning_content', 'reasoning_tokens'):
                if field in message and message[field] is None:
                    record[field] = None
        for field in ('tool_calls', 'cut_tool_calls'):
            if isinstance(message.get(field), list):
                record[field] = [
                    projected for call in message[field]
                    if isinstance(call, dict) and (projected := clean_call(call, redact)) is not None
                ]
        yield record


def read_result(path, row_id):
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text(encoding='utf-8'))
    if len(rows) != 1 or rows[0]['id'] != row_id or len(rows[0]['samples']) != 1:
        raise ValueError('eval results must have one sample for the selected ID')
    return rows[0]['samples'][0]


def verdict_row(row, sample, exit_code):
    info = object_or_empty(object_or_empty(sample.get('trajectory')).get('info'))
    verdict = info.get('verdict')
    verdict = verdict if isinstance(verdict, str) and verdict in VERDICTS else None
    reward, success = sample.get('reward'), sample.get('success')
    reward = reward if type(reward) in (int, float) and math.isfinite(reward) else None
    success = success if type(success) is bool else None
    if exit_code is None:
        status = 'not_admitted'
    elif exit_code == 124:
        status = 'wall_deadline'
    elif exit_code == 125:
        status = 'budget_stopped'
    elif exit_code:
        status = 'eval_failed'
    elif sample.get('generation_error'):
        status = 'generation_error'
    elif sample.get('error'):
        status = 'eval_error'
    elif reward is not None and success is not None and verdict is not None:
        status = 'scored'
    else:
        status = 'unavailable'
    return dict(row, status=status, verdict=verdict, reward=reward, success=success)


def hidden_literals(answer):
    yield answer
    for future in json.loads(answer):
        for content in future['files'].values():
            if isinstance(content, str) and content.strip():
                yield content


def read_trajectory(path, row_id):
    if not path.is_file():
        return {}, {}
    header, episode = map(json.loads, path.read_text(encoding='utf-8').splitlines())
    if (header.get('type') != 'meta' or episode.get('type') != 'episode'
            or episode.get('id') != row_id or episode.get('sample_index') != 0):
        raise ValueError('eval trajectory must have one episode for the selected ID')
    return header, episode


def clean_trajectory(episode, verdict, private, redact):
    def redact_text(value):
        for hidden in private:
            value = value.replace(hidden, '[REDACTED]')
        return redact(value)

    original = object_or_empty(episode.get('info'))
    tests = object_or_empty(original.get('tests'))
    info = {'verdict': verdict['verdict']} if verdict['verdict'] is not None else {}
    if original.get('refused_outside_write'):
        info['refused_outside_write'] = True
    if network := object_or_empty(original.get('grade')).get('network_use'):
        info['network_use'] = [redact_text(str(address)) for address in network]
    for path, content in tests.items():
        relative = PurePosixPath(path)
        if relative.is_absolute() or '..' in relative.parts or not relative.parts or not isinstance(content, str):
            continue
        safe_path, safe_content = redact_text(path), redact_text(content)
        info.setdefault('tests', {})[safe_path] = safe_content
        if safe_path != path or safe_content != content:
            info['snapshot_redacted'] = True
    return {
        'type': 'episode', **verdict,
        **typed_fields(episode, {'done': bool, 'truncated': bool, 'reasoning_effort': str}, redact_text),
        'stats': typed_fields(object_or_empty(episode.get('stats')), STATS, redact),
        'messages': list(clean_messages(episode.get('messages') or [], redact_text)),
        'info': info,
    }


def session_dir(folder, ordinal):
    return folder / 'sessions' / f'{ordinal + 1:04d}'


def write_archive(folder, plan, codes, key, settings, answers):
    def redact(value):
        return value.replace(key, '[REDACTED]')

    metadata = {'type': 'meta', **{
        field: redact(value) if isinstance(value, str) else value for field, value in settings.items()
    }}
    trajectories, verdicts = [metadata], []
    for ordinal, row in enumerate(plan):
        row_id, code = row['id'], codes.get(ordinal)
        location = session_dir(folder, ordinal)
        sample, header, episode = {}, {}, {}
        if code == 0:
            sample = read_result(location / 'eval-results.json', row_id)
            header, episode = read_trajectory(location / 'eval-trajectories.jsonl', row_id)
        verdict = verdict_row({**row, 'id': redact(row_id)}, sample, code)
        verdicts.append(verdict)
        if episode:
            if ('reasoning_effort' in settings and episode.get('reasoning_effort') != settings['reasoning_effort']
                    and (episode.get('reasoning_effort') is not None or verdict['status'] == 'scored')):
                raise ValueError('saved episode reasoning level differs from the requested level')
            metadata.update(typed_fields(header, {'max_turns': int, 'system_prompt': str}, redact))
            trajectories.append(clean_trajectory(episode, verdict, tuple(hidden_literals(answers[row_id])), redact))
    payloads = {'trajectories.jsonl': trajectories, 'verdicts.jsonl': verdicts}
    target = folder / 'sessions.tar.gz'
    with tarfile.open(target, 'x:gz') as archive:
        for name, rows in payloads.items():
            data = ''.join(json.dumps(row, ensure_ascii=True, allow_nan=False) + '\n' for row in rows).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return target
