import argparse
import json
import random
import subprocess
from collections import Counter, defaultdict
from functools import cache
from itertools import chain, islice
from pathlib import Path

from ci_maintainer import replay_suite
from ci_maintainer.collection.practice import practice_groups
from ci_maintainer.choice_report import paid
from ci_maintainer.choice_split import REFRAIN_VALIDATION_REPOS, SEALED_CHECK_SPEED, balanced_order, choice_kind, repository_key
from ci_maintainer.sft_rows import attempted_source_write, jsonl, settle_covered_review, supervised
from ci_maintainer.sweep_admission import verify_dataset

MAX_TARGET_REASONING_TOKENS = 4000
MAX_SESSION_SHOWINGS = 3


def training_order(categories, seed, kept_tests=None):
    if kept_tests and any(kept_tests):
        from ci_maintainer.farm_order import farm_order
        ordinary = [i for i, kept in enumerate(kept_tests) if not kept]
        kinds = [categories[i] for i in ordinary]
        if len(set(kinds)) == 2:
            order = [ordinary[i] for i in training_order(kinds, seed)]
            order.extend(i for i, kept in enumerate(kept_tests) if kept)
            random.Random(seed).shuffle(order)
        else:
            order = training_order(categories, seed)
        return farm_order(order, categories, kept_tests)
    order = balanced_order(categories, seed)
    if max(Counter(order).values()) <= MAX_SESSION_SHOWINGS:
        return order
    copies = Counter()
    capped = []
    for index in order:
        if copies[index] < MAX_SESSION_SHOWINGS:
            capped.append(index)
            copies[index] += 1
    random.Random(seed).shuffle(capped)
    return capped


def session_turns(session, measure):
    messages = session['messages']
    history = []
    previous_carried_text_and_call = False
    for i, message in enumerate(messages):
        visible = {k: message[k] for k in ('role', 'content', 'name', 'tool_call_id', 'tool_calls') if message.get(k) is not None}
        if message['role'] == 'user' and isinstance(visible.get('content'), str):
            visible['content'] = replay_suite.current_request(visible['content'])
        if message['role'] == 'assistant':
            calls = message.get('tool_calls') or []
            replies = []
            for following in islice(messages, i + 1, None):
                if following['role'] != 'tool':
                    break
                replies.append(following)
            returned = {m.get('tool_call_id'): m.get('content') or '' for m in replies}
            write_error = any(
                c['function']['name'] in ('write_file', 'edit_file')
                and returned.get(c.get('id'), '').lstrip().startswith(('Error:', 'Tool call refused'))
                for c in calls
            )
            cap = message.get('thinking_cap')
            capped = cap is not None and message.get('reasoning_tokens') is not None and message['reasoning_tokens'] >= cap
            thought = message.get('reasoning_content') or message.get('reasoning')
            long_thought = thought and (message.get('reasoning_tokens') or 0) > MAX_TARGET_REASONING_TOKENS
            completed = (all(c.get('id') in returned for c in calls) if calls else
                         bool(message.get('content')) and i == len(messages) - 1)
            closing = completed and not calls
            if (not message.get('replayed_student') and (closing or not previous_carried_text_and_call) and completed
                    and (closing or (not capped and not long_thought)) and not write_error and not message.get('truncated')
                    and message.get('finish_reason') != 'length' and not message.get('cut_tool_calls')
                    and not message.get('calls_rejected') and not message.get('refused_call_ids')
                    and not attempted_source_write([message, *replies])):
                candidate = [*history, dict(visible, reasoning_content=thought) if thought else visible]
                if closing and previous_carried_text_and_call:
                    index = next(n for n in reversed(range(len(history))) if history[n]['role'] == 'assistant')
                    prior = history[index]
                    candidate[index:index+1] = [dict(role='assistant', content=prior['content']),
                                                {k: v for k, v in prior.items() if k != 'content'}]
                offered = None if message.get('summary_only') else session['tools']
                tokens = measure(candidate, offered)
                while closing and tokens is not None and tokens > 32768:
                    first = next((n for n, m in enumerate(candidate) if m['role'] == 'assistant'), None)
                    if first is None:
                        break
                    end = next((n + 1 for n in range(first, len(candidate)-1) if candidate[n].get('tool_calls')), None)
                    if end is None or any(m['role'] != 'assistant' for m in candidate[first:end]):
                        break
                    while candidate[end]['role'] == 'tool':
                        end += 1
                    if end == len(candidate) - 1:
                        break
                    candidate = candidate[:first] + candidate[end:]
                    tokens = measure(candidate, offered)
                if tokens is not None and tokens <= 32768:
                    yield dict(id=f"{session['id']}:{session['seed']}:{i}", task_id=session['id'], seed=session['seed'],
                               turn=i, source=session['source'], reasoning_effort='low', messages=candidate,
                               tools=offered, tokens=tokens)
            previous_carried_text_and_call = bool(message.get('content') and calls)
        history.append(visible)


def timing_before_edit(session):
    for m in session['messages']:
        for call in m.get('tool_calls') or []:
            f = call['function']
            if f['name'] in ('write_file','edit_file'):
                return False
            args = f.get('arguments') or {}
            args = json.loads(args) if isinstance(args,str) else args
            if f['name'] in ('read_file','run_bash_command') and '.ci/test-timings.txt' in str(args):
                return True
    return False


def demonstrated_kind(session, category):
    if session['grade'].get('covered_edit', {}).get('status') == 'incremental catch':
        return 'needs_test'
    return choice_kind(category)


def apply_covered_receipt(session, receipt):
    from ci_maintainer.covered_judge import grade_receipt
    from ci_maintainer.covered_replay import session_digest

    if (receipt['id'] != session['id'] or receipt['session_id'] != session['session_id']
            or receipt['archive_sha256'] != session['archive_sha256'] or choice_kind(session['kind']) != 'covered'):
        raise ValueError('covered replay receipt does not match the session or packet')
    if receipt['status'] == 'incremental catch':
        if (not all(receipt.get(k) is True for k in ('archive_matched', 'historical_control', 'unchanged_control'))
                or receipt.get('session_sha256') != session_digest(session)):
            raise ValueError('covered replay is missing matched controls or transcript')
        return dict(session, grade=grade_receipt(session['grade'], receipt))
    return session


def select_sessions(sessions, categories, measured_misses=()):
    groups = defaultdict(list)
    seen = set()
    for s in sessions:
        task = s['id']
        if (task,s['seed']) in seen:
            raise ValueError(f'duplicate session for {task} at seed {s["seed"]}')
        seen.add((task,s['seed']))
        g = s['grade']
        if task in measured_misses and g.get('verdict') == 'covered':
            continue
        end = s['messages'][-1]
        if (not s['done'] or s['truncated'] or end['role'] != 'assistant' or not end.get('content')
                or end.get('tool_calls') or g.get('restored_files') or g.get('network_use') != []
                or g.get('network_trace_missing') is not False
                or g['verdict'] not in ('catch','no catch','covered') or g['train_reward'] <= 0):
            continue
        if paid(categories[task], g):
            groups[task, demonstrated_kind(s, categories[task]), s.get('correction') is True].append(s)
    result = []
    for (task, kind, _), group in sorted(groups.items()):
        if kind == 'covered':
            group.sort(key=lambda s: (s.get('attempt', 0), s['seed']))
        else:
            group.sort(key=lambda s: (-s['grade']['train_reward'], -(s['grade'].get('speed', 0) > 0 and timing_before_edit(s)),
                                      s.get('stats',{}).get('completion_tokens',float('inf')), s['seed']))
        result.extend(group[:1 if kind=='needs_test' else 2])
    return result


def turn_counter(model):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from halo.data.chat_render import render_conversation, tokenize_rendered, tokenize_training_conversation
    from halo.data.turn_markers import resolve_eos_token_ids

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer.chat_template = (Path(__file__).resolve().parents[1]/'jinja-templates/gemma4/gemma4-reasoning-effort.jinja').read_text(encoding='utf-8')
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(model,local_files_only=True),
                                GenerationConfig.from_pretrained(model,local_files_only=True))
    fields = dict(conversation_field='messages', tools_field='tools', reasoning_effort_field='reasoning_effort')
    def measure(messages, tools):
        thought = messages[-1].get('reasoning_content')
        if thought and messages[-1].get('tool_calls') and len(tokenizer.encode(thought, add_special_tokens=False)) > MAX_TARGET_REASONING_TOKENS:
            return None
        row = dict(tools=tools, reasoning_effort='low')
        prompt = render_conversation(tokenizer,messages[:-1],row,add_generation_prompt=True,**fields)
        prefix = tokenize_rendered(tokenizer,prompt,for_generation=True)['input_ids']
        tokens = tokenize_training_conversation(tokenizer,messages,row,eos,**fields)['input_ids']
        if (not messages[-1].get('reasoning_content') and messages[-2]['role'] == 'tool'
                and prompt.endswith('<|channel>thought\n')):
            prefix = tokenize_rendered(tokenizer,prompt.removesuffix('<|channel>thought\n'),for_generation=True)['input_ids']
        return len(tokens) if tokens[:len(prefix)] == prefix else None
    return measure


@cache
def runtime_is_admitted(admission, runtime):
    if admission == runtime:
        return True
    git = ['git', '-C', str(Path(__file__).resolve().parents[1]), 'merge-base', '--is-ancestor']
    return all(subprocess.run([*git, before, after], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
               for before, after in [(admission, runtime), (runtime, 'HEAD')])


def main():
    from datasets import Dataset, DatasetDict, load_from_disk
    from ci_maintainer.environment import MaintainerEnvironment, maintainer_prompt
    from ci_maintainer.eval import MAX_TURNS
    from ci_maintainer.session_archive import hidden_literals
    parser = argparse.ArgumentParser()
    for name in ('sessions','manifest','index','previous_dataset','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--model',default='google/gemma-4-26B-A4B-it')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--former-check-manifest', type=Path)
    parser.add_argument('--reassigned-manifest', type=Path)
    parser.add_argument('--covered-replays', type=Path)
    parser.add_argument('--farm-state', type=Path, action='append', default=[])
    parser.add_argument('--show-once', action='store_true')
    args = parser.parse_args()
    receipts = {}
    if args.covered_replays:
        for receipt in jsonl(args.covered_replays):
            key = receipt['session_id']
            if key in receipts:
                raise ValueError(f'duplicate covered replay receipt: {key}')
            receipts[key] = receipt
    verifiers = {r['verifier_sha256'] for r in receipts.values()}
    labels = {r['id']:r for r in jsonl(args.index)}
    tasks, provenance = {}, {}
    manifests = [(args.manifest, 'sft', 'hf-job')]
    primary = json.loads(args.manifest.with_suffix('.sweep.json').read_bytes())
    former = args.former_check_manifest
    if former is None and 'former_check_manifest' in primary:
        former = args.manifest.with_name(primary['former_check_manifest'])
    if former is not None:
        manifests.append((former, 'check', 'modal-cpu'))
    if args.reassigned_manifest:
        manifests.append((args.reassigned_manifest, 'grpo', 'hf-job'))
    for manifest, stage, host in manifests:
        members = verify_dataset(manifest, {stage}, runner_kind=host, network='monitored')
        sweep = json.loads(manifest.with_suffix('.sweep.json').read_bytes())
        if stage == 'check' and primary.get('former_check_sha256', sweep['dataset_sha256']) != sweep['dataset_sha256']:
            raise ValueError('former check manifest differs from the SFT release')
        selected = set(practice_groups(members)['train']) if stage == 'grpo' else members
        pins = sweep.get('commits', [sweep['commit']])
        for row in jsonl(manifest):
            k = row['id']
            if k not in selected:
                continue
            label = labels[k]
            if (k in tasks or k in SEALED_CHECK_SPEED or label['group'] != stage
                    or not supervised(dict(label, group='sft'))):
                raise ValueError(f'{k}: PR does not belong to this training manifest')
            tasks[k] = row
            provenance[k] = (host, pins)
    held = {repository_key(r) for r in load_from_disk(str(args.previous_dataset))['test']['repo']}
    held.update(REFRAIN_VALIDATION_REPOS)
    grpo_ids = {k for k, label in labels.items() if label['group'] == 'grpo'}
    if any(repository_key(labels[k]['repo']) in held for k in grpo_ids):
        raise ValueError('validation and GRPO repositories overlap')
    farm_tasks, farm_sessions = {}, []
    for state in args.farm_state:
        from ci_maintainer.kept_farm import load_farm_sessions
        members, farm_labels, sessions = load_farm_sessions(state)
        if farm_tasks.keys() & members.keys():
            raise ValueError('duplicate PR across farm states')
        farm_tasks.update(members)
        farm_sessions.extend(sessions)
        for k in members:
            label = farm_labels[k]
            if (k in tasks or k in SEALED_CHECK_SPEED or k in grpo_ids or
                    (k in labels and labels[k]['group'] != 'not_used') or not supervised(label)):
                raise ValueError(f'{k}: farm PR overlaps a reserved split')
            if repository_key(label['repo']) in held:
                continue
            tasks[k], labels[k] = farm_tasks[k], label
            provenance[k] = ('hf-job', [label['admission_commit']])
    env = MaintainerEnvironment(system_prompt=maintainer_prompt('monitored', 30, 180),
                                sandbox_backend='local', reasoning_effort='low', max_turns=30)
    try:
        prompt, tools = env.system_prompt, env.get_tools_schema()
    finally:
        env.close()
    prompts = {False: prompt, True: maintainer_prompt('monitored', MAX_TURNS, 180)}
    eligible = []
    measured_misses = {key for key, row in tasks.items() if any(
        future.get('kept_test_measurements', {}).get('misses', 0) > 0 for future in json.loads(row['answer']))}
    for s, farm in chain(((s, False) for s in jsonl(args.sessions)), ((s, True) for s in farm_sessions)):
        k = s['id']
        if (k in farm_tasks) != farm:
            raise ValueError(f'{k}: farm sessions must come from the prepared farm state')
        if farm and k not in tasks:
            continue
        if k in grpo_ids and k not in tasks:
            continue
        admission = s.get('admission_commit', s['commit'])
        if (k not in tasks or admission not in provenance[k][1] or not runtime_is_admitted(admission, s['commit'])
                or s['network']!='monitored'
                or ((former is not None or farm) and s.get('runner_kind') != provenance[k][0])
                or s['reasoning_effort']!='low' or s['tools']!=tools or s['messages'][0]!={'role':'system','content':prompts[s.get('correction') is True]}):
            raise ValueError(f'{k}: session does not match the frozen SFT sweep and harness')
        if s.get('session_id') in receipts:
            s = apply_covered_receipt(s, receipts.pop(s['session_id']))
        if s['grade'].get('covered_edit', {}).get('status') == 'incremental catch':
            measured_misses.add(k)
        text = json.dumps(s['messages'],ensure_ascii=False)
        if '[REDACTED]' in text or any(json.dumps(h,ensure_ascii=False)[1:-1] in text for h in hidden_literals(tasks[k]['answer'])):
            continue
        if s['grade'].get('verdict') == 'covered':
            grade = settle_covered_review(s['grade'].copy(), s['messages'], json.loads(tasks[k]['answer']))
            s = dict(s, grade=grade)
        eligible.append(s)
    if receipts:
        raise ValueError(f'{len(receipts)} covered replay receipts lack an admitted session')
    measure = turn_counter(args.model)
    categories = {k:choice_kind(labels[k]['category']) for k in tasks}
    pools = {'train':[], 'test':[]}
    for s in select_sessions(eligible,categories,measured_misses):
        k = s['id']
        rows = list(session_turns(s,measure))
        repo = labels[k]['repo']
        for row in rows:
            if args.farm_state:
                row['kept_tests'] = k in farm_tasks
            row.update(repo=repo,category=demonstrated_kind(s, categories[k]),tools=json.dumps(row['tools'],ensure_ascii=False))
        if rows:
            pools['test' if repository_key(repo) in held else 'train'].append(rows)
    training = pools['train']
    kinds = [part[0]['category'] for part in training]
    flags = [part[0]['kept_tests'] for part in training] if args.farm_state else None
    order = (random.Random(args.seed).sample(range(len(training)), len(training)) if args.show_once
             else training_order(kinds, args.seed, flags))
    if not pools['test']:
        raise ValueError('no validation sessions')
    samples = {'train':[r for i in order for r in training[i]],'test':[r for part in pools['test'] for r in part]}
    from datasets import Features, Value
    features = Features({k:Value('string' if k not in ('seed','turn','tokens') else 'int64') for k in
                         ('id','task_id','seed','turn','source','reasoning_effort','messages','tools','tokens','repo','category')})
    if args.farm_state:
        features['kept_tests'] = Value('bool')
    dataset = DatasetDict({k:Dataset.from_list([dict(r,messages=json.dumps(r['messages'],ensure_ascii=False)) for r in part],
                                                features=features) for k,part in samples.items()})
    dataset.save_to_disk(str(args.output))
    validation = sorted(k for k in tasks if repository_key(labels[k]['repo']) in held)
    print(json.dumps({'covered_verifier_sha256s': sorted(verifiers), 'admitted_prs': len(tasks), 'validation_prs': validation,
                      'sessions_passing_provenance': len(eligible),
                      'train_session_showings': Counter(training[i][0]['category'] for i in order),
                      **({'kept_test_session_showings': sum(training[i][0]['kept_tests'] for i in order)} if args.farm_state else {}),
                      'train_max_session_showings': max(Counter(order).values()),
                      'splits': {name: {'sessions_with_rows': len(pools[name]),
                                       'unique_turns': sum(map(len, pools[name])),
                                       'written_rows': len(rows), 'tokens': sum(r['tokens'] for r in rows),
                                       'rows_by_kind': Counter(r['category'] for r in rows)}
                                 for name, rows in samples.items()}, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
