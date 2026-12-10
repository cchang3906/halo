import argparse
import json
import sys
from pathlib import Path

import halo
import yaml
from datasets import Dataset, load_from_disk
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.chat_render import render_conversation, tokenize_rendered
from halo.data.collators.factory import select_data_collator
from halo.data.conversation import resolve_json_value
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.tokenizer_setup import load_chat_template, reject_unrendered_reasoning_effort, set_run_chat_template


def load_rows(path):
    if Path(path).is_dir():
        data = load_from_disk(path, keep_in_memory=True)
        splits = {'rows': data} if isinstance(data, Dataset) else data
        return [(split, row) for split, rows in splits.items() for row in rows]
    return [('rows', json.loads(line)) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def trained_positions(row, collator, process):
    ids = process(row)['input_ids']
    labels = collator.torch_call([{'input_ids': ids, 'attention_mask': [1] * len(ids)}])['labels'][0].tolist()
    return ids, [i for i, label in enumerate(labels) if label != LABEL_IGNORE_INDEX]


def coverage_row(row, tokenizer, collator, process, render, max_length):
    ids, trained = trained_positions(row, collator, process)
    over = len(ids) > max_length
    problems = [] if over or trained else ['no token trains']
    return {'tokens': len(ids), 'trained': len(trained), 'over_max_length': over, 'problems': problems}


def check_row(row, tokenizer, collator, process, render, max_length):
    messages = resolve_json_value(row[render['conversation_field']])
    last = messages[-1]
    calls = last.get('tool_calls') or []
    reasoning = last.get('content') if calls else last.get('thinking')
    problems = []
    if last.get('role') != 'assistant':
        problems.append('the last message is not an assistant turn')
    if len(calls) > 1:
        problems.append('the last turn holds more than one tool call')
    ids, trained = trained_positions(row, collator, process)
    if len(ids) > max_length:
        return {'tokens': len(ids), 'trained': len(trained), 'over_max_length': True, 'problems': problems}
    prefix_text = render_conversation(tokenizer, messages[:-1], row, **render)
    prefix = tokenize_rendered(tokenizer, prefix_text, truncation=False, padding=False)['input_ids']
    opening = render_conversation(tokenizer, messages[:-1], row, add_generation_prompt=True, **render)[len(prefix_text):]
    if ids[:len(prefix)] != prefix:
        problems.append('the turns before the last one do not render as a prefix of the row')
    result = {'tokens': len(ids), 'last_turn_starts_at': len(prefix), 'trained': len(trained), 'has_reasoning': bool(reasoning)}
    if not trained:
        problems.append('no token trains')
        return dict(result, problems=problems)
    start, end = trained[0], trained[-1]
    text = tokenizer.decode(ids[start:end + 1], clean_up_tokenization_spaces=False)
    result.update(trained_from=start, trained_to=end, trained_head=text[:80], trained_tail=text[-80:])
    if trained != list(range(start, end + 1)):
        problems.append('the trained tokens are not one span')
    if start < len(prefix):
        problems.append('tokens before the last assistant turn train')
    elif not opening.startswith(tokenizer.decode(ids[len(prefix):start], clean_up_tokenization_spaces=False)):
        problems.append('the trained span starts after the beginning of the last turn')
    if end != len(ids) - 1:
        problems.append('the trained span stops before the end of the last turn')
    if reasoning and reasoning not in text:
        problems.append('the reasoning message does not train')
    if calls:
        function = calls[0]['function']
        arguments = function.get('arguments')
        if f"functions.{function['name']}" not in text or not isinstance(arguments, str) or arguments not in text:
            problems.append('the tool-call message does not train')
    elif last.get('content') not in text:
        problems.append('the final message does not train')
    return dict(result, problems=problems)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--rows', required=True)
    parser.add_argument('--recipe', required=True)
    parser.add_argument('--revision')
    parser.add_argument('--coverage', action='store_true')
    parser.add_argument('--max_over', type=int, default=0)
    args = parser.parse_args()
    recipe = yaml.safe_load(Path(args.recipe).read_text(encoding='utf-8'))
    if recipe.get('packing') or recipe.get('padding_free') or not recipe.get('train_on_completions_only', True):
        raise SystemExit('label_check covers padded completion-only rows only')
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    set_run_chat_template(tokenizer, load_chat_template(str(Path(halo.__file__).resolve().parents[1] / recipe['chat_template'])))
    reject_unrendered_reasoning_effort(tokenizer, recipe.get('reasoning_effort_field'))
    config = AutoConfig.from_pretrained(args.tokenizer, revision=args.revision)
    generation = GenerationConfig.from_pretrained(args.tokenizer, revision=args.revision)
    eos = resolve_eos_token_ids(tokenizer, config, generation)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template=recipe['assistant_message_template'],
        train_on_last_assistant_only=recipe.get('train_on_last_assistant_only', False),
        model_config=config,
        generation_config=generation,
    )
    render = {
        'conversation_field': recipe['conversation_field'],
        'system_prompt': recipe.get('system_prompt'),
        'model_supports_system_role': recipe.get('model_supports_system_role', True),
        'interleaved_thinking': recipe.get('interleaved_thinking', False),
        'tools_field': recipe.get('tools_field'),
        'reasoning_effort_field': recipe.get('reasoning_effort_field'),
    }
    process = build_chat_row_processor(tokenizer, sys.maxsize, eos_token_ids=eos, **render)
    check = coverage_row if args.coverage else check_row
    report = []
    for split, row in load_rows(args.rows):
        report.append(dict(split=split, id=row.get('id'), **check(row, tokenizer, collator, process, render, recipe['max_length'])))
    failed = [r for r in report if r['problems']]
    over = [r['id'] for r in report if r.get('over_max_length')]
    kept = [r for r in report if not r.get('over_max_length')]
    tokens = sum(r['tokens'] for r in kept)
    passed = bool(report) and not failed and len(over) <= args.max_over
    print(json.dumps({'mode': 'coverage' if args.coverage else 'strict', 'marker': recipe['assistant_message_template'],
                      'last_only': recipe.get('train_on_last_assistant_only', False),
                      'terminators': sorted(tokenizer.convert_ids_to_tokens(sorted(eos))),
                      'rows': len(report), 'tokens_total': sum(r['tokens'] for r in report),
                      'failed': len(failed), 'over_max_length': over, 'max_over': args.max_over,
                      'trained_share': sum(r['trained'] for r in kept) / tokens if tokens else 0.0,
                      'passed': passed, 'per_row': report}, indent=1, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
