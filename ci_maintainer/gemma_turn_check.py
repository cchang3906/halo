import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from ci_maintainer.collection.protocol import GEMMA, GEMMA_REVISION, digest

REPO = Path(__file__).resolve().parents[1]
RECIPE = REPO / "examples/sft/gemma4/gemma4-26b-a4b-ci-maintainer-lora.yaml"
TOKENS_PER_SECOND = 3_953_000 / 797.6
HOURLY_COMPUTE = (1.50531665 + 0.03365889 + 0.03861333) / (1082.475 / 3600)


def dataset_hash(path):
    result = hashlib.sha256()
    for file in sorted(f for f in path.rglob("*") if f.is_file()):
        result.update(f"{file.relative_to(path).as_posix()} {digest(file)}\n".encode())
    return result.hexdigest()


def row_checker():
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from halo.data.chat_render import render_conversation, tokenize_rendered, tokenize_training_conversation
    from halo.data.collators.factory import select_data_collator
    from halo.data.conversation import resolve_json_value
    from halo.data.turn_markers import resolve_eos_token_ids

    recipe = yaml.safe_load(RECIPE.read_text())
    opts = dict(revision=GEMMA_REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(GEMMA, **opts)
    tokenizer.chat_template = (REPO / recipe["chat_template"]).read_text(encoding="utf-8")
    config, generation = AutoConfig.from_pretrained(GEMMA, **opts), GenerationConfig.from_pretrained(GEMMA, **opts)
    eos = resolve_eos_token_ids(tokenizer, config, generation)
    marker = recipe["assistant_message_template"]
    collator = select_data_collator(tokenizer, train_on_completions_only=True, assistant_message_template=marker,
                                   train_on_last_assistant_only=recipe["train_on_last_assistant_only"],
                                   model_config=config, generation_config=generation)
    fields = {k: recipe[k] for k in ("conversation_field", "tools_field", "reasoning_effort_field")}

    def check(row):
        msgs = resolve_json_value(row["messages"])
        if not msgs or msgs[-1]["role"] != "assistant" or row["reasoning_effort"] != "low":
            raise ValueError(f"{row['id']}: expected one final assistant target at low reasoning")
        ids = tokenize_training_conversation(tokenizer, msgs, row, eos, **fields)["input_ids"]
        if row["tokens"] != len(ids) or len(ids) > recipe["max_length"]:
            raise ValueError(f"{row['id']}: recorded or allowed length differs ({len(ids)})")
        prompt = render_conversation(tokenizer, msgs[:-1], row, add_generation_prompt=True, **fields)
        history = prompt.removesuffix("<|channel>thought\n").removesuffix(marker)
        prefix = tokenize_rendered(tokenizer, history, for_generation=True)["input_ids"]
        if ids[:len(prefix)] != prefix:
            raise ValueError(f"{row['id']}: target boundary could not be verified")
        labels = collator.torch_call([{"input_ids": ids}])["labels"][0].tolist()
        trained = [i for i, label in enumerate(labels) if label != -100]
        if (not trained or not len(prefix) <= trained[0] <= len(prefix) + len(collator.response_token_ids)
                or trained[-1] <= trained[0]):
            raise ValueError(f"{row['id']}: loss mask misses the final answer or includes its history")
        return len(ids), len(trained)

    return check


def check_dataset(path):
    from datasets import load_from_disk

    data = load_from_disk(str(path))
    if set(data) != {"train", "test"} or not all(len(rows) for rows in data.values()):
        raise ValueError("nonempty train and test splits required")
    check = row_checker()
    report = {}
    for split, rows in data.items():
        counts = Counter()
        for row in rows:
            tokens, labels = check(row)
            counts.update(rows=1, tokens=tokens, loss_tokens=labels)
            counts["longest"] = max(counts["longest"], tokens)
        report[split] = dict(counts)
    minutes = report["train"]["tokens"] / TOKENS_PER_SECOND / 60
    return dict(splits=report, rows_sha256=dataset_hash(path), recipe_sha256=digest(RECIPE),
                estimated_minutes_per_pass=round(minutes, 2), estimated_compute_usd_per_pass=round(minutes / 60 * HOURLY_COMPUTE, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dataset", type=Path)
    print(json.dumps(check_dataset(cli.parse_args().dataset)))
