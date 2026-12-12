import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import jinja2
from datasets import load_dataset

MODEL = "openai/gpt-oss-20b"
MODEL_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
AQUA_REVISION = "33301c6a050c96af81f63cad5562cb5363e88971"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
PROMPT_DATE = "2026-12-11"
WANTED = {"writing": 50, "constraint": 55, "knowledge": 70, "math": 70, "code": 70, "irrelevant_tools": 35}
LONGEST = 1000


def tool(name, description, **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": kind, "description": text} for key, (kind, text) in fields.items()},
                "required": list(fields),
            },
        },
    }


TOOLS = [
    tool("get_weather", "Get the current weather in a city.", city=("string", "City name")),
    tool(
        "search_flights",
        "Find flights between two cities on a date.",
        origin=("string", "Departure city"),
        destination=("string", "Arrival city"),
        date=("string", "Date as YYYY-MM-DD"),
    ),
    tool(
        "convert_currency",
        "Convert an amount using today's exchange rate.",
        amount=("number", "Amount to convert"),
        source=("string", "Currency code to convert from"),
        target=("string", "Currency code to convert to"),
    ),
    tool(
        "create_event",
        "Add an event to the user's calendar.",
        title=("string", "Event title"),
        date=("string", "Date as YYYY-MM-DD"),
        time=("string", "Start time as HH:MM"),
    ),
    tool("get_stock_price", "Get the latest price of a stock.", symbol=("string", "Ticker symbol")),
]
IRRELEVANT = TOOLS + [
    tool("play_music", "Play a song on the living room speaker.", song=("string", "Song title")),
    tool("set_thermostat", "Set the home thermostat.", degrees=("number", "Target temperature in Celsius")),
    tool("order_taxi", "Order a taxi to the user's location.", destination=("string", "Where to go")),
    tool("track_parcel", "Look up where a parcel is.", number=("string", "Tracking number")),
]


def lines(text):
    return [line for line in text.strip().splitlines() if line.strip()]


def is_json_object(text):
    try:
        return set(json.loads(text)) == {"title", "body"}
    except (ValueError, TypeError):
        return False


CONSTRAINTS = [
    ("Write the whole answer in lowercase letters.", lambda t: t == t.lower()),
    ("Do not use any commas.", lambda t: "," not in t),
    ("Keep the answer under 60 words.", lambda t: len(t.split()) < 60),
    (
        'Use exactly four bullet points, each starting with "- ", and write nothing else.',
        lambda t: len(lines(t)) == 4 and all(line.startswith("- ") for line in lines(t)),
    ),
    ("Finish with this exact line on its own: That is all.", lambda t: lines(t)[-1] == "That is all."),
    (
        "Begin with a title in square brackets on its own line.",
        lambda t: bool(re.fullmatch(r"\[[^\]]+\]", lines(t)[0].strip())),
    ),
    ('Return only a JSON object with the keys "title" and "body".', is_json_object),
    (
        "Write exactly two paragraphs separated by one blank line.",
        lambda t: len([p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]) == 2,
    ),
    (
        "Number the points as a list from 1 to 5 and write nothing before or after the list.",
        lambda t: [line.strip()[:2] for line in lines(t)] == ["1.", "2.", "3.", "4.", "5."],
    ),
    ("Write at least 150 words.", lambda t: len(t.split()) >= 150),
]


def renderer(template_path):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda value, **kw: json.dumps(value, ensure_ascii=False, **kw)
    env.globals["strftime_now"] = lambda form: PROMPT_DATE
    text = template_path.read_text(encoding="utf-8")
    template = env.from_string(text)
    return lambda messages, tools=None: template.render(
        messages=messages, add_generation_prompt=True, **({"tools": tools} if tools else {})
    )


def general_questions():
    rng = random.Random(3)
    dolly = [
        dict(row, number=i)
        for i, row in enumerate(
            load_dataset("databricks/databricks-dolly-15k", split="train", revision=DOLLY_REVISION)
        )
    ]
    rng.shuffle(dolly)
    dolly = [row for row in dolly if 25 <= len(row["instruction"]) <= 600 and len(row["context"]) <= 4000]

    def take(count, categories, context):
        picked = [row for row in dolly if row["category"] in categories and bool(row["context"]) == context][:count]
        for row in picked:
            dolly.remove(row)
        return picked

    def asked(row):
        return row["instruction"].strip() + ("\n\n" + row["context"].strip() if row["context"] else "")

    items = []
    for row in take(65, {"creative_writing", "brainstorming"}, False) + take(
        35, {"summarization", "information_extraction"}, True
    ):
        items.append({"kind": "writing", "id": f"dolly-{row['number']}", "text": asked(row)})
    for i, row in enumerate(take(130, {"creative_writing", "brainstorming", "general_qa"}, False)):
        items.append(
            {
                "kind": "constraint",
                "id": f"dolly-{row['number']}",
                "check": i % len(CONSTRAINTS),
                "text": asked(row) + " " + CONSTRAINTS[i % len(CONSTRAINTS)][0],
            }
        )
    for row in take(120, {"open_qa", "general_qa"}, False):
        items.append({"kind": "knowledge", "id": f"dolly-{row['number']}", "text": asked(row)})
    for row in take(65, {"open_qa", "general_qa", "brainstorming"}, False):
        items.append(
            {
                "kind": "irrelevant_tools",
                "id": f"dolly-{row['number']}",
                "text": asked(row),
                "tools": rng.sample(IRRELEVANT, rng.randint(1, 4)),
            }
        )
    aqua = load_dataset("deepmind/aqua_rat", "raw", split="train", revision=AQUA_REVISION)
    count = 0
    for i in rng.sample(range(len(aqua)), 5000):
        row = aqua[i]
        answer = next((o.split(")", 1)[1].strip() for o in row["options"] if o.startswith(row["correct"] + ")")), "")
        if (
            re.fullmatch(r"\d+(\.\d+)?", answer)
            and 60 <= len(row["question"]) <= 600
            and "following" not in row["question"]
        ):
            items.append({"kind": "math", "id": f"aqua-{i}", "text": row["question"].strip(), "answer": answer})
            count += 1
            if count == 190:
                break
    for row in (
        load_dataset("google-research-datasets/mbpp", "full", split="train", revision=MBPP_REVISION)
        .shuffle(seed=3)
        .select(range(150))
    ):
        items.append(
            {
                "kind": "code",
                "id": f"mbpp-{row['task_id']}",
                "tests": row["test_setup_code"] + "\n" + "\n".join(row["test_list"]),
                "text": row["text"].strip() + " It should pass this test:\n\n" + row["test_list"][0],
            }
        )
    return items


def prepare(output, template_path):
    render = renderer(template_path)
    items = general_questions()
    for item in items:
        item["prompt"] = render([{"role": "user", "content": item["text"]}], item.get("tools"))
    output.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


def parse(reply):
    text = reply["text"]
    final = re.split(r"<\|channel\|>final[^<]*<\|message\|>", text)
    analysis = re.match(r"\s*<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", text, re.S)
    called = re.findall(r"(?:^|<\|(?:start|channel)\|>)[^<]*?to=([\w.]+)", text)
    return {
        "final": re.split(r"<\|(?:end|return|start)\|>", final[1])[0].strip() if len(final) > 1 else "",
        "analysis": analysis[1].strip() if analysis else "",
        "called": called,
        "finished": reply["finish_reason"] == "stop",
    }


def passes_tests(code, tests):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", code, re.S)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "answer.py")
        path.write_text("\n\n".join(blocks or [code]) + "\n\n" + tests + "\n", encoding="utf-8")
        try:
            return (
                subprocess.run(
                    [sys.executable, "-I", str(path)], capture_output=True, timeout=10, cwd=folder
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            return False


def keep(item, part, reply):
    if (
        not part["final"]
        or not part["analysis"]
        or part["called"]
        or not part["finished"]
        or "<|" in part["final"]
        or reply["completion_tokens"] > LONGEST
    ):
        return False
    if item["kind"] == "constraint":
        return CONSTRAINTS[item["check"]][1](part["final"])
    if item["kind"] == "math":
        found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", part["final"])
        return bool(found) and abs(float(found[-1].replace(",", "")) - float(item["answer"])) < 1e-6
    if item["kind"] == "code":
        return reply["tests_passed"]
    return True


def complete_item(item, *, base_url, model):
    request_data = {
        "model": model,
        "prompt": item["prompt"],
        "max_tokens": 8192,
        "temperature": 0,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "stop_token_ids": [200002, 200012, 199999],
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(request_data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        body = json.load(response)
    choice = body["choices"][0]
    return {
        "text": choice["text"],
        "finish_reason": choice["finish_reason"],
        "stop_reason": choice.get("stop_reason"),
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "completion_tokens": body["usage"]["completion_tokens"],
    }


def complete(questions, output, base_url, model):
    items = json.loads(questions.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(64) as pool:
        replies = list(pool.map(partial(complete_item, base_url=base_url, model=model), items))
        code = [(item, reply) for item, reply in zip(items, replies, strict=True) if item["kind"] == "code"]
        test_results = pool.map(
            passes_tests, (parse(reply)["final"] for _, reply in code), (item["tests"] for item, _ in code)
        )
        for (_, reply), passed in zip(code, test_results, strict=True):
            reply["tests_passed"] = passed
    output.write_text(json.dumps({"general": replies}, ensure_ascii=False), encoding="utf-8")


def build_rows(items, replies):
    kept, made = Counter(), []
    for item, reply in zip(items, replies, strict=True):
        part = parse(reply)
        if not keep(item, part, reply):
            continue
        if kept[item["kind"]] == WANTED[item["kind"]]:
            continue
        kept[item["kind"]] += 1
        made.append(
            {
                "id": f"general:{item['id']}",
                "task_id": f"general:{item['id']}",
                "seed": 0,
                "turn": 0,
                "source": MODEL,
                "reasoning_effort": "medium",
                "messages": json.dumps(
                    [
                        {"role": "user", "content": item["text"]},
                        {"role": "assistant", "content": part["final"], "thinking": part["analysis"]},
                    ],
                    ensure_ascii=False,
                ),
                "tools": json.dumps(item["tools"]) if item.get("tools") else "null",
                "tokens": reply["prompt_tokens"] + reply["completion_tokens"],
                "kept_tests": False,
                "repo": "",
                "category": f"general_{item['kind']}",
                "target_tokens": reply["completion_tokens"],
            }
        )
    return made


def save_rows(questions, completions, output):
    items = json.loads(questions.read_text(encoding="utf-8"))
    replies = json.loads(completions.read_text(encoding="utf-8"))["general"]
    rows = build_rows(items, replies)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    sys.stdout.write(json.dumps(dict(Counter(row["category"] for row in rows))) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate general-capability SFT rows from the base GPT-OSS model.")
    actions = parser.add_subparsers(dest="action", required=True)

    prompts = actions.add_parser("prepare", help="Sample and render training prompts from Dolly, AQuA-RAT and MBPP.")
    prompts.add_argument("output", type=Path)
    prompts.add_argument("--template", type=Path, default=TEMPLATE)

    answers = actions.add_parser(
        "complete",
        help="Generate answers on a local vLLM server.",
        description=f"Use vLLM serving {MODEL} at revision {MODEL_REVISION}. Run in an isolated container for MBPP code execution.",
    )
    answers.add_argument("questions", type=Path)
    answers.add_argument("output", type=Path)
    answers.add_argument("--base-url", default="http://127.0.0.1:8000")
    answers.add_argument("--model", default=MODEL)

    rows = actions.add_parser("rows", help="Select and convert locally saved general completions to training rows.")
    rows.add_argument("questions", type=Path)
    rows.add_argument("completions", type=Path)
    rows.add_argument("output", type=Path)

    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.template)
    elif args.action == "complete":
        complete(args.questions, args.output, args.base_url, args.model)
    else:
        save_rows(args.questions, args.completions, args.output)


if __name__ == "__main__":
    main()
