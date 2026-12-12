import argparse
import json
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

from ci_maintainer.session_archive import hidden_literals
from ci_maintainer.sft_rows import jsonl, settle_covered_review
from ci_maintainer.turn_rows import select_sessions, session_turns, turn_counter

STOP_SEEDS = {
    "jonathanhaigh__multiconfparse-95": 1076175419,
    "narwhals-dev__narwhals-1280": 1076175419,
    "joke2k__faker-1821": 1076175419,
    "marshmallow-code__apispec-811": 1076175419,
    "joke2k__faker-1416": 23907376,
    "Duke-GCB__DukeDSClient-259": 23907376,
}
TURN_TOKENIZER = "google/gemma-4-26B-A4B-it"


def build_refrain_rows(sessions_path, states, measure):
    answers = {}
    repos = {}
    for state in states:
        answers.update({row["id"]: row["answer"] for row in jsonl(state / "farm.jsonl") if row["id"] in STOP_SEEDS})
        repos.update({row["id"]: row["repo"] for row in jsonl(state / "labels.jsonl") if row["id"] in STOP_SEEDS})
    picked = []
    for session in jsonl(sessions_path):
        task_id = session["id"]
        if task_id not in STOP_SEEDS or session["seed"] != STOP_SEEDS[task_id]:
            continue
        answer = answers[task_id]
        text = json.dumps(session["messages"], ensure_ascii=False)
        if "[REDACTED]" in text or any(
            json.dumps(literal, ensure_ascii=False)[1:-1] in text for literal in hidden_literals(answer)
        ):
            raise ValueError(f"{task_id}: the session holds part of a hidden answer")
        grade = settle_covered_review(session["grade"].copy(), session["messages"], json.loads(answer))
        picked.append(dict(session, grade=grade))

    chosen = select_sessions(picked, dict.fromkeys(STOP_SEEDS, "covered"))
    if {session["id"] for session in chosen} != STOP_SEEDS.keys():
        raise ValueError("not every selected refrain session is credited")
    return [
        dict(
            row,
            repo=repos[session["id"]],
            category="covered",
            tools=json.dumps(row["tools"], ensure_ascii=False),
            messages=json.dumps(row["messages"], ensure_ascii=False),
        )
        for session in chosen
        for row in session_turns(session, measure)
    ]


def append_rows(built, stops, general):
    features = built["train"].features
    added = Dataset.from_list([{name: row[name] for name in features} for row in stops + general], features=features)
    train = concatenate_datasets([built["train"], added])
    if len(set(train["id"])) != len(train):
        raise ValueError("duplicate row ids")
    if set(added["task_id"]) & {*built["train"]["task_id"], *built["test"]["task_id"]}:
        raise ValueError("an added task is already in the rows")
    return DatasetDict({"train": train, "test": built["test"]})


def main():
    parser = argparse.ArgumentParser(
        description="Append the six additional refrain demonstrations and general rows to Round 2."
    )
    parser.add_argument("source", type=Path, help="Round 2 turn-row dataset before selection")
    parser.add_argument(
        "sessions", type=Path, help="JSONL of exported training sessions containing the six selected reviews"
    )
    parser.add_argument("general_rows", type=Path, help="JSONL built by general_data rows")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--state", type=Path, action="append", required=True, help="Training state with farm.jsonl and labels.jsonl"
    )
    parser.add_argument(
        "--turn-tokenizer", default=TURN_TOKENIZER, help="Locally cached Gemma tokenizer or snapshot path"
    )
    args = parser.parse_args()

    built = load_from_disk(str(args.source))
    stops = build_refrain_rows(args.sessions, args.state, turn_counter(args.turn_tokenizer))
    general = list(jsonl(args.general_rows))
    result = append_rows(built, stops, general)
    result.save_to_disk(str(args.output))
    sys.stdout.write(
        json.dumps(
            {
                "built": len(built["train"]),
                "stop_rows": len(stops),
                "general_rows": len(general),
                "train": len(result["train"]),
                "test": len(result["test"]),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
