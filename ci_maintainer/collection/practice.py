import json
from pathlib import Path


SPLIT = Path(__file__).resolve().parents[1] / "tasks/practice-split.json"


def practice_groups(members):
    groups = json.loads(SPLIT.read_bytes())
    ordered = groups["train"] + groups["exam"]
    if len(ordered) != len(set(ordered)) or set(ordered) != set(members):
        raise ValueError("practice split differs from the frozen GRPO list")
    return groups
