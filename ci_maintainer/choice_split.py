import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

TRAIN_GROUPS = ("sft", "grpo", "check")
NEEDS = {"sft": 70, "grpo": 60, "check": 60}
CATEGORIES = ("needs_test", "speed", "covered")
CHOICE_KINDS = ("needs_test", "covered")
REFRAIN_VALIDATION_REPOS = frozenset({"pmorissette/ffn", "scottcjn/rustchain"})
SEALED_CHECK_SPEED = frozenset({
    "ESSS__oop-ext-37", "andersbogsnes__ml_tooling-752", "nipype__pydra-261",
    "polkascan__py-scale-codec-72", "scikit-rf__scikit-rf-1256", "unt-libraries__django-invite-66",
})
GRPO_GUARD_HOLDS = frozenset({"owkin__PyDESeq2-356", "pydicom__pynetdicom-936"})
FROZEN_REPOSITORIES = {
    "datamodel-code-generator/datamodel-code-generator": "koxudaxi/datamodel-code-generator",
    "scverse/pydeseq2": "owkin/pydeseq2",
    "simplexlab/torchjd": "torchjd/torchjd",
    "vega/altair": "altair-viz/altair",
    "datachain-ai/datachain": "iterative/datachain",
}


def repository_key(name):
    name = name.lower()
    return FROZEN_REPOSITORIES.get(name, name)


def rank(task):
    return hashlib.sha256(("ci-choice-0:" + task).encode()).hexdigest(), task


def category(label):
    if label["kind"] == "covered":
        return "covered"
    return "speed" if label["verified_speed"] else "needs_test"


def choice_kind(category):
    return "needs_test" if category in ("speed", "coverage", "strengthen") else category


def runnable_in_group(task_id, group):
    if group == "check" and task_id in SEALED_CHECK_SPEED:
        return False
    return group != "grpo" or task_id not in GRPO_GUARD_HOLDS


def balanced_order(categories, seed, block_size=1):
    categories = [choice_kind(category) for category in categories]
    pools = {kind: [i for i, value in enumerate(categories) if value == kind] for kind in CHOICE_KINDS}
    if any(not pool for pool in pools.values()) or sum(map(len, pools.values())) != len(categories):
        raise ValueError("balanced training requires verified rows for both task kinds")
    quantum = block_size // math.gcd(block_size, len(CHOICE_KINDS))
    draws = math.ceil(max(map(len, pools.values())) / quantum) * quantum
    rng = random.Random(seed)
    streams = []
    for pool in pools.values():
        stream = []
        while len(stream) < draws:
            rng.shuffle(pool)
            stream.extend(pool)
        streams.append(stream[:draws])
    order = []
    for pair in zip(*streams, strict=True):
        order.extend(rng.sample(pair, len(pair)))
    return order


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def by_id(rows):
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate task ID")
    return result


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def take(ids, n):
    selected = sorted(ids, key=rank)[:n]
    if len(selected) != n:
        raise ValueError(f"need {n} eligible PRs, found {len(selected)}")
    return set(selected)


def reserve_check(labels, eligible):
    by_repo = defaultdict(list)
    for task in sorted(eligible, key=rank):
        by_repo[repository_key(labels[task]["repo"])].append(task)
    choices = {(0, 0): ()}
    for members in by_repo.values():
        costs = Counter(category(labels[t]) for t in members)
        for (speed, covered), previous in tuple(choices.items()):
            key = (speed + costs["speed"], covered + costs["covered"])
            if max(key) > 5:
                continue
            selection = tuple(sorted((*previous, *(rank(t) for t in members))))
            if key not in choices or selection < choices[key]:
                choices[key] = selection
    if (5, 5) not in choices:
        raise ValueError("five covered and five speed check PRs cannot be reserved by repository")
    return {task for _, task in choices[5, 5]}


def initial(labels, sft_rows, slate):
    training = {t for t, r in labels.items() if not r["held_out"]}
    rows = set(by_id(sft_rows))
    needs, speed, covered = ({t for t in training if category(labels[t]) == c} for c in CATEGORIES)
    if len(covered) != 20 or len(speed) != 20 or len(needs) != 276 or not rows <= training:
        raise ValueError("initial freeze requires the original 316 training PRs")
    if len(rows & needs) != 70 or len(rows & speed) != 5 or len(rows) != 75:
        raise ValueError("original 75 supervised PRs do not match their verified categories")
    required = {r["id"] for r in slate if r["stratum"] == "strengthen_or_add"} - rows
    if len(required) != 41 or not required <= needs:
        raise ValueError("expected 41 original GRPO needs-a-test PRs")
    def repos(tasks):
        return {repository_key(labels[t]["repo"]) for t in tasks}
    fixed_repos = repos(rows | required)
    check = reserve_check(labels, {t for t in (speed | covered) - rows if repository_key(labels[t]["repo"]) not in fixed_repos})
    protected = repos(check)
    sft = rows | take(covered - check, 5)
    grpo = required | (covered - check - sft) | (speed - check - sft)
    grpo |= take((t for t in needs - required - sft if repository_key(labels[t]["repo"]) not in protected), 19)
    used_repos = repos(sft | grpo)
    check |= take((t for t in needs if repository_key(labels[t]["repo"]) not in used_repos), 60)
    result = {t: "test" if r["held_out"] else "not_used" for t, r in labels.items()}
    for group, keys in (("sft", sft), ("grpo", grpo), ("check", check)):
        result.update(dict.fromkeys(keys, group))
    return result


def validate(labels, groups):
    repositories = defaultdict(set)
    for key, group in groups.items():
        row = labels[key]
        if row["held_out"] != (group == "test"):
            raise ValueError(f"{key} crosses the fixed train/test split")
        if group not in (*TRAIN_GROUPS, "not_used", "test"):
            raise ValueError(f"{key} has an unknown group")
        repositories[group].add(repository_key(row["repo"]))
    if repositories["check"] & (repositories["sft"] | repositories["grpo"]):
        raise ValueError("CHECK shares a repository with SFT or GRPO")
    if repositories["test"] & set.union(set(), *(repositories[g] for g in (*TRAIN_GROUPS, "not_used"))):
        raise ValueError("a held-out repository occurs in the training bank")


def expand(labels, previous):
    if previous.keys() - labels.keys():
        raise ValueError("a frozen PR is missing from the new index")
    groups = {}
    for task, row in labels.items():
        old = previous.get(task)
        if old is not None:
            if repository_key(old["repo"]) != repository_key(row["repo"]) or old["held_out"] != row["held_out"]:
                raise ValueError(f"{task} changed repository or split")
            if category(row) != old["category"] and (old["category"], category(row)) != ("needs_test", "speed"):
                raise ValueError(f"{task} lost or changed a frozen qualification")
        groups[task] = old["group"] if old is not None else ("test" if row["held_out"] else "not_used")
    validate(labels, groups)
    counts = Counter((group, category(labels[t])) for t, group in groups.items())
    repos = {g: {repository_key(labels[t]["repo"]) for t in groups if groups[t] == g} for g in TRAIN_GROUPS}

    def compatible(task, group):
        repo = repository_key(labels[task]["repo"])
        if group == "check":
            return repo not in repos["sft"] and repo not in repos["grpo"]
        return repo not in repos["check"]

    def assign(task, group):
        groups[task] = group
        counts[group, category(labels[task])] += 1
        repos[group].add(repository_key(labels[task]["repo"]))

    order = sorted((t for t, group in groups.items() if group == "not_used"), key=rank)
    for task in order:
        col = category(labels[task])
        if col == "needs_test":
            continue
        options = [g for g in TRAIN_GROUPS if compatible(task, g) and counts[g, col] < 20]
        if options:
            assign(task, min(options, key=lambda g: (counts[g, col], rank(task + ":" + g))))
    for task in order:
        if groups[task] != "not_used" or category(labels[task]) != "needs_test":
            continue
        options = [g for g in TRAIN_GROUPS if compatible(task, g) and counts[g, "needs_test"] < NEEDS[g]]
        if options:
            assign(task, min(options, key=lambda g: (counts[g, "needs_test"] - NEEDS[g], rank(task + ":" + g))))
    return groups


def main():
    parser = argparse.ArgumentParser()
    for name in ("labels", "slate_index", "gemma_rows", "train_tasks", "test_tasks", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--previous-index", type=Path)
    args = parser.parse_args()
    labels = by_id(read_rows(args.labels))
    tasks = by_id(read_rows(args.train_tasks) + read_rows(args.test_tasks))
    if tasks.keys() != labels.keys():
        raise ValueError("task IDs and label IDs differ")
    groups = (expand(labels, by_id(read_rows(args.previous_index))) if args.previous_index
              else initial(labels, read_rows(args.gemma_rows), read_rows(args.slate_index)))
    validate(labels, groups)
    args.out.mkdir(exist_ok=True, parents=True)
    ordered = sorted(labels, key=rank)
    index = [dict(labels[t], group=groups[t], category=category(labels[t]),
                  covered_and_speed=labels[t]["kind"] == "covered" and labels[t]["verified_speed"]) for t in ordered]
    for row in index:
        if row['id'] in SEALED_CHECK_SPEED:
            if row['group'] != 'check' or row['category'] != 'speed':
                raise ValueError(f"{row['id']} changed its sealed CHECK speed assignment")
            row['sealed_final_speed'] = True
        if row["group"] == "grpo" and not runnable_in_group(row["id"], row["group"]):
            row["grpo_hold"] = "uncached_guard_cost"
    write_rows(args.out / "index.jsonl", index)
    for group in (*TRAIN_GROUPS, "not_used", "test"):
        write_rows(args.out / f"{group}-tasks.jsonl",
                   (tasks[t] for t in ordered if groups[t] == group and runnable_in_group(t, group)))
    final = [r for r in index if (r["group"] == "test" or r.get("sealed_final_speed"))
             and r.get("verified_for_assigned_category", True)]
    write_rows(args.out / "final-tasks.jsonl", (tasks[r["id"]] for r in final))
    write_rows(args.out / "final-speed-tasks.jsonl", (tasks[r["id"]] for r in final if r["category"] == "speed"))
    summary = {g: dict(Counter(r["category"] for r in index if r["group"] == g)) for g in (*TRAIN_GROUPS, "not_used", "test")}
    (args.out / "counts.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
