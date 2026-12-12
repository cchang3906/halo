from collections import Counter
from pathlib import Path

import pytest
import yaml

from ci_maintainer import choice_split as split


def bank():
    labels = {}
    for prefix, n in (("n", 276), ("s", 20), ("c", 20)):
        for i in range(n):
            key = f"{prefix}{i:03d}"
            labels[key] = {"id": key, "repo": f"org/{key}", "held_out": False,
                           "kind": "covered" if prefix == "c" else "strengthen", "verified_speed": prefix == "s"}
    labels["c018"]["repo"] = labels["c019"]["repo"]
    labels["s018"]["repo"] = labels["s019"]["repo"]
    labels["outside"] = {"id": "outside", "repo": "other/repo", "held_out": True, "kind": "covered",
                         "verified_speed": True}
    rows = [{"id": f"n{i:03d}"} for i in range(70)] + [{"id": f"s{i:03d}"} for i in range(5)]
    slate = [{"id": f"n{i:03d}", "stratum": "strengthen_or_add"} for i in (*range(19), *range(70, 111))]
    return labels, rows, slate


def test_initial_split_has_exact_counts_and_preserves_reserved_prs():
    labels, rows, slate = bank()
    groups = split.initial(labels, rows, slate)
    split.validate(labels, groups)
    assert groups == split.initial(dict(reversed(list(labels.items()))), rows[::-1], slate[::-1])
    assert all(groups[row["id"]] == "sft" for row in rows)
    assert all(groups[f"n{i:03d}"] == "grpo" for i in range(70, 111))
    counts = Counter((group, split.category(labels[key])) for key, group in groups.items())
    for group, expected in (("sft", (70, 5, 5)), ("grpo", (60, 10, 10)), ("check", (60, 5, 5))):
        assert tuple(counts[group, c] for c in split.CATEGORIES) == expected
    assert counts["not_used", "needs_test"] == 86
    assert groups["outside"] == "test" and split.category(labels["outside"]) == "covered"


def test_speed_promotion_refills_existing_group_and_keeps_check_repositories_separate():
    labels, rows, slate = bank()
    assigned = split.initial(labels, rows, slate)
    before = {k: dict(labels[k], group=g, category=split.category(labels[k])) for k, g in assigned.items()}
    ordered = sorted(labels, key=split.rank)
    promoted = next(k for k in ordered if assigned[k] == "grpo" and split.category(labels[k]) == "needs_test")
    unused = next(k for k in ordered if assigned[k] == "not_used")
    labels[promoted]["verified_speed"] = labels[unused]["verified_speed"] = True
    labels["fresh"] = dict(labels["outside"], id="fresh", repo="fresh/test")
    groups = split.expand(labels, before)
    split.validate(labels, groups)
    assert groups[promoted] == "grpo" and groups[unused] in split.TRAIN_GROUPS and groups["fresh"] == "test"
    assert all(groups[k] == g for k, g in assigned.items() if g != "not_used")
    assert sum(g == "grpo" and split.category(labels[k]) == "needs_test" for k, g in groups.items()) == 60
    assert groups == split.expand(dict(reversed(list(labels.items()))), before)


def test_grpo_recipe_uses_the_manifest_without_an_implicit_resplit():
    root = Path(split.__file__).resolve().parents[1]
    path = root / "examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-ci-maintainer-lora-ep1.yaml"
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert recipe["dataset"] == ["/tasks/grpo-monitored-tasks.jsonl"]
    assert recipe["environment_kwargs"]["network"] == "monitored" and not recipe["enable_prefetch"]
    assert recipe.get("test_size") is None and recipe["eval_strategy"] == "no"


def test_guard_cost_holds_stay_assigned_and_verified_but_leave_the_grpo_dataset(tmp_path, monkeypatch):
    ids = ["pydicom__pynetdicom-936", "owkin__PyDESeq2-356", "other-1"]
    labels = [dict(id=key, repo=f"org/{key}", held_out=False, kind="strengthen", verified_speed=True)
              for key in ids]
    source, previous, empty, output = [tmp_path / name for name in ("labels", "previous", "empty", "output")]
    split.write_rows(source, labels)
    split.write_rows(previous, [dict(row, group="grpo", category="speed") for row in labels])
    split.write_rows(empty, [])
    monkeypatch.setattr("sys.argv", ["choice_split", *map(str, (source, empty, empty, source, empty, output)),
                                     "--previous-index", str(previous)])
    split.main()
    index = split.by_id(split.read_rows(output / "index.jsonl"))
    assert all(row["group"] == "grpo" and row["verified_speed"] for row in index.values())
    assert {k for k, row in index.items() if row.get("grpo_hold")} == set(ids[:2])
    assert list(split.by_id(split.read_rows(output / "grpo-tasks.jsonl"))) == ["other-1"]


def test_repository_transfer_cannot_cross_the_frozen_groups(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(split.__file__).resolve().parent))
    import covered_cases
    from rebench_cases import held_out

    for new, old in split.FROZEN_REPOSITORIES.items():
        assert held_out(new.upper()) == held_out(old)
        assert covered_cases.pr_key(new, 1) == covered_cases.pr_key(old, 1)
    labels = {
        "old": {"repo": "owkin/PyDESeq2", "held_out": False},
        "new": {"repo": "scverse/PyDESeq2", "held_out": False},
    }
    with pytest.raises(ValueError, match="CHECK shares a repository"):
        split.validate(labels, {"old": "sft", "new": "check"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
