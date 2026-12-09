import hashlib
from collections import Counter, defaultdict

from ci_maintainer.choice_report import paid


LIMIT = 78


def decisions(tasks, attempts):
    reasons = Counter()
    first = Counter()
    requests = []
    for stage, cases in tasks.items():
        for case in cases:
            if case["kind"] != "covered" or case["attempt"] != 1:
                continue
            key = case["id"]
            grades = attempts.get(key, {})
            if set(grades) != {0, 1}:
                reasons["awaiting_pair"] += 1
                if 0 in grades:
                    g = grades[0]
                    first["unscored" if g is None else "credited" if g[0] else "left_alone" if g[1] else "edited"] += 1
                continue
            scored = [g for g in grades.values() if g is not None]
            credits = sum(g[0] for g in scored)
            if credits == 2:
                reason, extra = "two_credits", 0
            elif credits == 1:
                reason, extra = "one_credit", 2
            elif any(g[1] for g in scored):
                reason, extra = "no_credit_left_alone", 3
            elif len(scored) < 2:
                reason, extra = "replace_unscored", 2 - len(scored)
            else:
                reason, extra = "edited_twice", 0
            reasons[reason] += 1
            if extra:
                requests.append((key, stage, extra))
    selected = defaultdict(dict)
    remaining = LIMIT
    for key, stage, extra in sorted(requests, key=lambda r: hashlib.sha256(r[0].encode()).digest()):
        if extra <= remaining:
            selected[stage][key] = extra
            remaining -= extra
        else:
            reasons["deferred_at_cap"] += 1
    return dict(selected), {"prs_by_reason": dict(reasons), "first_only": dict(first),
                            "requested_sessions": sum(n for _, _, n in requests), "scheduled_sessions": LIMIT - remaining}


def grade_result(entry):
    grade = entry["grade"]
    return paid("covered", grade), grade["verdict"] in {"covered", "no change"}
