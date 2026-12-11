import argparse
import hashlib
import json
import os
import math
import re
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

from ci_maintainer.choice_split import CATEGORIES, REFRAIN_VALIDATION_REPOS, SEALED_CHECK_SPEED, choice_kind, repository_key
from ci_maintainer.collection import hosts, receipts
from ci_maintainer.collection.corrections import correction_inputs, roster_subset
from ci_maintainer.collection.practice import practice_groups
from ci_maintainer.collection.topup import LIMIT, decisions, grade_result
from ci_maintainer.collection.protocol import (
    NEBIUS,
    NEBIUS_CAP,
    RECIPE,
    TEMPLATE,
    arm_seed,
    digest,
    encoded,
    read_rows,
    request_bound,
)
from ci_maintainer.sweep_admission import verify_dataset

REPO = Path(__file__).resolve().parents[1]
HOSTS = {"sft": "hf-job", "check": "modal-cpu", "reassigned": "hf-job"}
REPEATS = {"needs_test": 1, "covered": 2}
MAX_ACTIVE = 4
TOPUP_DISPATCH_LIMIT_NUSD = 7_120_000_000
TOPUP_MINUTES = {"sft": 80, "reassigned": 60, "check": 50}
WORKER_FILES = ("protocol.py", "prepare.py", "runner.py")


def read(path):
    return json.loads(path.read_bytes())


def require_key(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key):
        raise ValueError(f"invalid task ID {key!r}")
    return key


def load_admitted(root, stage, index, packets):
    host = HOSTS[stage]
    reassigned = stage == "reassigned"
    stage = "grpo" if reassigned else stage
    name = "grpo-monitored-tasks.jsonl" if reassigned else f"{stage}-tasks.jsonl"
    path = root / "release" / name
    members = verify_dataset(path, {stage}, runner_kind=host, network="monitored")
    selected = set(practice_groups(members)["train"]) if reassigned else members
    sweep = read(path.with_suffix(".sweep.json"))
    rows = {}
    for row in read_rows(path):
        key = require_key(row["id"])
        if key not in selected:
            continue
        label, packet = index[key], packets[key]
        control = read(root / "release/packets/controls" / (key + ".json"))
        if (key in rows or key in SEALED_CHECK_SPEED or label["group"] != stage or label["held_out"]
                or not label["verified_for_assigned_category"] or label["category"] not in CATEGORIES
                or (packet["stage"], packet["category"]) != (stage, label["category"])
                or (control["stage"], control["category"], control["row"]) != (stage, label["category"], row)):
            raise ValueError(f"{key} differs from its admitted {stage} control")
        rows[key] = row
    return rows, {k: sweep[k] for k in ("stage", "runner_kind", "dataset_sha256", "commit")} | {
        "commits": sweep.get("commits", [sweep["commit"]])}


def trial_cohort(root, rows, index, packets):
    saved = read(root / "trials/check-c/startup2/plan.json")
    cases = saved["tasks"]
    validation = {repository_key(repo) for repo in read(root / "validation-repos.json")["repos"]}
    if (saved["check"] != "C" or saved["arms"] != ["deepseek"] or len(cases) != 30
            or len({case["id"] for case in cases}) != len(cases)):
        raise ValueError("the recorded 30-session DeepSeek trial is required")
    for case in cases:
        key = require_key(case["id"])
        if (key not in rows or case["kind"] not in ("speed", "covered") or case["kind"] != index[key]["category"]
                or repository_key(index[key]["repo"]) in validation or case["archive_sha256"] != packets[key]["archive"]
                or case["seed"] != arm_seed("C", "cohort")):
            raise ValueError(f"{key} is outside the approved trial cohort")
    return [case["id"] for case in cases]


def session(key, kind, attempt, packet):
    seed = arm_seed("C", "cohort" if attempt == 0 else f"cohort/{attempt}")
    return {"id": key, "kind": kind, "seed": seed, "attempt": attempt, "archive_sha256": packet["archive"],
                "session_id": f"deepseek__{key}__{seed}"}


def schedule(root, phase, *, repaired=None):
    index_rows = read_rows(root / "entrants/index.jsonl")
    index = {row["id"]: row for row in index_rows}
    if len(index) != len(index_rows):
        raise ValueError("duplicate ID in the entrant index")
    packets = read(root / "release/packets/index.json")
    rows, sweeps, tasks = {}, {}, {}
    for stage in (("sft",) if phase == "trial" else HOSTS):
        group, sweeps[stage] = load_admitted(root, stage, index, packets)
        if group.keys() & rows.keys():
            raise ValueError("training lists overlap")
        rows.update(group)
        tasks[stage] = [session(key, choice_kind(index[key]["category"]), attempt, packets[key])
                        for attempt in range(max(REPEATS.values())) for key in group
                        if attempt < REPEATS[choice_kind(index[key]["category"])]]
    cohort = trial_cohort(root, {case["id"] for case in tasks["sft"]}, index, packets)
    trial = [session(key, index[key]["category"], 0, packets[key]) for key in cohort]
    reused = {t["session_id"] for t in trial}
    tasks["sft"] = trial if phase == "trial" else [t for t in tasks["sft"] if t["session_id"] not in reused]
    if phase == "full" and repaired:
        for case in (case for stage in tasks.values() for case in stage if case["id"] in repaired):
            case["original_archive_sha256"] = case["archive_sha256"]
            case["archive_sha256"] = hashlib.sha256(repaired[case["id"]]).hexdigest()
    return tasks, rows, sweeps, trial


def verify_release(root, repo, sweeps, tasks, trial, phase):
    versioned = read(repo / "ci_maintainer/tasks/training-release.json")
    if read(root / "release/training-release.json") != versioned:
        raise ValueError("the private release differs from the versioned training receipt")
    practice = versioned["groups"]["grpo"]
    manifest = root / "release" / practice["manifest"]
    members = verify_dataset(manifest, {"grpo"}, runner_kind="hf-job", network="monitored")
    if len(members) != practice["admitted"] or digest(manifest) != practice["dataset_sha256"]:
        raise ValueError("the GRPO practice list differs from its frozen receipt")
    packets = read(root / "release/packets/index.json")
    for stage, sweep in sweeps.items():
        if stage == "reassigned":
            if (sweep["dataset_sha256"] != practice["dataset_sha256"] or
                    {case["id"] for case in tasks[stage]} != set(practice_groups(members)["train"])):
                raise ValueError("reassigned collection differs from its frozen split")
            continue
        expected = versioned["groups"]["sft" if stage == "sft" else "sft_former_check"]
        if (sweep["dataset_sha256"] != expected["dataset_sha256"] or sweep["runner_kind"] != expected["runner_kind"]
                or expected["manifest"] != f"{stage}-tasks.jsonl"):
            raise ValueError(f"the {stage} list differs from the versioned training receipt")
        if phase == "full":
            distinct = {s["id"]: s["kind"] for s in tasks[stage] + (trial if stage == "sft" else [])}
            raw_kinds = {key: packets[key]["category"] for key in distinct}
            if (len(distinct) != expected["admitted"] or Counter(raw_kinds.values()) != expected["kinds"]
                    or any(choice_kind(kind) != choice_kind(raw_kinds[key]) for key, kind in distinct.items())):
                raise ValueError(f"the {stage} quota differs from the versioned training receipt")


def preflight(root):
    check = read(root / "baseten-one-turn.json")
    if (check["passed"] is not True or check["returned"] != NEBIUS or check["requested"] != NEBIUS
            or not check["thinking_field"] or check["thinking_characters"] <= 0):
        raise ValueError("the recorded Nebius route and thinking check is required")
    return check


def trial_budget(root):
    prior = read(root / "release/billing.json")
    usage = receipts.nano(prior["nebius_usage_with_preflight"])
    old_spend = read(root / "trials/check-c/startup2/results/nebius-spend.json")
    charged = receipts.nano(preflight(root)["estimated_usd"]) + receipts.nano(old_spend["committed_upper_usd"])
    if old_spend["unresolved_requests"] or charged != usage or not 0 < usage < NEBIUS_CAP:
        raise ValueError("unexpected prior Nebius spend")
    jobs = [job for job in prior["hf_jobs"] if job["category"] == "stronger_provider_cpu"]
    previous_ids = {read(root / "trials" / name / "cpu.job.json")["id"]
                    for name in ("check-c", "check-c/startup2")}
    if (len(jobs) != len(previous_ids) or {j["id"] for j in jobs} != previous_ids
            or any(j["status"] not in {"COMPLETED", "ERROR"} or j["seconds"] <= 0 or j["per_hour"] != 1 for j in jobs)):
        raise ValueError("missing prior HF trial receipts")
    used_minutes = sum(math.ceil(job["seconds"] / 60) for job in jobs)
    remaining = 2_000_000_000 - used_minutes * hosts.HF_MINUTE_NUSD
    minutes = min(116, remaining // hosts.HF_MINUTE_NUSD)
    if minutes < 2:
        raise ValueError("the HF trial allowance is exhausted")
    return {"nebius_cap_nusd": NEBIUS_CAP - usage, "compute_cap_nusd": minutes * hosts.HF_MINUTE_NUSD,
                "timeout_seconds": (minutes - 1) * 60}


def full_budget(measured, count, stage, *, topup=False):
    divisor = 10 * measured["sessions"]
    projected = measured["nebius_nusd"] * count
    nebius = (13 * projected + divisor - 1) // divisor
    if topup:
        minutes = TOPUP_MINUTES[stage]
        seconds = minutes * 60
        budget = {"timeout_seconds": seconds, "nebius_dispatch_cutoff_nusd": nebius,
                  "nebius_cap_nusd": nebius + min(count, MAX_ACTIVE) * request_bound(8192)}
        if HOSTS[stage] == "hf-job":
            budget["compute_cap_nusd"] = minutes * hosts.HF_MINUTE_NUSD
        else:
            budget["nonpreemptible"] = True
            rate = hosts.MODAL_SECOND_NUSD * hosts.MODAL_NONPREEMPTIBLE_MULTIPLIER
            budget["compute_cap_nusd"] = (seconds + hosts.MODAL_OVERHEAD_SECONDS) * rate
        return budget

    compute = (13 * measured["hf_compute_nusd"] * count + divisor - 1) // divisor
    if HOSTS[stage] == "hf-job":
        seconds = (compute // hosts.HF_MINUTE_NUSD) * 60
    else:
        seconds = compute // hosts.MODAL_SECOND_NUSD - hosts.MODAL_OVERHEAD_SECONDS
    if seconds < 1:
        raise ValueError("trial-derived budget cannot reserve its host")
    return {"nebius_cap_nusd": nebius, "compute_cap_nusd": compute, "timeout_seconds": seconds}


def grader_commit(repo, sweep):
    allowed = sweep["commits"]
    pin = sweep["commit"]
    if pin not in allowed or not re.fullmatch("[0-9a-f]{40}", pin):
        raise ValueError("the recorded grader commit is not admitted")
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", f"{pin}^{{commit}}"], text=True).strip()
    if actual != pin:
        raise ValueError("the exact admitted grader commit is unavailable")
    return pin


def runtime_commit(repo, admission):
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", admission, commit], check=True)
    return commit


def worker_plan(root, repo, stage, phase, cases, rows, sweep, budget, *, repaired=None, prefixes=None, packet_root=None, tag=""):
    candidates = {case["id"]: rows[case["id"]] for case in cases}
    files = {"tasks.jsonl": b"".join(encoded(row) for row in candidates.values())}
    if prefixes:
        files["student-prefixes.json"] = encoded({key: prefixes[key] for key in candidates})
    for case in cases:
        key = case["id"]
        name = f"tasks/{key}.tgz"
        if name not in files:
            path = (packet_root if packet_root is not None else root / "release/packets") / name
            if digest(path) != case.get("original_archive_sha256", case["archive_sha256"]):
                raise ValueError(f"{key} visible archive differs from its frozen receipt")
            files[name] = repaired[key] if "original_archive_sha256" in case else path
            if isinstance(files[name], bytes) and hashlib.sha256(files[name]).hexdigest() != case["archive_sha256"]:
                raise ValueError(f"{key} repaired archive differs from its plan")
    admission = grader_commit(repo, sweep)
    pin = runtime_commit(repo, admission)
    git = ["git", "-C", str(repo), "show"]
    files["gemma-template.jinja"] = subprocess.check_output([*git, f"{pin}:{TEMPLATE}"])
    for script in WORKER_FILES:
        files[script] = subprocess.check_output([*git, f"{pin}:ci_maintainer/collection/{script}"])
    checksums = {name: (digest(data) if isinstance(data, Path) else hashlib.sha256(data).hexdigest())
                 for name, data in files.items()}
    collector = hashlib.sha256(encoded({s: checksums[s] for s in WORKER_FILES})).hexdigest()
    group = f"ci-deepseek-{phase}-{stage}-{sweep['dataset_sha256'][:12]}{tag}"
    plan = dict(group=group, check="C", phase=phase, model=NEBIUS, arms=["deepseek"], max_active=MAX_ACTIVE,
                runner_kind=HOSTS[stage], tasks=cases, sweep=sweep, commit=pin, admission_commit=admission,
                recipe=RECIPE, grader_bundle=True,
                collector_sha256=collector, provider_preflight=preflight(root), files=checksums, **(budget or {}))
    return plan, files


def attach_bundle(root, repo, state, plan, files):
    git = ["git", "-C", str(repo)]
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=all", "--",
                                     "ci_maintainer", "halo", "scripts", RECIPE, TEMPLATE])
    if dirty:
        raise ValueError("commit the collection runtime sources before staging or dispatch")
    if subprocess.check_output([*git, "rev-parse", "work"], text=True).strip() != plan["commit"]:
        raise ValueError("the committed collection runtime must be the tip of work")
    old = root / "repo.bundle"
    heads = subprocess.check_output(["git", "-C", str(repo), "bundle", "list-heads", str(old), "refs/heads/work"],
                                    text=True).split()
    if heads != [plan["commit"], "refs/heads/work"]:
        old = state / "repo.bundle"
        subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", plan["commit"], "work"], check=True)
        subprocess.run(["git", "-C", str(repo), "bundle", "create", str(old), "refs/heads/work"], check=True)
    files["repo.bundle"] = old
    plan["files"]["repo.bundle"] = digest(old)
    files["plan.json"] = encoded(plan)


def migrated_trial_session(entry, root, rows, trial):
    key = entry["id"]
    from ci_maintainer.choice_report import paid
    legacy = key in trial and not entry.get("admission_commit") and entry["seed"] == trial[key]["seed"]
    if not legacy and (choice_kind(entry["kind"]) != "covered" or entry["grade"]["verdict"] != "covered"):
        return entry
    from ci_maintainer.choice_split import CHOICE_KINDS
    from ci_maintainer.sft_rows import rescore_transcript_grade, settle_covered_review

    futures = json.loads(rows[key]["answer"])
    if legacy:
        path = root / "release/packets/tasks" / f"{key}.tgz"
        if digest(path) != trial[key]["archive_sha256"]:
            raise ValueError(f"{key} original archive differs from its frozen receipt")
        with tarfile.open(path, "r:gz") as archive:
            base_files = {member.name.removeprefix("B/") for member in archive
                          if member.name.startswith("B/") and member.isfile()}
        grade = rescore_transcript_grade(entry["grade"], entry["messages"], futures, base_files)
    else:
        grade = settle_covered_review(entry["grade"].copy(), entry["messages"], futures)
    kind = choice_kind(entry["kind"])
    if kind != "covered" and paid(kind, entry["grade"]) and not paid(kind, grade):
        grade = entry["grade"]
    credits = {name: paid(name, grade) for name in CHOICE_KINDS}
    own_kind_credit = credits[kind]
    accepted_grade = own_kind_credit and grade["train_reward"] > 0 and not grade.get("restored_files")
    entry = dict(entry, kind=kind, grade=grade, credits=credits, own_kind_credit=own_kind_credit,
                 E3_own_kind_credit=accepted_grade)
    entry["rows_session_eligible"] = all(entry.get(name) for name in (
        "E1_sft_training_admitted", "E2_frozen_harness", "E3_own_kind_credit", "E4_closed_naturally",
        "E5_no_flagged_network"))
    return entry


def topup_tasks(root, tasks, rows, trial, packets, repaired, *, launch=False, trial_only=False):
    base = root / "deepseek-collection"
    frozen = base / "topup-wave.json"
    if frozen.exists() and not trial_only:
        wave = read(frozen)
    else:
        attempts = {}
        old_trial = {case["id"]: case for case in trial}
        stages = [("trial-sft", trial)]
        if not trial_only:
            stages += [(f"full-{stage}", cases) for stage, cases in tasks.items()]
        incomplete = []
        for folder, cases in stages:
            state = base / folder
            expected = {c["session_id"]: c for c in cases if choice_kind(c["kind"]) == "covered"}
            if not (state / "plan.json").exists():
                incomplete.append(folder)
                continue
            for entry in receipts.archives(state, cases, include_unscored=True):
                case = expected.pop(entry["session_id"], None)
                if case is None:
                    continue
                grade = None
                if entry["scored"]:
                    entry = migrated_trial_session(entry, root, rows, old_trial)
                    grade = grade_result(entry)
                attempts.setdefault(case["id"], {})[case["attempt"]] = grade
            if expected:
                pulled = (hosts.terminal_modal_pull(state) if folder == "full-check" else
                          (state / "results/completed.json").exists() or (state / "meter.json").exists())
                if not pulled:
                    incomplete.append(folder)
        if incomplete and not trial_only:
            raise ValueError(f"pull the remaining round-one results before freezing the wave: {incomplete}")
        selected, report = decisions(tasks, attempts)
        wave = {"selected": selected, "report": report}
        if launch:
            with frozen.open("xb") as stream:
                stream.write(encoded(wave))
    planned = {}
    for stage, cases in tasks.items():
        selected = wave["selected"].get(stage, {})
        allowed = {case["id"] for case in cases if case["kind"] == "covered"}
        if not set(selected) <= allowed or any(n not in (1, 2, 3) for n in selected.values()):
            raise ValueError("invalid covered top-up selection")
        planned[stage] = [session(key, "covered", attempt, packets[key]) for key, n in selected.items()
                          for attempt in range(2, 2 + n)]
        for case in planned[stage]:
            if case["id"] in repaired:
                case["original_archive_sha256"] = case["archive_sha256"]
                case["archive_sha256"] = hashlib.sha256(repaired[case["id"]]).hexdigest()
    if sum(map(len, planned.values())) != wave["report"]["scheduled_sessions"] or wave["report"]["scheduled_sessions"] > LIMIT:
        raise ValueError("top-up wave exceeds its frozen count")
    return planned, wave["report"]


def extra_covered(tasks, ids, labels, validation):
    if not ids or len(ids) > LIMIT or len(ids) != len(set(ids)):
        raise ValueError("provide a nonempty list of unique old-style covered PRs within the wave limit")
    eligible = {c["id"]: (stage, c) for stage, cases in tasks.items() for c in cases
                if c["kind"] == "covered" and repository_key(labels[c["id"]]["repo"]) not in validation}
    if not set(ids) <= eligible.keys():
        raise ValueError("extra wave includes an ineligible PR or a validation repository")
    planned = {stage: [] for stage in tasks}
    for key in ids:
        stage, case = eligible[key]
        attempt = session(key, "covered", 5, {"archive": case["archive_sha256"]})
        if "original_archive_sha256" in case:
            attempt["original_archive_sha256"] = case["original_archive_sha256"]
        planned[stage].append(attempt)
    return planned


def run(args):
    root = args.root.resolve()
    base = root / "deepseek-collection"
    if (args.ids or args.nebius_usd or args.cpu_minutes) and args.phase != "correction":
        raise ValueError("--ids, --nebius-usd and --cpu-minutes apply to the correction phase")
    tag = f"-{require_key(args.ids.stem)}" if args.ids else ""
    state = base / f"{args.phase}{tag}-{args.stage}"
    if args.phase == "trial" and args.stage != "sft":
        raise ValueError("the trial uses only the HF training list")
    if args.trial_only and (args.phase != "topup" or any((args.launch, args.stage_inputs, args.sessions, args.status, args.pull))):
        raise ValueError("--trial-only is a local top-up preview")
    repaired = None
    is_topup = args.phase in ("topup", "extra-covered")
    if args.phase in ("full", "topup", "extra-covered", "correction") and not (args.pull or args.status):
        from ci_maintainer.collection.baseline import repaired_archives

        repaired = repaired_archives(root / "release/packets/tasks")
    round_one = "trial" if args.phase == "trial" else "full"
    tasks, rows, sweeps, trial = schedule(root, round_one, repaired=repaired)
    verify_release(root, args.repo, sweeps, tasks, trial, round_one)
    if args.pull or args.status:
        hosts.pull(state, args.repo, args.bucket, status_only=args.status)
        return
    prefixes = None
    if args.phase == "correction":
        if args.stage == "check":
            raise ValueError("correction collection uses the two HF training lists")
        if not args.student_sessions and (args.launch or args.stage_inputs or args.sessions):
            raise ValueError("--student-sessions is required for correction collection and export")
        tasks["sft"] = [*trial, *tasks["sft"]]
        if args.ids:
            tasks = roster_subset(tasks, args.ids)
        tasks, prefixes = correction_inputs(tasks, args.student_sessions)
    wave_report = None
    if args.phase == "extra-covered":
        if not args.covered_ids:
            raise ValueError("extra-covered requires --covered-ids")
        ids = args.covered_ids.read_text(encoding="utf-8-sig").splitlines()
        labels = {row["id"]: row for row in read_rows(root / "entrants/index.jsonl")}
        held = {repository_key(repo) for repo in read(root / "validation-repos.json")["repos"]}
        tasks = extra_covered(tasks, ids, labels, held | REFRAIN_VALIDATION_REPOS)
    if args.phase == "topup":
        tasks, wave_report = topup_tasks(root, tasks, rows, trial, read(root / "release/packets/index.json"),
                                         repaired or {}, launch=args.launch or args.stage_inputs, trial_only=args.trial_only)
    if args.sessions:
        groups = [(args.trial or base / "trial-sft", trial)]
        if args.phase == "full":
            groups.extend((base / f"full-{stage}", cases) for stage, cases in tasks.items())
        if args.phase in ("topup", "extra-covered", "correction"):
            groups = [(base / f"{args.phase}{tag}-{stage}", cases) for stage, cases in tasks.items() if cases]
        old_trial = {case["id"]: case for case in trial}
        from ci_maintainer.choice_report import paid
        by_commit, by_kind, before, after = Counter(), Counter(), Counter(), Counter()

        def transform(entry):
            kind = choice_kind(entry["kind"])
            before[kind] += paid(kind, entry["grade"])
            entry = migrated_trial_session(entry, root, rows, old_trial)
            after[kind] += paid(kind, entry["grade"])
            by_commit[entry["commit"]] += 1
            by_kind[choice_kind(entry["kind"])] += 1
            return entry

        count = receipts.export_sessions(args.sessions, groups, transform=transform)
        print(json.dumps({"exported": count, "scheduled": sum(len(c) for _, c in groups),
                          "planned_by_folder": {state.name: len(cases) for state, cases in groups},
                          "exported_by_commit": by_commit, "exported_by_kind": by_kind, "output": str(args.sessions),
                          "credited_before": before, "credited_after": after}))
        return
    explicit = None
    if args.nebius_usd or args.cpu_minutes:
        from ci_maintainer import kept_farm

        explicit = kept_farm.budget(args.nebius_usd, args.cpu_minutes)
    measured = None
    if args.phase != "trial" and explicit is None:
        measured = receipts.measured_trial(args.trial or base / "trial-sft", trial, sweeps["sft"],
                                           required=args.launch or args.stage_inputs or args.trial is not None)
    prepared = {}
    for stage, cases in tasks.items():
        if not cases:
            continue
        budget = (trial_budget(root) if args.phase == "trial" else explicit if explicit else
                  full_budget(measured, len(cases), stage, topup=is_topup) if measured is not None else None)
        plan, files = worker_plan(root, args.repo, stage, args.phase, cases, rows, sweeps[stage], budget, repaired=repaired,
                                  prefixes=prefixes, tag=tag)
        prepared[stage] = (plan, files)
    if args.launch or args.stage_inputs:
        if is_topup and sum(p["nebius_dispatch_cutoff_nusd"] for p, _ in prepared.values()) > TOPUP_DISPATCH_LIMIT_NUSD:
            raise ValueError("the top-up lists exceed the approved $7.12 dispatch limit")
        if args.stage not in prepared:
            raise ValueError("no sessions for the selected stage")
        plan, files = prepared[args.stage]
        if plan["nebius_cap_nusd"] < request_bound(8192):
            raise ValueError("the proposed cap cannot cover one provider request reservation")
        state.mkdir(parents=True, exist_ok=True)
        if (state / "submission.json").exists():
            raise ValueError("a submission for this collection already exists")
        attach_bundle(root, args.repo, state, plan, files)
        hosts.launch(state, args.repo, args.bucket, plan, files, stage_only=args.stage_inputs)
        return
    result = {"phase": args.phase, "player": NEBIUS, "trial_sessions": len(trial),
                  "scheduled_sessions": sum(map(len, tasks.values())),
                  "total_sessions": sum(len(x) for x in tasks.values()) + (len(trial) if args.phase == "full" else 0),
                  "measured_trial": measured, "hosts": {}}
    if wave_report is not None:
        result["topup"] = wave_report
    for stage, (plan, _) in prepared.items():
        result["hosts"][stage if stage == "reassigned" else HOSTS[stage]] = {"scheduled": len(plan["tasks"]), "grader": plan["commit"],
            "admission_commit": plan["admission_commit"],
            "kinds": dict(Counter(t["kind"] for t in plan["tasks"])), "nebius_cap_nusd": plan.get("nebius_cap_nusd"),
            "compute_cap_nusd": plan.get("compute_cap_nusd"), "timeout_seconds": plan.get("timeout_seconds")}
        if measured:
            projected = math.ceil(measured["nebius_nusd"] * len(plan["tasks"]) / measured["sessions"])
            host = result["hosts"][stage if stage == "reassigned" else HOSTS[stage]]
            slots = 1
            if is_topup:
                slots = min(len(plan["tasks"]), plan["max_active"])
                host.update(reservation_slots=slots, nebius_dispatch_cutoff_nusd=plan["nebius_dispatch_cutoff_nusd"])
                if plan.get("nonpreemptible"):
                    host["nonpreemptible"] = True
            host["projected_nebius_nusd"] = projected
            host["reservation_shortfall_at_projected_spend_nusd"] = max(0, projected + slots * request_bound(8192) - plan["nebius_cap_nusd"])
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("trial", "full", "topup", "extra-covered", "correction"))
    parser.add_argument("--covered-ids", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--trial-only", action="store_true")
    parser.add_argument("--student-sessions", type=Path)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--nebius-usd")
    parser.add_argument("--cpu-minutes", type=int)
    parser.add_argument("--stage", choices=tuple(HOSTS), default="sft")
    parser.add_argument("--bucket", default=os.environ.get("CI_MAINTAINER_BUCKET"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--launch", action="store_true")
    action.add_argument("--pull", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--stage-inputs", action="store_true")
    action.add_argument("--sessions", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
