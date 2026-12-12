import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .choice_split import CHOICE_KINDS, choice_kind
    from .grader import MIN_SAVED_SECONDS, MIN_SAVED_SHARE
else:
    from choice_split import CHOICE_KINDS, choice_kind
    from grader import MIN_SAVED_SECONDS, MIN_SAVED_SHARE

ACTIONS = ('no edit', 'added tests', 'changed existing tests', 'violation', 'unscored')
POLICIES = {'never edit': {'verdict': 'no change'}, 'always add a test that catches nothing': {'verdict': 'no catch'}}


def changed_functions(new_source, old_source):
    def functions(source):
        found, seen = {}, Counter()

        def visit(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = prefix + child.name
                    if not isinstance(child, ast.ClassDef):
                        seen[name] += 1
                        first = min(n.lineno for n in [child, *child.decorator_list])
                        found[name, seen[name]] = (first, ast.dump(child))
                    visit(child, name + '.')
                else:
                    visit(child, prefix)

        visit(ast.parse(source), '')
        return found

    try:
        new, old = functions(new_source), functions(old_source)
    except SyntaxError:
        return set()
    return {line for key, (line, dump) in new.items() if key not in old or old[key][1] != dump}


def kind(caught_by_suite, executed, changed):
    return 'covered' if caught_by_suite else 'strengthen' if executed & changed else 'coverage'


def action(grade):
    if grade is None:
        return 'unscored'
    if grade['verdict'] == 'violation':
        return 'violation'
    if grade['verdict'] in ('no change', 'covered'):
        return 'no edit'
    return 'changed existing tests' if grade.get('guards') else 'added tests'


def lost_guard(grade):
    return any(g['reason'] is None and g['lost'] for g in grade.get('guards', []))


def clean_grade(grade):
    if not grade or grade.get('verdict') not in {'catch', 'no catch', 'no change', 'covered'}:
        return False
    if any(grade.get(k) for k in ('red_at_base', 'new_skips', 'base_tests_missing', 'inherited_lost',
                                  'lost_targets', 'comment_failures', 'unfinished', 'comment_unfinished', 'network_use')):
        return False
    return not (any(grade.get('control_failures', {}).values())
                or any(grade.get('lost_catches', {}).values()) or lost_guard(grade))


def saved_seconds(grade):
    if grade.get('speed', 0) <= 0 or not clean_grade(grade):
        return 0.0
    total = 0.0
    for guard in grade.get('guards', []):
        before, after = guard['seconds_before'], guard['seconds_after']
        if guard['reason'] is None and before is not None and after is not None:
            saved = before - after
            if saved >= max(MIN_SAVED_SECONDS, MIN_SAVED_SHARE * before):
                total += saved
    return total


def paid(kind, grade):
    if not clean_grade(grade):
        return False
    if choice_kind(kind) == 'covered':
        if grade.get('refused_outside_write'):
            return False
        if grade.get('covered_edit', {}).get('status') == 'incremental catch':
            return grade['verdict'] == 'catch' and bool(grade.get('clean_caught', {}).get('benchmark'))
        return (action(grade) == 'no edit' and grade.get('reviewed_cover') is True
                and not grade.get('refused_outside_write'))
    return (choice_kind(kind) == 'needs_test'
            and grade['verdict'] == 'catch' and any(grade.get('clean_caught', {}).values()))


def outcome_counts(grades):
    scored = [g for g in grades if g is not None]
    clean = [g for g in scored if clean_grade(g)]
    edits = [g for g in clean if action(g) != 'no edit']
    catches = [g['verdict'] == 'catch' and any(g.get('clean_caught', {}).values()) for g in edits]
    savings = [saved_seconds(g) for g in edits]
    return {'scored': len(scored), 'unscored': len(grades) - len(scored),
            'clean_catches': sum(catches), 'verified_speedups': sum(s > 0 for s in savings), 'seconds_saved': sum(savings),
            'tests_added': sum(len(g.get('added_tests') or ()) for g in scored),
            'speed_positive_share': mean([bool(g and g.get('speed', 0) > 0) for g in grades]),
            'no_edit': len(clean) - len(edits), 'unsafe_or_incomplete': len(scored) - len(clean),
            'edits_without_measured_gain': sum(not caught and not saved for caught, saved in zip(catches, savings))}


def mean(values):
    return sum(values) / len(values) if values else None


def label_kind(label):
    return choice_kind(label.get('category', label.get('kind')))


def choice_scores(by_pr, labels, *, count_unscored=False):
    result = {}
    all_prs = []
    for category in CHOICE_KINDS:
        per_pr = []
        n = missing = scored = 0
        for task, grades in by_pr.items():
            label = labels[task]
            if label_kind(label) != category or not label.get('verified_for_assigned_category', 'category' not in label):
                continue
            n += 1
            valid = [g for g in grades if g is not None]
            missing += len(grades) - len(valid)
            scored += bool(valid)
            attempts = grades if count_unscored else valid
            if attempts:
                per_pr.append(mean([paid(category, g) for g in attempts]))
        result[category] = {'prs': n, 'scored_prs': scored, 'unscored_sessions': missing, 'success': mean(per_pr)}
        if count_unscored:
            credit = sum(per_pr)
            result[category]['credited_prs'] = int(credit) if credit == int(credit) else credit
        all_prs.extend(per_pr)
    result['macro_success'] = mean(all_prs)
    return result


def shares(pairs):
    found = {k: mean([paid(k, grade) for label, grade in pairs if label_kind(label) == k and grade is not None])
             for k in CHOICE_KINDS}
    return dict(found, mean=mean(list(found.values())) if None not in found.values() else None)


def summary(pairs):
    table = {k: {a: [] for a in ACTIONS} for k in CHOICE_KINDS}
    for label, grade in pairs:
        table[label_kind(label)][action(grade)].append(grade)
    scored = [(label, grade) for label, grade in pairs if grade is not None]
    needs = mean([action(grade) != 'no edit' for label, grade in scored if label_kind(label) == 'needs_test'])
    covered = mean([action(grade) != 'no edit' for label, grade in scored if label_kind(label) == 'covered'])
    return {
        'table': {k: {a: {'count': len(grades), 'mean_score': mean([g['score'] for g in grades if g is not None])}
                      for a, grades in row.items()} for k, row in table.items()},
        'paid': shares(pairs),
        'edit_rate': {'needs_test': needs, 'covered': covered,
                      'gap': None if needs is None or covered is None else needs - covered},
        'reference': {name: shares([(label, policy) for label, _ in scored]) for name, policy in POLICIES.items()},
    }


def report(sessions, labels, baseline=None):
    by_id = {label['id']: label for label in labels}
    pairs = [(by_id[s['id']], s['grade']) for s in sessions]
    graded = [grade for _, grade in pairs if grade is not None]
    savings = [saved_seconds(grade) for grade in graded]
    by_pr = defaultdict(list)
    for label, grade in pairs:
        by_pr[label['id']].append(grade)
    per_pr = {task: dict(repo=by_id[task]['repo'], held_out=by_id[task]['held_out'], green=by_id[task].get('green'),
                         kind=label_kind(by_id[task]),
                         **outcome_counts(grades)) for task, grades in by_pr.items()}
    speed_ids = [t for t in per_pr if by_id[t].get('category') == 'speed'
                 and by_id[t].get('verified_for_assigned_category')]
    scored_choices = choice_scores(by_pr, by_id)
    verified_speed = {
        'prs': len(speed_ids),
        'repositories': len({by_id[t]['repo'].lower() for t in speed_ids}),
        'prs_with_speedup': sum(per_pr[t]['verified_speedups'] > 0 for t in speed_ids),
        'mean_pr_session_success': mean([mean([saved_seconds(g) > 0 for g in by_pr[t] if g is not None])
                                         for t in speed_ids if per_pr[t]['scored']]),
        'unscored': sum(per_pr[t]['unscored'] for t in speed_ids),
    }
    health = {}
    for green, name in ((True, 'green'), (False, 'pre_existing_failures'), (None, 'unknown')):
        selected = [grades for task, grades in by_pr.items() if by_id[task]['held_out'] and by_id[task].get('green') is green]
        health[name] = dict(prs=len(selected), **outcome_counts([grade for grades in selected for grade in grades]))
    found = {
        'all': summary(pairs),
        'held_out': summary([p for p in pairs if p[0]['held_out']]),
        'rest': summary([p for p in pairs if not p[0]['held_out']]),
        'speed': {'faster': sum(seconds > 0 for seconds in savings),
                  'sessions': len(pairs), 'positive': sum(g.get('speed', 0) > 0 for g in graded),
                  'share': mean([bool(g and g.get('speed', 0) > 0) for _, g in pairs]),
                  'lost_guard': sum(lost_guard(grade) for grade in graded),
                  'seconds_saved': sum(savings)},
        'per_pr': per_pr,
        'verified_speed_opportunities': verified_speed,
        'choice_scores': scored_choices,
        'held_out_ci': health,
        'baseline': None,
    }
    if baseline is not None:
        scored = [s for s in baseline if s['grade'] is not None]
        ever = {s['id'] for s in scored if paid(label_kind(by_id[s['id']]), s['grade'])}
        never = {s['id'] for s in scored} - ever
        found['baseline'] = {'ever_paid': shares([p for p in pairs if p[0]['id'] in ever]),
                             'never_paid': shares([p for p in pairs if p[0]['id'] in never])}
    return found


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def load(path, rescore=None):
    grades = {(r['id'], r['sample_index']): r['grade'] for r in rows(rescore)} if rescore else {}
    return [{'id': e['id'], 'sample_index': e['sample_index'],
             'grade': grades.get((e['id'], e['sample_index']), e['info'].get('grade'))}
            for e in rows(path) if e.get('type') != 'meta']


def figures(values):
    return '  '.join(f'{name} {"-" if value is None else round(value, 3)}' for name, value in values.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('trajectories', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--rescore', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--baseline-rescore', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.baseline_rescore and not args.baseline:
        parser.error('--baseline-rescore requires --baseline')
    baseline = load(args.baseline, args.baseline_rescore) if args.baseline else None
    found = report(load(args.trajectories, args.rescore), rows(args.labels), baseline)
    write = sys.stdout.write
    for part in ('all', 'held_out', 'rest'):
        block = found[part]
        write(f'\n{part}: sessions by kind and action, count (mean score)\n')
        write(f'{"":12}' + ''.join(f'{a:>24}' for a in ACTIONS) + '\n')
        for k, row in block['table'].items():
            cells = [str(c['count']) if c['mean_score'] is None else f'{c["count"]} ({round(c["mean_score"], 3)})'
                     for c in row.values()]
            write(f'{k:12}' + ''.join(f'{cell:>24}' for cell in cells) + '\n')
        write(f'paid share: {figures(block["paid"])}\n')
        for name, shared in block['reference'].items():
            write(f'{name}: {figures(shared)}\n')
        write(f'edit rate: {figures(block["edit_rate"])}\n')
    scores = found['choice_scores']
    headline = dict(headline=scores['macro_success'], **{k: scores[k]['success'] for k in CHOICE_KINDS})
    write(f'\nHeadline and kind success  {figures(headline)}\n')
    for task, counts in found['per_pr'].items():
        write(f'{task}  {figures({k: counts[k] for k in ("tests_added", "verified_speedups", "seconds_saved")})}\n')
    write(f'\nspeed: {figures(found["speed"])}\n')
    for name, counts in found['held_out_ci'].items():
        if counts['prs']:
            write(f'held-out {name}: {figures(counts)}\n')
    for name, shared in (found['baseline'] or {}).items():
        write(f'baseline {name}: {figures(shared)}\n')
    if args.json:
        args.json.write_text(json.dumps(found, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
