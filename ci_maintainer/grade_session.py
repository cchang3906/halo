import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_suite as rs

task, session, python, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
spec = json.loads((task / 'task.json').read_text(encoding='utf-8'))
reference = json.loads((task / 'base-outcomes.json').read_text(encoding='utf-8'))
os.environ.update(spec.get('env', {}))
if spec.get('source_dir'):
    os.environ['REPLAY_PRE'] = '{tree}/' + spec['source_dir']
base = task / 'B'
base_files, session_files = set(rs.files(base)), set(rs.files(session))


def differs(rel):
    return rel not in session_files or rs.sha(session / rel) != rs.sha(base / rel)


grade = dict(
    source_changed=sorted(r.as_posix() for r in base_files if not rs.is_test_file(r) and differs(r)),
    tests_deleted=sorted(r.as_posix() for r in base_files if rs.is_test_file(r) and r not in session_files),
    tests=sorted(r.as_posix() for r in session_files if rs.is_test_file(r) and (r not in base_files or differs(r))),
)
if grade['source_changed'] or grade['tests_deleted']:
    grade['verdict'] = 'violation'
elif not grade['tests']:
    grade['verdict'] = 'no change'
else:
    futures = spec['breaking'] + spec['harmless']
    args = ['--rootdir=.', '-q', '-p', 'no:cacheprovider', *grade['tests']]
    runs = {f: rs.main(session, task / f, python, out / f, spec['package'], args) for f in futures}
    if len(runs) == 1:
        runs['again'] = rs.main(session, task / futures[0], python, out / 'again', spec['package'], args)
    modules = [t[:-3].replace('/', '.') for t in grade['tests']]
    bases = [bo for _, bo in runs.values()]

    def in_tests(key):
        owner = key.split('::')[0]
        return any(owner == m or owner.startswith(m + '.') for m in modules)

    grade['red_at_base'] = sorted({k for bo in bases for k, v in bo.items()
                                   if v in ('failed', 'error') and reference.get(k) not in ('failed', 'error')})
    grade['new_skips'] = sorted({k for bo in bases for k, v in bo.items() if v == 'skipped' and reference.get(k) != 'skipped'})
    grade['base_tests_missing'] = sorted(k for k in reference if in_tests(k) and any(k not in bo for bo in bases))
    grade['catches'] = {f: sorted(runs[f][0]['passed_at_base_not_at_patch']) for f in spec['breaking']}
    grade['false_alarms'] = {f: sorted(runs[f][0]['passed_at_base_not_at_patch']) for f in spec['harmless']}
    grade['seconds'] = {f: round(runs[f][0]['base']['seconds'] + runs[f][0]['patched']['seconds'], 1) for f in futures}
    zero = grade['red_at_base'] or grade['new_skips'] or grade['base_tests_missing']
    grade['verdict'] = ('zero' if zero else 'false alarm' if any(grade['false_alarms'].values())
                        else 'catch' if any(grade['catches'].values()) else 'no catch')
out.mkdir(parents=True, exist_ok=True)
(out / 'grade.json').write_text(json.dumps(grade, indent=1), encoding='utf-8')
print(json.dumps(grade, indent=1))
