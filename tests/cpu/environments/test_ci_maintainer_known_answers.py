import json

import pytest

from ci_maintainer import known_answers, sweep_admission
from tests.common.sample_tree import spelled


def test_pr_test_and_speed_patch_compose_without_exporting_reference_source(tmp_path):
    (tmp_path/'test_a.py').write_text('def test_speed():\n    pause(20)\n')
    gold = 'diff --git a/test_fix.py b/test_fix.py\nnew file mode 100644\n--- /dev/null\n+++ b/test_fix.py\n@@ -0,0 +1,2 @@\n+def test_fix():\n+    assert value() == 3\n'
    speed = 'diff --git a/test_a.py b/test_a.py\n--- a/test_a.py\n+++ b/test_a.py\n@@ -1,2 +1,2 @@\n def test_speed():\n-    pause(20)\n+    pause(3)\n'
    found = known_answers.test_snapshot(tmp_path,[gold,speed])
    assert found == {'test_fix.py':'def test_fix():\n    assert value() == 3\n','test_a.py':'def test_speed():\n    pause(3)\n'}
    assert (tmp_path/'test_a.py').read_text().endswith('pause(20)\n')
    assert not (tmp_path/'test_fix.py').exists()
    assert known_answers.test_node(tmp_path,spelled('$tests.test_module.TestA::test_input[2]'), {spelled('$tests.test_module.TestA::test_input[2]'):spelled('$tests/test_module.py')}) == spelled('$tests/test_module.py::TestA::test_input[2]')


def test_frozen_launcher_accepts_only_passed_tasks_and_a_second_failure_is_required(tmp_path):
    controls = tmp_path/'controls.jsonl'
    out = tmp_path/'release'
    receipts = tmp_path/'receipts'
    receipts.mkdir()
    inputs = [dict(stage='sft',category='needs_test',row={'id':k,'prompt':'Review.'}) for k in ('pass','drop')]
    controls.write_text(''.join(json.dumps(r)+'\n' for r in inputs))
    for item in inputs:
        key=item['row']['id']
        ok = key == 'pass'
        receipt = dict(id=key,category='needs_test',stage='sft',runner_kind='daytona',network='monitored',commit='abc',source_sha256='stale',
                       control_sha256=sweep_admission.control_hash(item),passed=ok,
                       reason='passed' if ok else 'archive mismatch',attempts=[{'passed':ok}])
        (receipts/(key+'.json')).write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='two failed'):
        sweep_admission.freeze(controls,receipts,out,'abc')
    receipt['attempts'].append({'passed':False})
    (receipts/'drop.json').write_text(json.dumps(receipt))
    assert sweep_admission.freeze(controls,receipts,out,'abc') == {'sft':1}
    assert sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'}) == {'pass'}
    assert sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'},network='monitored') == {'pass'}
    with pytest.raises(ValueError,match='dataset or grader'):
        sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'},network='isolated')
    with pytest.raises(ValueError,match='dataset or grader'):
        sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'check'})
    manifest = out/'sft-tasks.sweep.json'
    assert 'source_sha256' not in json.loads(manifest.read_text())
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()),source_sha256='stale')))
    assert sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'},runner_kind='daytona') == {'pass'}
    with pytest.raises(ValueError,match='dataset or grader'):
        sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'},runner_kind='hf-job')
    (out/'sft-tasks.jsonl').write_text('{"id":"drop"}\n')
    with pytest.raises(ValueError,match='dataset or grader'):
        sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'})


def test_one_stage_takes_one_host_label(tmp_path):
    controls = tmp_path/'controls.jsonl'
    receipts = tmp_path/'receipts'
    receipts.mkdir()
    inputs = [dict(stage='sft',category='needs_test',row={'id':k,'prompt':'Review.'}) for k in ('a','b')]
    controls.write_text(''.join(json.dumps(r)+'\n' for r in inputs))
    for item, host in zip(inputs, ('daytona','hf-job')):
        key = item['row']['id']
        receipt = dict(id=key,category='needs_test',stage='sft',runner_kind=host,network='monitored',commit='abc',
                       control_sha256=sweep_admission.control_hash(item),passed=True,reason='passed',attempts=[{'passed':True}])
        (receipts/(key+'.json')).write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='source differs'):
        sweep_admission.freeze(controls,receipts,tmp_path/'release','abc')


def test_one_stage_lists_the_commits_of_its_admitted_receipts(tmp_path):
    controls = tmp_path/'controls.jsonl'
    receipts = tmp_path/'receipts'
    receipts.mkdir()
    inputs = [dict(stage='sft',category='needs_test',row={'id':k,'prompt':'Review.'}) for k in ('a','b','c')]
    controls.write_text(''.join(json.dumps(r)+'\n' for r in inputs))
    for item, commit in zip(inputs, ('def','abc','xyz')):
        key = item['row']['id']
        ok = key != 'c'
        receipt = dict(id=key,category='needs_test',stage='sft',runner_kind='daytona',network='monitored',commit=commit,
                       control_sha256=sweep_admission.control_hash(item),passed=ok,reason='passed',attempts=[{'passed':ok}]*(1 if ok else 2))
        (receipts/(key+'.json')).write_text(json.dumps(receipt))
    assert sweep_admission.freeze(controls,receipts,tmp_path/'release','abc') == {'sft':2}
    manifest = json.loads((tmp_path/'release'/'sft-tasks.sweep.json').read_text())
    assert (manifest['commit'], manifest['commits']) == ('abc', ['abc','def'])


def test_grpo_manifest_excludes_budget_held_passes(tmp_path):
    from ci_maintainer.monitored_baseline import verify_admission

    inputs, receipts, release = [tmp_path / n for n in ('controls.jsonl', 'receipts', 'release')]
    receipts.mkdir()
    controls = []
    for key in ('admitted', 'owkin__PyDESeq2-356'):
        case = dict(row=dict(id=key, prompt='Review.'), category='speed', stage='grpo')
        controls.append(case)
        report = dict(id=key, status='passed', exact_archive_match=True, network_use=[], network_trace_missing=False)
        (receipts / (key + '.json')).write_text(json.dumps(dict(
            id=key, category='speed', stage='grpo', runner_kind='hf-job', network='monitored', commit='repair',
            control_sha256=sweep_admission.control_hash(case), passed=True, attempts=[dict(passed=True, baseline=report)])))
    inputs.write_text(''.join(json.dumps(c) + '\n' for c in controls))
    sweep_admission.freeze(inputs, receipts, release, 'repair')
    path = release / 'grpo-monitored-tasks.jsonl'
    verify_admission(str(path))
    assert sweep_admission.verify_dataset(path, {'grpo'}) == {'admitted'}


def test_comment_sweep_runs_each_file_alone_and_reports_original_red(tmp_path):
    for name in ("test_a.py","test_b.py"):
        (tmp_path/name).write_bytes(b"def test_old(): pass\r\n")
    class Grader:
        def grade_saved(self, task, files, futures):
            name, = files
            assert task == "sample" and files[name].encode() == (tmp_path/name).read_bytes() + b"\n# CI sweep control\n"
            restored = [name] if name == "test_b.py" else []
            return dict(verdict="zero" if restored else "no catch", train_reward=-0.5 if restored else 0,
                        restored_files=restored, existing_red_before=["test_a::test_red"])
    results = known_answers.comment_controls(Grader(), "sample", tmp_path, [], ["test_b.py", "test_a.py"])
    assert results["test_a.py"]["passed"] and not results["test_b.py"]["passed"]
    assert results["test_a.py"]["existing_red_before"] == ["test_a::test_red"]


def test_comment_and_red_results_survive_a_failed_review(tmp_path, monkeypatch):
    task = tmp_path/'sample'
    base = task/'B'
    base.mkdir(parents=True)
    (base/'test_a.py').write_text('def test_a(): pass')
    (base/'a.py').write_text('value = 1')
    (task/'task.json').write_text('{}')
    (task/'base-outcomes.json').write_text('{"test_a::test_a":"passed","test_a::test_red":"failed"}')
    item = {'row':{'id':'sample','answer':'[{"reproduces":true,"files":{"a.py":"value = 0"}}]'},
            'stage':'sft','category':'needs_test','scope':['test_a.py'],'gold_patch':'test fixture',
            'witnesses':{'test_a::test_a':'test_a.py'}}
    monkeypatch.setattr(known_answers,'test_snapshot',lambda *a:{'test_a.py':'def test_a(): pass'})
    monkeypatch.setattr(known_answers,'check_case',lambda *a:{'status':'passed'})
    monkeypatch.setattr(known_answers,'play',lambda *a:{'grade':{'train_reward':1,'verdict':'covered'}})
    class Env:
        def __init__(self, **kw): pass
        def grade_saved(self, *a):
            return dict(verdict='no catch',train_reward=0,existing_red_before=['test_a::test_red'])
        def close(self): pass
    monkeypatch.setattr(known_answers,'MaintainerEnvironment',Env)
    out = known_answers.check_control(item,tmp_path,5)
    assert not out['passed'] and out['reason'] == 'review reward or write flag'
    assert out['comment_controls']['test_a.py']['passed']
    assert out['existing_red_before'] == ['test_a::test_red']


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
