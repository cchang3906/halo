import json

import pytest

from ci_maintainer import known_answers, sweep_admission


def test_pr_test_and_speed_patch_compose_without_exporting_reference_source(tmp_path):
    (tmp_path/'test_a.py').write_text('def test_speed():\n    pause(20)\n')
    gold = 'diff --git a/test_fix.py b/test_fix.py\nnew file mode 100644\n--- /dev/null\n+++ b/test_fix.py\n@@ -0,0 +1,2 @@\n+def test_fix():\n+    assert value() == 3\n'
    speed = 'diff --git a/test_a.py b/test_a.py\n--- a/test_a.py\n+++ b/test_a.py\n@@ -1,2 +1,2 @@\n def test_speed():\n-    pause(20)\n+    pause(3)\n'
    found = known_answers.test_snapshot(tmp_path,[gold,speed])
    assert found == {'test_fix.py':'def test_fix():\n    assert value() == 3\n','test_a.py':'def test_speed():\n    pause(3)\n'}
    assert (tmp_path/'test_a.py').read_text().endswith('pause(20)\n')
    assert not (tmp_path/'test_fix.py').exists()
    assert known_answers.test_node(tmp_path,'tests.test_module.TestA::test_input[2]', {'tests.test_module.TestA::test_input[2]':'tests/test_module.py'}) == 'tests/test_module.py::TestA::test_input[2]'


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
        receipt = dict(id=key,category='needs_test',stage='sft',runner_kind='azure-cpu',commit='abc',source_sha256=sweep_admission.source_hashes(),
                       control_sha256=sweep_admission.control_hash(item),passed=ok,
                       reason='passed' if ok else 'archive mismatch',attempts=[{'passed':ok}])
        (receipts/(key+'.json')).write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='two failed'):
        sweep_admission.freeze(controls,receipts,out,'abc')
    receipt['attempts'].append({'passed':False})
    (receipts/'drop.json').write_text(json.dumps(receipt))
    assert sweep_admission.freeze(controls,receipts,out,'abc') == {'sft':1}
    assert sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'}) == {'pass'}
    with pytest.raises(ValueError,match='dataset or grader'):
        sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'check'})
    (out/'sft-tasks.jsonl').write_text('{"id":"drop"}\n')
    with pytest.raises(ValueError,match='dataset or grader'):
        sweep_admission.verify_dataset(out/'sft-tasks.jsonl',{'sft'})
