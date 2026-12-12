import hashlib
import json
from importlib import import_module

import pytest


def test_gemma_consumes_the_same_preconversion_rows_as_gptoss(tmp_path):
    pytest.importorskip('modal')
    shared_rows = import_module('ci_maintainer.gemma_sft_modal').shared_rows

    filled = tmp_path / 'filled'
    filled.mkdir()
    file = filled / 'dataset_dict.json'
    file.write_bytes(b'{"splits":["train","test"]}')
    expected = hashlib.sha256(f'dataset_dict.json {hashlib.sha256(file.read_bytes()).hexdigest()}\n'.encode()).hexdigest()
    run = tmp_path / 'runs'
    run.mkdir()
    (run / 'convert.json').write_text(json.dumps({'source': '/tasks/filled', 'source_sha256': expected}))
    assert shared_rows(tmp_path) == (filled, expected)
    file.write_bytes(b'{"splits":["other"]}')
    with pytest.raises(ValueError, match='differ'):
        shared_rows(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
