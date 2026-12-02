import sys
from pathlib import Path

import convert_case as cc

for task in sorted(p for p in Path(sys.argv[1]).resolve().iterdir() if p.is_dir()):
    if not (task / 'env' / 'bin' / 'python').exists():
        cc.rebuild(task, task / 'env', (task / '.python-version').read_text(encoding='utf-8').strip())
        print('built', task.name, flush=True)
