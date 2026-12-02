import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_URL = 'https://api.tokenfactory.nebius.com/v1'
MODEL = 'openai/gpt-oss-120b'
KEY = 'NEBIUS_API_KEY'
MINABLE = ('task ready', 'lead: the suite misses the break, caller needed', 'lead: the suite catches the break', 'the label did not reproduce')
CASE_SECONDS = 3 * 3600
LIBRARY_SECONDS = 100 * 60
CONVERT_SHARE = 0.45
AT_ONCE = 3


def log(*words):
    print(time.strftime('%H:%M:%S'), *words, flush=True)


def lines(path):
    return path.read_text(encoding='utf-8').splitlines() if path.exists() else []


def convert(cases, out, case_id):
    with open(out / 'logs' / f'convert-{case_id}.log', 'w', encoding='utf-8') as output:
        try:
            subprocess.run([sys.executable, HERE / 'convert_case.py', cases, out / 'cases', case_id], stdout=output, stderr=subprocess.STDOUT, timeout=CASE_SECONDS)
        except subprocess.TimeoutExpired:
            output.write(f'\nstopped after {CASE_SECONDS} seconds\n')
    status = out / 'cases' / case_id / 'status.json'
    log('converted', case_id, '|', json.loads(status.read_text(encoding='utf-8'))['status'][:150] if status.exists() else 'no status, see its log')


def converted(out):
    best = {}
    for path in sorted((out / 'cases').glob('*/status.json')):
        status = json.loads(path.read_text(encoding='utf-8'))
        if status['status'] in MINABLE and status.get('whole') and (path.parent / 'env').exists():
            rank = (status['status'] != 'task ready', status['base_seconds'])
            if status['package'] not in best or rank < best[status['package']][0]:
                best[status['package']] = (rank, path.parent)
    return [folder for _, folder in sorted(best.values())]


def mine(folder, out, jobs, deadline):
    if time.time() > deadline - 600:
        return log('not mined, out of time:', folder.name)
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    target = out / 'mine' / folder.name
    with open(out / 'logs' / f'mine-{folder.name}.log', 'a', encoding='utf-8') as output:
        if not (folder / 'env').exists():
            subprocess.run(['bash', folder / 'build_env.sh', folder / 'env'], stdout=output, stderr=subprocess.STDOUT)
        command = [sys.executable, HERE / 'mine_breaks.py', folder, folder / 'env', target, '--base-url', BASE_URL, '--model', MODEL, '--api-key-env', KEY,
                   '--jobs', str(jobs), '--caller-timeout', '300', '--suite-timeout', '3600', '--max-pairs', '200', '--max-harmless', '40', '--', *status['suite']]
        try:
            subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=max(60, min(LIBRARY_SECONDS, deadline - time.time())))
        except subprocess.TimeoutExpired:
            output.write('\nstopped at its time cap\n')
    log('mined', folder.name, '| accepted', len(lines(target / 'accepted.jsonl')), 'rejected', len(lines(target / 'rejected.jsonl')))


def mine_all(folders, out, deadline):
    jobs = max(2, os.cpu_count() // 6)
    with concurrent.futures.ThreadPoolExecutor(AT_ONCE) as pool:
        futures = [pool.submit(mine, folder, out, jobs, deadline) for folder in folders]
    for folder, future in zip(folders, futures):
        if future.exception():
            log('mining failed', folder.name, repr(future.exception()))


def main():
    hours, label = float(sys.argv[1]), sys.argv[2]
    share = [int(x) for x in sys.argv[3:5]]
    start = time.time()
    deadline = start + hours * 3600
    out = ROOT / 'out'
    for name in ('cases', 'logs', 'mine'):
        (out / name).mkdir(parents=True, exist_ok=True)
    for line in lines(ROOT / 'key.env'):
        if '=' in line:
            name, value = line.strip().split('=', 1)
            os.environ[name] = value.strip('"\'')
    if not os.environ.get(KEY):
        sys.exit(f'STOP: {KEY} is not set. Put a line {KEY}=... in key.env next to ci_maintainer/ and start again.')
    urllib.request.urlopen(urllib.request.Request(BASE_URL + '/models', headers={'Authorization': 'Bearer ' + os.environ[KEY]}), timeout=60).read()
    if not shutil.which('uv'):
        subprocess.run('curl -LsSf https://astral.sh/uv/install.sh | sh', shell=True, check=True)
        os.environ['PATH'] = f'{Path.home() / ".local" / "bin"}{os.pathsep}{os.environ["PATH"]}'
    log('node', label, 'started |', os.cpu_count(), 'cpus |', hours, 'hours')

    ready = sorted(p.parent for p in (ROOT / 'ready').glob('*/status.json')) if 'ready' in sys.argv[5:] else []
    log('mining', len(ready), 'ready libraries')
    mine_all(ready, out, deadline)

    if share:
        cases = HERE / 'tasks' / 'training-cases.jsonl'
        left_out = set(lines(HERE / 'tasks' / 'left-out.txt'))
        ids = [json.loads(line)['id'] for line in lines(cases)]
        mine_ids = [i for n, i in enumerate(sorted(i for i in ids if i not in left_out)) if n % share[1] == share[0] and not (out / 'cases' / i).exists()]
        log('converting', len(mine_ids), 'cases')
        pool = concurrent.futures.ThreadPoolExecutor(max(2, os.cpu_count() // 4))
        futures = [pool.submit(convert, cases, out, case_id) for case_id in mine_ids]
        concurrent.futures.wait(futures, timeout=(deadline - time.time()) * CONVERT_SHARE)
        log('conversion time is up or all cases are done; not started:', sum(f.cancel() for f in futures))
        folders = converted(out)
        log('mining', len(folders), 'converted libraries')
        mine_all(folders, out, deadline)
        pool.shutdown(wait=False)

    archive = ROOT / f'results-{label}.tgz'
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(out, arcname=f'results-{label}', filter=lambda info: None if Path(info.name).parts[3:4] in (('env',), ('work',)) else info)
    log('NODE DONE |', archive, round(archive.stat().st_size / 1e6), 'MB |', round((time.time() - start) / 3600, 1), 'hours')
    os._exit(0)


if __name__ == '__main__':
    main()
