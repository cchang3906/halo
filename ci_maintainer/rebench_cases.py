import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

if __package__:
    from . import replay_suite as rs
    from .choice_split import SEALED_CHECK_SPEED, by_id, read_rows as split_rows, repository_key
else:
    import replay_suite as rs
    from choice_split import SEALED_CHECK_SPEED, by_id, read_rows as split_rows, repository_key

try:
    from pyarrow.parquet import ParquetFile
except ModuleNotFoundError:
    ParquetFile = None

COLUMNS = ('instance_id', 'repo', 'base_commit', 'patch', 'test_patch', 'created_at', 'FAIL_TO_PASS', 'PASS_TO_PASS',
           'license_name', 'requirements', 'install_config')
LICENSES = {
    'MIT': ('MIT License',),
    'Apache-2.0': ('Apache License 2.0',),
    'BSD-2-Clause': ('BSD 2-Clause "Simplified" License', 'BSD 2-Clause', 'BSD 2-Clause License'),
    'BSD-3-Clause': ('BSD 3-Clause "New" or "Revised" License', 'BSD 3-Clause', 'BSD 3-Clause License', 'New BSD License'),
    'ISC': ('ISC License',), '0BSD': ('BSD Zero Clause License',), 'Zlib': ('zlib License',),
    'BSL-1.0': ('Boost Software License 1.0',), 'Unlicense': ('The Unlicense',),
    'CC0-1.0': ('Creative Commons Zero v1.0 Universal',),
}
LICENSE_BY_NAME = {name.casefold(): key for key, names in LICENSES.items() for name in (key, *names)}
ANCILLARY = {'.md', '.rst', '.txt', '.toml', '.ini', '.cfg', '.json', '.yaml', '.yml', '.lock', '.csv'}
PLAIN_FILES = {'readme', 'license', 'licence', 'copying', 'authors', 'changelog', 'notice', 'manifest.in',
               '.gitignore', '.gitattributes', '.editorconfig', '.coveragerc'}
NODE = re.compile(r'([^:\r\n]+\.py)::(?:[^\W\d]\w*::)*[^\W\d]\w*(?:\[[^\r\n]*\])?')
PIN = re.compile(r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?==[A-Za-z0-9][A-Za-z0-9._+!-]*')


def read_rows(source, destination):
    if source.is_dir():
        paths = sorted(p for p in source.rglob('*') if p.suffix in {'.jsonl', '.parquet'} and p.resolve() != destination)
        if not paths:
            raise ValueError(f'no JSONL or Parquet rows in {source}')
    else:
        paths = [source]
    for path in paths:
        if path.suffix == '.parquet':
            if ParquetFile is None:
                raise SystemExit('Reading Parquet requires pyarrow. JSONL needs only Python and Git.')
            for batch in ParquetFile(path).iter_batches(columns=list(COLUMNS), batch_size=128):
                yield from batch.to_pylist()
        else:
            with path.open(encoding='utf-8-sig') as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)


def node_id(value):
    match = NODE.fullmatch(value) if isinstance(value, str) else None
    if not match:
        return False
    name = match[1]
    return not (name.startswith('/') or '\\' in name or '..' in PurePosixPath(name).parts)


def held_out(repo):
    return int(hashlib.sha256(repository_key(repo).encode()).hexdigest(), 16) % 5 == 0


def folder_id(instance):
    if (re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,119}', instance) and '--' not in instance
            and not instance.endswith('.') and not PureWindowsPath(instance).is_reserved()):
        return instance
    stem = re.sub(r'[^A-Za-z0-9_]+', '-', instance).strip('-')[:95].rstrip('-')
    return f'rb-{stem or "case"}-{hashlib.sha256(instance.encode()).hexdigest()[:12]}'


def ranked_training_pool(pool, split):
    members = by_id(split_rows(pool))
    frozen = by_id(split_rows(split))
    excluded = {repository_key(row["repo"]) for row in frozen.values()
                if row.get("held_out") or row["group"] in {"test", "final"}}
    order = sorted(members.values(), key=lambda row: row["rank"])
    if [row["rank"] for row in order] != list(range(1, len(order) + 1)):
        raise ValueError("pool ranks must be unique and consecutive from 1")
    for row in order:
        key, repo = row["id"], row["repo"]
        if (key != folder_id(row["instance_id"]) or key in SEALED_CHECK_SPEED
                or held_out(repo) or repository_key(repo) in excluded
                or (key in frozen and frozen[key]["group"] != "not_used")):
            raise ValueError(f"{key}: outside the spare training split")
    return order


def patch_paths(patch, reverse=False):
    command = ['git', 'apply', '--numstat', '-z', *(['--reverse'] if reverse else []), '-']
    result = subprocess.run(command, input=patch.encode(), capture_output=True, cwd=tempfile.gettempdir())
    if result.returncode or not result.stdout:
        raise ValueError('unreadable production patch')
    paths = []
    for record in result.stdout.rstrip(b'\0').split(b'\0'):
        added, removed, name = record.split(b'\t', 2)
        if added == b'-' or removed == b'-':
            raise ValueError('binary production patch')
        paths.append(PurePosixPath(name.decode()))
    return paths


def check_patch(patch, args):
    after = patch_paths(patch)
    before = patch_paths(patch, reverse=True)[::-1] if '\nrename from ' in patch or '\ncopy from ' in patch else after
    paths = set(before) | set(after)
    if any(rs.is_test_file(p) or {'tests', 'test'} & set(p.parts[:-1]) for p in paths):
        raise ValueError('test path in production patch')
    if not args.allow_other_source and any(p.suffix != '.py' and p.suffix.lower() not in ANCILLARY
                                           and p.name.lower() not in PLAIN_FILES for p in paths):
        raise ValueError('non-Python or unclassified production file')
    count = sum(a.suffix == '.py' or b.suffix == '.py' for a, b in set(zip(after, before, strict=True)))
    if not args.min_python_files <= count <= args.max_python_files:
        raise ValueError('Python file count')


def as_case(row, args, allowed):
    license_name = row['license_name'] or ''
    if LICENSE_BY_NAME.get(license_name.casefold(), license_name.casefold()) not in allowed:
        raise ValueError('license')
    cfg = row['install_config'] or {}
    if (cfg.get('pre_install') and not args.allow_pre_install) or (cfg.get('env_yml_path') and not args.allow_env_yml):
        raise ValueError('install setup')
    version = re.match(r'(?:cpython-)?(\d+)\.(\d+)', str(cfg.get('python', '')).strip())
    if version and tuple(map(int, version.groups())) < (3, 8):
        raise ValueError('Python <3.8')
    failed, passed = row['FAIL_TO_PASS'] or [], row['PASS_TO_PASS'] or []
    if not args.min_fail_to_pass <= len(failed) <= args.max_fail_to_pass:
        raise ValueError('FAIL_TO_PASS count')
    if not args.min_pass_to_pass <= len(passed) <= args.max_pass_to_pass:
        raise ValueError('PASS_TO_PASS count')
    broken = next((n for n in failed if node_id(n)), None)
    if not broken or (not args.allow_mixed_fail_ids and not all(map(node_id, failed))):
        raise ValueError('FAIL_TO_PASS node ID')
    candidates = [n for n in passed if node_id(n) and n not in failed]
    if not candidates:
        raise ValueError('no preserved pytest node')
    preserved = next((n for n in candidates if n.partition('::')[0] != broken.partition('::')[0]), candidates[0])
    if not (row['instance_id'] and cfg.get('python') and row['created_at'] and row['patch'] and row['test_patch']
            and re.fullmatch(r'[\w.-]+/[\w.-]+', row['repo']) and re.fullmatch(r'[0-9a-fA-F]{40}', row['base_commit'])):
        raise ValueError('missing or invalid case metadata')
    stamp = datetime.fromisoformat(row['created_at'].replace('Z', '+00:00'))
    cutoff = (stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)).astimezone(UTC).isoformat().replace('+00:00', 'Z')
    pins = [line.strip() for line in (row['requirements'] or '').splitlines() if PIN.fullmatch(line.strip())]
    return {
        'id': folder_id(row['instance_id']), 'repo': row['repo'], 'python': cfg['python'], 'cutoff': cutoff, 'pins': pins,
        'broken': broken, 'broken_is_test': True, 'preserved': preserved, 'base_commit': row['base_commit'],
        'patch': row['patch'], 'test_patch': row['test_patch'], 'license_name': license_name,
    }


def add_selection_arguments(parser):
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-per-repo', type=int, default=2)
    parser.add_argument('--min-fail-to-pass', type=int, default=1)
    parser.add_argument('--max-fail-to-pass', type=int, default=12)
    parser.add_argument('--min-pass-to-pass', type=int, default=20)
    parser.add_argument('--max-pass-to-pass', type=int, default=3000)
    parser.add_argument('--min-python-files', type=int, default=1)
    parser.add_argument('--max-python-files', type=int, default=5)
    parser.add_argument('--licenses', nargs='+', default=list(LICENSES), help='accepted SPDX IDs or license names')
    parser.add_argument('--allow-pre-install', action='store_true', help='admit rows with pre-install steps; steps are ignored')
    parser.add_argument('--allow-env-yml', action='store_true', help='admit rows with an environment YAML; the file is ignored')
    parser.add_argument('--allow-other-source', action='store_true')
    parser.add_argument('--allow-mixed-fail-ids', action='store_true')


def select(args, out):
    if args.rows.resolve() == out.resolve():
        raise ValueError('input and output must differ')
    if args.limit < 0 or args.max_per_repo < 1 or any(lo < 0 or hi < lo for lo, hi in (
            (args.min_fail_to_pass, args.max_fail_to_pass), (args.min_pass_to_pass, args.max_pass_to_pass),
            (args.min_python_files, args.max_python_files))):
        raise ValueError('invalid limit or filter range')
    allowed = {LICENSE_BY_NAME.get(name.casefold(), name.casefold()) for name in args.licenses}
    seen, candidates = set(), []
    counts, per_repo = Counter(), Counter()
    for row in read_rows(args.rows, out.resolve()):
        instance = row['instance_id']
        prefix, _, number = instance.rpartition('-')
        identity = instance
        if number.isdecimal() and prefix.lower() == row['repo'].lower().replace('/', '__'):
            identity = (repository_key(row['repo']), number)
        if identity in seen:
            counts['duplicate instance'] += 1
            continue
        seen.add(identity)
        try:
            case = as_case(row, args, allowed)
        except ValueError as error:
            counts[str(error)] += 1
            continue
        rank = hashlib.sha256(f'{args.seed}\0{instance}'.encode()).digest()
        candidates.append((rank, instance, case))
    selected = []
    for _, _, case in sorted(candidates):
        if len(selected) == args.limit:
            break
        repo = repository_key(case['repo'])
        if per_repo[repo] >= args.max_per_repo:
            counts['repository cap'] += 1
            continue
        try:
            check_patch(case['patch'], args)
        except ValueError as error:
            counts[str(error)] += 1
            continue
        selected.append(case)
        per_repo[repo] += 1
    with out.open('w', encoding='utf-8', newline='\n') as stream:
        for case in selected:
            stream.write(json.dumps(case) + '\n')
    return {'unique_rows': len(seen), 'written': len(selected), 'repositories': len(per_repo), 'excluded': counts}


def main():
    parser = argparse.ArgumentParser(description='Select private converter inputs from SWE-rebench fix PRs.')
    parser.add_argument('rows', type=Path, help='local JSONL or Parquet file, or directory of shards')
    parser.add_argument('out', type=Path, help='private JSONL case list, including both PR patches')
    add_selection_arguments(parser)
    args = parser.parse_args()
    try:
        stats = select(args, args.out)
    except ValueError as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(stats) + '\n')


if __name__ == '__main__':
    main()
