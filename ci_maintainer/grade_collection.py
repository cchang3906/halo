import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path


def replay_key(key, checkout=None):
    owner, bracket, params = key.partition('[')
    if not bracket:
        return key
    roots = [r'/repo', r'/(?:var/)?tmp/halo_sandbox_[^/\[\]]+/\.grade/checkout']
    if checkout:
        roots.insert(0, re.escape(str(checkout)))
    params = re.sub(r'(?<![\w./])(?:' + '|'.join(roots) + r')(?=/)', '{checkout}', params)
    return owner + bracket + params


def replay_outcomes(outcomes, checkout=None):
    result = {replay_key(k, checkout): v for k, v in outcomes.items()}
    if len(result) != len(outcomes):
        raise ValueError('ambiguous checkout-relative pytest IDs')
    return result


def pytest_runtest_setup(item):
    seed = os.environ.get('CI_COVERED_PAIRED_SEED')
    if seed is not None:
        import random
        node = replay_key(item.nodeid, Path.cwd())
        random.seed(int.from_bytes(hashlib.sha256((seed + node).encode()).digest(), 'big'))


def parameter_value(value):
    kind = type(value)
    if value is None or kind in (str, bool, int, float):
        return [kind.__name__, value]
    if kind is bytes:
        return ['bytes', value.hex()]
    if isinstance(value, Enum):
        return ['enum', kind.__module__, kind.__qualname__, value.name]
    if isinstance(value, Path):
        return ['path', value.as_posix()]
    if isinstance(value, re.Pattern):
        return ['pattern', parameter_value(value.pattern), value.flags]
    if is_dataclass(value) and not isinstance(value, type):
        return ['dataclass', kind.__module__, kind.__qualname__,
                [[field.name, parameter_value(getattr(value, field.name))] for field in fields(value)]]
    if kind in (list, tuple, set, frozenset):
        children = [parameter_value(v) for v in value]
        return [kind.__name__, sorted(children, key=json.dumps) if kind in (set, frozenset) else children]
    if kind is dict:
        entries = [[parameter_value(k), parameter_value(v)] for k, v in value.items()]
        return ['dict', sorted(entries, key=json.dumps)]
    if isinstance(value, type) or (callable(value) and hasattr(value, '__qualname__')):
        return ['symbol', value.__module__, value.__qualname__]
    raise TypeError


def pytest_collection_modifyitems(config, items):
    from _pytest.junitxml import mangle_test_address

    selection = json.loads(os.environ.get('CI_GRADE_SELECTION', '{}'))
    scope_file = os.environ.get('CI_GRADE_ARCHIVED_SCOPE')
    only = set(json.loads(Path(scope_file).read_bytes())) if scope_file else None
    paired = 'CI_COVERED_PAIRED_SEED' in os.environ
    if paired and only is not None:
        only = {replay_key(k) for k in only}
    editable = os.environ.get('CI_GRADE_EDIT_TREE')
    if editable and Path.cwd() != Path(editable):
        selection = {}
    ignored = set(selection.get('functions', ()))
    cases = set(selection.get('cases', ()))
    shadows = selection.get('shadows', {})
    records, keep, drop = {}, [], []
    prefix = getattr(config.option, 'junitprefix', None)
    for item in items:
        parts = mangle_test_address(item.nodeid)
        path = Path(os.path.relpath(str(item.fspath))).as_posix()
        name = getattr(item, 'originalname', None) or parts[-1].partition('[')[0]
        owner = '.'.join(([prefix] if prefix else []) + parts[:-1])
        raw = owner + '::' + parts[-1]
        if only is not None and (replay_key(raw, Path.cwd()) if paired else raw) not in only:
            drop.append(item)
            continue
        if path in shadows:
            shadow = shadows[path]
            if name in shadow['inherited']:
                drop.append(item)
                continue
            path = shadow['original']
            owner = '.'.join(([prefix] if prefix else []) + [mangle_test_address(path)[0], *parts[1:-1]])
        function = owner + '::' + name
        if function in ignored or raw in cases:
            drop.append(item)
            continue
        call = getattr(item, 'callspec', None)
        digest = None
        if call is not None:
            try:
                data = json.dumps(parameter_value(dict(call.params)), ensure_ascii=True).encode()
                digest = hashlib.sha256(data).hexdigest()
            except (TypeError, ValueError, RecursionError):
                pass
        records[raw] = [path, function, digest, owner + '::' + parts[-1]]
        keep.append(item)
    if drop:
        items[:] = keep
        config.hook.pytest_deselected(items=drop)
    if os.environ.get('CI_GRADE_ITEMS'):
        Path(os.environ['CI_GRADE_ITEMS']).write_text(json.dumps(records), encoding='utf-8')


def aliases(original, edited):
    groups = defaultdict(lambda: [[], []])
    for index, collection in enumerate((original, edited)):
        for key, (_, fn, digest, _) in collection.items():
            if '[' in key.partition('::')[2]:
                groups[fn][index].append((key, digest))
    mapping, changed = {}, {}
    for before, after in groups.values():
        remaining = dict(sorted(before))
        unmatched = dict(sorted(after))
        for key, digest in sorted(after):
            if key in remaining and remaining[key] == digest:
                remaining.pop(key)
                unmatched.pop(key)
        for key, digest in list(unmatched.items()):
            match = next((k for k, d in remaining.items() if digest is not None and d == digest), None)
            if match is not None:
                mapping[key] = match
                remaining.pop(match)
                unmatched.pop(key)
        if len(after) >= len(before):
            for key in sorted(remaining.keys() & unmatched.keys()):
                changed[key] = key
                remaining.pop(key)
                unmatched.pop(key)
            for key, prior in zip(list(unmatched), remaining):
                changed[key] = prior
                mapping[key] = prior
                unmatched.pop(key)
        occupied = set(dict(before))
        for key in unmatched.keys() & occupied:
            mapped = key + ' [new case]'
            while mapped in occupied or mapped in dict(after):
                mapped += '+'
            mapping[key] = mapped
            occupied.add(mapped)
    return mapping, changed
