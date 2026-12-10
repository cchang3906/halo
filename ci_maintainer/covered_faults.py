import ast
import difflib
import hashlib
import io
import itertools
import tokenize
from collections import defaultdict

if __package__:
    from . import guards
    from .replay_suite import writable_test
else:
    import guards
    from replay_suite import writable_test


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dumps(node):
    return ast.dump(node, include_attributes=False)


def edits(old, new):
    old_lines, new_lines = old.splitlines(keepends=True), new.splitlines(keepends=True)
    delta = [
        s for s in difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes() if s[0] != "equal"
    ]
    changed = {n for _, _, _, start, end in delta for n in range(start + 1, end + 1)}
    for _, a, b, c, d in delta:
        yield "revert-hunk", c + 1, "".join(new_lines[:c] + old_lines[a:b] + new_lines[d:])
    before, after = ast.parse(old), ast.parse(new)
    raw = new.encode()
    starts = [0, *itertools.accumulate(len(line.encode()) for line in new_lines)]

    def replace(node, value):
        start = starts[node.lineno - 1] + node.col_offset
        end = starts[node.end_lineno - 1] + node.end_col_offset
        return (raw[:start] + value.encode() + raw[end:]).decode()

    def segment(node):
        return ast.get_source_segment(old, node)

    def align(a, b):
        if not isinstance(a, ast.AST) or not isinstance(b, ast.AST) or dumps(a) == dumps(b):
            return
        if isinstance(a, ast.expr) and isinstance(b, ast.expr):
            yield "restore-expression", b.lineno, replace(b, segment(a))
            if isinstance(b, ast.Call) and isinstance(b.func, ast.Attribute):
                if not isinstance(a, ast.Call) or not isinstance(a.func, ast.Attribute) or a.func.attr != b.func.attr:
                    yield "omit-call", b.lineno, replace(b, ast.get_source_segment(new, b.func.value))
        if type(a) is not type(b):
            return
        for name, left in ast.iter_fields(a):
            right = getattr(b, name)
            if isinstance(left, ast.AST):
                yield from align(left, right)
            elif isinstance(left, list) and all(isinstance(x, ast.AST) for x in [*left, *right]):
                matcher = difflib.SequenceMatcher(
                    None, list(map(dumps, left)), list(map(dumps, right)), autojunk=False
                )
                for tag, i, j, k, end in matcher.get_opcodes():
                    if tag == "equal":
                        continue
                    if tag == "replace" and j - i == end - k:
                        for x, y in zip(left[i:j], right[k:end], strict=True):
                            yield from align(x, y)
                    if tag == "insert":
                        for y in right[k:end]:
                            if isinstance(y, ast.stmt) and not isinstance(y, (ast.Import, ast.ImportFrom)):
                                if isinstance(y, ast.If) and y.orelse:
                                    continue
                                yield "omit-statement", y.lineno, replace(y, "pass")

    yield from align(before, after)
    original_conditions = {dumps(n.test) for n in ast.walk(before) if isinstance(n, (ast.If, ast.IfExp))}
    for node in ast.walk(after):
        if (
            isinstance(node, (ast.If, ast.IfExp))
            and node.test.lineno in changed
            and dumps(node.test) not in original_conditions
        ):
            for value in ("True", "False"):
                yield "take-branch", node.test.lineno, replace(node.test, value)
    functions = {
        min(n.lineno for n in [fn, *fn.decorator_list])
        for fn in ast.walk(after)
        if isinstance(fn, guards.FUNCTIONS) and any(fn.lineno <= line <= fn.end_lineno for line in changed)
    }
    if functions:
        changed_bytes = []
        old_raw = old.encode()
        old_starts = [0, *itertools.accumulate(len(line.encode()) for line in old_lines)]
        for _, a, b, c, d in delta:
            prior = old_raw[old_starts[a] : old_starts[b]]
            post = raw[starts[c] : starts[d]]
            for tag, _, _, start, end in difflib.SequenceMatcher(None, prior, post).get_opcodes():
                if tag != "equal":
                    changed_bytes.append((starts[c] + start, starts[c] + end))
        for fault in guards.seeded_faults(new, functions, 0, 100000):
            place, change = fault["id"].split(" ", 1)
            line, col = map(int, place.split(":"))
            start = starts[line - 1] + col - 1
            end = start + len(change.split(" -> ")[0].encode())
            if any(start < hi and low < end for low, hi in changed_bytes):
                yield "operator", line, fault["text"]


def bank(base, parent, limit=30):
    groups = defaultdict(list)
    seen = set()
    files = [p for p in sorted(parent) if p.endswith(".py") and not writable_test(p)]
    differing = [p for p in files if (base / p).is_file() and (base / p).read_text(encoding="utf-8") != parent[p]]
    for path in differing:
        new = (base / path).read_text(encoding="utf-8")
        old = parent[path] or ""
        try:
            current = dumps(ast.parse(new))
            historical = dumps(ast.parse(old))
            for kind, line, text in edits(old, new):
                try:
                    tree = compile(text, path, "exec", flags=ast.PyCF_ONLY_AST)
                    compile(tree, path, "exec")
                except (SyntaxError, ValueError):
                    continue
                shape = dumps(tree)
                if shape == current or (shape == historical and len(differing) == 1) or (path, shape) in seen:
                    continue
                seen.add((path, shape))
                groups[path, kind].append((digest(text), path, kind, line, text))
        except (SyntaxError, UnicodeError):
            continue
    ordered = [sorted(group) for _, group in sorted(groups.items())]
    return [item for wave in itertools.zip_longest(*ordered) for item in wave if item is not None][:limit]


def manifest(base, parent, limit=30):
    patches = []
    originals = {}
    for sha, path, family, line, text in bank(base, parent, limit):
        before = (base / path).read_text(encoding="utf-8")
        originals[path] = digest(before)
        start = next((i for i, (a, b) in enumerate(zip(before, text, strict=False)) if a != b),
                     min(len(before), len(text)))
        a, b = len(before), len(text)
        while a > start and b > start and before[a-1] == text[b-1]:
            a -= 1
            b -= 1
        patches.append(dict(file=path, family=family, line=line, sha256=sha, start=start, end=a, replace=text[start:b]))
    return dict(version=1, limit=limit, sources=originals, mutations=patches)


def materialize(base, parent, packed):
    if packed["version"] != 1:
        raise ValueError("unsupported fault bank version")
    items = []
    for patch in packed["mutations"]:
        path = patch["file"]
        file = base / path
        if path not in parent or writable_test(path) or not file.resolve().is_relative_to(base.resolve()):
            raise ValueError("fault bank patch outside changed source")
        before = file.read_text(encoding="utf-8")
        start, end = patch["start"], patch["end"]
        if digest(before) != packed["sources"][path] or not 0 <= start <= end <= len(before):
            raise ValueError("fault bank source differs")
        changed = before[:start] + patch["replace"] + before[end:]
        if digest(changed) != patch["sha256"]:
            raise ValueError("fault bank variant differs")
        items.append((patch["sha256"], path, patch["family"], patch["line"], changed))
    return items


def private_imports(tests, base=None):
    names = set()
    for path, text in tests.items():
        try:
            tree = ast.parse(text)
            original = (base / path) if base is not None else None
            old_tree = (
                ast.parse(original.read_text(encoding="utf-8"))
                if original and original.is_file()
                else ast.Module(body=[], type_ignores=[])
            )
            old = {dumps(x) for x in ast.walk(old_tree) if isinstance(x, (ast.ImportFrom, *guards.FUNCTIONS))}
            aliases = {
                a.asname or a.name: a.name
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)
                for a in n.names
                if a.name.startswith("_") and not a.name.startswith("__")
            }
            nodes = [
                x
                for n in ast.walk(tree)
                if isinstance(n, (ast.ImportFrom, *guards.FUNCTIONS)) and dumps(n) not in old
                for x in ast.walk(n)
            ]
        except SyntaxError:
            continue
        for n in nodes:
            if isinstance(n, ast.ImportFrom):
                names.update(a.name for a in n.names if a.name.startswith("_") and not a.name.startswith("__"))
            elif isinstance(n, ast.Attribute) and n.attr.startswith("_") and not n.attr.startswith("__"):
                names.add(n.attr)
            elif isinstance(n, ast.Name) and n.id in aliases:
                names.add(aliases[n.id])
    return names


def equivalent_condition(base, path, line):
    source = (base / path).read_text(encoding="utf-8")
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.IfExp, ast.If))
             and n.test.lineno <= line <= n.test.end_lineno]
    if not nodes:
        return {}
    node = nodes[0]
    if isinstance(node, ast.IfExp):
        replacement = ast.IfExp(ast.UnaryOp(ast.Not(), node.test), node.orelse, node.body)
    else:
        node = node.test
        replacement = ast.UnaryOp(ast.Not(), ast.UnaryOp(ast.Not(), node))
    raw = source.encode()
    starts = [0, *itertools.accumulate(map(len, raw.splitlines(keepends=True)))]
    start = starts[node.lineno - 1] + node.col_offset
    end = starts[node.end_lineno - 1] + node.end_col_offset
    return {path: (raw[:start] + ('(' + ast.unparse(replacement) + ')').encode() + raw[end:]).decode()}


def rename_control(base, name):
    changed = {}
    definitions = 0
    for file in base.rglob("*.py"):
        path = file.relative_to(base).as_posix()
        if writable_test(path) or file.is_symlink():
            continue
        raw = file.read_bytes()
        if name.encode() not in raw:
            continue
        try:
            text = raw.decode()
            nodes = ast.walk(ast.parse(text))
            definitions += sum(isinstance(n, (*guards.FUNCTIONS, ast.ClassDef)) and n.name == name for n in nodes)
            span = [
                t
                for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type == tokenize.NAME and t.string == name
            ]
        except (ValueError, SyntaxError, UnicodeError, tokenize.TokenError):
            return {}
        if span:
            replacement = "_ci_private_" + digest(name)[:12]
            if replacement in text:
                return {}
            lines = text.splitlines(keepends=True)
            for t in reversed(span):
                i, a = t.start
                _, b = t.end
                lines[i - 1] = lines[i - 1][:a] + replacement + lines[i - 1][b:]
            changed[path] = "".join(lines)
    return changed if definitions == 1 else {}
