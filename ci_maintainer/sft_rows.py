import json
import sys
from pathlib import Path


def main():
    out, threshold = Path(sys.argv[1]), float(sys.argv[2])
    kept = seen = 0
    with open(out, 'w', encoding='utf-8') as rows:
        for path in map(Path, sys.argv[3:]):
            lines = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            tools = next(line['tools'] for line in lines if line['type'] == 'meta')
            for episode in (line for line in lines if line['type'] == 'episode'):
                grade = episode['info'].get('grade') or {}
                seen += 1
                if grade.get('verdict') == 'catch' and grade['reward'] >= threshold:
                    kept += 1
                    rows.write(json.dumps(dict(id=episode['id'], reward=grade['reward'], messages=episode['messages'], tools=tools)) + '\n')
    print('kept', kept, 'of', seen, 'sessions')


if __name__ == '__main__':
    main()
