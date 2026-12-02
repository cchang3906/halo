import json
import sys
from pathlib import Path

from halo.environments.registry import build_environment

from ci_maintainer import environment  # noqa: F401


def main():
    trajectories, dataset, kwargs = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
    futures = {row['id']: json.loads(row['answer']) for row in map(json.loads, dataset.read_text(encoding='utf-8').splitlines())}
    env = build_environment('ci_maintainer', kwargs)
    try:
        for episode in map(json.loads, trajectories.read_text(encoding='utf-8').splitlines()):
            info = episode.get('info', {})
            if 'tests' in info and 'verdict' not in info:
                report = env.grade_saved(episode['id'], info['tests'], futures[episode['id']])
                print(json.dumps(dict(id=episode['id'], sample_index=episode['sample_index'], grade=report)))
    finally:
        env.close()


if __name__ == '__main__':
    main()
