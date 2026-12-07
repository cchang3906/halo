import json
import sys
from pathlib import Path

from ci_maintainer import environment  # noqa: F401
from ci_maintainer.grader import VIOLATION_SCORE
from ci_maintainer.sft_rows import attempted_source_write
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, SANDBOX_FAULT_KEY
from halo.environments.registry import build_environment
from halo.environments.sandbox.results import SandboxInfraError
from halo.log import configure_cli_logging


def main():
    trajectories, dataset, kwargs = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
    rescore = '--rescore' in sys.argv[4:]
    futures = {row['id']: json.loads(row['answer']) for row in map(json.loads, dataset.read_text(encoding='utf-8').splitlines())}
    env = build_environment('ci_maintainer', kwargs)
    try:
        for episode in map(json.loads, trajectories.read_text(encoding='utf-8').splitlines()):
            if episode.get('type') == 'meta':
                continue
            info = episode.get('info', {})
            result = {'id': episode['id'], 'sample_index': episode['sample_index']}
            if info.get('snapshot_redacted'):
                result.update(grade=None, reason='saved tests contain redactions')
            elif rescore and (EPISODE_ERROR_KEY in info or SANDBOX_FAULT_KEY in info or episode.get('generation_error')):
                result.update(grade=None, reason='session ended with an error')
            elif rescore and (info.get('verdict') == 'violation' or info.get('network_use') or (info.get('grade') or {}).get('network_use')):
                result['grade'] = {'verdict': 'violation', 'score': VIOLATION_SCORE, 'train_reward': VIOLATION_SCORE}
                network = info.get('network_use') or (info.get('grade') or {}).get('network_use')
                if network:
                    result['grade']['network_use'] = network
            elif ('tests' in info and ('verdict' not in info or rescore)) or (rescore and info.get('verdict') in ('no change', 'covered')):
                try:
                    refused = info.get('refused_outside_write') or attempted_source_write(episode.get('messages', []))
                    result['grade'] = env.grade_saved(episode['id'], info.get('tests', {}), futures[episode['id']],
                                                      refused_outside_write=bool(refused), messages=episode.get('messages', []))
                except SandboxInfraError as error:
                    result.update(grade=None, reason=str(error))
            elif rescore:
                result.update(grade=None, reason='no saved test snapshot')
            else:
                continue
            sys.stdout.write(json.dumps(result) + '\n')
    finally:
        env.close()


if __name__ == '__main__':
    configure_cli_logging()
    main()
