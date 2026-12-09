import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

if not modal.is_local():
    from datasets import load_from_disk

RECIPE = 'gemma4-26b-a4b-ci-maintainer-lora.yaml'
app = modal.App('ci-maintainer-gemma-shared-sft')
shared = modal.Volume.from_name('halo-ci-maintainer-gptoss-stage3', version=2).with_mount_options(read_only=True)
results = modal.Volume.from_name('halo-ci-maintainer-sft-35ad9eb4', version=2)
image = (
    modal.Image.from_registry('public.ecr.aws/whitecircle/halo:hopper-1.3.0').entrypoint([])
    .env({'HALO_IN_CONTAINER': '1', 'PYTHONPATH': '/workspace', 'HF_HOME': '/results/hf',
          'PYTHONUNBUFFERED': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
          'CUDA_DEVICE_MAX_CONNECTIONS': '1'})
    .add_local_file(Path(__file__).resolve().parents[1] / 'examples/sft/gemma4' / RECIPE, '/recipe/' + RECIPE)
)


def shared_rows(root):
    converted = json.loads((root / 'runs/convert.json').read_bytes())
    relative = Path(converted['source']).relative_to('/tasks')
    folder = (root / relative).resolve()
    if not folder.is_relative_to(root.resolve()) or not (folder / 'dataset_dict.json').is_file():
        raise ValueError('Shared filled dataset is missing')
    signature = hashlib.sha256()
    for file in sorted(p for p in folder.rglob('*') if p.is_file()):
        with file.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        signature.update(f'{file.relative_to(folder).as_posix()} {digest}\n'.encode())
    if signature.hexdigest() != converted['source_sha256']:
        raise ValueError('Gemma inputs differ from the rows used for the gpt-oss conversion')
    return folder, signature.hexdigest()


@app.function(image=image, gpu='H200', cpu=2, memory=16384, retries=0, max_containers=1,
              timeout=9000, volumes={'/shared': shared, '/results': results},
              secrets=[modal.Secret.from_name('huggingface-secret')])
def train(epochs: int, rows_sha256: str):
    os.chdir('/workspace')
    folder, digest = shared_rows(Path('/shared'))
    if digest != rows_sha256:
        raise ValueError('The shared rows differ from the local Gemma tokenizer check')
    dataset = load_from_disk(str(folder))
    if (set(dataset) != {'train', 'test'} or dataset['train'].features != dataset['test'].features
            or not all(len(rows) for rows in dataset.values())):
        raise ValueError('Shared rows require nonempty train and validation splits with the same columns')
    inputs = Path('/tasks/sft-balanced')
    inputs.parent.mkdir(parents=True, exist_ok=True)
    inputs.symlink_to(folder, target_is_directory=True)
    out = Path('/results/shared-sft') / digest / f'{epochs}-epochs'
    out.mkdir(parents=True, exist_ok=False)
    command = ['halo', 'launch', 'sft', '/recipe/' + RECIPE, f'--num_train_epochs={epochs}',
               '--eval_strategy=epoch', f'--output_dir={out / "checkpoints"}']
    record = {'dataset_sha256': digest, 'rows': {k: len(v) for k, v in dataset.items()}, 'command': command}
    (out / 'inputs.json').write_text(json.dumps(record) + '\n')
    results.commit()
    try:
        with (out / 'trainer.log').open('xb', buffering=0) as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT
        ) as process:
            while process.poll() is None:
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    results.commit()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        results.commit()
    return str(out)


@app.local_entrypoint()
def main(epochs: int, timeout_seconds: int, rows_sha256: str):
    if epochs < 1 or timeout_seconds < 1 or len(rows_sha256) != 64:
        raise ValueError('Supply the approved epochs, timeout and checked dataset hash')
    sys.stdout.write(train.with_options(timeout=timeout_seconds).remote(epochs, rows_sha256) + '\n')
