# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal, Nebius Token Factory, Baseten and OpenRouter
- Team lead: @cchang3906
- Branch of the public fork that holds the final code: `work`
- [Write-up](https://huggingface.co/spaces/cchang3906/ci-agent) and [X post](https://x.com/cchang_3906/status/2131929341739356217)

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

I trained CI-Agent with Halo to review Python pull requests (PRs) and maintain their tests. I first trained gpt-oss-20b on successful reviews, then on expert corrections and general questions. On Missing Tests PRs, a test must catch the historical regression. On Covered PRs, the agent must identify and run an existing test that caught the regression or catch an additional fault the existing suite missed. The environment, grader and data pipeline are in `ci_maintainer/`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

| PRs earning credit | Base | CI-Agent |
|---|---:|---:|
| Missing Tests | 16/97 | 36/97 |
| Covered | 0/29 | 5/29 |
| **Overall** | **16/126 (12.7%)** | **41/126 (32.5%)** |

I ran one session per PR at seed 0, temperature 1, top-p 0.95 and low reasoning effort. I ran 16 sessions at once, allowing 48 turns and 25 minutes per session plus grading. I pooled the [recorded counts](measurements.json) from 96 PRs and 30 PRs used during development after the runs. Each PR has one vote. Timeouts and infrastructure failures earn zero.

## How to reproduce

Run from the submission checkout. I trained for one epoch per round at seed 42 on one B200 with `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The two training processes took 69.65 minutes combined, excluding setup and export. Use an empty output directory on a large scratch disk.

```bash
python ci_maintainer/gptoss/train.py --output-dir /scratch/ci-agent
```

I served each model on one H200 with `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Set `MODEL` to `openai/gpt-oss-20b` or `cchang3906/gptoss-20b-ci-maintainer-stage3-round2-selective`. The launcher pins both revisions and uses the same template.

```bash
python3 ci_maintainer/gptoss/serve.py --model "$MODEL"
```

Run evaluation as root in the Halo 1.3.0 training image with the checkout at a root-owned, writable `/workspace`. Set `VLLM_SERVER_URL` to the endpoint including `/v1`, `MODEL` to the same name and `SEED` to the evaluation seed. The command downloads the 126 packets, checks their hashes and rebuilds the locked environments with `uv`. The host must allow `setpriv` and `strace` on child processes.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -P -m ci_maintainer.eval score \
  --release cchang3906/ci-agent-eval --receipts-dir /root/ci-agent-receipts \
  --base_url "$VLLM_SERVER_URL" --model "$MODEL" --seed "$SEED"
```

The checkout takes precedence over the image's installed Halo. Before contacting the model, the command checks that turn 47 offers tools and turn 48 reserves the reply for a summary. The grader checks edits on Covered PRs against faults the original suite missed. It keeps the test snapshots and transcripts under `/root/ci-agent-receipts/`.

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench/tree/89cdfbab4ab1bd8f5a658bb212d1b63624f4f881) (Nebius, CC BY 4.0): the source of most of our pull requests.
- [BugSwarm 1.3.1](https://github.com/BugSwarm/bugswarm) (Tomassi et al., ICSE 2019): the source of a few of our pull requests.
- [CI-Repair-Bench](https://huggingface.co/datasets/ci-benchmark-user/ci-repair-bench/tree/7ea7828bd13d098015e88cd9b8f6470df5b38595) for PR discovery.
- [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) and Halo's Harmony templates. I trained on [Modal](https://github.com/cchang3906/halo/blob/work/ci_maintainer/gptoss/launch_sft.py#L120-L146).
- [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) via [Nebius Token Factory](https://github.com/cchang3906/halo/blob/e2bced27b22dfd1283fbdfe1a131f0202e7c4a3f/ci_maintainer/collection/runner.py#L479-L496) in Round 1 and [Baseten](https://github.com/cchang3906/halo/blob/work/ci_maintainer/collection/runner.py#L495-L512) in Round 2. I tested the environment with [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) via [OpenRouter](https://github.com/cchang3906/halo/blob/work/ci_maintainer/openrouter_sessions.py#L404-L468).
- [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a), [AQuA-RAT](https://huggingface.co/datasets/deepmind/aqua_rat/tree/33301c6a050c96af81f63cad5562cb5363e88971) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c) for general examples. I used [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) with lm-evaluation-harness 0.4.13 for a separate screen.

I release my independent code under [Apache 2.0](../APACHE-2.0.txt). Changes to Halo follow the [Halo licence](../LICENSE). Third-party material retains its own terms.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

I tested Python projects using pytest. Four repositories contributed different PRs to training and evaluation. I selected the per-PR average after the runs. One seed cannot establish stability, and the score does not measure CI runtime. CI-Agent still trailed the base model on my separate general capability screen.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @cchang3906, 2026-12-01
