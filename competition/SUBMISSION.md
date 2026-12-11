# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @cchang3906
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

gpt-oss-20b is post-trained with Halo to maintain a Python repository's test suite when a pull request arrives. The agent writes tests only, never source. The request does not say what to do, so the agent has to choose. The change may need a new test. Or the suite already covers the change and should be left alone.

`ci_maintainer/` holds the Halo environment, the grader, the data pipeline and the eval. Every score comes from running code on real merged pull requests. New tests are scored against hidden faulty versions of the source. On a pull request the suite already covers, an edited test earns credit only if it catches a small fault, built from the source diff, that the old suite missed. Leaving the suite alone is scored against the test that already guards the change.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

Run the evaluation as root from the submission checkout inside the Halo image. A checkout mounted at `/workspace` must be owned by root. Set `VLLM_SERVER_URL` to the OpenAI-compatible endpoint including `/v1`, `MODEL` to the served model name, and `SEED` to the evaluation seed. Mount the frozen evaluation dataset, its sweep receipt and task directories under `/tasks`. Make the dataset JSONL root-owned with mode `0600` or `0400` before mounting it. Use the same command and seeds for both models. A session-level infrastructure failure earns zero and appears in the unscored count for its category.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -P -m ci_maintainer.eval score --base_url "$VLLM_SERVER_URL" --model "$MODEL" --seed "$SEED"
```

The checkout takes precedence over the image's installed Halo. Before opening the dataset or contacting the model, the command prints the loaded runner path and checks that turn 29 offers tools and turn 30 reserves the reply for a summary. A failed check stops evaluation. For edited covered PRs, a separate CPU check replays the saved tests against faults derived from the PR. A repeated catch earns credit if the archived suite misses it and the harmless controls pass. The report distinguishes a repository-wide check from one confirmed only within the archived benchmark scope. The model receives no more turns during grading. Private pre-grading transcripts and test snapshots go under `eval-receipts/` by default.

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench) (Nebius, CC BY 4.0): the source of most of our pull requests.
- [BugSwarm](https://github.com/BugSwarm/bugswarm) (Tomassi et al., ICSE 2019): the source of a few of our pull requests.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- Python repositories with pytest suites only.
- The agent never edits source.
- Pull requests whose suites reach the public internet, or give different results on the grading host than when they were recorded, are left out and listed in the writeup.
- Speed-ups add nothing to the headline. They are reported beside it, and the time they save varies with machine load.
- The steps from a new pull request to an admitted task exist as separate commands, not yet as one documented command.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @cchang3906, 2026-12-01
