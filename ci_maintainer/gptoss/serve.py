import argparse
import os
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
REVISIONS = {
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "cchang3906/gptoss-20b-ci-maintainer-stage3": "6167cf8b637e5228b35c7690224f4ea43a1024a8",
    "cchang3906/gptoss-20b-ci-maintainer-stage3-round2-selective": "c6664d0338bd75c338f0667da1733dc2b82aaab8",
}


def command(model, revision, port):
    revision = revision or REVISIONS.get(model)
    return [
        "vllm",
        "serve",
        model,
        *(["--revision", revision] if revision else []),
        "--served-model-name",
        model,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        str(TEMPLATE),
        "--enable-prefix-caching",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--moe-backend",
        "triton",
        "--max-num-seqs",
        "32",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    os.execvp("vllm", command(args.model, args.revision, args.port))
