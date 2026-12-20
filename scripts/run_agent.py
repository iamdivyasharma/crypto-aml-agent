"""Run only the investigation agent on the transactions from the last pipeline run.

Reads artifacts/ (written by run_pipeline.py), so a prompt or model change takes minutes,
not a full retrain. Set OPENAI_MODEL (and OPENAI_BASE_URL for a local server such as Ollama).

    set OPENAI_BASE_URL=http://localhost:11434/v1
    set OPENAI_API_KEY=ollama
    set OPENAI_MODEL=qwen2.5:3b-instruct-q4_K_M
    uv run python scripts/run_agent.py --prompt v2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from cryptoaml.agent.agent import OfflineAgent, make_agent
from cryptoaml.agent.runner import investigate, investigation_ids, load_context


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--reports", type=Path, default=None, help="default: reports/agent/<model>-<prompt>")
    p.add_argument("--offline", action="store_true", help="run the rule-based baseline instead of an LLM")
    p.add_argument("--fresh", action="store_true", help="discard saved reports instead of resuming")
    p.add_argument("--skip-preflight", action="store_true", help="skip the tool-calling check")
    args = p.parse_args()

    missing = [v for v in ("OPENAI_API_KEY", "OPENAI_MODEL") if not os.environ.get(v)]
    if missing and not args.offline:
        raise SystemExit(
            f"Not set in this terminal: {', '.join(missing)}. Without them the offline agent would run.\n"
            "Windows cmd:   set OPENAI_BASE_URL=http://localhost:11434/v1\n"
            "               set OPENAI_API_KEY=ollama\n"
            "               set OPENAI_MODEL=qwen2.5:3b-instruct-q4_K_M\n"
            "PowerShell:    $env:OPENAI_BASE_URL='http://localhost:11434/v1'; $env:OPENAI_API_KEY='ollama'; "
            "$env:OPENAI_MODEL='qwen2.5:3b-instruct-q4_K_M'\n"
            "Or pass --offline to run the baseline on purpose."
        )
    if not args.offline and not os.environ.get("OPENAI_BASE_URL"):
        print("note: OPENAI_BASE_URL not set, so requests go to api.openai.com")

    ctx = load_context(args.artifacts)
    agent = OfflineAgent(ctx) if args.offline else make_agent(ctx, prompt_version=args.prompt)
    model = "offline" if args.offline else os.environ["OPENAI_MODEL"]
    if not args.offline and not args.skip_preflight and not agent.supports_tool_calls():
        sys.exit(
            f"{model} did not return a tool call on a simple test, so it cannot run this agent "
            "(its reports would be guesses). With Ollama, check `ollama show <model>`: the "
            "Capabilities list must include 'tools'. Use --skip-preflight to run anyway."
        )
    out = args.reports or Path("reports/agent") / re.sub(r"[^\w.-]+", "_", f"{model}-{args.prompt}")
    print(f"agent={agent.name} -> {out}")
    summary = investigate(agent, ctx, investigation_ids(ctx, args.n), out, resume=not args.fresh)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
