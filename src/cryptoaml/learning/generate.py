"""Sample reports with vLLM and score each one with the checker.

    python -m cryptoaml.learning.generate --model Qwen/Qwen2.5-3B-Instruct --role student \
        --episodes episodes.jsonl --split train --n 8 --temperature 0.8 --out samples_student.jsonl

Greedy evaluation is the same command with --n 1 --temperature 0. Runs in its own process so the
GPU memory is released when it ends.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cryptoaml.learning.episodes import FrozenContext, load_episodes, render_prompt
from cryptoaml.learning.reward import score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--role", required=True, help="label stored with each sample: student, teacher, sft, dpo ...")
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=700)
    p.add_argument("--quantization", default=None, help="e.g. awq for an AWQ checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    episodes = load_episodes(args.episodes, args.split)
    all_eps = load_episodes(args.episodes)
    ctx = FrozenContext(all_eps)
    llm = LLM(model=args.model, dtype="half", quantization=args.quantization, max_model_len=4096,
              gpu_memory_utilization=0.85, enforce_eager=True, seed=args.seed)
    tok = llm.get_tokenizer()
    prompts = [render_prompt(tok, e) for e in episodes]
    params = SamplingParams(n=args.n, temperature=args.temperature, top_p=0.95 if args.temperature > 0 else 1.0,
                            max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    wall = time.perf_counter() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_tokens, passed = 0, 0
    with args.out.open("w") as f:
        for ep, out in zip(episodes, outputs, strict=True):
            for i, o in enumerate(out.outputs):
                s = score(ctx, ep["tx_id"], o.text)
                n_tokens += len(o.token_ids)
                passed += s["passed"]
                f.write(json.dumps({"tx_id": ep["tx_id"], "split": ep["split"], "role": args.role, "idx": i,
                                    "text": o.text, **s}) + "\n")
    total = len(episodes) * args.n
    meta = {"model": args.model, "role": args.role, "split": args.split, "n": args.n,
            "temperature": args.temperature, "transactions": len(episodes), "samples": total,
            "pass_rate": round(passed / max(1, total), 4), "wall_s": round(wall, 1),
            "output_tokens": n_tokens, "output_tokens_per_s": round(n_tokens / max(wall, 1e-9), 1),
            "prompt_tokens_mean": round(sum(len(tok.encode(x)) for x in prompts) / max(1, len(prompts)))}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
