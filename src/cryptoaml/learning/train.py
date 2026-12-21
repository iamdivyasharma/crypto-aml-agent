"""LoRA training on one GPU: supervised fine-tuning, then DPO. Plain PyTorch + PEFT, no trainer
framework, so every line of the objective is visible.

    python -m cryptoaml.learning.train sft --base Qwen/Qwen2.5-3B-Instruct --episodes ep.jsonl \
        --data sft.jsonl --out adapters/sft --merged-out /tmp/model_sft
    python -m cryptoaml.learning.train dpo --base /tmp/model_sft --episodes ep.jsonl \
        --data dpo.jsonl --out adapters/dpo --merged-out /tmp/model_dpo

DPO starts from the merged SFT model, which is also its reference model: the reference
log-probabilities are the same network with the new adapter switched off.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU: DataParallel on 2x T4 was slower

from cryptoaml.learning.episodes import load_episodes, render_prompt


def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta: float):
    """Direct Preference Optimization (Rafailov et al., 2023).

    Each argument is the summed log-probability of a whole response. The policy is pushed to raise
    chosen over rejected by more than the reference model does:
        loss = -log sigmoid(beta * ((pol_c - ref_c) - (pol_r - ref_r)))
    Returns the loss and the implicit reward margin (for logging).
    """
    import torch.nn.functional as F

    margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    return -F.logsigmoid(margin).mean(), margin.detach()


def _encode(tok, prompt: str, completion: str, max_len: int) -> tuple[list[int], int]:
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + c)[:max_len]
    return ids, min(len(p), len(ids))


def _completion_logp(model, ids: list[int], start: int):
    """Summed log-prob of tokens ids[start:], and their count."""
    import torch

    x = torch.tensor([ids], device=model.device)
    logits = model(input_ids=x).logits[0, start - 1 : -1].float()
    target = x[0, start:]
    logp = torch.log_softmax(logits, -1).gather(-1, target[:, None]).squeeze(-1)
    return logp.sum(), target.numel()


def _load(base: str, r: int):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for p in model.parameters():  # trainable LoRA weights in fp32, frozen base in fp16
        if p.requires_grad:
            p.data = p.data.float()
    return tok, model


def _save(model, tok, out: Path, merged_out: Path | None, meta: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    if merged_out:
        import torch

        merged = model.merge_and_unload()
        merged.to(torch.float16).save_pretrained(merged_out, safe_serialization=True)
        tok.save_pretrained(merged_out)


def _schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main() -> None:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["sft", "dpo"])
    p.add_argument("--base", required=True)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--merged-out", type=Path, default=None)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=None, help="default 1e-4 (sft), 5e-6 (dpo)")
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    lr = args.lr or (1e-4 if args.stage == "sft" else 5e-6)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    episodes = {e["tx_id"]: e for e in load_episodes(args.episodes)}
    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    tok, model = _load(args.base, args.rank)
    prompts = {r["tx_id"]: render_prompt(tok, episodes[r["tx_id"]]) for r in rows}

    if args.stage == "dpo":  # reference log-probs once, with the adapter off (= the SFT model)
        model.eval()
        with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.float16):
            for r in rows:
                for k in ("chosen", "rejected"):
                    ids, start = _encode(tok, prompts[r["tx_id"]], r[k], args.max_len)
                    r[f"ref_{k}"] = _completion_logp(model, ids, start)[0].item()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    total_steps = max(1, math.ceil(len(rows) * args.epochs / args.accum))
    warmup = max(1, total_steps // 10)
    order = [r for _ in range(math.ceil(args.epochs)) for r in random.sample(rows, len(rows))]
    order = order[: int(len(rows) * args.epochs)]
    log, t0, step = [], time.perf_counter(), 0
    for g in opt.param_groups:
        g["lr"] = lr * _schedule(0, total_steps, warmup)
    for i, r in enumerate(order, 1):
        with torch.autocast("cuda", dtype=torch.float16):
            if args.stage == "sft":
                ids, start = _encode(tok, prompts[r["tx_id"]], r["completion"], args.max_len)
                lp, n = _completion_logp(model, ids, start)
                loss, extra = -lp / n, {}
            else:
                ids_c, s_c = _encode(tok, prompts[r["tx_id"]], r["chosen"], args.max_len)
                ids_r, s_r = _encode(tok, prompts[r["tx_id"]], r["rejected"], args.max_len)
                pol_c, _ = _completion_logp(model, ids_c, s_c)
                pol_r, _ = _completion_logp(model, ids_r, s_r)
                loss, margin = dpo_loss(pol_c, pol_r, torch.tensor(r["ref_chosen"], device=pol_c.device),
                                        torch.tensor(r["ref_rejected"], device=pol_c.device), args.beta)
                extra = {"margin": margin.item(), "acc": float(margin.item() > 0)}
        scaler.scale(loss / args.accum).backward()
        log.append({"loss": loss.item(), **extra})
        if i % args.accum == 0 or i == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * _schedule(step, total_steps, warmup)
            recent = log[-args.accum :]
            msg = f"step {step}/{total_steps} loss {sum(x['loss'] for x in recent) / len(recent):.4f}"
            if args.stage == "dpo":
                msg += f" pref-acc {sum(x['acc'] for x in recent) / len(recent):.2f}"
            print(f"{msg} ({time.perf_counter() - t0:.0f} s)", flush=True)

    meta = {"stage": args.stage, "base": args.base, "examples": len(rows), "epochs": args.epochs, "lr": lr,
            "rank": args.rank, "beta": args.beta if args.stage == "dpo" else None, "steps": step,
            "train_minutes": round((time.perf_counter() - t0) / 60, 2),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "first_loss": log[0]["loss"] if log else None,
            "last_loss_mean": sum(x["loss"] for x in log[-args.accum:]) / max(1, len(log[-args.accum:]))}
    _save(model, tok, args.out, args.merged_out, meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
