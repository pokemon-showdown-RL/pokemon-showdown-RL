"""Evaluate players in Showdown and measure agreement with expert actions."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from .battles import play, wilson, BattleContext
from .inference import Batcher


async def evaluate_baseline(name: str, player, ctx: BattleContext, battle_count: int) -> dict:
    from poke_env.player import MaxBasePowerPlayer

    opponent = MaxBasePowerPlayer(**ctx.kwargs("maxbp"))
    result = await play(player, opponent, battle_count)
    result["win_rate_95ci"] = wilson(result["won"], result["battles"])
    print("EVAL", name, result, flush=True)
    return result


def evaluate_qwen(name: str, model, tokenizer, device: str, cfg, ctx: BattleContext,
                  QwenPlayer, output_dir: Path) -> dict:
    model.eval()
    batcher = Batcher(model, tokenizer, device, max_batch=cfg.inference_batch_size)
    replay_dir = output_dir / "replays" / name
    replay_dir.mkdir(parents=True, exist_ok=True)

    async def run():
        player = QwenPlayer(**ctx.kwargs("qwen", batcher=batcher, save_replays=str(replay_dir)))
        return await evaluate_baseline(name, player, ctx, cfg.eval_battles)

    started = time.time()
    result = asyncio.run(run())
    result["decisions"] = batcher.decisions
    result["decisions_per_second"] = round(batcher.decisions / max(0.001, time.time() - started), 1)
    return result


def expert_agreement(model, tokenizer, device: str, rows: list[dict], batch_size: int = 64) -> float:
    import torch

    model.eval()
    batcher = Batcher(model, tokenizer, device, max_batch=batch_size)
    hits = 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            prompts = [batcher.prompt(row["prompt"]) for row in chunk]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, batcher.digit_ids].float()
            for scores, row in zip(logits, chunk):
                predicted = int(scores[:row["n_options"]].argmax()) + 1
                hits += predicted == int(row["answer"])
    return round(hits / max(1, len(rows)), 4)
