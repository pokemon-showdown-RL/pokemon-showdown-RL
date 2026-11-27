"""Generate labeled expert decisions from synthetic Pokémon Showdown battles."""
from __future__ import annotations

import random
import time

from .battles import BattleContext
from .config import RunConfig


async def collect_expert_decisions(cfg: RunConfig, ctx: BattleContext, Expert) -> tuple[list[dict], dict]:
    from poke_env.player import MaxBasePowerPlayer, RandomPlayer

    rows: list[dict] = []
    started = time.time()
    # Preserve upstream mixture (60% max-damage, 20% random, 20% self-play).
    plan = [(MaxBasePowerPlayer, 0.6), (RandomPlayer, 0.2), (Expert, 0.2)]
    for opponent_type, share in plan:
        n = max(1, int(cfg.data_battles * share))
        teacher = Expert(**ctx.kwargs("teach", record=rows))
        opponent = opponent_type(**ctx.kwargs("foe"))
        await teacher.battle_against(opponent, n_battles=n)
    random.Random(cfg.seed).shuffle(rows)
    answers = [int(r["answer"]) for r in rows]
    metrics = {
        "decisions": len(rows),
        "seconds": round(time.time() - started, 1),
        "answer_histogram": {str(d): answers.count(d) for d in range(1, 10)},
        "switch_share": round(sum(r["switch"] for r in rows) / max(1, len(rows)), 4),
    }
    return rows, metrics
