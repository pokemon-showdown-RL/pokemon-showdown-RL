"""Account creation, battle runs, and frequentist confidence intervals."""
from __future__ import annotations

import itertools
import time

from .config import BATTLE_FORMAT


class BattleContext:
    def __init__(self, max_concurrent: int = 32):
        from poke_env import AccountConfiguration

        self._account_type = AccountConfiguration
        self._count = itertools.count()
        self.max_concurrent = max_concurrent

    def kwargs(self, prefix: str, **extra):
        return dict(account_configuration=self._account_type(f"{prefix}{next(self._count)}", None),
                    battle_format=BATTLE_FORMAT, max_concurrent_battles=self.max_concurrent, **extra)


async def play(player, opponent, count: int) -> dict:
    started = time.time()
    await player.battle_against(opponent, n_battles=count)
    won = player.n_won_battles
    tied = player.n_tied_battles
    finished = player.n_finished_battles
    return {"won": won, "tied": tied, "lost": finished - won - tied,
            "battles": finished, "win_rate": won / max(1, finished),
            "seconds": round(time.time() - started, 1)}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 4), round(c + h, 4)]
