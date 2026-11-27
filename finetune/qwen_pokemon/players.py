"""poke-env agent implementations; no training logic in this module."""
from __future__ import annotations

from .prompts import describe, order_index


def make_players():
    # Deferred import keeps non-GPU unit tests lightweight.
    from poke_env.player import Player, SimpleHeuristicsPlayer

    class Expert(SimpleHeuristicsPlayer):
        """Original heuristic teacher with terastallization disabled by choice path."""

        def __init__(self, *args, record=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.record = record

        def choose_move(self, battle):
            order = self.choose_singles_move(battle)[0]
            text, options = describe(battle)
            idx = order_index(order, options)
            if idx is None or len(options) > 9:
                return order if getattr(order, "order", None) is None else self.create_order(order.order)
            if self.record is not None and len(options) > 1:
                self.record.append({"prompt": text, "answer": str(idx + 1), "n_options": len(options),
                                    "switch": idx >= len(battle.available_moves)})
            return self.create_order(options[idx])

    class QwenPlayer(Player):
        """Scores only legal answer digits, so it never generates invalid commands."""

        def __init__(self, *args, batcher=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.batcher = batcher

        async def choose_move(self, battle):
            text, options = describe(battle)
            if not options or len(options) > 9:
                return self.choose_random_move(battle)
            if len(options) == 1:
                return self.create_order(options[0])
            idx = await self.batcher.ask(text, len(options))
            return self.create_order(options[idx])

    return Expert, QwenPlayer
