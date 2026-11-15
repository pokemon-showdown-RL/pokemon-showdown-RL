"""Terminal and faint rewards for completed battles.

Implements models_and_rl_File_Guide.pdf, page 8 (_finalize_trajectory rewards).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pokerl.observation.assembler import ObservationAssembler


def terminal_reward(won: bool | None, cfg: Any) -> float:
    """Configured win/loss reward, or zero for a draw (won is None)."""
    if won is None:
        return 0.0
    return float(cfg.terminal_win if won else cfg.terminal_loss)


def compute_episode_rewards(
    observations: np.ndarray,
    battle: Any,
    cfg: Any,
    assembler: ObservationAssembler,
) -> np.ndarray:
    """Return one float32 reward per action in a completed battle.

    observations has shape (T, assembler.total_dim), with one state BEFORE
    each action. Do not append a terminal observation. A faint first visible
    in observation t+1 credits action t. The battle-ending faint has no next
    observation, so it gets no faint reward; the win/loss reward is added to
    the last action instead. No HP shaping or reward clipping is applied.

    cfg is the reward section of the run settings: terminal_win (guide: +1),
    terminal_loss (-1), use_faint_reward (True), faint_self (-0.1), and
    faint_opp (+0.1). battle.won is True, False or None (draw).

    Faint counts use roster order: our slots first, then the opponent's.
    Existing faints are not counted again; decreases after revival are not
    penalized. Input observations and battle state are left untouched.
    """
    observations = np.asarray(observations)
    if observations.ndim != 2 or observations.shape[1] != assembler.total_dim:
        raise ValueError(
            f"observations must have shape (T, {assembler.total_dim}), "
            f"got {observations.shape}"
        )

    steps = observations.shape[0]
    rewards = np.zeros(steps, dtype=np.float32)
    if steps == 0:
        return rewards

    if cfg.use_faint_reward and steps > 1:
        meta = assembler.meta
        slots = meta["n_pokemon_slots"]
        team_size = slots // 2
        start, end = assembler.offsets["pokemon_body"]
        body = observations[:, start:end].reshape(
            steps, slots, meta["dim_pokemon_body"]
        )
        fainted = body[:, :, meta["faint_internal_idx"]] > 0.5
        self_counts = fainted[:, :team_size].sum(axis=1)
        opp_counts = fainted[:, team_size:].sum(axis=1)
        rewards[:-1] = (
            np.maximum(0, np.diff(self_counts)) * float(cfg.faint_self)
            + np.maximum(0, np.diff(opp_counts)) * float(cfg.faint_opp)
        )

    rewards[-1] += terminal_reward(battle.won, cfg)
    return rewards
