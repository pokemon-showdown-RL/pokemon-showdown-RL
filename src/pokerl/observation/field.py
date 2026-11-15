"""
Global battle features: turn, Terastallization flags, weather, fields and
side conditions, written in place into the observation buffer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# ORIGINAL (kept for reference):
# from utils import get_id, two_hot_encode_inplace
# CHANGE: Use the sibling module when importing pokerl.observation as a package.
from .utils import get_id, two_hot_encode_inplace

_WEATHER = "global.weather"
_FIELD = "global.field"
_SIDE = "global.side_condition"

_TURN_WRAP = 251
_WEATHER_DURATION_BINS = 10
_WEATHER_MAX_TURNS = 8.0
_MAX_LAYERS = 3.0  # Spikes stack up to 3 layers


def _block_len(vocab_lists: dict[str, list[str]], path: str) -> int:
    """One slot per vocab entry, plus slot 0 for padding/unknown."""
    return len(vocab_lists.get(path, [])) + 1


# ADDED: The assembler already imports this function, but it was missing.
# It reports the existing encoder's block size without changing encoded values.
# There is no original function to comment out.
def global_scalar_dim(vocab_lists: dict[str, list[str]]) -> int:
    """Width of the existing global block written by encode_global_inplace."""
    return (
        3
        + _block_len(vocab_lists, _WEATHER)
        + _WEATHER_DURATION_BINS
        + _block_len(vocab_lists, _FIELD)
        + 2 * _block_len(vocab_lists, _SIDE)
    )
# END ADDED: global_scalar_dim.


def _one_hot(
    buffer: np.ndarray,
    block_start: int,
    vocab_map: dict[str, dict[str, int]],
    path: str,
    key: Any,
) -> None:
    """Set `key`'s slot in a vocab block to 1.0; unknown keys are skipped."""
    idx = get_id(vocab_map, path, key)
    if idx > 0:
        buffer[block_start + idx] = 1.0


def encode_global_inplace(
    battle: Any,
    buffer: np.ndarray,
    offset_tuple: tuple[int, int],
    vocab_map: dict[str, dict[str, int]],
    vocab_lists: dict[str, list[str]],
) -> None:
    """
    Write global battle features into `buffer`, starting at offset_tuple[0].

    Layout, in order:
      - 3 scalars: turn % 251, used_tera, opponent_used_tera
      - weather one-hot (vocab + 1), then weather duration two-hot (10 bins)
      - field multi-hot (vocab + 1)
      - side conditions for our side, then the opponent's (vocab + 1 each)

    Slot 0 of each vocab block is padding/unknown and is never written. Only
    active entries are written, so the block must already be zeroed.
    """
    pos, _ = offset_tuple

    # Scalars
    buffer[pos] = battle.turn % _TURN_WRAP
    buffer[pos + 1] = 1.0 if getattr(battle, "used_tera", False) else 0.0
    buffer[pos + 2] = 1.0 if getattr(battle, "opponent_used_tera", False) else 0.0
    pos += 3

    # Weather: at most one is active
    weather_len = _block_len(vocab_lists, _WEATHER)
    if battle.weather:
        _one_hot(buffer, pos, vocab_map, _WEATHER, next(iter(battle.weather)))
        duration = getattr(battle, "weather_duration", 0)
        two_hot_encode_inplace(
            duration / _WEATHER_MAX_TURNS, _WEATHER_DURATION_BINS, buffer, pos + weather_len
        )
    pos += weather_len + _WEATHER_DURATION_BINS

    # Fields: several can be active at once
    field_len = _block_len(vocab_lists, _FIELD)
    for field in battle.fields or ():
        _one_hot(buffer, pos, vocab_map, _FIELD, field)
    pos += field_len

    # Side conditions: ours, then the opponent's
    side_len = _block_len(vocab_lists, _SIDE)
    sides = (
        (pos, getattr(battle, "side_conditions", {})),
        (pos + side_len, getattr(battle, "opponent_side_conditions", {})),
    )
    for side_start, conditions in sides:
        for condition, count in conditions.items():
            idx = get_id(vocab_map, _SIDE, condition)
            if idx > 0:
                buffer[side_start + idx] = min(1.0, float(count) / _MAX_LAYERS)