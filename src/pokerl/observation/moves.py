"""
Move encoder for Pokémon Showdown observations.

Each Pokémon gets MOVES_PER_MON move slots. Every slot has an entry in the
move-ID block and a fixed-width scalar block (see get_move_metadata) holding
discrete features (type, category, target, status, priority, position) and
numeric ones (accuracy, power, PP, expected hits, self-boosts).
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

# ORIGINAL (kept for reference):
# from utils import get_id
# CHANGE: Use the sibling module when importing pokerl.observation as a package.
from .utils import get_id

MOVES_PER_MON: Final[int] = 4
PRIORITY_OFFSET: Final[int] = 6  # shifts priority [-6, +6] to [0, 12]
PRIORITY_BINS: Final[int] = 13

_TEAM_SLOTS: Final[int] = 12  # 6 own + 6 opponent; one-hot of the move's owner
_PRIORITY_START: Final[int] = 6  # priority one-hot sits at slots 6-18; 3-5 are unused
_SELF_TARGETS: Final = ("self", "allAlly")
_MAX_BOOST_SUM: Final[int] = 10

# Fixed head of every move block: raw accuracy / power / PP, then the one-hot area.
_FIXED_FEATURES: Final = {"acc_int": 0, "pwr_int": 1, "pp_int": 2, "onehots_raw": (3, 19)}
_FIXED_DIM: Final[int] = 19

# The rest of the block, in order. Size is a vocab path (vocab length + 1 slots),
# an int (fixed-width block), or None (a single scalar).
_LAYOUT: Final = (
    ("type_raw", "pokemon.type"),
    ("category_raw", "move.category"),
    ("target_raw", "move.target"),
    ("stab_flag", None),
    ("status_raw", "pokemon.status"),
    ("status_prob", None),
    ("owner_raw", _TEAM_SLOTS),
    ("slot_raw", MOVES_PER_MON),
    ("is_available", None),
    ("expected_hits", None),
    ("self_boost_sum", None),
)


def get_move_metadata(vocab_lists: dict[str, list[str]]) -> dict[str, Any]:
    """
    Source of truth for the per-move scalar layout.

    Returns {"single_move_dim": int, "feature_map": {name: index or (start, end)}},
    with indices relative to the start of one move's block.
    """
    feature_map: dict[str, Any] = dict(_FIXED_FEATURES)
    pos = _FIXED_DIM
    for name, size in _LAYOUT:
        if size is None:
            feature_map[name] = pos
            pos += 1
            continue
        width = size if isinstance(size, int) else len(vocab_lists.get(size, [])) + 1
        feature_map[name] = (pos, pos + width)
        pos += width
    feature_map["flags_end"] = pos
    return {"single_move_dim": pos, "feature_map": feature_map}


def get_move_scalar_dim(vocab_lists: dict[str, list[str]]) -> int:
    """Width of one move's scalar block (kept for legacy callers)."""
    return get_move_metadata(vocab_lists)["single_move_dim"]


def get_accuracy_int(move: Any) -> int:
    """
    Move accuracy as a 0-100 integer.

    Accepts a 0-1 fraction (poke-env) or a 0-100 percentage. Always-hit
    (True) and missing or non-numeric accuracy count as 100.
    """
    acc = getattr(move, "accuracy", 100)
    if acc is True or not isinstance(acc, (int, float)):
        return 100
    return int(acc) if acc > 1.0 else int(acc * 100)


def encode_moves_inplace(
    mon: Any | None,
    buffer: np.ndarray,
    mon_idx: int,
    scalar_dim: int,
    offsets: dict[str, tuple[int, int]],
    vocab: dict[str, dict[str, int]],
    vocab_lists: dict[str, list[str]],
    is_self: bool = True,
    available_move_ids: list[str] | None = None,
) -> None:
    """
    Write one Pokémon's MOVES_PER_MON move slots into `buffer`.

    Every slot gets its owner and slot one-hots. A revealed move gets its ID
    and full scalar block, an unrevealed move of a known Pokémon gets the
    "unknown" ID, and an empty team slot gets ID 0. Only active features are
    written, so the blocks must already be zeroed.

    Args:
        mon: poke-env Pokemon, or None for an empty team slot.
        buffer: Observation buffer.
        mon_idx: Team slot (0-5 self, 6-11 opponent).
        scalar_dim: Scalar width per Pokémon (all of its move blocks).
        offsets: Needs "move_ids" and "move_scalars" -> (start, end).
        vocab: Vocabulary map passed to get_id.
        vocab_lists: Vocabulary lists that size the layout.
        is_self: Whether `mon` is on our side.
        available_move_ids: IDs of the moves we can choose this turn.
    """
    meta = get_move_metadata(vocab_lists)
    fmap, move_dim = meta["feature_map"], meta["single_move_dim"]

    id_base, _ = offsets["move_ids"]
    scalar_base, _ = offsets["move_scalars"]
    id_start = id_base + mon_idx * MOVES_PER_MON
    scalar_start = scalar_base + mon_idx * scalar_dim

    revealed = list(mon.moves.values())[:MOVES_PER_MON] if mon else []
    slots = revealed + [None] * (MOVES_PER_MON - len(revealed))

    for slot, move in enumerate(slots):
        s = scalar_start + slot * move_dim

        # Position one-hots go on every slot, so even empty slots are located.
        buffer[s + fmap["owner_raw"][0] + mon_idx] = 1.0
        buffer[s + fmap["slot_raw"][0] + slot] = 1.0

        if not move:
            # Known Pokémon with an unrevealed move -> "unknown"; empty team slot -> 0.
            buffer[id_start + slot] = get_id(vocab, "move.id", "unknown") if mon else 0
            continue

        buffer[id_start + slot] = get_id(vocab, "move.id", move.id)
        _encode_move_features(buffer, s, fmap, move, mon, vocab, is_self, available_move_ids)


def _encode_move_features(
    buffer: np.ndarray,
    s: int,
    fmap: dict[str, Any],
    move: Any,
    mon: Any,
    vocab: dict[str, dict[str, int]],
    is_self: bool,
    available_move_ids: list[str] | None,
) -> None:
    """Write the scalar block of a revealed move, starting at `s`."""
    buffer[s + fmap["acc_int"]] = get_accuracy_int(move)
    buffer[s + fmap["pwr_int"]] = int(move.base_power)
    buffer[s + fmap["pp_int"]] = int(move.current_pp)
    buffer[s + fmap["expected_hits"]] = float(getattr(move, "expected_hits", 1.0))
    buffer[s + fmap["self_boost_sum"]] = _self_boost_sum(move)

    priority = int(move.priority + PRIORITY_OFFSET)
    if 0 <= priority < PRIORITY_BINS:
        buffer[s + _PRIORITY_START + priority] = 1.0

    if move.type:
        _one_hot(buffer, s + fmap["type_raw"][0], vocab, "pokemon.type", move.type.name.lower())
    if move.category:
        _one_hot(buffer, s + fmap["category_raw"][0], vocab, "move.category", move.category.name.lower())
    if move.target:
        _one_hot(buffer, s + fmap["target_raw"][0], vocab, "move.target", move.target.name.lower())

    buffer[s + fmap["stab_flag"]] = 1.0 if _has_stab(move, mon) else 0.0

    status, chance = _status_effect(move)
    if status:
        _one_hot(buffer, s + fmap["status_raw"][0], vocab, "pokemon.status", status)
    buffer[s + fmap["status_prob"]] = float(chance)

    available = _is_available(move, mon, is_self, available_move_ids)
    buffer[s + fmap["is_available"]] = 1.0 if available else 0.0


def _one_hot(
    buffer: np.ndarray,
    block_start: int,
    vocab: dict[str, dict[str, int]],
    path: str,
    key: Any,
) -> None:
    """Set `key`'s slot in a vocab block to 1.0; unknown keys are skipped."""
    idx = get_id(vocab, path, key)
    if idx > 0:
        buffer[block_start + idx] = 1.0


def _self_boost_sum(move: Any) -> float:
    """Total stat boosts a self-targeting move gives, clamped to [0, 10]."""
    total = sum(move.boosts.values()) if move.boosts and move.target in _SELF_TARGETS else 0
    return float(max(0, min(_MAX_BOOST_SUM, total)))


def _has_stab(move: Any, mon: Any) -> bool:
    """Whether the move's type matches one of the user's types (plus Tera type once used)."""
    types = [mon.type_1, mon.type_2]
    if getattr(mon, "terastallized", False) and getattr(mon, "tera_type", None):
        types.append(mon.tera_type)
    return move.type in types


def _status_effect(move: Any) -> tuple[str | None, float]:
    """The status a move inflicts and its chance (0-100), from its main or secondary effect."""
    if move.status:
        return move.status.name.lower(), 100
    for effect in move.secondary or ():
        if "status" in effect:
            status = effect["status"]
            name = status.name if hasattr(status, "name") else str(status)
            return name.lower(), effect.get("chance", 100)
    return None, 0


def _is_available(
    move: Any, mon: Any, is_self: bool, available_move_ids: list[str] | None
) -> bool:
    """Whether the move can be used now: any move of the opponent's active mon, or ours if listed."""
    if not getattr(mon, "active", False):
        return False
    if not is_self:
        return True
    return bool(available_move_ids) and move.id in available_move_ids