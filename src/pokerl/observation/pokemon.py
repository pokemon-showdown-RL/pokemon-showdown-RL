"""
Pokémon body encoder for Pokémon Showdown observations.

Writes one Pokémon's species/item IDs and its scalar block (HP, estimated
stats, boosts, flags, hidden-information markers, types, effects, status,
gender, team position) into the observation buffer. get_pokemon_metadata is
the single source of truth for the block layout.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Final

import numpy as np

# ORIGINAL (kept for reference):
# from utils import get_id
# CHANGE: Use the sibling module when importing pokerl.observation as a package.
from .utils import get_id

TEAM_SIZE: Final[int] = 6
TOTAL_SLOTS: Final[int] = 12

_COMBAT_STATS: Final = ("atk", "def", "spa", "spd", "spe")
_BOOST_STATS: Final = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
_BOOST_OFFSET: Final[int] = 6  # stage -6..+6 -> bin 0..12
_BOOST_BINS: Final[int] = 13
_STATUS_COUNTER_MAX: Final[int] = 8  # status counter one-hot has bins 0..8
_MAX_MOVES: Final[int] = 4

# Gen 9 Random Battles spreads. 84 and 85 EVs give the same stat (both are 21 after // 4).
_RANDBATS_IV: Final[int] = 31
_RANDBATS_EV: Final[int] = 84
_SLOW_MOVES: Final = ("trickroom", "gyroball")  # sets that run 0 Speed
_STAT_CAP: Final[int] = 799

# Physical moves that don't use the user's own Attack stat.
_NON_ATTACK_PHYSICAL: Final = frozenset({"foulplay", "bodypress", "rapidspin"})

_ITEM_MULT: Final[float] = 1.5
_ITEM_BOOSTS: Final = {
    "atk": frozenset({"choiceband", "thickclub", "lightball"}),
    "def": frozenset({"eviolite"}),
    "spa": frozenset({"choicespecs", "lightball"}),
    "spd": frozenset({"assaultvest", "eviolite"}),
    "spe": frozenset({"choicescarf"}),
}

_ABILITY_MULT: Final[float] = 2.0
_ABILITY_DOUBLERS: Final = {
    "atk": frozenset({"hugepower", "purepower"}),
    "def": frozenset({"furcoat"}),
    "spe": frozenset({"swiftswim", "chlorophyll", "sandrush", "slushrush", "surgesurfer", "unburden"}),
}


def _vocab_len(vocab_lists: dict[str, list[str]], path: str) -> int:
    """One slot per vocab entry, plus slot 0 for padding/unknown."""
    return len(vocab_lists.get(path, [])) + 1


@lru_cache(maxsize=None)
def _build_layout(
    type_len: int, effect_len: int, status_len: int, gender_len: int
) -> tuple[int, dict[str, Any]]:
    """(scalar_dim, feature_map) for the given vocab block sizes. Cached; treat as read-only."""
    layout = (
        ("hp_int", None),  # HP percent
        ("hp_abs_raw", 2),  # current HP, max HP
        ("stats_int", len(_COMBAT_STATS) * 3),  # (min, est, max) per stat
        ("boosts_raw", len(_BOOST_STATS) * _BOOST_BINS),
        ("level_int", None),
        ("weight_int", None),
        ("height_int", None),
        ("flags_raw", 3 + _STATUS_COUNTER_MAX + 1),  # active, fainted, tera, status counter
        ("mechanics_raw", 5),  # item unknown, ability unknown, unrevealed moves, protect count, first turn
        ("types_raw", 2 * type_len),  # current types, then Tera type
        ("effects_raw", effect_len),
        ("status_raw", status_len),
        ("gender_raw", gender_len),
        ("pos_raw", TOTAL_SLOTS),  # team-slot one-hot
    )

    feature_map: dict[str, Any] = {}
    pos = 0
    for name, size in layout:
        if size is None:
            feature_map[name] = pos
            pos += 1
        else:
            feature_map[name] = (pos, pos + size)
            pos += size
    return pos, feature_map


def _layout_for(vocab_lists: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
    return _build_layout(
        _vocab_len(vocab_lists, "pokemon.type"),
        _vocab_len(vocab_lists, "pokemon.effect"),
        _vocab_len(vocab_lists, "pokemon.status"),
        _vocab_len(vocab_lists, "pokemon.gender"),
    )


def get_pokemon_metadata(vocab_lists: dict[str, list[str]]) -> dict[str, Any]:
    """
    Source of truth for the per-Pokémon scalar layout.

    Returns {"scalar_dim", "feature_map", "faint_internal_idx"}; feature_map
    values are an index or a (start, end) range relative to the block start.
    """
    scalar_dim, feature_map = _layout_for(vocab_lists)
    return {
        "scalar_dim": scalar_dim,
        "feature_map": dict(feature_map),
        # ORIGINAL (kept for reference, including its original note):
        # NOTE: this is mechanics_raw + 1 (the "ability unknown" flag);
        # the fainted flag is at flags_raw[0] + 1.
        # "faint_internal_idx": feature_map["mechanics_raw"][0] + 1,
        # CHANGE: Point rewards to the fainted flag, not the ability-unknown flag.
        "faint_internal_idx": feature_map["flags_raw"][0] + 1,
    }


def _stat_core(base: float, iv: int, ev: int, level: int) -> int:
    """The level-scaled part of the stat formula, before the +5 (or HP's + level + 10)."""
    return int(((2 * base + iv + ev // 4) * level) / 100)


def estimate_stat(mon: Any, stat_name: str) -> int:
    """
    Estimate a stat for Random Battles, where exact IVs/EVs are hidden.

    Assumes 31 IVs / 84 EVs and a neutral nature, except 0 Speed IV/EV with
    a 0.9 nature when Trick Room or Gyro Ball has been revealed.
    """
    base = mon.base_stats.get(stat_name, 100)
    level = mon.level

    iv, ev, nature = _RANDBATS_IV, _RANDBATS_EV, 1.0
    if stat_name == "spe" and any(move_id in _SLOW_MOVES for move_id in (mon.moves or {})):
        iv, ev, nature = 0, 0, 0.9

    core = _stat_core(base, iv, ev, level)
    if stat_name == "hp":
        return core + level + 10
    return int((core + 5) * nature)


def get_combat_bounds(mon: Any, stat_name: str) -> tuple[int, int, int]:
    """
    (min, estimate, max) of a non-HP stat for a Random Battles Pokémon.

    Starts from the fixed Random Battles spread, widens it where the set may
    have dumped the stat, narrows it using revealed moves, then applies items
    and abilities that are confirmed (all three values) or still possible
    (max only). Each value is capped at 799.
    """
    base = mon.base_stats.get(stat_name, 100)
    level = mon.level

    min_iv = est_iv = max_iv = _RANDBATS_IV
    min_ev = est_ev = max_ev = _RANDBATS_EV
    if stat_name == "atk":
        # Sets without an Attack-based physical move run 0 Atk.
        if not _has_attack_based_physical_move(mon):
            min_iv = min_ev = 0
    elif stat_name == "spe":
        # Trick Room sets run 0 Speed; without evidence either way, only the min drops.
        min_iv = min_ev = 0
        if _has_slow_move(mon):
            est_iv = est_ev = max_iv = max_ev = 0

    min_stat = _stat_core(base, min_iv, min_ev, level) + 5
    est_stat = _stat_core(base, est_iv, est_ev, level) + 5
    max_stat = _stat_core(base, max_iv, max_ev, level) + 5

    min_mult, est_mult, max_mult = _stat_multipliers(mon, stat_name)
    return (
        min(int(min_stat * min_mult), _STAT_CAP),
        min(int(est_stat * est_mult), _STAT_CAP),
        min(int(max_stat * max_mult), _STAT_CAP),
    )


def _has_attack_based_physical_move(mon: Any) -> bool:
    for move in (mon.moves or {}).values():
        category = getattr(move, "category", None)
        if category and category.name == "PHYSICAL" and move.id not in _NON_ATTACK_PHYSICAL:
            return True
    return False


def _has_slow_move(mon: Any) -> bool:
    for move in (mon.moves or {}).values():
        if move.id in _SLOW_MOVES:
            return True
    return False


def _stat_multipliers(mon: Any, stat_name: str) -> tuple[float, float, float]:
    """(min, est, max) multipliers from boosting items and abilities for this stat."""
    lo = est = hi = 1.0
    item = getattr(mon, "item", None)
    ability = getattr(mon, "ability", None)

    boost_items = _ITEM_BOOSTS.get(stat_name)
    if boost_items:
        if item in boost_items:
            lo, est, hi = lo * _ITEM_MULT, est * _ITEM_MULT, hi * _ITEM_MULT
        elif not item:  # unknown item could be a booster
            hi *= _ITEM_MULT

    doublers = _ABILITY_DOUBLERS.get(stat_name)
    if doublers:
        if ability in doublers:
            lo, est, hi = lo * _ABILITY_MULT, est * _ABILITY_MULT, hi * _ABILITY_MULT
        else:
            possible = getattr(mon, "possible_abilities", None)
            if possible and any(a.lower().replace(" ", "") in doublers for a in possible):
                hi *= _ABILITY_MULT

    return lo, est, hi


def _is_terastallized(mon: Any) -> bool:
    return bool(getattr(mon, "terastallized", False) or getattr(mon, "is_terastallized", False))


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


def encode_pokemon_body_inplace(
    mon: Any | None,
    buffer: np.ndarray,
    mon_idx: int,
    scalar_dim: int,
    offsets: dict[str, tuple[int, int]],
    vocab: dict[str, dict[str, int]],
    vocab_lists: dict[str, list[str]],
) -> None:
    """
    Write one Pokémon's IDs and scalar block into `buffer`.

    The team-slot one-hot (last TOTAL_SLOTS entries of the block) is set even
    for an empty slot; everything else is skipped when `mon` is None. Only
    active features are written, so the blocks must already be zeroed.
    """
    body_base, _ = offsets["pokemon_body"]
    body = body_base + mon_idx * scalar_dim

    if 0 <= mon_idx < TOTAL_SLOTS:
        buffer[body + scalar_dim - TOTAL_SLOTS + mon_idx] = 1.0

    id_base, _ = offsets["pokemon_ids"]
    ids = id_base + mon_idx * 2

    if mon is None:
        return

    _, fmap = _layout_for(vocab_lists)

    # Identity
    buffer[ids] = get_id(vocab, "pokemon.species", mon.species)
    buffer[ids + 1] = get_id(vocab, "pokemon.item", mon.item)

    # HP: percent, then absolute current / max
    hp_fraction = mon.current_hp_fraction
    buffer[body + fmap["hp_int"]] = int(hp_fraction * 100)
    max_hp = estimate_stat(mon, "hp")
    hp_abs = body + fmap["hp_abs_raw"][0]
    buffer[hp_abs] = int(max_hp * hp_fraction)
    buffer[hp_abs + 1] = max_hp

    # Estimated stats: (min, est, max) each
    pos = body + fmap["stats_int"][0]
    for stat in _COMBAT_STATS:
        buffer[pos], buffer[pos + 1], buffer[pos + 2] = get_combat_bounds(mon, stat)
        pos += 3

    # Boost stages, one-hot per stat
    pos = body + fmap["boosts_raw"][0]
    for stat in _BOOST_STATS:
        buffer[pos + (mon.boosts.get(stat, 0) + _BOOST_OFFSET)] = 1.0
        pos += _BOOST_BINS

    # Level, log-scaled weight, height
    buffer[body + fmap["level_int"]] = int(mon.level)
    buffer[body + fmap["weight_int"]] = int(np.clip(np.log10(max(0.1, mon.weight)) * 5, 0, 20))
    buffer[body + fmap["height_int"]] = int(np.clip(mon.height * 10, 0, 200))

    # Flags and status-counter one-hot
    flags = body + fmap["flags_raw"][0]
    buffer[flags] = 1.0 if mon.active else 0.0
    buffer[flags + 1] = 1.0 if mon.fainted else 0.0
    buffer[flags + 2] = 1.0 if _is_terastallized(mon) else 0.0
    buffer[flags + 3 + int(np.clip(mon.status_counter, 0, _STATUS_COUNTER_MAX))] = 1.0

    # Hidden information and turn mechanics
    mech = body + fmap["mechanics_raw"][0]
    buffer[mech] = 1.0 if not mon.item else 0.0
    buffer[mech + 1] = 1.0 if not mon.ability else 0.0
    buffer[mech + 2] = float(max(0, _MAX_MOVES - len(mon.moves or {})))
    buffer[mech + 3] = float(getattr(mon, "protect_counter", 0))
    buffer[mech + 4] = 1.0 if getattr(mon, "first_turn", False) else 0.0

    # Types: current types, then Tera type in the second half of the block
    types = body + fmap["types_raw"][0]
    for ptype in (mon.type_1, mon.type_2):
        if ptype:
            _one_hot(buffer, types, vocab, "pokemon.type", ptype.name.lower())
    if mon.tera_type:
        tera = types + _vocab_len(vocab_lists, "pokemon.type")
        _one_hot(buffer, tera, vocab, "pokemon.type", mon.tera_type.name.lower())

    # Volatile effects, status, gender
    for effect in mon.effects or ():
        _one_hot(buffer, body + fmap["effects_raw"][0], vocab, "pokemon.effect", effect)
    if mon.status:
        _one_hot(buffer, body + fmap["status_raw"][0], vocab, "pokemon.status", mon.status.name.lower())
    if mon.gender:
        gender = getattr(mon.gender, "name", str(mon.gender)).lower()
        _one_hot(buffer, body + fmap["gender_raw"][0], vocab, "pokemon.gender", gender)