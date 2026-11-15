"""
Transition event encoder for Pokémon Showdown observations.

Reads one turn's raw protocol events (each a "|"-split line such as
["", "move", "p1a: Pikachu", "Thunderbolt", "p2a: Garchomp"]) and writes a
summary of what happened into the observation buffer:

- an ID block (TRANSITION_ID_DIM): latest move / actor / target / ability / item per side
- a scalar block per side (SIDE_SCALAR_DIM): FLAG_DIM event flags, then the net
  stat-stage change for each stat in STAT_ORDER, scaled by 1/6

Sides are relative: side 0 is us, side 1 the opponent. In the IDX_P1_* / IDX_P2_*
names, "P1" means our side, not Showdown's p1.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

# ORIGINAL (kept for reference):
# from utils import get_id
# CHANGE: Use the sibling module when importing pokerl.observation as a package.
from .utils import get_id

# ---------------------------------------------------------------------
# Transition ID block layout (relative to id_start)
# ---------------------------------------------------------------------

IDX_P1_MOVE_ID: Final[int] = 0
IDX_P2_MOVE_ID: Final[int] = 1

IDX_P1_ACTOR_POKEMON_ID: Final[int] = 2
IDX_P1_TARGET_POKEMON_ID: Final[int] = 3
IDX_P2_ACTOR_POKEMON_ID: Final[int] = 4
IDX_P2_TARGET_POKEMON_ID: Final[int] = 5

IDX_P1_ABILITY_ID: Final[int] = 6
IDX_P2_ABILITY_ID: Final[int] = 7

IDX_P1_ITEM_ID: Final[int] = 8
IDX_P2_ITEM_ID: Final[int] = 9

TRANSITION_ID_DIM: Final[int] = 10

# ---------------------------------------------------------------------
# Per-side scalar layout
# ---------------------------------------------------------------------

IDX_MOVED_FIRST: Final[int] = 0
IDX_DID_MOVE: Final[int] = 1
IDX_DID_SWITCH: Final[int] = 2
IDX_DID_DRAG: Final[int] = 3
IDX_DID_TERA: Final[int] = 4

IDX_GOT_CRIT: Final[int] = 5
IDX_GOT_SUPER_EFFECTIVE: Final[int] = 6
IDX_GOT_RESISTED: Final[int] = 7
IDX_GOT_IMMUNE: Final[int] = 8

IDX_FAILED: Final[int] = 9
IDX_NO_TARGET: Final[int] = 10

IDX_FAINTED: Final[int] = 11
IDX_TOOK_DAMAGE: Final[int] = 12
IDX_HEALED: Final[int] = 13

IDX_STATUS_SET: Final[int] = 14
IDX_STATUS_CLEARED: Final[int] = 15

IDX_ABILITY_SEEN: Final[int] = 16
IDX_ITEM_CHANGED: Final[int] = 17

IDX_SIDE_CONDITION_SET: Final[int] = 18
IDX_SIDE_CONDITION_CLEARED: Final[int] = 19
IDX_SIDE_CONDITION_TRIGGERED: Final[int] = 20

IDX_PIVOT_SWITCH: Final[int] = 21

IDX_FROM_ITEM: Final[int] = 22
IDX_FROM_ABILITY: Final[int] = 23
IDX_FROM_STATUS: Final[int] = 24
IDX_FROM_WEATHER: Final[int] = 25
IDX_FROM_TERRAIN: Final[int] = 26
IDX_FROM_RECOIL: Final[int] = 27
IDX_FROM_MOVE: Final[int] = 28
IDX_FROM_OTHER: Final[int] = 29

IDX_FORM_CHANGED: Final[int] = 30
IDX_STATS_RESET: Final[int] = 31
IDX_VOLATILE_SET: Final[int] = 32
IDX_VOLATILE_CLEARED: Final[int] = 33
IDX_BLOCKED: Final[int] = 34
IDX_PREPARING: Final[int] = 35
IDX_WEATHER_CHANGED: Final[int] = 36
IDX_FIELD_CHANGED: Final[int] = 37

FLAG_DIM: Final[int] = 38

STAT_ORDER: Final[tuple[str, ...]] = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
STAT_TO_LOCAL: Final[dict[str, int]] = {s: i for i, s in enumerate(STAT_ORDER)}

SIDE_SCALAR_DIM: Final[int] = FLAG_DIM + len(STAT_ORDER)
TRANSITION_SCALAR_DIM: Final[int] = 2 * SIDE_SCALAR_DIM

# ---------------------------------------------------------------------
# Event tables
# ---------------------------------------------------------------------

# ID slot per kind, indexed by side (0 = us, 1 = opponent).
_ID_SLOTS: Final = {
    "move": (IDX_P1_MOVE_ID, IDX_P2_MOVE_ID),
    "actor": (IDX_P1_ACTOR_POKEMON_ID, IDX_P2_ACTOR_POKEMON_ID),
    "target": (IDX_P1_TARGET_POKEMON_ID, IDX_P2_TARGET_POKEMON_ID),
    "ability": (IDX_P1_ABILITY_ID, IDX_P2_ABILITY_ID),
    "item": (IDX_P1_ITEM_ID, IDX_P2_ITEM_ID),
}

# Field-wide events: flag both sides.
_BOTH_SIDES_FLAGS: Final = {
    "-weather": IDX_WEATHER_CHANGED,
    "-fieldstart": IDX_FIELD_CHANGED,
    "-fieldend": IDX_FIELD_CHANGED,
    "-clearallboost": IDX_STATS_RESET,
    "-swapsideconditions": IDX_SIDE_CONDITION_SET,
}

# Side-condition events: flag the side named in the event ("p1: Player").
_SIDE_CONDITION_FLAGS: Final = {
    "-sidestart": IDX_SIDE_CONDITION_SET,
    "-sideend": IDX_SIDE_CONDITION_CLEARED,
}

# Actions: the only events that write the actor, target and move IDs.
_ACTION_FLAGS: Final = {"move": IDX_DID_MOVE, "switch": IDX_DID_SWITCH, "drag": IDX_DID_DRAG}

_FORM_CHANGE_CMDS: Final = frozenset({"-formechange", "detailschange", "replace", "-transform"})

# Events that set a single flag on the Pokémon's side.
_SIMPLE_FLAGS: Final = {
    "-end": IDX_VOLATILE_CLEARED,
    "-block": IDX_BLOCKED,
    "-prepare": IDX_PREPARING,
    "-clearboost": IDX_STATS_RESET,
    "-clearnegativeboost": IDX_STATS_RESET,
    "-setboost": IDX_STATS_RESET,
    "-terastallize": IDX_DID_TERA,
    "-crit": IDX_GOT_CRIT,
    "-supereffective": IDX_GOT_SUPER_EFFECTIVE,
    "-resisted": IDX_GOT_RESISTED,
    "-immune": IDX_GOT_IMMUNE,
    "-curestatus": IDX_STATUS_CLEARED,
    "faint": IDX_FAINTED,
}

# Events that set a flag and also record where the effect came from.
_SOURCED_FLAGS: Final = {
    "-start": IDX_VOLATILE_SET,
    "-singlemove": IDX_VOLATILE_SET,
    "-singleturn": IDX_VOLATILE_SET,
    "-mustrecharge": IDX_VOLATILE_SET,
    "-damage": IDX_TOOK_DAMAGE,
    "-sethp": IDX_TOOK_DAMAGE,
    "-heal": IDX_HEALED,
    "-status": IDX_STATUS_SET,
}

_FAIL_CMDS: Final = frozenset({"-fail", "-miss", "cant"})
_STATUS_SOURCES: Final = frozenset({"brn", "psn", "tox", "par", "slp", "frz"})
_WEATHER_WORDS: Final = ("rain", "sun", "snow", "sand")
_MAX_STAGE: Final[float] = 6.0

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def transition_id_dim() -> int:
    return TRANSITION_ID_DIM


def transition_scalar_dim() -> int:
    return TRANSITION_SCALAR_DIM


def _side_of(token: Any, self_is_p1: bool) -> int | None:
    """0 if `token` names our side ("p1a: ..." when we are p1), 1 for the opponent, else None."""
    if not isinstance(token, str):
        return None
    token = token.strip()
    if token.startswith("p1"):
        abs_side = 0
    elif token.startswith("p2"):
        abs_side = 1
    else:
        return None
    return abs_side if self_is_p1 else 1 - abs_side


def _extract_name(token: Any) -> str:
    """'p1a: Pikachu' -> 'Pikachu'; 'Pikachu, L92, M' -> 'Pikachu'; non-strings -> ''."""
    if not isinstance(token, str):
        return ""
    name = token.strip()
    if ":" in name:
        name = name.partition(":")[2].strip()
    return name.partition(",")[0].strip()


def _effect_name(raw: Any, prefix: str) -> str:
    """'ability: Intimidate' -> 'Intimidate' (the prefix is optional); non-strings -> ''."""
    if not isinstance(raw, str):
        return ""
    name = raw.strip()
    if name.lower().startswith(prefix):
        name = name.split(":", 1)[1].strip()
    return name


def _split_args_and_tags(parts: list[Any]) -> tuple[list[Any], dict[str, Any]]:
    """Separate plain arguments from '[key] value' tags; a bare '[key]' maps to True."""
    plain: list[Any] = []
    tags: dict[str, Any] = {}
    for part in parts:
        if isinstance(part, str) and part.startswith("[") and "]" in part:
            key, rest = part[1:].split("]", 1)
            tags[key.strip().lower()] = rest.strip() or True
        else:
            plain.append(part)
    return plain, tags


def _base(sc_start: int, side: int) -> int:
    return sc_start + side * SIDE_SCALAR_DIM


def _write_id(
    buffer: np.ndarray,
    id_start: int,
    kind: str,
    side: int,
    vocab: dict[str, dict[str, int]],
    path: str,
    name: str,
) -> None:
    """Write `name`'s vocab ID into the side's `kind` slot; empty names are skipped."""
    if name:
        buffer[id_start + _ID_SLOTS[kind][side]] = get_id(vocab, path, name.lower())


def _add_stat_delta(buffer: np.ndarray, base: int, stat_name: Any, delta: float) -> None:
    j = STAT_TO_LOCAL.get(str(stat_name).lower())
    if j is not None:
        buffer[base + FLAG_DIM + j] += float(delta) / _MAX_STAGE


def _source_flag(source: str) -> int:
    """Map a lowercased [from] / [source] value to its FROM_* flag."""
    if source == "recoil":
        return IDX_FROM_RECOIL
    if source.startswith("item:"):
        return IDX_FROM_ITEM
    if source.startswith("ability:"):
        return IDX_FROM_ABILITY
    if source.startswith("move:"):
        return IDX_FROM_MOVE
    if "terrain" in source:
        return IDX_FROM_TERRAIN
    if source in _STATUS_SOURCES:
        return IDX_FROM_STATUS
    if any(word in source for word in _WEATHER_WORDS):
        return IDX_FROM_WEATHER
    return IDX_FROM_OTHER


def _mark_source_flags(buffer: np.ndarray, base: int, tags: dict[str, Any]) -> None:
    """Flag where an effect came from, using its [fromitem], [from] or [source] tag."""
    if tags.get("fromitem"):
        buffer[base + IDX_FROM_ITEM] = 1.0
    source = tags.get("from") or tags.get("source")
    if isinstance(source, str):
        source = source.strip().lower()
        if source:
            buffer[base + _source_flag(source)] = 1.0


# ---------------------------------------------------------------------
# Main encoder
# ---------------------------------------------------------------------


def encode_transitions_inplace(
    events: list[list[str]],
    buffer: np.ndarray,
    id_start: int,
    sc_start: int,
    vocab: dict[str, dict[str, int]],
    self_is_p1: bool,
) -> None:
    """
    Write one turn's transition summary into `buffer`.

    IDs go to buffer[id_start : id_start + TRANSITION_ID_DIM] and side scalars to
    buffer[sc_start : sc_start + TRANSITION_SCALAR_DIM]. Flags are only set and
    stat changes are added, so both blocks must already be zeroed. When the same
    ID slot is written more than once in a turn, the latest event wins.
    """
    first_action_seen = False

    for event in events or ():
        if len(event) < 2:
            continue

        cmd = event[1]
        actor = event[2] if len(event) > 2 else ""
        side = _side_of(actor, self_is_p1)
        args, tags = _split_args_and_tags(event[3:])

        flag = _BOTH_SIDES_FLAGS.get(cmd)
        if flag is not None:
            buffer[_base(sc_start, 0) + flag] = 1.0
            buffer[_base(sc_start, 1) + flag] = 1.0
            continue

        flag = _SIDE_CONDITION_FLAGS.get(cmd)
        if flag is not None:
            if side is not None:
                buffer[_base(sc_start, side) + flag] = 1.0
            continue

        # Everything below is about one Pokémon and needs its side.
        if side is None:
            continue
        base = _base(sc_start, side)

        flag = _ACTION_FLAGS.get(cmd)
        if flag is not None:
            buffer[base + flag] = 1.0
            if not first_action_seen:
                buffer[base + IDX_MOVED_FIRST] = 1.0
                first_action_seen = True

            details = args[0] if args else None
            species = _extract_name(actor) or _extract_name(details)
            _write_id(buffer, id_start, "actor", side, vocab, "pokemon.species", species)

            if cmd == "move":
                if args:
                    buffer[id_start + _ID_SLOTS["move"][side]] = get_id(vocab, "move.id", args[0].lower())
                if len(args) > 1 and args[1]:
                    target = _extract_name(args[1])
                    _write_id(buffer, id_start, "target", side, vocab, "pokemon.species", target)
            elif cmd == "switch" and tags.get("from"):
                buffer[base + IDX_PIVOT_SWITCH] = 1.0
                buffer[base + IDX_FROM_MOVE] = 1.0

            if tags.get("notarget"):
                buffer[base + IDX_NO_TARGET] = 1.0
            continue

        if cmd in _FORM_CHANGE_CMDS:
            buffer[base + IDX_FORM_CHANGED] = 1.0
            details = args[0] if args else None
            species = _extract_name(actor) or _extract_name(details)
            _write_id(buffer, id_start, "actor", side, vocab, "pokemon.species", species)
            continue

        flag = _SIMPLE_FLAGS.get(cmd)
        if flag is not None:
            buffer[base + flag] = 1.0
            continue

        flag = _SOURCED_FLAGS.get(cmd)
        if flag is not None:
            buffer[base + flag] = 1.0
            _mark_source_flags(buffer, base, tags)
            if cmd == "-damage" and args and "fnt" in str(args[0]).lower():
                buffer[base + IDX_FAINTED] = 1.0
            continue

        if cmd in _FAIL_CMDS:
            buffer[base + IDX_FAILED] = 1.0
            if tags.get("notarget"):
                buffer[base + IDX_NO_TARGET] = 1.0

        elif cmd in ("-boost", "-unboost"):
            if len(args) >= 2:
                try:
                    amount = float(args[1])
                except ValueError:
                    amount = 0.0
                _add_stat_delta(buffer, base, args[0], amount if cmd == "-boost" else -amount)

        elif cmd in ("-ability", "-activate"):
            buffer[base + IDX_ABILITY_SEEN] = 1.0
            if args:
                head = str(args[0]).strip().lower()
                if head.startswith("ability:"):
                    buffer[base + IDX_FROM_ABILITY] = 1.0
                    ability = _effect_name(args[0], "ability:")
                    _write_id(buffer, id_start, "ability", side, vocab, "pokemon.ability", ability)
                elif head.startswith("move:"):
                    buffer[base + IDX_SIDE_CONDITION_TRIGGERED] = 1.0
                    buffer[base + IDX_FROM_MOVE] = 1.0

        elif cmd in ("-enditem", "-item"):
            buffer[base + IDX_ITEM_CHANGED] = 1.0
            if args:
                item = _effect_name(args[0], "item:")
                _write_id(buffer, id_start, "item", side, vocab, "pokemon.item", item)