"""
Observation assembler for Pokémon Showdown reinforcement learning.

Turns a poke-env Battle (plus the turn's protocol events) into one flat NumPy
vector by running each feature encoder into a shared buffer, and maps between
policy action indices and poke-env orders.

Observation blocks, in order (see `layout` / `offsets`): Pokémon bodies,
Pokémon IDs, ability IDs, move IDs, move scalars, global scalars, transition
IDs, transition scalars, action mask.

Action space (ACTION_DIM = 14):
    0-3    use the move in slot 0-3
    4-9    switch to team slot 0-5
    10-13  Terastallize and use the move in slot 0-3
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

# ORIGINAL (kept for reference):
# from abilities import ABILITY_SLOTS_PER_MON, encode_ability_inplace
# from field import encode_global_inplace, global_scalar_dim
# from moves import MOVES_PER_MON, encode_moves_inplace, get_move_metadata
# from pokemon import encode_pokemon_body_inplace, get_pokemon_metadata
# from transitions import (
#     SIDE_SCALAR_DIM,
#     encode_transitions_inplace,
#     transition_id_dim,
#     transition_scalar_dim,
# )
# CHANGE: Use sibling modules so factory.py can import the assembler as a package.
from .abilities import ABILITY_SLOTS_PER_MON, encode_ability_inplace
from .field import encode_global_inplace, global_scalar_dim
from .moves import MOVES_PER_MON, encode_moves_inplace, get_move_metadata
from .pokemon import encode_pokemon_body_inplace, get_pokemon_metadata
from .transitions import (
    SIDE_SCALAR_DIM,
    encode_transitions_inplace,
    transition_id_dim,
    transition_scalar_dim,
)

VOCAB_PATH = "vocab.json"
TEAM_SIZE = 6
N_SLOTS = 2 * TEAM_SIZE  # 6 own + 6 opponent
ACTION_DIM = 14
_SWITCH_OFFSET = 4  # actions 4-9
_TERA_OFFSET = 10  # actions 10-13

_GLOBAL_SCALAR_NAMES = {0: "turn_int", 1: "p1_tera_flag", 2: "p2_tera_flag"}
_TRANSITION_ID_NAMES = (
    "P1_Move", "P2_Move", "P1_Actor", "P1_Target", "P2_Actor",
    "P2_Target", "P1_Abil", "P2_Abil", "P1_Item", "P2_Item",
)


class ObservationAssembler:
    """
    Converts Battle states into numerical observations.

    Owns the observation layout and maps policy action indices to and from
    game-engine orders.
    """

    def __init__(self, vocab: dict[str, list[str]] | None = None):
        """
        Args:
            vocab: Vocabulary lists per category (species, items, moves, ...).
                Loaded from vocab.json when omitted.
        """
        if vocab is None:
            vocab = self._load_vocab(VOCAB_PATH)

        self.vocab_lists = vocab
        self.vocab_map = {
            category: {item.lower(): i for i, item in enumerate(items)}
            for category, items in vocab.items()
        }

        # Block sizes that depend on vocab sizes (e.g. the number of types).
        self.meta = self.get_schema_metadata(vocab)
        self.pokemon_scalar_dim = self.meta["dim_pokemon_body"]
        self.move_scalar_dim = self.meta["dim_move_scalars"]
        self.global_dim = self.meta["dim_global_scalars"]
        self.transition_id_dim = self.meta["dim_transition_ids"]
        self.transition_scalar_dim = self.meta["dim_transition_scalars"]
        self.action_dim = self.meta["action_dim"]

        # (name, shape, size) for each block of the flat observation, in order.
        self.layout = [
            _block("pokemon_body", N_SLOTS, self.pokemon_scalar_dim),
            _block("pokemon_ids", N_SLOTS, 2),
            _block("ability_ids", N_SLOTS, ABILITY_SLOTS_PER_MON),
            _block("move_ids", N_SLOTS, MOVES_PER_MON),
            _block("move_scalars", N_SLOTS, self.move_scalar_dim),
            _block("global_scalars", self.global_dim),
            _block("transition_ids", self.transition_id_dim),
            _block("transition_scalars", self.transition_scalar_dim),
            _block("action_mask", self.action_dim),
        ]

        self.offsets = {}
        pos = 0
        for name, _, size in self.layout:
            self.offsets[name] = (pos, pos + size)
            pos += size
        self.meta["offsets"] = self.offsets
        self.total_dim = pos
        self.calc_buf = np.zeros(self.total_dim, dtype=np.float16)

    @staticmethod
    def _load_vocab(path: str) -> dict[str, list[str]]:
        """Load the vocabulary JSON file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Vocabulary file not found at {path}")
        with open(path, "r") as f:
            return json.load(f)

    # -----------------------------------------------------------------
    # Observation
    # -----------------------------------------------------------------

    def assemble(self, battle: Any, events: list[list[str]] | None = None) -> np.ndarray:
        """
        Encode `battle` and this turn's protocol `events` as a vector of shape (total_dim,).

        Returns a copy; the internal buffer is reused between calls.
        """
        buf = self.calc_buf
        buf.fill(0)
        off = self.offsets

        self_team = list(battle.team.values())
        opp_team = list(battle.opponent_team.values())

        for slot in range(N_SLOTS):
            is_self = slot < TEAM_SIZE
            team = self_team if is_self else opp_team
            team_idx = slot % TEAM_SIZE
            mon = team[team_idx] if team_idx < len(team) else None

            encode_pokemon_body_inplace(
                mon, buf, slot, self.pokemon_scalar_dim, off, self.vocab_map, self.vocab_lists
            )
            encode_ability_inplace(mon, buf, slot, off, self.vocab_map)

            # Only our active Pokémon has moves we can choose right now.
            available_move_ids = []
            if is_self and mon and mon.active and battle.available_moves:
                available_move_ids = [m.id for m in battle.available_moves]
            encode_moves_inplace(
                mon, buf, slot, self.move_scalar_dim, off, self.vocab_map, self.vocab_lists,
                is_self=is_self, available_move_ids=available_move_ids,
            )

        encode_global_inplace(battle, buf, off["global_scalars"], self.vocab_map, self.vocab_lists)

        # Unknown or missing roles are treated as p1.
        self_is_p1 = getattr(battle, "player_role", None) != "p2"
        encode_transitions_inplace(
            events, buf, off["transition_ids"][0], off["transition_scalars"][0],
            self.vocab_map, self_is_p1=self_is_p1,
        )

        mask_start, mask_end = off["action_mask"]
        buf[mask_start:mask_end] = self.create_action_mask(battle, self_team)

        return buf.copy()

    # -----------------------------------------------------------------
    # Actions
    # -----------------------------------------------------------------

    def create_action_mask(self, battle: Any, self_team: list[Any]) -> np.ndarray:
        """
        Valid-action mask (1.0 = allowed) from poke-env's available moves and switches.

        If no action would be allowed, action 0 is enabled so the policy always
        has a choice (except when there is no active Pokémon at all).
        """
        mask = np.zeros(self.action_dim, dtype=np.float32)
        active_mon = battle.active_pokemon
        if not active_mon:
            return mask

        if battle.available_moves:
            move_ids = _move_ids(active_mon)
            for move in battle.available_moves:
                if move.id in move_ids:
                    slot = move_ids.index(move.id)
                    if slot < MOVES_PER_MON:
                        mask[slot] = 1.0
                        if battle.can_tera:
                            mask[_TERA_OFFSET + slot] = 1.0
                elif move.id == "struggle":
                    mask[0] = 1.0
            # Available moves that match no known slot (e.g. after Transform).
            if not mask[:MOVES_PER_MON].any():
                mask[0] = 1.0

        # poke-env's available_switches already accounts for trapping and fainting.
        for mon in battle.available_switches or ():
            try:
                team_idx = self_team.index(mon)
            except ValueError:
                continue
            if team_idx < TEAM_SIZE:
                mask[_SWITCH_OFFSET + team_idx] = 1.0

        if not mask.any():
            mask[0] = 1.0
        return mask

    def map_index_to_order(self, index: int, battle: Any) -> tuple[str | Any, dict]:
        """
        Map a policy action index to (poke-env Move or Pokémon, order kwargs).

        Returns ("DEFAULT", {}) when nothing sensible matches.
        """
        active_mon = battle.active_pokemon
        if not active_mon:
            return "DEFAULT", {}

        if 0 <= index <= 3 or 10 <= index <= 13:  # move, or Tera + move
            move_slot = index if index <= 3 else index - _TERA_OFFSET
            move_ids = _move_ids(active_mon)
            if move_slot < len(move_ids):
                wanted = move_ids[move_slot]
                for move in battle.available_moves:
                    if move.id == wanted:
                        return move, ({"terastallize": True} if index >= _TERA_OFFSET else {})
                    if move.id == "struggle" and move_slot == 0:
                        return move, {}

            # Fall back to the first available move, then the first switch.
            if battle.available_moves:
                return battle.available_moves[0], {}
            if battle.available_switches:
                return battle.available_switches[0], {}
            return "DEFAULT", {}

        if 4 <= index <= 9:  # switch
            team = list(battle.team.values())
            team_idx = index - _SWITCH_OFFSET
            if team_idx < len(team) and team[team_idx]:
                return team[team_idx], {}

        return "DEFAULT", {}

    def map_order_to_index(self, order: Any, battle: Any) -> int:
        """Reverse of map_index_to_order for a poke-env BattleOrder (used for imitation learning)."""
        if not order:
            return 0  # string / DEFAULT orders
        choice = getattr(order, "order", None)
        if not choice:
            return 0

        if hasattr(choice, "id"):  # a Move
            active_mon = battle.active_pokemon
            if not active_mon:
                return 0
            move_ids = _move_ids(active_mon)
            if choice.id not in move_ids:
                return 0  # includes Struggle
            slot = move_ids.index(choice.id)
            return slot + _TERA_OFFSET if getattr(order, "terastallize", False) else slot

        if hasattr(choice, "current_hp"):  # a Pokémon
            team = list(battle.team.values())
            try:
                return _SWITCH_OFFSET + team.index(choice)
            except ValueError:
                return _SWITCH_OFFSET

        return 0

    # -----------------------------------------------------------------
    # Schema
    # -----------------------------------------------------------------

    @staticmethod
    def get_schema_metadata(vocab_lists: dict[str, list[str]] | None = None) -> dict[str, Any]:
        """Block sizes, per-feature maps and vocab sizes for the observation schema."""
        if vocab_lists is None:
            vocab_lists = ObservationAssembler._load_vocab(VOCAB_PATH)

        move_meta = get_move_metadata(vocab_lists)
        pok_meta = get_pokemon_metadata(vocab_lists)

        def vocab_size(path: str) -> int:
            return len(vocab_lists.get(path, [])) + 1  # + padding/unknown

        return {
            "dim_pokemon_body": pok_meta["scalar_dim"],
            "dim_move_scalars": move_meta["single_move_dim"] * MOVES_PER_MON,
            "dim_transition_ids": transition_id_dim(),
            "dim_transition_scalars": transition_scalar_dim(),
            "dim_global_scalars": global_scalar_dim(vocab_lists),
            "feature_map": {
                "body": pok_meta["feature_map"],
                "move": move_meta["feature_map"],
                "global": {"turn_int": 0, "remainder_raw": (1, None)},
                "transition": {
                    "move_ids": (0, 2), "pokemon_ids": (2, 6), "ability_ids": (6, 8), "item_ids": (8, 10),
                },
            },
            "faint_internal_idx": pok_meta["faint_internal_idx"],
            "vocab_pokemon": vocab_size("pokemon.species"),
            "vocab_item": vocab_size("pokemon.item"),
            "vocab_ability": vocab_size("pokemon.ability"),
            "vocab_move": vocab_size("move.id"),
            "vocab_type": vocab_size("pokemon.type"),
            "action_dim": ACTION_DIM,
            "n_pokemon_slots": N_SLOTS,
            "n_move_slots": MOVES_PER_MON,
            "n_ability_slots": ABILITY_SLOTS_PER_MON,
            "n_transition_ids": transition_id_dim(),
        }

    def translate_relative_index(self, block_name: str, relative_idx: int) -> str:
        """Human-readable name for an index within one observation block (for debugging)."""
        meta = self.meta
        try:
            if block_name == "pokemon_body":
                slot, idx = divmod(relative_idx, self.pokemon_scalar_dim)
                name = _feature_name(meta["feature_map"]["body"], idx)
                if name is not None:
                    return f"{_slot_label(slot)}.{name}"

            elif block_name == "move_scalars":
                per_mon = meta["dim_move_scalars"]  # all four moves of one Pokémon
                slot, idx_in_mon = divmod(relative_idx, per_mon)
                move_num, idx_in_move = divmod(idx_in_mon, per_mon // MOVES_PER_MON)
                name = _feature_name(meta["feature_map"]["move"], idx_in_move)
                if name is not None:
                    return f"{_slot_label(slot)}.Move{move_num}.{name}"

            elif block_name == "global_scalars":
                return _GLOBAL_SCALAR_NAMES.get(relative_idx, f"weather_or_side_condition[{relative_idx}]")

            elif block_name == "transition_ids":
                if relative_idx < len(_TRANSITION_ID_NAMES):
                    return _TRANSITION_ID_NAMES[relative_idx]
                return f"TransID[{relative_idx}]"

            elif block_name == "transition_scalars":
                side = "P1" if relative_idx < SIDE_SCALAR_DIM else "P2"
                return f"{side}_Transition_Scalar[{relative_idx % SIDE_SCALAR_DIM}]"

        except Exception:
            pass

        return f"Unknown[{relative_idx}]"


def _block(name: str, *shape: int) -> tuple[str, tuple[int, ...], int]:
    """A layout entry: (name, shape, flat size)."""
    return name, shape, math.prod(shape)


def _move_ids(mon: Any) -> list[str]:
    return [move.id for move in mon.moves.values()]


def _slot_label(slot: int) -> str:
    """'P1_Mon0'..'P1_Mon5' for our team slots, 'P2_Mon0'.. for the opponent's."""
    return f"P{slot // TEAM_SIZE + 1}_Mon{slot % TEAM_SIZE}"


def _feature_name(feature_map: dict[str, Any], idx: int) -> str | None:
    """Name of the feature at `idx`, with the offset inside multi-slot features ('boosts_raw[7]')."""
    for name, pos in feature_map.items():
        if isinstance(pos, tuple) and pos[0] <= idx < pos[1]:
            return f"{name}[{idx - pos[0]}]"
        if pos == idx:
            return name
    return None