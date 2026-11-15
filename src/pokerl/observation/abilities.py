"""
Ability encoder for Pokémon Showdown observations.

Each Pokémon gets a block of ABILITY_SLOTS_PER_MON ability IDs. Slot 0 holds
the confirmed ability; the remaining slots hold the abilities its species can
have, which accounts for hidden information about the opponent.
"""

from __future__ import annotations

import logging
from itertools import islice
from typing import Any, Final

import numpy as np

# ORIGINAL (kept for reference):
# from utils import get_id
# CHANGE: Use the sibling module when importing pokerl.observation as a package.
from .utils import get_id

logger = logging.getLogger(__name__)

ABILITY_SLOTS_PER_MON: Final[int] = 4
_VOCAB_PATH: Final[str] = "pokemon.ability"


def encode_ability_inplace(
    mon: Any | None,
    buffer: np.ndarray,
    mon_idx: int,
    offsets: dict[str, tuple[int, int]],
    vocab: dict[str, dict[str, int]],
) -> None:
    """
    Write one Pokémon's ability-ID block into `buffer`.

    Only known slots are written, so the block must already be zeroed
    (ID 0 means None/padding). An empty team slot writes nothing.

    Args:
        mon: poke-env Pokemon, or None for an empty team slot.
        buffer: Observation buffer.
        mon_idx: Team slot (0-5 self, 6-11 opponent).
        offsets: Feature offsets; needs "ability_ids" -> (start, end).
        vocab: Vocabulary map passed to get_id.
    """
    try:
        base_start, _ = offsets["ability_ids"]
    except KeyError:
        logger.error("Offset 'ability_ids' not found in provided offsets dictionary.")
        return

    start = base_start + mon_idx * ABILITY_SLOTS_PER_MON

    if mon is None:
        return

    # Slot 0: the ability confirmed or revealed in battle.
    try:
        buffer[start] = get_id(vocab, _VOCAB_PATH, mon.ability)
    except Exception as e:
        logger.warning("Failed to encode confirmed ability for %s: %s", mon.species, e)

    # Slots 1-3: abilities the species could have.
    possible = getattr(mon, "possible_abilities", None) or ()
    for slot, ability in enumerate(islice(possible, ABILITY_SLOTS_PER_MON - 1), start=1):
        try:
            buffer[start + slot] = get_id(vocab, _VOCAB_PATH, ability)
        except Exception as e:
            logger.debug(
                "Error encoding possible ability slot %d for %s: %s", slot, mon.species, e
            )