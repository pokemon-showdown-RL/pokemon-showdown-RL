"""
Utility functions for the Pokémon Showdown RL environment.

Provides cached name normalization, vocabulary lookups with out-of-vocabulary
tracking, and in-place two-hot encoding.
"""

from __future__ import annotations

import logging
from collections import Counter
from functools import cache
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Counts of out-of-vocabulary lookups, for debugging vocab coverage.
UNKNOWN_ENTITIES: Counter[str] = Counter()

# Separator characters dropped during normalization.
_SEPARATORS = str.maketrans("", "", " -_")


def _extract_text(value: Any) -> str:
    """Return the identifying string of a poke-env object, enum or plain string."""
    if hasattr(value, "name"):
        return str(value.name)
    if hasattr(value, "id"):
        return str(value.id)
    # Drop decorations such as " (active)" from string representations.
    return str(value).split(" (")[0]


@cache
def _clean(text: str) -> str | None:
    cleaned = text.lower().translate(_SEPARATORS).strip()
    return cleaned if cleaned and cleaned != "none" else None


def normalize_name(value: Any) -> str | None:
    """
    Normalize a poke-env object, enum or string to a lowercase ID.

    Returns None for null-like input (None, "", "None"). Results are cached
    by the extracted string, so the cache is bounded by vocabulary size and
    never holds references to battle objects.
    """
    if value is None:
        return None
    return _clean(_extract_text(value))


def get_id(vocab_map: dict[str, dict[str, int]], path: str, value: Any) -> int:
    """
    Look up the 1-based vocabulary ID of `value` under `path`.

    Index 0 is reserved across the model for padding / None / unknown, so
    known entries are shifted up by one. Misses are counted in UNKNOWN_ENTITIES.
    """
    name = normalize_name(value)
    if name is None:
        return 0

    vocab = vocab_map.get(path)
    if not vocab:
        logger.debug("Vocabulary path %r not found in vocab_map.", path)
        return 0

    idx = vocab.get(name)
    if idx is None:
        raw = getattr(value, "name", value)
        UNKNOWN_ENTITIES[f"{path} | Raw: {raw} | Normalized: {name}"] += 1
        return 0

    return idx + 1


def two_hot_encode_inplace(
    value: float,
    n_bins: int,
    buffer: np.ndarray,
    start_idx: int,
    v_min: float = 0.0,
    v_max: float = 1.0,
) -> None:
    """
    Two-hot encode `value` into buffer[start_idx : start_idx + n_bins].

    The value is clamped to [v_min, v_max] and its weight of 1.0 is split
    between the two nearest bins in proportion to distance. Only those bins
    are written, so the block must already be zeroed.
    """
    val = max(v_min, min(v_max, float(value)))
    scaled = (val - v_min) / (v_max - v_min) * (n_bins - 1)
    lower = int(scaled)

    if lower >= n_bins - 1:  # value sits on the top bin
        buffer[start_idx + n_bins - 1] = 1.0
        return

    frac = scaled - lower
    buffer[start_idx + lower] = 1.0 - frac
    buffer[start_idx + lower + 1] = frac