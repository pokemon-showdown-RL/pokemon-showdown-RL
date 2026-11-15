"""Build the shared network for the learner, inference actor and checkpoint player.

Implements models_and_rl_File_Guide.pdf, page 5 (RunConfig.make_model).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from pokerl.observation.assembler import ObservationAssembler

if TYPE_CHECKING:
    from .transformer import PokeTransformer


def build_model(cfg: Any) -> PokeTransformer:
    """Construct a PokeTransformer using run settings and observation metadata.

    Required settings:
        cfg.obs.vocab_path: vocabulary JSON path, e.g. "data/vocab.json".
        cfg.env.act_dim: 14, matching the observation action space.
        cfg.model: emb_dims, out_dims, bank_dims, bank_ranges, n_heads,
            n_layers, kv_cache_len, ff_expansion and dropout.
        cfg.learner.v_bins: number of value bins (51 in the guide).

    Relative vocabulary paths are relative to the working directory. Device,
    dtype, train/eval mode and checkpoint loading are left to the caller.
    ff_expansion and dropout are forwarded; the current transformer ignores
    them, as noted in the guide. PyTorch is required when building the model.
    """
    with open(cfg.obs.vocab_path, encoding="utf-8") as stream:
        assembler = ObservationAssembler(json.load(stream))

    if cfg.env.act_dim != assembler.action_dim:
        raise ValueError(
            f"act_dim ({cfg.env.act_dim}) must match the observation action "
            f"space ({assembler.action_dim})"
        )

    from .transformer import PokeTransformer

    return PokeTransformer(
        act_dim=cfg.env.act_dim,
        meta=assembler.meta,
        emb_dims=cfg.model.emb_dims,
        out_dims=cfg.model.out_dims,
        bank_dims=cfg.model.bank_dims,
        bank_ranges=cfg.model.bank_ranges,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        kv_cache_len=cfg.model.kv_cache_len,
        v_bins=cfg.learner.v_bins,
        ff_expansion=cfg.model.ff_expansion,
        dropout=cfg.model.dropout,
    )
