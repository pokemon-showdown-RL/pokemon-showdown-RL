"""
Network factory for PokeTransformer.

Every component that needs the network -- the learner, the inference actor and
the (future) checkpoint player -- must build it through this module so that
their architectures always match.

Sources of truth
----------------
* ``config.ModelConfig``       -> architecture hyperparameters (embedding sizes,
                                  layers, heads, kv-cache length, ...)
* ``config.RunConfig``         -> ``env.act_dim``, ``learner.v_bins`` and the
                                  vocabulary path (``obs.vocab_path``)
* ``obs_assembler.ObservationAssembler`` -> observation schema metadata
                                  (``assembler.meta``: input sizes, vocab sizes,
                                  slot counts, offsets)

Usage
-----
    from config import RunConfig
    from factory import build_model, architecture_fingerprint

    cfg = RunConfig.default()
    model = build_model(cfg, device="cuda")                  # learner
    actor = build_model(cfg, device="cuda", eval_mode=True)  # inference actor

    # Checkpoint player: refuse to load weights from a different architecture.
    fp = architecture_fingerprint(cfg)
    assert fp == saved_fingerprint

Notes
-----
* The model always receives the *instance* ``assembler.meta`` (it includes the
  ``offsets`` entry that ``get_schema_metadata`` alone does not), built from the
  vocabulary at ``cfg.obs.vocab_path`` -- not whichever ``vocab.json`` happens
  to be in the current working directory.
* ``learner.device`` / ``infer.device`` are intentionally NOT used here: the
  caller says where the model should live via ``device``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import torch
import torch.nn as nn

from config import RunConfig
from obs_assembler import ObservationAssembler

logger = logging.getLogger(__name__)

__all__ = [
    "load_vocab",
    "build_assembler",
    "model_kwargs",
    "architecture_spec",
    "architecture_fingerprint",
    "build_model",
]


# ----------------------------------------------------------------------
# Observation side
# ----------------------------------------------------------------------
def _resolve_path(path: Union[str, Path]) -> Path:
    """Resolve ``path`` as given, then relative to this file's directory."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    alt = Path(__file__).resolve().parent / p
    return alt if alt.exists() else p


def load_vocab(cfg: Optional[RunConfig] = None) -> Dict[str, List[str]]:
    """Load the vocabulary named by ``cfg.obs.vocab_path``."""
    cfg = cfg or RunConfig.default()
    path = _resolve_path(cfg.obs.vocab_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found: {cfg.obs.vocab_path!r} "
            f"(also looked next to factory.py)"
        )
    with open(path, "r") as f:
        return json.load(f)


def build_assembler(
    cfg: Optional[RunConfig] = None,
    vocab: Optional[Dict[str, List[str]]] = None,
) -> ObservationAssembler:
    """Create the ObservationAssembler for this config.

    Args:
        cfg: run config (defaults to ``RunConfig.default()``).
        vocab: pre-loaded vocabulary, to avoid reading the file twice.
    """
    cfg = cfg or RunConfig.default()
    vocab = vocab if vocab is not None else load_vocab(cfg)
    return ObservationAssembler(vocab=vocab)


# ----------------------------------------------------------------------
# Architecture description
# ----------------------------------------------------------------------
def model_kwargs(cfg: RunConfig, meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Keyword arguments for ``PokeTransformer(...)``.

    This is the one place that maps config fields onto constructor arguments.
    Dict-valued settings are copied so the model can never mutate the
    (frozen) config.
    """
    act_dim = int(cfg.env.act_dim)
    if "action_dim" in meta and int(meta["action_dim"]) != act_dim:
        raise ValueError(
            f"EnvConfig.act_dim ({act_dim}) does not match the observation "
            f"schema's action_dim ({meta['action_dim']})"
        )

    m = cfg.model
    return dict(
        act_dim=act_dim,
        meta=meta,
        emb_dims=dict(m.emb_dims),
        out_dims=dict(m.out_dims),
        bank_dims=dict(m.bank_dims),
        bank_ranges=dict(m.bank_ranges),
        n_heads=int(m.n_heads),
        n_layers=int(m.n_layers),
        v_bins=int(cfg.learner.v_bins),
        ff_expansion=float(m.ff_expansion),
        dropout=float(m.dropout),
        kv_cache_len=int(m.kv_cache_len),
    )


def _vocab_sha(vocab: Mapping[str, List[str]]) -> str:
    """Hash of vocabulary contents *and order* (ids index embeddings)."""
    blob = json.dumps(vocab, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def architecture_spec(
    cfg: Optional[RunConfig] = None,
    assembler: Optional[ObservationAssembler] = None,
) -> Dict[str, Any]:
    """JSON-serialisable description of everything that fixes the network's
    shape and the meaning of its inputs. Store it next to checkpoints."""
    cfg = cfg or RunConfig.default()
    assembler = assembler or build_assembler(cfg)

    kwargs = model_kwargs(cfg, assembler.meta)
    kwargs.pop("meta")
    # feature_map only holds human-readable names; it does not affect shapes.
    meta = {k: v for k, v in assembler.meta.items() if k != "feature_map"}

    return {
        "model": kwargs,
        "obs_meta": meta,
        "vocab_sha": _vocab_sha(assembler.vocab_lists),
    }


def architecture_fingerprint(
    cfg: Optional[RunConfig] = None,
    assembler: Optional[ObservationAssembler] = None,
) -> str:
    """Short stable hash of :func:`architecture_spec`.

    Two processes with the same fingerprint build the same network with the
    same input semantics.
    """
    spec = architecture_spec(cfg, assembler)
    blob = json.dumps(spec, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def build_model(
    cfg: Optional[RunConfig] = None,
    *,
    assembler: Optional[ObservationAssembler] = None,
    device: Optional[Union[str, torch.device]] = None,
    eval_mode: bool = False,
    state_dict: Optional[Mapping[str, torch.Tensor]] = None,
    strict: bool = True,
) -> nn.Module:
    """Build the PokeTransformer described by ``cfg``.

    Args:
        cfg: run config (defaults to ``RunConfig.default()``).
        assembler: reuse an existing assembler (must have been built from the
            same config) instead of creating a new one.
        device: where to place the model. None leaves it on CPU.
        eval_mode: call ``model.eval()`` (inference actor / checkpoint player).
        state_dict: optional weights to load right after construction.
        strict: forwarded to ``load_state_dict``.

    Returns:
        The initialised model.
    """
    # Imported lazily: ppo_core may itself import config.
    from ppo_core import PokeTransformer

    cfg = cfg or RunConfig.default()
    assembler = assembler or build_assembler(cfg)

    model = PokeTransformer(**model_kwargs(cfg, assembler.meta))

    if state_dict is not None:
        model.load_state_dict(state_dict, strict=strict)
    if device is not None:
        model.to(device)
    if eval_mode:
        model.eval()

    logger.debug("Built PokeTransformer (fingerprint=%s)",
                 architecture_fingerprint(cfg, assembler))
    return model
