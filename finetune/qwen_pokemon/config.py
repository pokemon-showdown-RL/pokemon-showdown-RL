"""All experiment constants and runtime parameters in one place."""
from __future__ import annotations

from dataclasses import dataclass, replace

BASE_MODEL = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BATTLE_FORMAT = "gen9randombattle"
NODE_VERSION = "v22.22.0"
SHOWDOWN_COMMIT = "a5df8274e85b0889bf2a9b3422a08b39732374fc"
SHOWDOWN_PORT = 8000
PUBLISHED_ADAPTER = "theoriclabs/qwen3-0.6b-pokemon-showdown"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class RunConfig:
    """Defaults reproduce the upstream H100 job (except publishing is opt-in)."""

    sample: bool = False
    data_battles: int = 3000
    eval_battles: int = 200
    epochs: int = 1
    batch_size: int = 32
    gradient_accumulation: int = 1
    inference_batch_size: int = 64
    max_concurrent_battles: int = 32
    seed: int = 0
    cpu_smoke: bool = False
    push: bool = False
    hub_repo: str | None = None
    work_dir: str | None = None
    output_dir: str | None = None
    checkpoint_every: int = 0  # Optimizer updates; 0 disables checkpointing
    checkpoint_repo: str | None = None  # Private Hugging Face USER/REPO
    checkpoint_dir: str | None = None  # Local durable location (default: outputs/checkpoints)
    resume: bool = False

    def resolved(self) -> RunConfig:
        """Apply upstream sample / smoke settings, then validate."""
        cfg = self
        if cfg.sample:
            cfg = replace(cfg, data_battles=60, eval_battles=20, epochs=1)
        if cfg.cpu_smoke:
            # Match the original source's tiny local smoke experiment, not a full run.
            cfg = replace(cfg, data_battles=10, eval_battles=4, epochs=1,
                          batch_size=min(cfg.batch_size, 4),
                          inference_batch_size=min(cfg.inference_batch_size, 4),
                          max_concurrent_battles=min(cfg.max_concurrent_battles, 4))
        for name in ("data_battles", "eval_battles", "epochs", "batch_size",
                     "gradient_accumulation", "inference_batch_size", "max_concurrent_battles"):
            if getattr(cfg, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if cfg.push and (not cfg.hub_repo or "/" not in cfg.hub_repo):
            raise ValueError("Publishing requires --hub-repo USER/REPO; no default upload target")
        if cfg.sample and cfg.push:
            raise ValueError("Sample runs must not publish adapters")
        if cfg.checkpoint_every < 0:
            raise ValueError("checkpoint_every must be nonnegative")
        if cfg.checkpoint_repo and "/" not in cfg.checkpoint_repo:
            raise ValueError("checkpoint_repo must be USER/REPO")
        if (cfg.checkpoint_repo or cfg.resume) and not cfg.checkpoint_every:
            raise ValueError("checkpoint_every must be positive when using checkpoint_repo or resume")
        if cfg.cpu_smoke and cfg.checkpoint_repo:
            raise ValueError("CPU smoke runs should use local checkpoints, not remote")
        return cfg
