"""Crash-resilient LoRA checkpoints, with optional off-machine Hugging Face storage.

The remote repo must be PRIVATE and explicitly chosen by the user. The original
training data is uploaded before training so a resumed job can use the identical
ordered examples. Each versioned checkpoint is uploaded BEFORE its latest.json
pointer; interruption during upload leaves the prior pointer valid.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

from .config import BASE_MODEL, BASE_REVISION, BATTLE_FORMAT, LORA_TARGETS, RunConfig, SHOWDOWN_COMMIT

SCHEMA = 1
DATA_NAME = "expert_decisions.jsonl"
LATEST_NAME = "latest.json"


def sha256_file(path: Path) -> str:
    hash_obj = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hash_obj.update(block)
    return hash_obj.hexdigest()


def signature_for_training(cfg: RunConfig, data_hash: str, example_count: int) -> dict[str, Any]:
    """All inputs affecting training or its learning-rate schedule."""
    return {
        "schema": SCHEMA,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "battle_format": BATTLE_FORMAT,
        "showdown_commit": SHOWDOWN_COMMIT,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_targets": list(LORA_TARGETS),
        "optimizer": "AdamW-lr0.0002-wd0",
        "schedule": "warmup50-linear-decay",
        "seed": cfg.seed,
        "sample": cfg.sample,
        "data_battles": cfg.data_battles,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "gradient_accumulation": cfg.gradient_accumulation,
        "training_examples": example_count,
        "dataset_sha256": data_hash,
    }


class PrivateHubStorage:
    """Private Hugging Face model repo acting as checkpoint object storage."""

    def __init__(self, repo_id: str, token: str | None):
        if not token:
            raise ValueError(
                "Remote checkpoints require a Hugging Face write token. "
                "For Compute, run `compute secrets set hf` and use train.py::train_checkpointed."
            )
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.token = token
        self.api = HfApi(token=token)

    def prepare(self, *, resume: bool) -> None:
        if not resume:
            self.api.create_repo(repo_id=self.repo_id, private=True, exist_ok=True)
        info = self.api.repo_info(repo_id=self.repo_id)
        if not info.private:
            raise RuntimeError(
                f"Checkpoint repository {self.repo_id!r} is public. "
                "Use a new private repository; refusing to upload training state."
            )

    def exists(self, name: str) -> bool:
        return name in self.api.list_repo_files(repo_id=self.repo_id)

    def upload(self, source: Path, name: str) -> None:
        # A transient upload failure should not immediately discard a paid run.
        for attempt in range(3):
            try:
                self.api.upload_file(
                    path_or_fileobj=str(source), path_in_repo=name, repo_id=self.repo_id,
                    commit_message=f"Qwen Pokémon checkpoint: {name}")
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))

    def fetch(self, name: str) -> Path:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=self.repo_id, filename=name, token=self.token))


class CheckpointManager:
    """Local atomic snapshots, optionally mirrored immediately to a private HF repo."""

    def __init__(self, output_dir: Path, cfg: RunConfig, token: str | None = None,
                 remote: Any | None = None):
        self.output_dir = Path(output_dir)
        self.directory = Path(cfg.checkpoint_dir).expanduser().resolve() if cfg.checkpoint_dir else self.output_dir / "checkpoints"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.remote = remote if remote is not None else (
            PrivateHubStorage(cfg.checkpoint_repo, token) if cfg.checkpoint_repo else None)
        self.dataset_path = self.output_dir / DATA_NAME
        self.latest_path = self.directory / LATEST_NAME
        self.last_saved_update = 0
        self.saved_this_run = 0

    def initialize(self) -> None:
        if self.remote:
            self.remote.prepare(resume=self.cfg.resume)
        if self.cfg.resume:
            if self.remote:
                if not self.remote.exists(DATA_NAME):
                    raise FileNotFoundError("Remote dataset missing: cannot safely resume this training job")
            elif not self.dataset_path.is_file():
                raise FileNotFoundError("Local dataset missing: cannot safely resume this training job")
        else:
            if self.latest_path.exists() or (self.remote and self.remote.exists(DATA_NAME)):
                raise FileExistsError(
                    "A checkpointed experiment already exists at this destination. "
                    "Use resume=true with identical training arguments, or choose a new checkpoint repo/directory."
                )

    def load_dataset(self) -> list[dict]:
        if self.remote:
            downloaded = self.remote.fetch(DATA_NAME)
            self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, self.dataset_path)
        with self.dataset_path.open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
        if not rows:
            raise ValueError("Checkpoint dataset is empty")
        print(f"CHECKPOINT restored dataset: {len(rows)} decisions", flush=True)
        return rows

    def upload_dataset(self) -> None:
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"Cannot checkpoint missing dataset: {self.dataset_path}")
        if self.remote:
            self.remote.upload(self.dataset_path, DATA_NAME)
            print(f"CHECKPOINT dataset persisted remotely: {self.remote.repo_id}", flush=True)

    def _read_manifest(self) -> dict | None:
        if self.remote:
            if not self.remote.exists(LATEST_NAME):
                return None
            return json.loads(self.remote.fetch(LATEST_NAME).read_text(encoding="utf-8"))
        if not self.latest_path.exists():
            return None
        return json.loads(self.latest_path.read_text(encoding="utf-8"))

    def restore(self, model, optimizer, scheduler, signature: dict) -> tuple[int, int, list[float]]:
        """Return completed (micro_steps, optimizer_updates, loss_history)."""
        manifest = self._read_manifest()
        if manifest is None:
            print("CHECKPOINT no completed snapshots found; training from update 0", flush=True)
            return 0, 0, []
        if manifest.get("schema") != SCHEMA or manifest.get("signature") != signature:
            raise ValueError(
                "Checkpoint signature mismatch. Resume requires the exact original dataset, "
                "model revision, epochs, batch size, accumulation, and seed."
            )
        name = manifest["file"]
        if Path(name).name != name or not name.startswith("step-") or not name.endswith(".pt"):
            raise ValueError("Unrecognized checkpoint filename in latest.json")
        source = self.remote.fetch(f"checkpoints/{name}") if self.remote else self.directory / name
        if sha256_file(source) != manifest["sha256"]:
            raise ValueError("Checkpoint hash mismatch: refusing to load corrupted checkpoint")

        import torch
        from peft import set_peft_model_state_dict

        # weights_only=True rejects unsafe Python objects in remote pickle data.
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state.get("schema") != SCHEMA or state.get("signature") != signature:
            raise ValueError("Checkpoint state signature mismatch")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["rng_python"])
        torch.set_rng_state(state["rng_cpu"])
        if torch.cuda.is_available() and state["rng_cuda"]:
            # Compute jobs use one GPU. Restore the first GPU even if machine topology changed.
            torch.cuda.set_rng_state(state["rng_cuda"][0], device=0)
        completed_micro = int(state["micro_steps"])
        completed_updates = int(state["updates"])
        losses = list(state["losses"])
        if completed_updates != manifest["updates"] or completed_micro != manifest["micro_steps"]:
            raise ValueError("Checkpoint counters disagree with latest.json")
        self.last_saved_update = completed_updates
        print(f"CHECKPOINT restored update {completed_updates} (micro-step {completed_micro})", flush=True)
        return completed_micro, completed_updates, losses

    def save(self, model, optimizer, scheduler, *, signature: dict,
             micro_steps: int, updates: int, losses: list[float]) -> None:
        import torch
        from peft import get_peft_model_state_dict

        name = f"step-{updates:06d}.pt"
        destination = self.directory / name
        temp = self.directory / (name + ".tmp")
        try:
            state = {
                "schema": SCHEMA,
                "signature": signature,
                "adapter": get_peft_model_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "micro_steps": micro_steps,
                "updates": updates,
                "losses": losses,
                "rng_python": random.getstate(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            torch.save(state, temp)
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)

        manifest = {
            "schema": SCHEMA,
            "signature": signature,
            "file": name,
            "sha256": sha256_file(destination),
            "micro_steps": micro_steps,
            "updates": updates,
            "size_bytes": destination.stat().st_size,
        }
        temp_latest = self.directory / "latest.json.tmp"
        try:
            temp_latest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if self.remote:
                # Remote latest.json stays on the prior snapshot until both uploads finish.
                self.remote.upload(destination, f"checkpoints/{name}")
                self.remote.upload(temp_latest, LATEST_NAME)
            os.replace(temp_latest, self.latest_path)
        finally:
            temp_latest.unlink(missing_ok=True)
        self.last_saved_update = updates
        self.saved_this_run += 1
        target = self.remote.repo_id if self.remote else str(self.directory)
        print(f"CHECKPOINT saved update {updates} to {target}", flush=True)
