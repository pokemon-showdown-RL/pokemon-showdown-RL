"""LoRA supervised fine-tuning on the next answer digit, with crash-safe resume.

A snapshot is taken only immediately after an optimizer update, when gradients
are clear. Resuming reconstructs deterministic epoch shuffles, skips completed
micro-batches, and restores model/optimizer/scheduler/RNG state.
"""
from __future__ import annotations

import math
import random
import time

from .checkpointing import CheckpointManager, signature_for_training
from .config import RunConfig
from .inference import Batcher


def train_lora(model, tokenizer, device: str, rows: list[dict], cfg: RunConfig,
               report=None, checkpoints: CheckpointManager | None = None,
               dataset_hash: str | None = None) -> tuple[object, dict]:
    import torch

    batcher = Batcher(model, tokenizer, device, max_batch=cfg.inference_batch_size)
    records = []
    for row in rows:
        ids = tokenizer.encode(batcher.prompt(row["prompt"]), add_special_tokens=False)
        records.append((ids, tokenizer.convert_tokens_to_ids(row["answer"])))
    if not records:
        raise ValueError("Training data is empty")

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, weight_decay=0.0)
    total_micro_steps = cfg.epochs * math.ceil(len(records) / cfg.batch_size)
    total_updates = math.ceil(total_micro_steps / cfg.gradient_accumulation)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / 50) * max(0.0, 1 - step / max(1, total_updates)))

    losses: list[float] = []
    micro_step = 0
    updates = 0
    resumed_from = 0
    pad = tokenizer.pad_token_id
    signature = None
    if checkpoints is not None:
        if dataset_hash is None:
            raise ValueError("Checkpointing requires the exact dataset hash")
        signature = signature_for_training(cfg, dataset_hash, len(records))
        if cfg.resume:
            micro_step, updates, losses = checkpoints.restore(model, optimizer, scheduler, signature)
            resumed_from = updates
            if micro_step < 0 or micro_step > total_micro_steps or updates > total_updates:
                raise ValueError("Checkpoint position is outside this training schedule")
            # Checkpoints must be at an optimizer boundary, not mid accumulation.
            if micro_step % cfg.gradient_accumulation and micro_step != total_micro_steps:
                raise ValueError("Checkpoint was saved before gradient accumulation completed")

    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    cursor = 0
    for epoch in range(cfg.epochs):
        # Reconstruct the SAME successive shuffles as the original training loop.
        random.Random(epoch).shuffle(records)
        model.train()
        for start in range(0, len(records), cfg.batch_size):
            cursor += 1
            if cursor <= micro_step:
                continue
            batch = records[start:start + cfg.batch_size]
            max_length = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([[pad] * (max_length - len(tokens)) + tokens for tokens, _ in batch], device=device)
            mask = torch.tensor([[0] * (max_length - len(tokens)) + [1] * len(tokens) for tokens, _ in batch], device=device)
            targets = torch.tensor([answer for _, answer in batch], device=device)
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1, :].float()
            loss = torch.nn.functional.cross_entropy(logits, targets)
            # Divide over actual accumulation group, including a short final group.
            group_start = (micro_step // cfg.gradient_accumulation) * cfg.gradient_accumulation
            group_count = min(cfg.gradient_accumulation, total_micro_steps - group_start)
            (loss / group_count).backward()
            losses.append(round(float(loss.detach()), 4))
            micro_step += 1
            if micro_step % cfg.gradient_accumulation == 0 or micro_step == total_micro_steps:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates % 50 == 0 or updates == 1:
                    print(f"TRAIN epoch {epoch + 1} update {updates}/{total_updates} "
                          f"loss {sum(losses[-50:]) / len(losses[-50:]):.4f}", flush=True)
                if checkpoints is not None and updates % cfg.checkpoint_every == 0:
                    checkpoints.save(model, optimizer, scheduler, signature=signature,
                                     micro_steps=micro_step, updates=updates, losses=losses)
            if cfg.cpu_smoke and micro_step >= 3:
                break
        if cfg.cpu_smoke:
            break
    # A final snapshot enables recovery from a failure during evaluation/publishing.
    if checkpoints is not None and updates > checkpoints.last_saved_update:
        checkpoints.save(model, optimizer, scheduler, signature=signature,
                         micro_steps=micro_step, updates=updates, losses=losses)
    metrics = {"examples": len(records),
               "max_prompt_tokens": max(len(ids) for ids, _ in records),
               "trainable_parameters": sum(p.numel() for p in parameters),
               "steps": updates, "micro_steps": micro_step,
               "seconds": round(time.time() - started, 1), "losses": losses,
               "batch_size": cfg.batch_size, "gradient_accumulation": cfg.gradient_accumulation,
               "resumed_from_update": resumed_from,
               "checkpoints_saved_this_run": checkpoints.saved_this_run if checkpoints else 0,
               "last_checkpoint_update": checkpoints.last_saved_update if checkpoints else None}
    model.config.use_cache = True
    if report:
        report(metrics)
    return model, metrics
