"""End-to-end orchestration, intentionally free of UI and Compute decorators."""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from pathlib import Path

from .battles import BattleContext
from .checkpointing import CheckpointManager, sha256_file
from .config import (BASE_MODEL, BASE_REVISION, BATTLE_FORMAT, NODE_VERSION,
                     SHOWDOWN_COMMIT, RunConfig)
from .data import collect_expert_decisions
from .evaluation import evaluate_baseline, evaluate_qwen, expert_agreement
from .modeling import add_lora, load_base, reload_adapter
from .outputs import ResultsStore, publish_adapter
from .players import make_players
from .showdown import start_showdown
from .sft import train_lora


def _device(cfg: RunConfig) -> str:
    import torch

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.cpu_smoke:
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Use an NVIDIA GPU, or --cpu-smoke for a tiny test.")
    return "cuda"


def _work_dir(cfg: RunConfig) -> Path:
    return Path(cfg.work_dir or os.environ.get("POKEMON_WORK", "/tmp/qwen-pokemon"))


def run_pipeline(config: RunConfig) -> dict:
    """Reproduce expert data, baselines, LoRA training, evaluation and reload check."""
    import torch
    from poke_env.player import MaxBasePowerPlayer, RandomPlayer

    cfg = config.resolved()
    device = _device(cfg)
    token = os.environ.get("HF_TOKEN") or os.environ.get("hf") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    store = ResultsStore(cfg.output_dir)
    checkpoints = CheckpointManager(store.path, cfg, token) if cfg.checkpoint_every else None
    if checkpoints:
        checkpoints.initialize()
    results = store.results
    results.update({"base": BASE_MODEL, "revision": BASE_REVISION, "format": BATTLE_FORMAT,
                    "sample": cfg.sample, "showdown_commit": SHOWDOWN_COMMIT, "node": NODE_VERSION,
                    "data_battles": cfg.data_battles, "eval_battles": cfg.eval_battles,
                    "epochs": cfg.epochs, "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                    "eval": {}})
    if checkpoints:
        results["checkpointing"] = {"every_updates": cfg.checkpoint_every,
                                    "remote_repo": cfg.checkpoint_repo, "resume": cfg.resume}
    store.save()

    with start_showdown(_work_dir(cfg)) as showdown:
        setup = {k: round(v, 1) for k, v in showdown.timings.items()}
        setup["total_seconds"] = round(sum(showdown.timings.values()), 1)
        results["setup"] = setup
        print("SETUP", json.dumps(setup), flush=True)
        store.save()

        Expert, QwenPlayer = make_players()
        ctx = BattleContext(cfg.max_concurrent_battles)

        async def collect_and_baselines():
            if cfg.resume:
                rows = checkpoints.load_dataset()
                answers = [int(row["answer"]) for row in rows]
                metrics = {"decisions": len(rows), "seconds": 0.0, "resumed_dataset": True,
                           "answer_histogram": {str(d): answers.count(d) for d in range(1, 10)},
                           "switch_share": round(sum(row["switch"] for row in rows) / len(rows), 4)}
            else:
                rows, metrics = await collect_expert_decisions(cfg, ctx, Expert)
            results["data"] = metrics
            results["eval"]["random"] = await evaluate_baseline(
                "random", RandomPlayer(**ctx.kwargs("rand")), ctx, cfg.eval_battles)
            results["eval"]["expert_no_tera"] = await evaluate_baseline(
                "expert_no_tera", Expert(**ctx.kwargs("expert")), ctx, cfg.eval_battles)
            return rows

        rows = asyncio.run(collect_and_baselines())
        if not cfg.resume:
            store.decisions(rows)
            if checkpoints:
                # Must survive loss of a GPU before any optimizer checkpoint exists.
                checkpoints.upload_dataset()
        print("DATA", json.dumps(results["data"]), flush=True)
        store.save()

        started = time.time()
        model, tokenizer, model_path = load_base(device, token)
        results["model_download_seconds"] = round(time.time() - started, 1)
        store.save()

        holdout = rows[:min(1000, len(rows) // 10)]
        training_rows = rows[len(holdout):]

        def agreement(name, current_model):
            score = expert_agreement(current_model, tokenizer, device, holdout,
                                     batch_size=cfg.inference_batch_size)
            results.setdefault("expert_agreement", {})[name] = score
            print("AGREE", name, score, flush=True)
            store.save()

        def model_eval(name, current_model):
            results["eval"][name] = evaluate_qwen(name, current_model, tokenizer, device,
                                                    cfg, ctx, QwenPlayer, store.path)
            store.save()

        agreement("untuned", model)
        model_eval("qwen_untuned", model)

        model = add_lora(model)
        model, metrics = train_lora(
            model, tokenizer, device, training_rows, cfg, checkpoints=checkpoints,
            dataset_hash=sha256_file(store.path / "expert_decisions.jsonl") if checkpoints else None)
        metrics["holdout"] = len(holdout)
        results["training"] = metrics
        store.save()

        adapter = store.path / "adapter"
        model.save_pretrained(adapter)
        tokenizer.save_pretrained(adapter)
        agreement("trained", model)
        model_eval("qwen_sft", model)

        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        reloaded = reload_adapter(model_path, str(adapter), device)
        agreement("reloaded", reloaded)
        results["reload_ok"] = (
            results["expert_agreement"]["reloaded"] == results["expert_agreement"]["trained"])
        del reloaded
        store.copy_source()
        results["hub_repo"] = None
        store.save()
        if cfg.push:
            publish_adapter(adapter, store, cfg.hub_repo, token, cfg.eval_battles)
            results["hub_repo"] = cfg.hub_repo
            store.save()

    summary = {key: value for key, value in results.items() if key != "training"}
    if "training" in results:
        summary["training"] = {key: value for key, value in results["training"].items()
                               if key != "losses"}
    print("RESULT", json.dumps(summary), flush=True)
    return summary


def evaluate_published(adapter_id: str, config: RunConfig) -> dict:
    """Run an existing Hugging Face LoRA adapter without doing any fine-tuning."""
    import torch
    from peft import PeftModel

    cfg = config.resolved()
    device = _device(cfg)
    store = ResultsStore(cfg.output_dir)
    with start_showdown(_work_dir(cfg)):
        model, tokenizer, _ = load_base(device)
        model = PeftModel.from_pretrained(model, adapter_id)
        _, QwenPlayer = make_players()
        ctx = BattleContext(cfg.max_concurrent_battles)
        metrics = evaluate_qwen("published_adapter", model, tokenizer, device,
                                cfg, ctx, QwenPlayer, store.path)
        results = {"adapter": adapter_id, "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                   "eval": {"published_adapter": metrics}}
        store.results.update(results)
        store.save()
    print("RESULT", json.dumps(results), flush=True)
    return results
