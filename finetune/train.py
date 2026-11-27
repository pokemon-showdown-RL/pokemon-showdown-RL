"""Small Compute entry point. All experiment logic lives in qwen_pokemon/.

Commands (after installing and authenticating Compute):
    compute run train.py::train --gpu runpod/H100-SXM --dry-run
    compute run train.py::train --gpu runpod/H100-SXM --timeout 3600 --wait

No GPU is started merely by importing this file.
"""
from __future__ import annotations

import compute

app = compute.App("qwen-pokemon")
image = compute.Image.cuda_pytorch().pip_install(
    "poke-env==0.16.1", "transformers==4.51.3", "peft==0.15.2",
    "accelerate==1.6.0", "huggingface_hub==0.30.2")
hf_secret = compute.Secret.from_name("hf")


@app.function(gpu="H100-SXM", image=image, timeout=7200, include=["qwen_pokemon"])
def train(sample: bool = False, data_battles: int = 3000, eval_battles: int = 200,
          epochs: int = 1, batch_size: int = 32, gradient_accumulation: int = 1,
          inference_batch_size: int = 64) -> dict:
    from qwen_pokemon.config import RunConfig
    from qwen_pokemon.runner import run_pipeline

    return run_pipeline(RunConfig(sample=sample, data_battles=data_battles,
                                  eval_battles=eval_battles, epochs=epochs,
                                  batch_size=batch_size, gradient_accumulation=gradient_accumulation,
                                  inference_batch_size=inference_batch_size))


@app.function(gpu="H100-SXM", image=image, timeout=7200,
              include=["qwen_pokemon"], secrets=[hf_secret])
def train_and_push(hub_repo: str, sample: bool = False, data_battles: int = 3000,
                   eval_battles: int = 200, epochs: int = 1, batch_size: int = 32,
                   gradient_accumulation: int = 1, inference_batch_size: int = 64) -> dict:
    """Requires an explicit owned USER/REPO. Never uploads to theoriclabs by default."""
    from qwen_pokemon.config import RunConfig
    from qwen_pokemon.runner import run_pipeline

    return run_pipeline(RunConfig(push=True, hub_repo=hub_repo, sample=sample,
                                  data_battles=data_battles, eval_battles=eval_battles,
                                  epochs=epochs, batch_size=batch_size,
                                  gradient_accumulation=gradient_accumulation,
                                  inference_batch_size=inference_batch_size))


@app.function(gpu="H100-SXM", image=image, timeout=7200,
              include=["qwen_pokemon"], secrets=[hf_secret])
def train_checkpointed(checkpoint_repo: str, resume: bool = False, checkpoint_every: int = 200,
                       sample: bool = False, data_battles: int = 3000, eval_battles: int = 200,
                       epochs: int = 1, batch_size: int = 32,
                       gradient_accumulation: int = 1, inference_batch_size: int = 64) -> dict:
    """Save progress to YOUR private HF repo; use resume=true after an interrupted run.

    Requires `compute secrets set hf` with a Hugging Face write token.
    Keep the same training arguments and checkpoint_repo when resuming.
    """
    from qwen_pokemon.config import RunConfig
    from qwen_pokemon.runner import run_pipeline

    return run_pipeline(RunConfig(
        checkpoint_repo=checkpoint_repo, checkpoint_every=checkpoint_every,
        resume=resume, sample=sample, data_battles=data_battles,
        eval_battles=eval_battles, epochs=epochs, batch_size=batch_size,
        gradient_accumulation=gradient_accumulation,
        inference_batch_size=inference_batch_size))
