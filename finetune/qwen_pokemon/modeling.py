"""Model download and explicit LoRA adapter configuration."""
from __future__ import annotations

from .config import BASE_MODEL, BASE_REVISION, LORA_TARGETS


def load_base(device: str, token: str | None = None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = snapshot_download(BASE_MODEL, revision=BASE_REVISION, token=token,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE*"])
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, attn_implementation="sdpa").to(device)
    return model, tok, path


def add_lora(model):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGETS)))
    model.config.use_cache = False
    return model


def reload_adapter(base_path: str, adapter_path: str, device: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=dtype, attn_implementation="sdpa").to(device)
    return PeftModel.from_pretrained(base, adapter_path)
