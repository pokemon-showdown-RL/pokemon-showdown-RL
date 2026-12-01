"""Turn a training checkpoint from a private HF checkpoint repo into a loadable LoRA adapter folder.

The checkpoint repos written by `train.py::train_checkpointed` hold resumable training snapshots
(`checkpoints/step-*.pt` plus `latest.json`), not a PEFT adapter folder. This script downloads the
latest (or a chosen) snapshot, verifies its hash, loads its LoRA weights onto the pinned base
model, and saves a normal adapter folder that `PeftModel.from_pretrained` can load. CPU is enough.

    hf auth login            # the checkpoint repo is private
    python scripts/export_adapter.py --repo RyxnWxst/qwen-pokemon-full-1 \
        --out outputs/qwen-pokemon/adapter-full-1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_pokemon.checkpointing import LATEST_NAME, sha256_file  # noqa: E402
from qwen_pokemon.modeling import add_lora, load_base  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="Checkpoint repo, e.g. USER/qwen-pokemon-full-1")
    parser.add_argument("--step", help="Snapshot file such as step-002024.pt (default: the one in latest.json)")
    parser.add_argument("--out", default="outputs/qwen-pokemon/adapter-full-1")
    args = parser.parse_args(argv)

    import torch
    from huggingface_hub import hf_hub_download
    from peft import set_peft_model_state_dict

    manifest = json.loads(Path(hf_hub_download(args.repo, LATEST_NAME)).read_text(encoding="utf-8"))
    name = args.step or manifest["file"]
    if Path(name).name != name or not name.startswith("step-") or not name.endswith(".pt"):
        raise SystemExit(f"Unrecognized checkpoint filename: {name}")
    print(f"Downloading checkpoints/{name} from {args.repo} ...", flush=True)
    source = Path(hf_hub_download(args.repo, f"checkpoints/{name}"))
    if name == manifest["file"] and sha256_file(source) != manifest["sha256"]:
        raise SystemExit("Checkpoint hash does not match latest.json; refusing to export")

    state = torch.load(source, map_location="cpu", weights_only=True)
    model, tokenizer, _ = load_base("cpu")
    model = add_lora(model)
    result = set_peft_model_state_dict(model, state["adapter"])
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise SystemExit(f"Checkpoint has weights the adapter does not expect: {unexpected[:5]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "SOURCE.json").write_text(json.dumps(
        {"repo": args.repo, "checkpoint": name, "updates": state["updates"],
         "sha256": sha256_file(source)}, indent=2), encoding="utf-8")
    print(f"Saved adapter from {name} (update {state['updates']}) to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
