# Codex / developer notes — Qwen Pokémon

- Read `README.md` and `docs/ARCHITECTURE.md` before changing the pipeline.
- Preserve the original battle prompt and digit-index mapping when benchmarking parity.
- `train.py` is ONLY the Compute entry point; place business logic inside `qwen_pokemon/`.
- Do not introduce any implicit Hugging Face publication target. Require `hub_repo` explicitly.
- Test with `python -m unittest discover -s tests -v` and `python -m compileall -q train.py local.py qwen_pokemon`.
- Never run cloud GPU jobs without user budget authorization and a dry-run quote.
- For cloud execution use `compute run train.py::train --gpu runpod/H100-SXM --dry-run` first.
- For local RTX 3070 prefer `python local.py evaluate` before `python local.py train --sample`.
- Do not expose the simulator's unprotected localhost server to public networks.

## Checkpointed cloud runs

- Use `train.py::train_checkpointed` to enable periodic snapshots and recovery.
- The `hf` Compute secret must contain a Hugging Face write token; never put credentials in CLI args or Git.
- Pass `checkpoint_repo=USER/REPO` and `checkpoint_every=200`; repo must be private.
- Retry the same entry point with `resume=true` and identical training arguments after a lost instance.
- The previous plain `train.py::train` runs have no recoverable checkpoints.
