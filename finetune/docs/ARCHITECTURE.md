# Architecture and refactoring notes

## Original source

Extracted from `posts/qwen-pokemon` in [theoriclabs/letsusecompute](https://github.com/theoriclabs/letsusecompute/tree/main/posts/qwen-pokemon).
The upstream file `train.py` (roughly 25 KB) combined nearly every stage of the experiment.
This is a standalone adaptation; no code is being pushed back to that repository.

## Flow

```text
train.py (Compute H100)       local.py (WSL2 / RTX 3070)
            \                   /
             \                 /
               runner.py
                   |
       showdown.py ─────────────+──────► Local Showdown server
                   |
       data.py + players.py + prompts.py
                   |
       expert_decisions.jsonl + baseline evaluations
                   |
       modeling.py ────────────+──────► Pinned Qwen3-0.6B
                   |
       evaluation.py + inference.py (untuned baseline)
                   |
       sft.py ──────────────────+──────► LoRA supervised training
                   |
       checkpointing.py ────────+──────► private HF dataset + step snapshots
                   |
       evaluation.py + inference.py (trained model)
                   |
       outputs.py ──────────────+──────► results.json, adapter, replay files
                   |
       Optional publish_adapter() (explicit HF repo only)
```

## Module responsibilities

| Path | Responsibility |
|---|---|
| `train.py` | Compute GPU image, decorators, two cloud functions |
| `local.py` | Local CLI with train and evaluate commands |
| `qwen_pokemon/config.py` | Fixed model revisions and tunable options |
| `qwen_pokemon/showdown.py` | Node + Showdown setup and process cleanup |
| `qwen_pokemon/prompts.py` | Battle-to-text and action numbering |
| `qwen_pokemon/players.py` | Teacher and Qwen poke-env agents |
| `qwen_pokemon/inference.py` | Asynchronous batching, legal-digit logits |
| `qwen_pokemon/battles.py` | Account names, match loop and Wilson CI |
| `qwen_pokemon/data.py` | Teacher demonstrations and train data metrics |
| `qwen_pokemon/modeling.py` | HF download, LoRA configuration, adapter loading |
| `qwen_pokemon/sft.py` | Gradient updates, optional accumulation and exact resume cursor |
| `qwen_pokemon/checkpointing.py` | Private HF snapshots, dataset replay, optimizer/scheduler/RNG and hash integrity |
| `qwen_pokemon/evaluation.py` | Battle evaluation and teacher agreement |
| `qwen_pokemon/outputs.py` | Result files and explicitly opted-in publishing |
| `qwen_pokemon/runner.py` | Top-level experiment sequencing |
| `scripts/plot_results.py` | Generate plots from any run's results |
| `tests/` | Dependency-light smoke tests of contracts |

## Intentional protections and changes

1. **Prompt parity:** keep the same move/switch numbering and wording for reproduction. Changing prompts requires a new training experiment.
2. **No unintended publishing:** `train_and_push` requires an explicit `hub_repo`; it cannot silently upload to the author's Hugging Face repository.
3. **Configurable VRAM:** local defaults are batch size 4 and inference batch 8, with gradient accumulation to approximate the original effective batch size 32.
4. **Server cleanup:** Showdown is stopped in a `with` block, including when training raises an exception.
5. **Cloud packaging:** `include=["qwen_pokemon"]` on each Compute-decorated function ships the modular package with the job.
6. **Results:** metric keys and artifact names mostly match upstream, with added batch-size metadata; training losses are tracked per micro-batch when accumulating.
7. **Local evaluation:** evaluate the already-published adapter without retraining.
8. **Off-machine checkpoints:** `train_checkpointed` requires a private user-owned Hugging Face repository and a write token injected by Compute secrets. The upload order is dataset → snapshots → latest pointer, so an interrupted upload retains the last published snapshot. Resume restores the original dataset and training position rather than regenerating new random battles.
9. **Resume guards:** model revision, LoRA shape, number of steps, batching, seed and dataset hash must match, and downloaded checkpoints are SHA-256 verified before `torch.load(weights_only=True)`.

## Behavior caveats

- The upstream H100 run has **not** been rerun as part of this static refactor. Unit tests do not establish exact result parity.
- Floating-point behavior, seed and Showdown server versions affect reproducibility; even on the original code, wins are stochastic.
- When using gradient accumulation with variable micro-batch sizes, the loss normalization is approximate at dataset tail; a follow-on change could weight by sample count.
- Local mode was designed for Linux or WSL2. The Showdown bootstrap downloads a Linux-x64 Node runtime when Node is absent.
- The Showdown server uses upstream `--no-security`; do not open port 8000 to untrusted networks.
- Existing interrupted runs without checkpoints cannot be resumed. The new feature only protects future runs.
- Remote checkpoint uploads add network overhead and Hugging Face storage usage. A 200-update interval is a recovery/cost tradeoff.
- No graphical player-vs-AI UI is included; `evaluate` runs bot-versus-bot battles.
- Check third-party and upstream code licensing before redistributing. The original GitHub repository does not advertise a top-level license in its GitHub metadata.
