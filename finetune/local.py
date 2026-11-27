"""Local WSL2/Linux CLI, independent of Compute credentials.

Examples:
    python local.py evaluate --adapter theoriclabs/qwen3-0.6b-pokemon-showdown
    python local.py train --sample --batch-size 4 --gradient-accumulation 8
    python local.py train --cpu-smoke
"""
from __future__ import annotations

import argparse
import json

from qwen_pokemon.config import PUBLISHED_ADAPTER, RunConfig
from qwen_pokemon.runner import evaluate_published, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen Pokémon Showdown local runner (Linux/WSL2)")
    modes = parser.add_subparsers(dest="command", required=True)
    for mode in ("train", "evaluate"):
        command = modes.add_parser(mode)
        command.add_argument("--eval-battles", type=int, default=20 if mode == "evaluate" else 200)
        command.add_argument("--inference-batch-size", type=int, default=8,
                             help="Keep small on RTX 3070 (8 GB)")
        command.add_argument("--max-concurrent-battles", type=int, default=8)
        command.add_argument("--work-dir")
        command.add_argument("--output-dir")
        command.add_argument("--cpu-smoke", action="store_true")
        if mode == "evaluate":
            command.add_argument("--adapter", default=PUBLISHED_ADAPTER)
        else:
            command.add_argument("--sample", action="store_true")
            command.add_argument("--data-battles", type=int, default=3000)
            command.add_argument("--epochs", type=int, default=1)
            command.add_argument("--batch-size", type=int, default=4)
            command.add_argument("--gradient-accumulation", type=int, default=8)
            command.add_argument("--checkpoint-every", type=int, default=0,
                                 help="Save every N optimizer updates (0 disables)")
            command.add_argument("--checkpoint-repo",
                                 help="Private Hugging Face USER/REPO for durable checkpoints")
            command.add_argument("--checkpoint-dir",
                                 help="Local checkpoints folder (defaults to OUTPUT/checkpoints)")
            command.add_argument("--resume", action="store_true",
                                 help="Resume latest checkpoint and reuse exact expert data")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    common = dict(eval_battles=args.eval_battles,
                  inference_batch_size=args.inference_batch_size,
                  max_concurrent_battles=args.max_concurrent_battles,
                  work_dir=args.work_dir, output_dir=args.output_dir,
                  cpu_smoke=args.cpu_smoke)
    if args.command == "evaluate":
        result = evaluate_published(args.adapter, RunConfig(**common))
    else:
        # CPU smoke tests must actually execute optimizer steps (no accumulation).
        accumulation = 1 if args.cpu_smoke else args.gradient_accumulation
        result = run_pipeline(RunConfig(**common, sample=args.sample,
                                        data_battles=args.data_battles,
                                        epochs=args.epochs, batch_size=args.batch_size,
                                        gradient_accumulation=accumulation,
                                        checkpoint_every=args.checkpoint_every,
                                        checkpoint_repo=args.checkpoint_repo,
                                        checkpoint_dir=args.checkpoint_dir,
                                        resume=args.resume))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
