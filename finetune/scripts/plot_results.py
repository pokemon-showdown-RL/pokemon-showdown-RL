"""Plot wins and training loss for any run (not hard-wired to the authors' data)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="Path to a generated results.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(args.results.read_text(encoding="utf-8"))
    output = args.output or args.results.parent
    output.mkdir(parents=True, exist_ok=True)
    values = report.get("eval", {})
    names = [key for key in ("random", "qwen_untuned", "qwen_sft", "expert_no_tera", "published_adapter")
             if key in values]
    if names:
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        rates = [100 * values[key]["win_rate"] for key in names]
        ax.barh(names, rates)
        ax.set(xlim=(0, 100), xlabel="Win rate vs max-damage bot (%)")
        ax.invert_yaxis()
        fig.savefig(output / "win-rates.png", dpi=160)
        plt.close(fig)
    losses = report.get("training", {}).get("losses", [])
    if losses:
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        ax.plot(range(1, len(losses) + 1), losses)
        ax.set(xlabel="Micro-batch", ylabel="Answer-digit cross-entropy")
        fig.savefig(output / "training-loss.png", dpi=160)
        plt.close(fig)
    print(f"Plots written to {output}")


if __name__ == "__main__":
    main()
