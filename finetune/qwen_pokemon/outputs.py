"""Durable run artifacts and optional explicit Hugging Face publishing."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .config import BASE_MODEL, BATTLE_FORMAT


class ResultsStore:
    def __init__(self, output_dir: str | None = None):
        if output_dir:
            self.path = Path(output_dir).expanduser().resolve()
        else:
            base = Path(os.environ.get("COMPUTE_ARTIFACT_DIR", "outputs"))
            self.path = (base / "qwen-pokemon").resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.results: dict = {}
        if "COMPUTE_ARTIFACT_DIR" in os.environ:
            (self.path / ".compute-artifact.json").write_text(json.dumps({
                "name": "qwen-pokemon", "version": 1, "kind": "output",
                "compatibility_key": "qwen3-0.6b-pokemon",
                "metadata": {"base": BASE_MODEL, "format": BATTLE_FORMAT}}), encoding="utf-8")

    def save(self) -> None:
        self.results["elapsed_seconds"] = round(time.time() - self.started, 1)
        (self.path / "results.json").write_text(json.dumps(self.results, indent=2), encoding="utf-8")

    def decisions(self, rows: list[dict]) -> None:
        with (self.path / "expert_decisions.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def copy_source(self) -> None:
        root = Path(__file__).resolve().parent.parent
        if (root / "train.py").exists():
            shutil.copy2(root / "train.py", self.path / "train.py")
        if (root / "qwen_pokemon").is_dir():
            shutil.copytree(root / "qwen_pokemon", self.path / "qwen_pokemon", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def publish_adapter(adapter: Path, store: ResultsStore, repo_id: str, token: str | None,
                    eval_battles: int) -> None:
    """Upload only when an explicit user-owned USER/REPO is supplied."""
    if not token:
        raise ValueError("HF_TOKEN (or the Compute 'hf' secret) is required to publish")
    from huggingface_hub import HfApi

    metadata = {name: {key: result[key] for key in ("won", "battles", "win_rate", "win_rate_95ci")}
                for name, result in store.results["eval"].items()}
    card = ("---\nlicense: apache-2.0\n"  # Base-model license, not a claim about upstream code.
            f"base_model: {BASE_MODEL}\nlibrary_name: peft\ntags:\n- pokemon\n- poke-env\n---\n"
            f"# Qwen Pokémon Showdown ({BATTLE_FORMAT})\n\n"
            "LoRA adapter trained by imitating poke-env's SimpleHeuristicsPlayer.\n\n"
            f"Results vs MaxBasePowerPlayer over {eval_battles} battles:\n\n"
            f"```json\n{json.dumps(metadata, indent=2)}\n```\n\n"
            "Source: https://github.com/theoriclabs/letsusecompute/tree/main/posts/qwen-pokemon\n")
    (adapter / "README.md").write_text(card, encoding="utf-8")
    shutil.copy2(store.path / "results.json", adapter / "results.json")
    api = HfApi(token=token)
    api.create_repo(repo_id, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(adapter),
                      commit_message="Qwen Pokémon Showdown LoRA fine-tuning")
