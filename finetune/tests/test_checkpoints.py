"""Checkpoint recovery tests without PEFT/Qwen downloads or paid GPUs."""
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from contextlib import contextmanager


@contextmanager
def inject_peft(module):
    previous = sys.modules.get("peft")
    sys.modules["peft"] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("peft", None)
        else:
            sys.modules["peft"] = previous

from qwen_pokemon.checkpointing import CheckpointManager, signature_for_training
from qwen_pokemon.config import RunConfig


class ConfigTests(unittest.TestCase):
    def test_invalid_checkpoint_arguments(self):
        with self.assertRaises(ValueError):
            RunConfig(resume=True).resolved()
        with self.assertRaises(ValueError):
            RunConfig(checkpoint_every=-1).resolved()
        with self.assertRaises(ValueError):
            RunConfig(checkpoint_every=200, checkpoint_repo="nonslash").resolved()

    def test_different_training_parameters_change_signature(self):
        first = signature_for_training(RunConfig(), "a", 100)
        second = signature_for_training(RunConfig(batch_size=4), "a", 100)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, signature_for_training(RunConfig(), "b", 100))

    def test_remote_is_required_for_resuming_on_new_machine(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = RunConfig(checkpoint_every=200, resume=True).resolved()
            mgr = CheckpointManager(Path(root), cfg)
            with self.assertRaises(FileNotFoundError):
                mgr.initialize()


class FakeRemote:
    def __init__(self, directory):
        self.repo_id = "test/private-repo"
        self.dir = Path(directory)
        self.uploads = []
        self.prepared = []

    def prepare(self, *, resume):
        self.prepared.append(resume)

    def exists(self, name):
        return (self.dir / name).is_file()

    def upload(self, path, name):
        import shutil
        target = self.dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        self.uploads.append(name)

    def fetch(self, name):
        return self.dir / name


class RemoteTests(unittest.TestCase):
    def test_dataset_is_persisted_and_resumed_without_regeneration(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source"
            remote_path = Path(root) / "remote"
            remote_path.mkdir()
            cfg = RunConfig(checkpoint_every=200, checkpoint_repo="test/private-repo").resolved()
            repo = FakeRemote(remote_path)
            mgr = CheckpointManager(source, cfg, remote=repo)
            mgr.initialize()
            rows = [{"prompt": "test", "answer": "1", "switch": False}]
            mgr.dataset_path.parent.mkdir(parents=True, exist_ok=True)
            mgr.dataset_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            mgr.upload_dataset()
            self.assertIn("expert_decisions.jsonl", repo.uploads)

            recovered = CheckpointManager(Path(root) / "second-machine",
                                          RunConfig(checkpoint_every=200, resume=True,
                                                    checkpoint_repo="test/private-repo").resolved(),
                                          remote=repo)
            recovered.initialize()
            self.assertEqual(recovered.load_dataset(), rows)

    def test_refuses_to_overwrite_existing_remote_dataset(self):
        with tempfile.TemporaryDirectory() as root:
            remote_path = Path(root) / "remote"
            remote_path.mkdir()
            (remote_path / "expert_decisions.jsonl").write_text("{}\n")
            cfg = RunConfig(checkpoint_every=200, checkpoint_repo="test/private-repo").resolved()
            with self.assertRaises(FileExistsError):
                CheckpointManager(Path(root) / "new", cfg, remote=FakeRemote(remote_path)).initialize()


class TrainingRecoveryTests(unittest.TestCase):
    def test_interrupted_training_matches_uninterrupted_parameters_and_losses(self):
        import torch

        # PEFT's adapter get/set APIs are stubbed; checkpoint/optimizer/LR/RNG and
        # training-step replay remain real torch operations.
        fake_peft = types.ModuleType("peft")
        fake_peft.get_peft_model_state_dict = lambda model: {
            k: value.detach().clone() for k, value in model.state_dict().items()}
        fake_peft.set_peft_model_state_dict = lambda model, state: model.load_state_dict(state)

        class TinyTokenizer:
            pad_token_id = 0

            def apply_chat_template(self, messages, **_):
                return messages[0]["content"]

            def encode(self, prompt, **_):
                return [1 + (sum(prompt.encode()) % 5), 2, 3]

            def convert_tokens_to_ids(self, token):
                return int(token) + 1

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(8, 6)
                self.head = torch.nn.Linear(6, 10)
                self.config = types.SimpleNamespace(use_cache=False)

            def forward(self, input_ids, attention_mask, logits_to_keep=1):
                return types.SimpleNamespace(logits=self.head(self.embed(input_ids[:, -1:])).float())

        from qwen_pokemon.sft import train_lora

        cfg = RunConfig(batch_size=2, gradient_accumulation=1, epochs=1, checkpoint_every=2).resolved()
        rows = [{"prompt": f"battle {i}", "answer": str((i % 3) + 1)} for i in range(12)]
        tokenizer = TinyTokenizer()

        with inject_peft(fake_peft):
            torch.manual_seed(1234)
            baseline_model = TinyModel()
            baseline, baseline_metrics = train_lora(baseline_model, tokenizer, "cpu", rows,
                                                     RunConfig(batch_size=2, epochs=1).resolved())

            with tempfile.TemporaryDirectory() as root:
                root = Path(root)
                mgr = CheckpointManager(root, cfg)
                mgr.initialize()
                mgr.dataset_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                torch.manual_seed(1234)
                interrupted_model = TinyModel()
                original_save = mgr.save

                def save_then_interrupt(*args, **kwargs):
                    original_save(*args, **kwargs)
                    if kwargs["updates"] == 4:
                        raise RuntimeError("Simulated spot-instance loss")

                mgr.save = save_then_interrupt
                with self.assertRaisesRegex(RuntimeError, "spot-instance"):
                    train_lora(interrupted_model, tokenizer, "cpu", rows, cfg,
                               checkpoints=mgr, dataset_hash="dataset-id")
                self.assertEqual(json.loads(mgr.latest_path.read_text())["updates"], 4)

                resumed_cfg = RunConfig(batch_size=2, epochs=1, checkpoint_every=2, resume=True).resolved()
                resumed_mgr = CheckpointManager(root, resumed_cfg)
                resumed_mgr.initialize()
                torch.manual_seed(8)  # Deliberately different; restored weights must win.
                recovered_model = TinyModel()
                trained, stats = train_lora(recovered_model, tokenizer, "cpu", rows, resumed_cfg,
                                            checkpoints=resumed_mgr, dataset_hash="dataset-id")
                self.assertEqual(stats["resumed_from_update"], 4)
                self.assertEqual(stats["steps"], baseline_metrics["steps"])
                self.assertEqual(stats["losses"], baseline_metrics["losses"])
                for name, expected in baseline.state_dict().items():
                    torch.testing.assert_close(expected, trained.state_dict()[name], atol=1e-6, rtol=1e-6)

    def test_checksum_detects_corrupted_file(self):
        from qwen_pokemon.checkpointing import sha256_file
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "file"
            path.write_bytes(b"hello")
            digest = sha256_file(path)
            path.write_bytes(b"hello!")
            self.assertNotEqual(sha256_file(path), digest)


class RemoteSnapshotTests(unittest.TestCase):
    def test_remote_snapshot_restores_on_replacement_machine(self):
        import torch
        fake_peft = types.ModuleType("peft")
        fake_peft.get_peft_model_state_dict = lambda model: {
            k: value.detach().clone() for k, value in model.state_dict().items()}
        fake_peft.set_peft_model_state_dict = lambda model, state: model.load_state_dict(state)
        with inject_peft(fake_peft), tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            remote_dir = root / "remote"
            remote_dir.mkdir()
            remote = FakeRemote(remote_dir)
            cfg = RunConfig(checkpoint_every=2, checkpoint_repo=remote.repo_id).resolved()
            manager = CheckpointManager(root / "machine-one", cfg, remote=remote)
            manager.initialize()
            manager.dataset_path.write_text('{"prompt":"one","answer":"1"}\n')
            manager.upload_dataset()

            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
            loss = model(torch.ones(1, 3)).sum()
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            signature = {"schema": 1, "data": "test"}
            manager.save(model, optimizer, scheduler, signature=signature,
                         micro_steps=2, updates=1, losses=[0.5])
            self.assertEqual(remote.uploads, ["expert_decisions.jsonl",
                                              "checkpoints/step-000001.pt", "latest.json"])

            resumed = CheckpointManager(root / "replacement-machine",
                RunConfig(checkpoint_every=2, checkpoint_repo=remote.repo_id, resume=True).resolved(),
                remote=remote)
            resumed.initialize()
            self.assertEqual(len(resumed.load_dataset()), 1)
            rebuilt = torch.nn.Linear(3, 2)
            rebuilt_optim = torch.optim.AdamW(rebuilt.parameters(), lr=0.01)
            rebuilt_schedule = torch.optim.lr_scheduler.LambdaLR(rebuilt_optim, lambda step: 1.0)
            cursor, steps, losses = resumed.restore(rebuilt, rebuilt_optim, rebuilt_schedule, signature)
            self.assertEqual((cursor, steps, losses), (2, 1, [0.5]))
            for key, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, rebuilt.state_dict()[key])
            with self.assertRaisesRegex(ValueError, "signature mismatch"):
                resumed.restore(rebuilt, rebuilt_optim, rebuilt_schedule, {"wrong": True})



if __name__ == "__main__":
    unittest.main()
