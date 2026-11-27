import unittest

from qwen_pokemon.config import RunConfig


class ConfigTests(unittest.TestCase):
    def test_upstream_defaults(self):
        cfg = RunConfig().resolved()
        self.assertEqual((cfg.data_battles, cfg.eval_battles, cfg.epochs), (3000, 200, 1))
        self.assertEqual((cfg.batch_size, cfg.gradient_accumulation), (32, 1))

    def test_sample_matches_upstream(self):
        cfg = RunConfig(sample=True).resolved()
        self.assertEqual((cfg.data_battles, cfg.eval_battles, cfg.epochs), (60, 20, 1))

    def test_sample_cannot_publish(self):
        with self.assertRaises(ValueError):
            RunConfig(sample=True, push=True, hub_repo="myorg/myadapter").resolved()

    def test_publishing_requires_explicit_destination(self):
        with self.assertRaises(ValueError):
            RunConfig(push=True).resolved()

    def test_cpu_smoke_caps_batch(self):
        cfg = RunConfig(cpu_smoke=True).resolved()
        self.assertEqual(cfg.batch_size, 4)
        self.assertEqual((cfg.data_battles, cfg.eval_battles), (10, 4))

    def test_invalid_batch_rejected(self):
        with self.assertRaises(ValueError):
            RunConfig(batch_size=0).resolved()


if __name__ == "__main__":
    unittest.main()
