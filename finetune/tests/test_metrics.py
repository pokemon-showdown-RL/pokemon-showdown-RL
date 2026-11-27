import unittest

from qwen_pokemon.battles import wilson


class MetricsTests(unittest.TestCase):
    def test_zero_battles(self):
        self.assertEqual(wilson(0, 0), [0.0, 0.0])

    def test_interval_contains_estimate(self):
        lower, upper = wilson(179, 200)
        self.assertLess(lower, 179 / 200)
        self.assertGreater(upper, 179 / 200)
        self.assertAlmostEqual(lower, 0.845, places=2)

    def test_empty_wins(self):
        lower, upper = wilson(0, 200)
        self.assertEqual(lower, 0)
        self.assertGreater(upper, 0)


if __name__ == "__main__":
    unittest.main()
