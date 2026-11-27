import unittest

from local import build_parser


class CliTests(unittest.TestCase):
    def test_local_training_flags(self):
        args = build_parser().parse_args(["train", "--batch-size", "4", "--gradient-accumulation", "8"])
        self.assertEqual((args.batch_size, args.gradient_accumulation), (4, 8))

    def test_default_published_adapter(self):
        args = build_parser().parse_args(["evaluate"])
        self.assertTrue(args.adapter.startswith("theoriclabs/"))
        self.assertEqual(args.inference_batch_size, 8)


if __name__ == "__main__":
    unittest.main()
