import csv
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


class Measurements(unittest.TestCase):
    def test_ratios(self):
        with (RESULTS / "t4_speed.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["tokens"]) for row in rows], [1024, 4096, 8192, 16384])
        for row in rows:
            r = {k: float(v) for k, v in row.items()}
            self.assertAlmostEqual(r["training_ratio"],
                                   r["strider_tokens_per_s"] / r["transformer_tokens_per_s"])
            self.assertAlmostEqual(r["prefill_ratio"],
                                   r["transformer_prefill_ms"] / r["strider_prefill_ms"])

    def test_logged_updates(self):
        with (RESULTS / "pg19_training.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        keys = {(r["seed"], r["model"], r["context_tokens"], r["stage_step"]) for r in rows}
        self.assertEqual(len(rows), 746)
        self.assertEqual(len(keys), len(rows))
        for step in (50, 100, 150, 200, 1050, 1100, 1150, 1200, 1250):
            self.assertIn(("42", "Transformer", "1024", str(step)), keys)
        offsets = {1024: 0, 4096: 49_971_200, 8192: 99_909_632}
        for row in rows:
            length = int(row["context_tokens"])
            tokens = int(row["stage_step"]) * (32768 if length == 1024 else 65536)
            self.assertEqual(int(row["stage_tokens"]), tokens)
            self.assertEqual(int(row["cumulative_tokens"]), tokens + offsets[length])
        for seed in ("42", "137"):
            for model in ("Strider", "Transformer"):
                run = [r for r in rows if (r["seed"], r["model"]) == (seed, model)]
                self.assertEqual(int(run[-1]["cumulative_tokens"]), 399867904)
