import csv
import importlib.util
import json
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
RESULTS = EVAL / "verified_108"

spec = importlib.util.spec_from_file_location(
    "verified_evaluation",
    EVAL / "verified_evaluation.py"
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class TestEvaluation(unittest.TestCase):

    def test_psnr_identical_images(self):
        image = np.full((32, 32, 3), 100, dtype=np.uint8)
        self.assertTrue(math.isinf(ev.psnr(image, image)))

    def test_psnr_different_images(self):
        a = np.zeros((32, 32, 3), dtype=np.uint8)
        b = np.full((32, 32, 3), 10, dtype=np.uint8)
        expected = 20 * math.log10(255 / 10)
        self.assertAlmostEqual(ev.psnr(a, b), expected, places=6)

    def test_ssim_identical_images(self):
        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        self.assertAlmostEqual(ev.ssim(image, image), 1.0)

    def test_edge_f1_identical_images(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[16:48, 16:48] = 255
        self.assertAlmostEqual(ev.edge_f1(image, image), 1.0)

    def test_edge_f1_empty_images(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        self.assertEqual(ev.edge_f1(image, image), 1.0)

    def test_evaluation_dataset(self):
        with (RESULTS / "summary.json").open() as f:
            report = json.load(f)

        self.assertEqual(report["matched_ids"], 108)
        self.assertEqual(report["skipped"], [])

        for name in ["Water-Net", "U-Shape", "Guided"]:
            self.assertEqual(
                report["summary"][name]["num_images"], 108
            )

    def test_csv_integrity(self):
        with (RESULTS / "per_image_metrics.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 324)
        self.assertEqual(
            len({row["image_id"] for row in rows}), 108
        )

        for row in rows:
            self.assertTrue(math.isfinite(float(row["psnr"])))
            self.assertTrue(0 <= float(row["ssim"]) <= 1)
            self.assertTrue(0 <= float(row["edge_f1"]) <= 1)

    def test_summary_matches_csv(self):
        with (RESULTS / "per_image_metrics.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            rows = list(csv.DictReader(f))

        with (RESULTS / "summary.json").open() as f:
            summary = json.load(f)["summary"]

        for name in ["Water-Net", "U-Shape", "Guided"]:
            subset = [r for r in rows if r["model"] == name]

            for metric, key in [
                ("psnr", "mean_psnr"),
                ("ssim", "mean_ssim"),
                ("edge_f1", "mean_edge_f1")
            ]:
                calculated = sum(
                    float(r[metric]) for r in subset
                ) / len(subset)

                self.assertAlmostEqual(
                    calculated,
                    summary[name][key],
                    places=9
                )

    def test_ablation_results(self):
        with (RESULTS / "ablation_results.json").open() as f:
            report = json.load(f)

        for metric in ["psnr", "ssim", "edge_f1"]:
            result = report[metric]

            self.assertEqual(result["paired_images"], 108)
            self.assertEqual(
                result["improved_images"]
                + result["degraded_images"]
                + result["unchanged_images"],
                108
            )


if __name__ == "__main__":
    unittest.main()
