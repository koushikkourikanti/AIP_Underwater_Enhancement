import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "verified_108" / "per_image_metrics.csv"
OUTPUT = ROOT / "verified_108" / "ablation_results.json"

def main():
    grouped = {}

    with INPUT.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["image_id"], {})[row["model"]] = row

    metrics = ["psnr", "ssim", "edge_f1"]
    results = {}

    for metric in metrics:
        differences = []

        for image_id, models in grouped.items():
            if "U-Shape" not in models or "Guided" not in models:
                continue

            baseline = float(models["U-Shape"][metric])
            refined = float(models["Guided"][metric])
            differences.append(refined - baseline)

        if not differences:
            raise RuntimeError(f"No paired results for {metric}")

        results[metric] = {
            "paired_images": len(differences),
            "mean_difference": mean(differences),
            "median_difference": median(differences),
            "improved_images": sum(d > 0 for d in differences),
            "degraded_images": sum(d < 0 for d in differences),
            "unchanged_images": sum(d == 0 for d in differences)
        }

    OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
