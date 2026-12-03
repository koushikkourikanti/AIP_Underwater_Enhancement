from pathlib import Path
import argparse
import csv
import json
import math

import cv2
import numpy as np


def load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def psnr(ref, pred):
    mse = np.mean(
        (ref.astype(np.float64) -
         pred.astype(np.float64)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * math.log10((255.0 ** 2) / mse)


def ssim(ref, pred):
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(
            ref,
            pred,
            data_range=255,
            channel_axis=2
        )
    )


def edge_f1(ref, pred, tolerance=2):
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    pred_gray = cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY)

    ref_edges = cv2.Canny(ref_gray, 100, 200) > 0
    pred_edges = cv2.Canny(pred_gray, 100, 200) > 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * tolerance + 1, 2 * tolerance + 1)
    )

    ref_dilated = cv2.dilate(
        ref_edges.astype(np.uint8), kernel
    ) > 0

    pred_dilated = cv2.dilate(
        pred_edges.astype(np.uint8), kernel
    ) > 0

    n_ref = np.count_nonzero(ref_edges)
    n_pred = np.count_nonzero(pred_edges)

    if n_ref == 0 and n_pred == 0:
        return 1.0

    if n_ref == 0 or n_pred == 0:
        return 0.0

    precision = np.count_nonzero(
        pred_edges & ref_dilated
    ) / n_pred

    recall = np.count_nonzero(
        ref_edges & pred_dilated
    ) / n_ref

    if precision + recall == 0:
        return 0.0

    return float(
        2 * precision * recall / (precision + recall)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--reference", required=True)
    parser.add_argument("--waternet", required=True)
    parser.add_argument("--ushape", required=True)
    parser.add_argument("--guided", required=True)
    parser.add_argument("--output", default="evaluation/verified")

    args = parser.parse_args()

    reference = Path(args.reference)

    model_dirs = {
        "Water-Net": Path(args.waternet),
        "U-Shape": Path(args.ushape),
        "Guided": Path(args.guided)
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    ref_files = {
        p.stem: p for p in reference.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    }

    model_files = {}

    for name, directory in model_dirs.items():
        model_files[name] = {
            p.stem: p for p in directory.iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        }

    common_ids = set(ref_files)

    for files in model_files.values():
        common_ids &= set(files)

    common_ids = sorted(common_ids)

    if not common_ids:
        raise RuntimeError(
            "No matching reference and output image IDs found."
        )

    rows = []
    skipped = []

    for image_id in common_ids:
        try:
            ref = load_rgb(ref_files[image_id])

            for model_name, files in model_files.items():
                pred = load_rgb(files[image_id])

                if pred.shape != ref.shape:
                    ref_aligned = cv2.resize(
                        ref,
                        (pred.shape[1], pred.shape[0]),
                        interpolation=cv2.INTER_AREA
                    )
                else:
                    ref_aligned = ref

                rows.append({
                    "image_id": image_id,
                    "model": model_name,
                    "psnr": psnr(ref_aligned, pred),
                    "ssim": ssim(ref_aligned, pred),
                    "edge_f1": edge_f1(ref_aligned, pred)
                })

        except Exception as exc:
            skipped.append({
                "image_id": image_id,
                "error": str(exc)
            })

    csv_path = output / "per_image_metrics.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id", "model",
                "psnr", "ssim", "edge_f1"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {}

    for model_name in model_dirs:
        subset = [
            r for r in rows if r["model"] == model_name
        ]

        summary[model_name] = {
            "num_images": len(subset),
            "mean_psnr": float(np.mean([
                r["psnr"] for r in subset
            ])) if subset else None,
            "mean_ssim": float(np.mean([
                r["ssim"] for r in subset
            ])) if subset else None,
            "mean_edge_f1": float(np.mean([
                r["edge_f1"] for r in subset
            ])) if subset else None
        }

    report = {
        "matched_ids": len(common_ids),
        "summary": summary,
        "skipped": skipped
    }

    with (output / "summary.json").open("w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()

