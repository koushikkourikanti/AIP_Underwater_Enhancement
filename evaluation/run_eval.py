import os
import glob
import json
import cv2
import numpy as np
import torch

from metrics import calculate_ssim, calculate_snr, calculate_psnr, calculate_edge_f1
from benchmark import measure_inference_time


def evaluate_dataset(model, gt_dir, enh_dir, device="cpu", output_json="evaluation_results.json"):
    """Evaluates an entire directory of enhanced images against ground truth references,

    computing SSIM, SNR, Edge F1, and average model runtime.
    """
    model.eval()
    model.to(device)

    # Find all image paths
    exts = ("*.png", "*.jpg", "*.jpeg")
    gt_paths = []
    for ext in exts:
        gt_paths.extend(glob.glob(os.path.join(gt_dir, ext)))
    gt_paths = sorted(gt_paths)

    if not gt_paths:
        print(f"No ground truth images found in {gt_dir}")
        return

    ssim_scores = []
    snr_scores = []
    psnr_scores = []
    f1_scores = []

    print(f"Evaluating {len(gt_paths)} image pairs...")

    for gt_path in gt_paths:
        filename = os.path.basename(gt_path)
        enh_path = os.path.join(enh_dir, filename)

        if not os.path.exists(enh_path):
            print(f"Warning: Enhanced image missing for {filename}, skipping.")
            continue

        # Load images using OpenCV (RGB format)
        img_ref = cv2.imread(gt_path)
        img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)

        img_enh = cv2.imread(enh_path)
        img_enh = cv2.cvtColor(img_enh, cv2.COLOR_BGR2RGB)

        # Ensure matching dimensions
        if img_ref.shape != img_enh.shape:
            img_enh = cv2.resize(img_enh, (img_ref.shape[1], img_ref.shape[0]))

        # Compute metrics
        ssim_scores.append(calculate_ssim(img_ref, img_enh))
        snr_scores.append(calculate_snr(img_ref, img_enh))
        psnr_scores.append(calculate_psnr(img_ref, img_enh))
        f1_scores.append(calculate_edge_f1(img_ref, img_enh))

    # Aggregate results
    results = {
        "num_images": len(ssim_scores),
        "mean_ssim": float(np.mean(ssim_scores)) if ssim_scores else 0.0,
        "mean_snr_db": float(np.mean(snr_scores)) if snr_scores else 0.0,
        "mean_psnr_db": float(np.mean(psnr_scores)) if psnr_scores else 0.0,
        "mean_edge_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
    }

    # Benchmark runtime using a dummy tensor matching typical input shape (e.g., 3x256x256)
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    benchmark_stats = measure_inference_time(model, dummy_input, device=device)
    results.update(benchmark_stats)

    # Save to JSON
    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)

    print("\n--- Evaluation Summary ---")
    print(f"  Mean SSIM:     {results['mean_ssim']:.4f}")
    print(f"  Mean SNR:      {results['mean_snr_db']:.2f} dB")
    print(f"  Mean PSNR:     {results['mean_psnr_db']:.2f} dB")
    print(f"  Mean Edge F1:  {results['mean_edge_f1']:.4f}")
    print(f"  Avg Latency:   {results['avg_latency_ms']:.2f} ms")
    print(f"  Throughput:    {results['fps']:.2f} FPS")
    print(f"\nResults successfully saved to {output_json}")


if __name__ == "__main__":
    # Smoke test with a dummy model to verify pipeline execution
    class DummyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(6, 3, kernel_size=3, padding=1)
        def forward(self, x):
            return self.conv(x)

    print("Running evaluation harness pipeline test...")
    net = DummyNet()
    
    # Create temporary test folders if they don't exist just for a quick dry run
    os.makedirs("test_gt", exist_ok=True)
    os.makedirs("test_enh", exist_ok=True)
    
    dummy_img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    cv2.imwrite("test_gt/sample.png", dummy_img)
    cv2.imwrite("test_enh/sample.png", dummy_img)

    evaluate_dataset(net, "test_gt", "test_enh", device="cpu", output_json="evaluation/test_results.json")
