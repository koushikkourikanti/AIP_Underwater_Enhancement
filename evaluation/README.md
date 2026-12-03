# AIP — Verified Evaluation and Ablation

## Project
Edge-Preserving Underwater Image Enhancement Using
U-Shape Transformer and Guided Filtering

Georgia State University — CSC 8260

## Purpose
Evaluate saved enhancement outputs from Water-Net,
U-Shape Transformer, and U-Shape + Guided Refinement.

## Dataset and Protocol
- 108 matched image IDs
- Reference source: U-shape Transformer test/GT
- Enhanced outputs: outputs/benchmark_108/
- RGB image-quality evaluation
- References resized to each prediction's resolution
  using OpenCV INTER_AREA when dimensions differ
- Same matched IDs used for all three methods

The 108-image benchmark is separate from the
400-image LSUI qualitative gallery.

## Evaluation Metrics
PSNR:
Peak Signal-to-Noise Ratio, measured in dB.

SSIM:
Structural Similarity Index, calculated using
scikit-image with data_range=255 and channel_axis=2.

Edge F1:
Canny edge detection with thresholds 100 and 200,
using a two-pixel tolerance implemented with a 5x5
elliptical dilation kernel.

This is a tolerance-based edge matching metric,
not an exact pixel-by-pixel edge comparison.

## Results (108 matched images)

| Method | PSNR (dB) | SSIM | Edge F1 |
|---|---:|---:|---:|
| Water-Net | 23.9205 | 0.9069 | 0.8332 |
| U-Shape Transformer | 24.0317 | 0.8953 | 0.8301 |
| U-Shape + Guided | 24.0099 | 0.8948 | 0.8303 |

## Guided Refinement Ablation

Compared with U-Shape alone:

| Metric | Mean Difference | Improved | Degraded | Unchanged |
|---|---:|---:|---:|---:|
| PSNR | -0.021846 | 46 | 62 | 0 |
| SSIM | -0.000481 | 43 | 65 | 0 |
| Edge F1 | +0.000171 | 52 | 54 | 2 |

Guided refinement changed image quality but did not
demonstrate a consistent overall improvement.

## Reproduction
Install dependencies:

    pip install numpy opencv-python scikit-image

From the Cecilia evaluation worktree, with the
original project in the adjacent directory:

    python evaluation/verified_evaluation.py --reference ../AIP_Underwater_Enhancement/external/U-shape_Transformer/test/GT --waternet ../AIP_Underwater_Enhancement/outputs/benchmark_108/water_net --ushape ../AIP_Underwater_Enhancement/outputs/benchmark_108/u_shape --guided ../AIP_Underwater_Enhancement/outputs/benchmark_108/guided_refinement --output evaluation/verified_108

Run ablation:

    python evaluation/run_ablation_verified.py

Run regression tests:

    python -m unittest discover -s tests -v

## Artifacts
- evaluation/verified_evaluation.py
- evaluation/run_ablation_verified.py
- evaluation/verified_108/per_image_metrics.csv
- evaluation/verified_108/summary.json
- evaluation/verified_108/ablation_results.json

## Limitations
- Spatial alignment and reference provenance have
  not been independently established.
- Resizing references can influence metric values.
- SSIM and Edge F1 may differ from previous results
  computed using other evaluation implementations.
- The saved-output evaluator does not measure
  neural-network inference runtime.
- The original dummy-model scripts are not the basis
  of the reported benchmark.
- The available evidence does not establish
  statistically significant improvement.

## Conclusion
U-Shape obtained the highest mean PSNR.
Water-Net obtained the highest mean SSIM and Edge F1.

Guided refinement was evaluated successfully, but
its mean image-quality benefits were minimal and
inconsistent across the test images.
