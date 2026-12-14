
# 🌊 Ocean Vision X
## Edge-Preserving Underwater Image Enhancement Using Deep Learning and Guided Filtering

**CSC 8260 — Advanced Image Processing**  
**Georgia State University | Fall 2026**

### Project Team
- Koushik Kourikanti
- Harika Chinnam
- Cecilia Muniz Siqueira

**Ocean Vision X Application Developer:** Koushik Kourikanti

---

## 1. Project Overview

Ocean Vision X is an interactive computer vision research platform developed to analyze, visualize, and compare underwater image enhancement methods.

Underwater images frequently suffer from color distortion, low contrast, reduced visibility, and loss of fine structural details because of light absorption and scattering.

This project evaluates pretrained enhancement models and investigates whether guided edge-aware refinement can improve image quality while preserving important boundaries and textures.

The research combines:

- Water-Net baseline enhancement
- U-Shape Transformer
- Guided Image Filtering
- Quantitative image-quality evaluation
- Brightness correction experiments
- Interactive visual analysis using Streamlit

Ocean Vision X brings these research components into a unified dashboard.

---

## 2. Research Objectives

1. Compare Water-Net and U-Shape Transformer for underwater image enhancement.
2. Investigate guided filtering for edge and texture preservation.
3. Tune filtering radius, epsilon, and refinement strength.
4. Evaluate the effects of brightness correction.
5. Compare original and enhanced images using PSNR, SSIM, and Edge F1.
6. Develop an interactive research platform for visualization and evaluation.

---

## 3. Research Papers

### Baseline — Water-Net

An Underwater Image Enhancement Benchmark Dataset and Beyond.

Paper:  
https://arxiv.org/pdf/1901.05495

Implementation:  
https://github.com/Li-Chongyi/Water-Net_Code

### Target — U-Shape Transformer

U-Shape Transformer for Underwater Image Enhancement.

Paper:  
https://doi.org/10.1109/TIP.2023.3276332

Implementation:  
https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement

### Supporting Method — Guided Image Filtering

Guided Image Filtering.

Paper:  
https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf

The respective authors retain ownership of their original models, implementations, and publications.

---

## 4. Dataset and Evaluation

The project uses underwater images from the LSUI dataset and the U-Shape Transformer evaluation collection.

### LSUI Dataset

- Training split: 3,879 images
- Test split: 400 images
- Final enhanced Water-Net outputs: 400 images

### Quantitative Benchmark

- 108 matched image-reference pairs
- Evaluated at 256 × 256 resolution
- Reference images resized to prediction dimensions
- Metrics: PSNR, SSIM, and Edge F1

The 400-image gallery is used for visual exploration. The reported numerical benchmark metrics are calculated from the 108 matched images, not all 400 outputs.

**Evaluation limitation:** The 108-image benchmark was also used during exploratory parameter tuning. Consequently, the reported improvements should not be interpreted as independently validated generalization.

---

## 5. Previous Implementation

The initial project evaluated Water-Net, U-Shape Transformer, and guided refinement of the U-Shape outputs.

The earlier U-Shape + Guided experiment produced:

| Method | PSNR (dB) | SSIM | Edge F1 |
|---|---:|---:|---:|
| U-Shape Transformer | 24.0317 | 0.895304 | 0.830119 |
| U-Shape + Guided | 24.0099 | 0.894823 | 0.830290 |

The original refinement produced a small increase in Edge F1 but reduced average PSNR and SSIM.

These findings motivated additional parameter tuning and investigation of guided filtering applied to Water-Net.

---

## 6. Improved Guided Filtering

Following experimental analysis, the updated approach applies tuned guided edge refinement to Water-Net outputs.

### Final Selected Pipeline

**Original Image → Water-Net → Tuned Guided Filter → Enhanced Output**

### Selected Parameters

| Parameter | Value |
|---|---:|
| Radius | 2 |
| Epsilon | 0.001 |
| Refinement strength | 0.25 |
| Gamma | 1.0 |
| Additional brightness adjustment | Disabled |

This configuration was selected from the explored candidates based on the benchmark results.

The implementation operates in LAB color space, extracts guided-filter details, and applies edge- and detail-dependent refinement.

Source implementation:

`research_upgrade/guided_filter_tunable.py`

---

## 7. Final Quantitative Results

All results below are averages across 108 matched images.

| Method | PSNR (dB) | SSIM | Edge F1 |
|---|---:|---:|---:|
| Water-Net | 23.920485 | 0.906915 | 0.833211 |
| LAB-only control | 23.958330 | 0.907770 | 0.833233 |
| Water-Net + Tuned Guided | 23.958711 | 0.908194 | 0.836680 |
| Guided + Brightness | 23.768587 | 0.905518 | 0.831752 |
| U-Shape Transformer | 24.031700 | 0.895304 | 0.830119 |
| U-Shape + Guided | 24.010132 | 0.894840 | 0.830364 |

### Improvement Relative to Water-Net

- PSNR: +0.038226 dB
- SSIM: +0.001280
- Edge F1: +0.003469

### Contribution Beyond the LAB-Only Control

- PSNR: +0.000381 dB
- SSIM: +0.000424
- Edge F1: +0.003447

The results show modest improvements in structural similarity and edge preservation.

Importantly, the LAB-only control explains most of the observed PSNR increase relative to the original Water-Net output.

U-Shape Transformer retains the highest average PSNR among these methods.

---

## 8. Brightness Correction Experiments

Additional gamma-based brightness correction was investigated for darker underwater images.

The gamma = 0.98 experiment slightly increased visual brightness in selected examples but reduced overall benchmark performance relative to the tuned guided configuration:

- PSNR: -0.190123 dB
- SSIM: -0.002676
- Edge F1: -0.004928

Because of this brightness-versus-fidelity trade-off, the final selected configuration uses gamma = 1.0.

The negative results are preserved as part of the experimental analysis.

---

## 9. Ocean Vision X — Interactive Research Application

Ocean Vision X is a Streamlit-based application developed to consolidate the enhancement models, saved outputs, and research evaluations.

### Application Features

**Side-by-Side Image Comparison**
- Original underwater images
- Water-Net outputs
- U-Shape Transformer outputs
- Water-Net + Tuned Guided outputs
- Ground-truth images where available

**400-Image Comparison Gallery**
- Matching image-ID selection
- Paginated image browsing
- Side-by-side enhancement visualization

**Scientific Benchmark Dashboard**
- PSNR comparison
- SSIM comparison
- Edge F1 comparison
- Earlier U-Shape guided ablation
- Updated Water-Net tuned guided results

**Additional Research Tools**
- Image visualization
- Interactive analysis
- Saved experiment comparisons
- Research-oriented dashboard components

Main application:

`webapp/streamlit_app_premium.py`

Gallery component:

`webapp/ocean_final_gallery.py`

---

## 10. Repository Structure

```text
AIP_Underwater_Enhancement/
|
|-- README.md
|-- run_app.ps1
|
|-- webapp/
|   |-- streamlit_app_premium.py
|   |-- ocean_final_gallery.py
|   |-- advanced_visuals.py
|   |-- ocean_intelligence_lab.py
|   |-- restoration_studio_pro.py
|
|-- scripts/
|   |-- run_waternet.py
|   |-- run_ushape.py
|   |-- guided_edge_refinement.py
|   |-- run_full_inference.py
|
|-- evaluation/
|   |-- verified_evaluation.py
|   |-- verified_108/
|   |-- run_ablation_verified.py
|
|-- research_upgrade/
|   |-- guided_filter_tunable.py
|   |-- experiments/
|   |-- evaluation/
|   |-- final_outputs/
|   |   |-- water_net_guided_final_400/
|   |-- report_figures/
|       |-- final_quantitative_results.csv
|
|-- outputs/
|-- tests/
```

Some external model code, datasets, and large checkpoints must be acquired separately.

---

## 11. Running Ocean Vision X

### Step 1 — Clone the Repository

```powershell
git clone -b guided-filter-improvement https://github.com/koushikkourikanti/AIP_Underwater_Enhancement.git
cd AIP_Underwater_Enhancement
```

### Step 2 — Create a Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Install Core Application and Evaluation Dependencies

```powershell
python -m pip install streamlit numpy pandas pillow plotly opencv-contrib-python scikit-image
```

These are core dashboard, image-processing, and evaluation dependencies. Pretrained Water-Net and U-Shape inference may require additional TensorFlow or PyTorch dependencies and compatible model-specific environments.

### Step 4 — Run the Application

```powershell
python -m streamlit run webapp\streamlit_app_premium.py --server.port 8510
```

Open:

http://localhost:8510

Alternatively, on the configured project machine:

```powershell
.\run_app.ps1
```

**Note:** The complete image gallery requires the original and model-output folders expected by the dashboard. Missing datasets or checkpoints may prevent some features from running in a fresh environment.

---

## 12. Reproduce Final Guided Filtering

With saved Water-Net outputs available, execute:

```powershell
python research_upgrade\guided_filter_tunable.py `
  --input outputs\water_net_400 `
  --output research_upgrade\reproduced_final_400 `
  --radius 2 `
  --eps 0.001 `
  --strength 0.25 `
  --gamma 1.0
```

The destination directory must be empty or nonexistent.

The original final outputs are stored in:

`research_upgrade/final_outputs/water_net_guided_final_400/`

---

## 13. Reproduce the 108-Image Benchmark

With the paired references and saved model predictions available:

```powershell
python evaluation\verified_evaluation.py `
  --reference external\U-shape_Transformer\test\GT `
  --waternet outputs\benchmark_108\water_net `
  --ushape outputs\benchmark_108\u_shape `
  --guided research_upgrade\experiments\water_r2_e001_s025_108 `
  --output evaluation\reproduced_tuned_108
```

This generates:

- `summary.json`
- `per_image_metrics.csv`

The saved final results are also available at:

`research_upgrade/evaluation/water_r2_e001_s025_108/`

The full six-method results table is available at:

`research_upgrade/report_figures/final_quantitative_results.csv`

---

## 14. Limitations and Future Work

Current limitations include:

- Modest overall gains from guided refinement
- Some degradation following aggressive smoothing
- Brightness enhancement reducing benchmark fidelity
- Resizing reference images during quantitative evaluation
- No independent held-out validation of tuned parameters
- Reliance on external pretrained models and datasets

Future directions include adaptive image enhancement, learnable edge-preserving refinement, higher-resolution restoration, and evaluation on independent paired underwater datasets.

---

## 15. Project Contributions

This work was completed as a collaborative research project.

- **Koushik Kourikanti:** Water-Net and U-Shape inference work, Ocean Vision X application development, research integration, and final guided-filter tuning and evaluation updates.
- **Harika Chinnam:** Guided edge-aware refinement research and implementation.
- **Cecilia Muniz Siqueira:** Evaluation metrics, benchmarking, and ablation analysis.

The final report and project research were developed collaboratively.

---

## 16. Repository and Research Resources

**Project GitHub Repository**

https://github.com/koushikkourikanti/AIP_Underwater_Enhancement/tree/guided-filter-improvement

**Water-Net Source**

https://github.com/Li-Chongyi/Water-Net_Code

**U-Shape Transformer Source and Dataset Information**

https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement

**Guided Image Filtering Paper**

https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf

---

## Attribution

© 2026 Ocean Vision X project contributors.

Original application code and research contributions are attributed to their respective contributors. Third-party models, datasets, code, and publications remain subject to their original authors' licenses and terms.

No license for third-party components is granted by this README.
