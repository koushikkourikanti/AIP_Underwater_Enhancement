import cv2
import numpy as np


def calculate_ssim(img_ref, img_enh):
    """Calculates Full-Reference Structural Similarity (SSIM).

    Args:
        img_ref (np.ndarray): Ground truth reference image.
        img_enh (np.ndarray): Enhanced test image.

    Returns:
        float: SSIM index score.
    """
    data_range = 255.0 if img_ref.dtype == np.uint8 else 1.0
    ref = np.asarray(img_ref, dtype=np.float64)
    enh = np.asarray(img_enh, dtype=np.float64)
    if ref.shape != enh.shape:
        raise ValueError("Reference and enhanced images must have the same shape")
    if ref.ndim == 2:
        ref = ref[..., np.newaxis]
        enh = enh[..., np.newaxis]
    elif ref.ndim != 3:
        raise ValueError("Images must be 2D or 3D arrays")

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    scores = []
    for channel in range(ref.shape[2]):
        x, y = ref[:, :, channel], enh[:, :, channel]
        mean_x = cv2.GaussianBlur(x, (7, 7), 1.6)
        mean_y = cv2.GaussianBlur(y, (7, 7), 1.6)
        mean_x2, mean_y2 = mean_x * mean_x, mean_y * mean_y
        mean_xy = mean_x * mean_y
        var_x = cv2.GaussianBlur(x * x, (7, 7), 1.6) - mean_x2
        var_y = cv2.GaussianBlur(y * y, (7, 7), 1.6) - mean_y2
        cov_xy = cv2.GaussianBlur(x * y, (7, 7), 1.6) - mean_xy
        ssim_map = ((2 * mean_xy + c1) * (2 * cov_xy + c2)) / (
            (mean_x2 + mean_y2 + c1) * (var_x + var_y + c2)
        )
        scores.append(float(np.mean(ssim_map)))
    return float(np.mean(scores))


def calculate_snr(img_ref, img_enh):
    """Calculates Signal-to-Noise Ratio (SNR) in dB using full-reference power comparison.

    Args:
        img_ref (np.ndarray): Ground truth reference image.
        img_enh (np.ndarray): Enhanced test image.

    Returns:
        float: SNR value in decibels (dB).
    """
    ref_float = img_ref.astype(np.float64)
    enh_float = img_enh.astype(np.float64)

    signal_power = np.sum(ref_float ** 2)
    noise_power = np.sum((ref_float - enh_float) ** 2)

    if noise_power == 0:
        return float('inf')

    snr = 10 * np.log10(signal_power / noise_power)
    return float(snr)


def calculate_edge_f1(img_ref, img_enh, threshold1=100, threshold2=200, tolerance=2):
    """Calculates Edge F1-Score using Canny edge detection with a spatial tolerance window.

    Args:
        img_ref (np.ndarray): Ground truth reference image.
        img_enh (np.ndarray): Enhanced test image.
        threshold1 (int): Lower threshold for Canny edge detector.
        threshold2 (int): Upper threshold for Canny edge detector.
        tolerance (int): Morphological dilation radius for spatial matching.

    Returns:
        float: Edge F1-score metric.
    """
    # Convert to grayscale if images are 3-channel
    gray_ref = cv2.cvtColor(img_ref.astype(np.uint8), cv2.COLOR_RGB2GRAY) if len(img_ref.shape) == 3 else img_ref.astype(np.uint8)
    gray_enh = cv2.cvtColor(img_enh.astype(np.uint8), cv2.COLOR_RGB2GRAY) if len(img_enh.shape) == 3 else img_enh.astype(np.uint8)

    # Extract binary edge maps
    edges_ref = cv2.Canny(gray_ref, threshold1, threshold2) > 0
    edges_enh = cv2.Canny(gray_enh, threshold1, threshold2) > 0

    # Apply dilation window to account for micro-shifts in enhanced edges
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), dtype=np.uint8)
    dilated_ref = cv2.dilate(edges_ref.astype(np.uint8), kernel) > 0
    dilated_enh = cv2.dilate(edges_enh.astype(np.uint8), kernel) > 0

    # Calculate True Positives, False Positives, and False Negatives
    true_positives = np.sum(edges_enh & dilated_ref)
    false_positives = np.sum(edges_enh & ~dilated_ref)
    false_negatives = np.sum(edges_ref & ~dilated_enh)

    precision = true_positives / (true_positives + false_positives + 1e-7)
    recall = true_positives / (true_positives + false_negatives + 1e-7)

    if precision + recall == 0:
        return 0.0

    f1_score = 2 * (precision * recall) / (precision + recall)
    return float(f1_score)

def calculate_psnr(img_ref, img_enh):
    """Calculates Peak Signal-to-Noise Ratio (PSNR) between reference and enhanced images.

    Args:
        img_ref (np.ndarray): Ground truth reference image (RGB, uint8).
        img_enh (np.ndarray): Enhanced test image (RGB, uint8).

    Returns:
        float: PSNR value in decibels (dB).
    """
    img_ref = img_ref.astype(np.float64)
    img_enh = img_enh.astype(np.float64)

    mse = np.mean((img_ref - img_enh) ** 2)
    if mse == 0:
        return float('inf')

    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return float(psnr)