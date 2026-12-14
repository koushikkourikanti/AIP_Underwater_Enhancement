
from pathlib import Path
import argparse

import cv2
import numpy as np
from tqdm import tqdm


def refine_image(image, strength=0.35):
    # Convert to float
    img = image.astype(np.float32) / 255.0

    # Work on luminance only to preserve color
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    y = L / 100.0

    # Guided filter estimates the smooth base
    base = cv2.ximgproc.guidedFilter(
        guide=y,
        src=y,
        radius=4,
        eps=0.0004
    )

    detail = y - base

    # Find stronger structural edges
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)

    # Smooth, conservative edge selection
    edge_mask = np.clip(
        (magnitude - 0.12) / 0.20,
        0.0, 1.0
    )
    edge_mask = cv2.GaussianBlur(
        edge_mask, (5, 5), 0
    )

    # Suppress very small variations
    detail_mask = np.clip(
        (np.abs(detail) - 0.008) / 0.025,
        0.0, 1.0
    )

    mask = edge_mask * detail_mask

    # Apply limited edge-aware detail enhancement
    refined_y = np.clip(
        y + strength * mask * detail,
        0.0, 1.0
    )

    refined_lab = cv2.merge([
        refined_y * 100.0, A, B
    ])

    refined = cv2.cvtColor(
        refined_lab, cv2.COLOR_LAB2BGR
    )

    return np.uint8(
        np.clip(refined * 255.0, 0, 255)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output",
        default="outputs/guided_refined_v3"
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.35
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not files:
        raise RuntimeError("No images found.")

    for path in tqdm(files):
        image = cv2.imread(str(path))
        if image is None:
            print("Skipping:", path)
            continue

        refined = refine_image(image, args.strength)

        destination = (
            output_dir / path.relative_to(input_dir)
        ).with_suffix(".png")

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        if not cv2.imwrite(str(destination), refined):
            raise RuntimeError(
                f"Failed to save {destination}"
            )

    print("Completed:", len(files), "images")
    print("Saved to:", output_dir)


if __name__ == "__main__":
    main()
