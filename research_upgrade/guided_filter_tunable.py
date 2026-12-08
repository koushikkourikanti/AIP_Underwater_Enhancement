from pathlib import Path
import argparse
import cv2
import numpy as np

def enhance(img, radius, eps, strength, gamma):
    if img is None or img.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    if radius < 1 or eps <= 0 or strength < 0 or not (0 < gamma <= 1):
        raise ValueError("Invalid parameters")

    if strength == 0 and gamma == 1:
        return img.copy()

    x = img.astype(np.float32) / 255.0
    lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    y = L / 100.0

    if strength > 0:
        base = cv2.ximgproc.guidedFilter(
            guide=y,
            src=y,
            radius=radius,
            eps=eps
        )

        detail = y - base

        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)

        edge_mask = np.clip(
            (magnitude - 0.12) / 0.20, 0, 1
        )
        edge_mask = cv2.GaussianBlur(
            edge_mask, (5, 5), 0
        )

        detail_mask = np.clip(
            (np.abs(detail) - 0.008) / 0.025, 0, 1
        )

        y = np.clip(
            y + strength * edge_mask * detail_mask * detail,
            0, 1
        )

    # Brighten shadows conservatively.
    # Gamma = 1 disables brightness correction.
    if gamma < 1:
        shadow_weight = np.clip(
            (0.70 - y) / 0.50, 0, 1
        )
        brighter = np.power(y, gamma)
        y = np.clip(
            y + shadow_weight * (brighter - y),
            0, 1
        )

    out_lab = cv2.merge([
        (y * 100).astype(np.float32),
        A.astype(np.float32),
        B.astype(np.float32)
    ])

    result = cv2.cvtColor(
        out_lab, cv2.COLOR_LAB2BGR
    )

    return np.clip(
        result * 255, 0, 255
    ).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.0004)
    parser.add_argument("--strength", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()

    source = Path(args.input)
    destination = Path(args.output)

    if not source.is_dir():
        raise FileNotFoundError(source)

    files = sorted(
        p for p in source.iterdir()
        if p.is_file() and p.suffix.lower()
        in {".png", ".jpg", ".jpeg"}
    )

    if args.ids:
        requested = set(args.ids)
        files = [p for p in files if p.stem in requested]
        if {p.stem for p in files} != requested:
            raise ValueError("Some requested IDs were not found")

    if not files:
        raise RuntimeError("No input images found")

    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(
            "Output folder is not empty. Use a new folder."
        )

    if not hasattr(getattr(cv2, "ximgproc", None), "guidedFilter"):
        raise RuntimeError("OpenCV guidedFilter unavailable")

    destination.mkdir(parents=True, exist_ok=True)

    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        output = enhance(
            image,
            args.radius,
            args.eps,
            args.strength,
            args.gamma
        )

        result_path = destination / f"{path.stem}.png"
        if not cv2.imwrite(str(result_path), output):
            raise RuntimeError(f"Cannot save {result_path}")

    print("SUCCESS")
    print("Processed:", len(files))
    print("Output:", destination)
    print("Radius:", args.radius)
    print("Epsilon:", args.eps)
    print("Strength:", args.strength)
    print("Gamma:", args.gamma)


if __name__ == "__main__":
    main()
