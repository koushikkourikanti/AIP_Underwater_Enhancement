
"""
Run U-Shape Transformer on the 108 paired
repository example images.

Preserves existing 400-image outputs.
"""

import sys
from pathlib import Path

import run_ushape as ushape


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT / "external" / "U-shape_Transformer"
    / "test" / "input"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "benchmark_108" / "u_shape"
)

NORMALIZED_DIR = (
    ROOT / "outputs" / "benchmark_108"
    / "u_shape_normalized"
)


def main():
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(INPUT_DIR)

    images = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print(f"Available benchmark images: {len(images)}")

    if len(images) != 108:
        raise RuntimeError(
            f"Expected 108 input images, found {len(images)}."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

    # Redirect original model's global paths.
    ushape.INPUT_DIR = INPUT_DIR
    ushape.OUTPUT_DIR = OUTPUT_DIR
    ushape.NORMALIZED_DIR = NORMALIZED_DIR

    # First run only one image to confirm everything works.
    test_mode = "--test" in sys.argv

    if test_mode:
        sys.argv = [
            "run_ushape.py",
            "--image",
            images[0].name
        ]
        print(f"TEST MODE: {images[0].name}")
    else:
        sys.argv = [
            "run_ushape.py",
            "--all"
        ]
        print("FULL MODE: Processing 108 images")

    ushape.main()

    outputs = list(OUTPUT_DIR.glob("*.png"))

    print("\nU-Shape benchmark finished.")
    print(f"Images currently saved: {len(outputs)}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
