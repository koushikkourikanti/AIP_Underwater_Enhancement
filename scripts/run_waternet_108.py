
"""
AIP PROJECT
Water-Net 108-Image Benchmark Runner

Runs the existing pretrained Water-Net model
on the 108 paired U-Shape repository test images.

Does not modify original pilot inputs or outputs.
"""

from pathlib import Path
import argparse
import subprocess


ROOT = Path(__file__).resolve().parents[1]

PYTHON_EXE = (
    ROOT / ".venv-waternet"
    / "Scripts" / "python.exe"
)

INPUT_DIR = (
    ROOT / "external"
    / "U-shape_Transformer"
    / "test"
    / "input"
)

OUTPUT_DIR = (
    ROOT / "outputs"
    / "benchmark_108"
    / "water_net"
)


# Run original Water-Net code in a separate
# Python process with redirected paths.
CHILD_CODE = r"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
image_path = Path(sys.argv[2])
output_dir = Path(sys.argv[3])

sys.path.insert(0, str(root / "scripts"))

# Prevent command-line arguments from being
# interpreted as an image filename.
sys.argv = ["run_waternet.py"]

import run_waternet as waternet

output_dir.mkdir(parents=True, exist_ok=True)

# Override original pilot paths.
waternet.INPUT_DIR = image_path.parent
waternet.IMAGE_NAME = image_path.name
waternet.INPUT = image_path

waternet.OUTPUT_DIR = output_dir
waternet.OUTPUT = (
    output_dir / (image_path.stem + ".png")
)

# Same output resolution as U-Shape benchmark.
waternet.WIDTH = 256
waternet.HEIGHT = 256

print("Selected input:", waternet.INPUT)
print("Selected output:", waternet.OUTPUT)

waternet.run_waternet()
"""


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        action="store_true",
        help="Process only one image"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process first N images"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess existing outputs"
    )

    args = parser.parse_args()

    if not PYTHON_EXE.is_file():
        raise FileNotFoundError(
            f"Water-Net Python missing: {PYTHON_EXE}"
        )

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"Benchmark input folder missing: {INPUT_DIR}"
        )

    images = sorted(
        image
        for image in INPUT_DIR.iterdir()
        if image.is_file()
        and image.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    if len(images) != 108:
        raise RuntimeError(
            f"Expected 108 inputs, found {len(images)}"
        )

    if args.test:
        images = images[:1]
        print("TEST MODE: Processing one image")

    elif args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        images = images[:args.limit]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("WATER-NET BENCHMARK")
    print("====================================")

    print("Selected images:", len(images))
    print("Input folder:", INPUT_DIR)
    print("Output folder:", OUTPUT_DIR)

    for index, image_path in enumerate(images, 1):

        output_path = (
            OUTPUT_DIR / f"{image_path.stem}.png"
        )

        if output_path.is_file() and not args.force:
            print(
                f"[{index}/{len(images)}] "
                f"Skipping existing {output_path.name}"
            )
            continue

        print(
            f"\n[{index}/{len(images)}] "
            f"Processing: {image_path.name}"
        )

        command = [
            str(PYTHON_EXE),
            "-c",
            CHILD_CODE,
            str(ROOT),
            str(image_path.resolve()),
            str(OUTPUT_DIR.resolve()),
        ]

        result = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)

            raise RuntimeError(
                f"Water-Net failed: {image_path.name}"
            )

        if not output_path.is_file():
            print(result.stdout)

            raise RuntimeError(
                f"Output not created: {output_path}"
            )

        print(f"SUCCESS: {output_path.name}")

    saved = list(OUTPUT_DIR.glob("*.png"))

    print("\n====================================")
    print("BENCHMARK SUMMARY")
    print("====================================")

    print("Available outputs:", len(saved))
    print("Saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
