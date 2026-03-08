"""
Detection-only example — no LLM required.

Shows how to use the low-level detect() and preprocess() methods
to locate seal regions and apply image preprocessing without
making any API calls.

Run:
    python examples/detection_only.py path/to/document.jpg
"""

import sys
import base64
from pathlib import Path
from seal_extractor import SealExtractor


def main(image_path: str) -> None:
    # No API key needed for pure detection
    extractor = SealExtractor(api_key="unused", model="unused")

    # ------------------------------------------------------------------ #
    # 1. Detect seal regions (OpenCV only, no LLM)
    # ------------------------------------------------------------------ #
    print(f"Detecting seals in: {image_path}\n")
    seals = extractor.detect(image_path, seal_type="red")

    if not seals:
        print("No red seals detected.")
    else:
        print(f"Found {len(seals)} seal(s):\n")
        for i, seal in enumerate(seals):
            bbox = seal["bbox"]
            print(
                f"  [{i}] type={seal['type']:4s}  shape={seal['shape']:10s}  "
                f"area={seal['area']:6d}  "
                f"circularity={seal['circularity']:.2f}  "
                f"bbox=({bbox['x']}, {bbox['y']}, {bbox['width']}x{bbox['height']})"
            )

    # ------------------------------------------------------------------ #
    # 2. Preprocess the image (remove red seal ink, auto-crop document)
    # ------------------------------------------------------------------ #
    print("\nPreprocessing image (remove_red=True, auto_crop=True)...")
    processed_bytes = extractor.preprocess(
        image_path,
        remove_red=True,
        auto_crop=True,
    )
    out_path = Path(image_path).with_stem(Path(image_path).stem + "_preprocessed")
    out_path.write_bytes(processed_bytes)
    print(f"Saved preprocessed image → {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detection_only.py <image_path>")
        sys.exit(1)
    main(sys.argv[1])
