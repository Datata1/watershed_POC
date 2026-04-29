"""CLI entry point: process every image found under input/ into output/<name>/."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from src.cv_court_test.pipeline import PipelineConfig, run_pipeline

INPUT_DIR = Path(__file__).parent / "input"
OUTPUT_DIR = Path(__file__).parent / "output"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> int:
    images = sorted(p for p in INPUT_DIR.rglob("*") if p.suffix.lower() in EXTS)
    if not images:
        print(f"No images found under {INPUT_DIR}.")
        print("Tip: extract frames from a video with 'make sample' or 'make frames'.")
        return 1

    cfg = PipelineConfig()
    for img_path in images:
        rel = img_path.relative_to(INPUT_DIR)
        print(f"Processing {rel} ...")
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"  could not read {img_path}")
            continue
        debug = OUTPUT_DIR / rel.with_suffix("")
        result = run_pipeline(bgr, config=cfg, debug_dir=debug)
        print(f"  found {len(result.lines)} straight lines, "
              f"{len(result.ellipses)} ellipses")
        print(f"  debug images written to {debug}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
