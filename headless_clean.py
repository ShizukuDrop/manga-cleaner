#!/usr/bin/env python
"""Headless driver for Manga-Cleaner's backend (no Qt GUI): detect text ->
LaMa inpaint -> save cleaned page + the detection mask. Run from the repo root
so `src.*` imports and Paths.MODELS resolve.
Usage: python headless_clean.py <input_image> <output_dir> [tile=512]"""
import sys, os, time
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.backend.processor import ImageProcessor
from src.utils.paths import Paths

def main(inp, outdir, tile=512):
    Paths.initialize()
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(inp))[0]
    img = cv2.imread(inp)
    if img is None: raise SystemExit(f"could not read {inp}")
    t0 = time.time()
    mask = ImageProcessor.run_ocr_logic(img)            # heatmap text-detection -> mask
    t1 = time.time()
    cleaned, _ = ImageProcessor.run_clean_logic(img, mask, max_tile_size=tile)
    t2 = time.time()
    cv2.imwrite(os.path.join(outdir, f"{stem}_mask.png"), mask)
    cv2.imwrite(os.path.join(outdir, f"{stem}_clean.png"), cleaned)
    pct = round(100 * (mask > 0).mean(), 1)
    print(f"{stem}: detect {t1-t0:.1f}s, inpaint {t2-t1:.1f}s | mask covers {pct}% of page")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 512)
