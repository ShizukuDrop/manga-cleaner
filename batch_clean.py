#!/usr/bin/env python
"""Batch headless Manga-Cleaner: load both ONNX models once (persistent), then
detect->inpaint every image in a folder. Optionally composite a registered
"donor" (pre-cleaned) plate inside translate regions, falling back to LaMa per box
when the donor is dirty or misaligned there.

Usage:
  python batch_clean.py <in_dir> <out_dir> [tile] [regions_dir] [pages_spec]
                        [--donor-dir DIR] [--donor-mode {off,free-only,translate,auto}]
                        [--force-lama]

Donor architecture (see manga/translator/donor_align.py and out/TRANSLATION_ARCHITECTURE_CONSULT.md):
  - RAW (<in_dir>) is ALWAYS the master canvas; output starts as a copy of it.
  - Only `translate` regions are modified; `keep` regions (SFX / JLPT N5 kana) are never touched,
    so kept pixels survive even if the upstream cleaner erased them.
  - For each translate box, cleanliness gates decide whether to composite the registered donor's
    true artist pixels or fall back to LaMa inpainting of the RAW page:
      * residual-ink: donor still shows text strokes here  -> LaMa
      * white-bubble integrity: RAW had a white balloon but donor isn't clean white -> LaMa
      * seam MAD: tone/compression mismatch ring around an over-art box -> LaMa
  - --donor-mode off (default) reproduces the legacy LaMa-only behavior byte-for-byte.
"""
import sys, os, glob, time, json, re, argparse
import cv2
import numpy as np

SRC_CLEAN_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# Gate thresholds (from the architecture consult).
RESIDUAL_INK_MAX = 0.03     # donor OCR-mask coverage in a box above this -> residual text -> LaMa
SEAM_MAD_MAX = 12.0         # median |raw-donor| luma around an over-art box above this -> seam -> LaMa
SEAM_RING_PX = 6            # exterior ring width for the seam check
WHITE_BUBBLE_P90 = 240      # RAW balloon considered "white" if 90th-pct luma above this ...
WHITE_BUBBLE_FRAC = 0.70    # ... and this fraction of non-text pixels are > 225 luma
DONOR_WHITE_MEAN = 235      # donor must average above this to count as clean white ...
DONOR_WHITE_DIRTY = 0.03    # ... with fewer than this fraction of pixels below 220 luma


def _parse_pages(spec):
    if not spec:
        return None
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = a.strip(), b.strip()
            if a.isdigit() and b.isdigit():
                lo, hi = int(a), int(b)
                out.update(range(min(lo, hi), max(lo, hi) + 1))
                continue
        if part.isdigit():
            out.add(int(part))
    return out


def _nat_stem_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", stem)]


def _collect_clean_files(indir, pages_spec=None):
    by_stem = {}
    for ext in SRC_CLEAN_EXTS:
        for p in glob.glob(os.path.join(indir, f"*{ext}")):
            stem = os.path.splitext(os.path.basename(p))[0]
            # Prefer lossless .png over lossy extensions if both exist for a stem
            if stem not in by_stem:
                by_stem[stem] = p
    wanted = _parse_pages(pages_spec)
    files = sorted(by_stem.values(), key=_nat_stem_key)
    if wanted is not None:
        files = [
            f for f in files
            if os.path.splitext(os.path.basename(f))[0].isdigit()
            and int(os.path.splitext(os.path.basename(f))[0]) in wanted
        ]
    return files


def _read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)
    else:
        cv2.imwrite(path, img)


def _allowed_mask(regions_dir, stem, h, w):
    """Union of the detected text-region boxes for this page, protecting `keep` boxes.

    - `clean_boxes` = bubbles + free + sfx + clean_expand (QA leftover cleanup).
    - If `bub_{stem}.json` exists and `clean_boxes` is empty (e.g. a protected
      cleaned_art / textless_raw plate), returns an all-zeros mask so LaMa touches 0%.
    - Otherwise: paints padded `clean_boxes`, subtracts `keep` boxes padded by 2px
      (preventing neighbor padding bleed over preserved SFX/N5 kana), then re-paints
      unpadded `clean_boxes` interiors so genuinely overlapping translated dialogue still
      gets cleaned cleanly.
    - Returns None when `regions_dir` or `bub_{stem}.json` is missing (unconfined fallback).
    """
    if not regions_dir:
        return None
    p = os.path.join(regions_dir, f"bub_{stem}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    clean_boxes = (
        (d.get("bubbles") or [])
        + (d.get("free") or [])
        + (d.get("sfx") or [])
        + (d.get("clean_expand") or [])
    )
    keep_boxes = d.get("keep") or []
    allowed = np.zeros((h, w), dtype=np.uint8)
    if not clean_boxes:
        return allowed

    pad = max(4, int(w * 0.012))
    for b in clean_boxes:
        x1, y1, x2, y2 = (int(v) for v in b[:4])
        cv2.rectangle(
            allowed,
            (max(0, x1 - pad), max(0, y1 - pad)),
            (min(w, x2 + pad), min(h, y2 + pad)),
            255,
            -1,
        )
    if keep_boxes:
        for kb in keep_boxes:
            x1, y1, x2, y2 = (int(v) for v in kb[:4])
            cv2.rectangle(
                allowed,
                (max(0, x1 - 2), max(0, y1 - 2)),
                (min(w, x2 + 2), min(h, y2 + 2)),
                0,
                -1,
            )
        for b in clean_boxes:
            x1, y1, x2, y2 = (int(v) for v in b[:4])
            cv2.rectangle(
                allowed,
                (max(0, x1), max(0, y1)),
                (min(w, x2), min(h, y2)),
                255,
                -1,
            )
        # The interior repaint above can undo keep protection when a keep box lies
        # inside a wide clean region. Re-subtract keep afterwards, except where it
        # genuinely overlaps translated dialogue (tl_boxes), so preserved SFX/kana
        # survive while overlapping translated text is still cleaned. Backward
        # compatible: pages whose bub json lacks tl_boxes behave exactly as before.
        tl_boxes = d.get("tl_boxes") or []
        for kb in keep_boxes:
            x1, y1, x2, y2 = (int(v) for v in kb[:4])
            cv2.rectangle(allowed, (max(0, x1 - 2), max(0, y1 - 2)), (min(w, x2 + 2), min(h, y2 + 2)), 0, -1)
            for tb in tl_boxes:
                tx1, ty1, tx2, ty2 = (int(v) for v in tb[:4])
                cv2.rectangle(allowed, (max(0, tx1), max(0, ty1)), (min(w, tx2), min(h, ty2)), 255, -1)
    return allowed


# ---------------------------------------------------------------------------
# Donor compositing helpers
# ---------------------------------------------------------------------------

def _luma(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _rect_mask(box, h, w):
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), 255, -1)
    return m


def _subtract_keep(mask, keep_boxes, h, w, pad=2):
    for kb in keep_boxes or []:
        x1, y1, x2, y2 = (int(v) for v in kb[:4])
        cv2.rectangle(mask, (max(0, x1 - pad), max(0, y1 - pad)),
                      (min(w, x2 + pad), min(h, y2 + pad)), 0, -1)
    return mask


def _residual_ink_reject(donor_ocr, box_mask):
    """True if the donor still shows text strokes inside this box (upstream cleaner missed it)."""
    sel = donor_ocr[box_mask > 0]
    if sel.size == 0:
        return False
    return float((sel > 0).mean()) > RESIDUAL_INK_MAX


def _white_bubble_reject(raw_luma, donor_luma, raw_ocr, box_mask):
    """True if RAW had a white speech balloon here but the donor isn't clean white
    (catches gray smudges AND erased/missing balloons)."""
    non_text = (box_mask > 0) & (raw_ocr == 0)
    if non_text.sum() < 50:
        return False  # not enough signal -> don't reject on this gate
    rl = raw_luma[non_text]
    if not (np.percentile(rl, 90) > WHITE_BUBBLE_P90 and float((rl > 225).mean()) > WHITE_BUBBLE_FRAC):
        return False  # RAW wasn't a white balloon -> gate doesn't apply
    dl = donor_luma[box_mask > 0]
    clean_white = float(dl.mean()) > DONOR_WHITE_MEAN and float((dl < 220).mean()) < DONOR_WHITE_DIRTY
    return not clean_white


def _seam_mad_reject(raw_luma, donor_luma, box_mask):
    """True if there's a tone/compression mismatch ring around an over-art box (visible seam)."""
    ring = cv2.dilate(box_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SEAM_RING_PX * 2 + 1, SEAM_RING_PX * 2 + 1)))
    ring = cv2.subtract(ring, box_mask)
    sel = ring > 0
    if sel.sum() < 50:
        return False
    mad = float(np.median(np.abs(raw_luma[sel] - donor_luma[sel])))
    return mad > SEAM_MAD_MAX


def _feather_composite(output, donor_img, region_mask, feather=2):
    """Composite donor pixels into output inside region_mask with a soft edge."""
    if feather <= 0:
        output[region_mask > 0] = donor_img[region_mask > 0]
        return output
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather * 2 + 1, feather * 2 + 1))
    alpha = cv2.dilate(region_mask, k).astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather / 2.0)[..., None]
    out_f = output.astype(np.float32)
    don_f = donor_img.astype(np.float32)
    blended = out_f * (1 - alpha) + don_f * alpha
    output[:] = np.clip(blended, 0, 255).astype(np.uint8)
    return output


def _donor_registered(donor_dir, stem, regions_dir):
    """Return the registered donor image for this stem, or None if unusable."""
    if not donor_dir:
        return None
    # Per-page opt-out: bub_{stem}.json may set "clean_source": "lama".
    if regions_dir:
        bp = os.path.join(regions_dir, f"bub_{stem}.json")
        if os.path.exists(bp):
            try:
                with open(bp, encoding="utf-8") as fh:
                    d = json.load(fh)
                if str(d.get("clean_source", "")).lower() == "lama":
                    return None
            except (json.JSONDecodeError, OSError):
                pass
    # Registered donor must exist and have passed the registration gates.
    meta_path = os.path.join(regions_dir or "", f"donor_meta_{stem}.json") if regions_dir else None
    donor_path = None
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        cand = os.path.join(donor_dir, f"{stem}{ext}")
        if os.path.exists(cand):
            donor_path = cand
            break
    if donor_path is None:
        return None
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            if not meta.get("registered_ok"):
                return None
        except (json.JSONDecodeError, OSError):
            pass
    img = _read_image(donor_path)
    return img


def main(indir, outdir, tile=512, regions_dir=None, pages_spec=None,
         donor_dir=None, donor_mode="off", force_lama=False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.backend.ai_manager import AIManager
    from src.backend.processor import ImageProcessor
    from src.utils.paths import Paths

    Paths.initialize()
    os.makedirs(outdir, exist_ok=True)
    AIManager.set_persistence(True)                       # keep both models resident
    files = _collect_clean_files(indir, pages_spec=pages_spec)
    use_donor = (not force_lama) and donor_mode != "off" and bool(donor_dir)
    t0 = time.time()
    donor_pages = 0
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        img = _read_image(f)
        if img is None:
            print(f"{stem}: unreadable")
            continue
        out_path = os.path.join(outdir, f"{stem}_clean.png")
        h, w = img.shape[:2]

        # ---- legacy / fallback path: no usable donor for this page ----
        donor_img = _donor_registered(donor_dir, stem, regions_dir) if use_donor else None
        if donor_img is None or donor_img.shape[:2] != (h, w):
            allowed = _allowed_mask(regions_dir, stem, h, w)
            if allowed is not None and not np.any(allowed):
                _write_png(out_path, img)
                print(f"{stem}: mask 0.0% (protected/no-clean)")
                continue
            mask = ImageProcessor.run_ocr_logic(img)
            if allowed is not None:                           # confine cleaning to detected text regions
                mask = cv2.bitwise_and(mask, allowed)
            cleaned, _ = ImageProcessor.run_clean_logic(img, mask, max_tile_size=tile)
            _write_png(out_path, cleaned)
            pct = round(100 * (mask > 0).mean(), 1)
            note = " (region-confined)" if allowed is not None else ""
            if use_donor:
                note += " [no-donor->lama]"
            print(f"{stem}: mask {pct}%{note}")
            continue

        # ---- donor path: RAW-anchored canvas, per-box gate -> donor or LaMa ----
        if regions_dir:
            bp = os.path.join(regions_dir, f"bub_{stem}.json")
        else:
            bp = None
        if not bp or not os.path.exists(bp):
            # No detection info -> can't gate per box; fall back to LaMa-only.
            allowed = _allowed_mask(regions_dir, stem, h, w)
            mask = ImageProcessor.run_ocr_logic(img)
            if allowed is not None:
                mask = cv2.bitwise_and(mask, allowed)
            cleaned, _ = ImageProcessor.run_clean_logic(img, mask, max_tile_size=tile)
            _write_png(out_path, cleaned)
            print(f"{stem}: mask {round(100*(mask>0).mean(),1)}% [no-detection->lama]")
            continue

        with open(bp, encoding="utf-8") as fh:
            bd = json.load(fh)
        keep_boxes = bd.get("keep") or []
        raw_luma = _luma(img)
        donor_luma = _luma(donor_img)
        raw_ocr = ImageProcessor.run_ocr_logic(img)      # RAW text mask (what must be replaced)
        donor_ocr = ImageProcessor.run_ocr_logic(donor_img)  # donor residual-text check

        output = img.copy()                              # RAW-anchored!
        lama_mask = np.zeros((h, w), dtype=np.uint8)
        n_donor = n_lama = 0

        # Iterate translate boxes by type so the right gate applies.
        box_groups = (
            ("bubble", bd.get("bubbles") or []),
            ("free", bd.get("free") or []),
            ("sfx", bd.get("sfx") or []),
            ("clean_expand", bd.get("clean_expand") or []),
        )
        for btype, boxes in box_groups:
            # free-only mode: bubbles always go to LaMa (keep crisp white balloons).
            if donor_mode == "free-only" and btype == "bubble":
                for b in boxes:
                    m = _subtract_keep(_rect_mask(b, h, w), keep_boxes, h, w)
                    lama_mask = cv2.bitwise_or(lama_mask, cv2.bitwise_and(m, raw_ocr))
                    n_lama += 1
                continue
            for b in boxes:
                region = _subtract_keep(_rect_mask(b, h, w), keep_boxes, h, w)
                if not np.any(region):
                    continue
                reject = False
                reason = ""
                if _residual_ink_reject(donor_ocr, region):
                    reject, reason = True, "residual-ink"
                elif btype == "bubble" and _white_bubble_reject(raw_luma, donor_luma, raw_ocr, region):
                    reject, reason = True, "white-bubble"
                elif btype in ("free", "sfx", "clean_expand") and _seam_mad_reject(raw_luma, donor_luma, region):
                    reject, reason = True, "seam-mad"
                if reject:
                    lama_mask = cv2.bitwise_or(lama_mask, cv2.bitwise_and(region, raw_ocr))
                    n_lama += 1
                else:
                    _feather_composite(output, donor_img, region)
                    n_donor += 1

        # LaMa only the rejected (dirty/misaligned) regions.
        if np.any(lama_mask):
            output, _ = ImageProcessor.run_clean_logic(output, lama_mask, max_tile_size=tile)
        _write_png(out_path, output)
        donor_pages += 1
        pct = round(100 * (lama_mask > 0).mean(), 1)
        print(f"{stem}: donor={n_donor} lama={n_lama} boxes, lama-mask {pct}% [donor-composited]")

    mode_note = f" donor-mode={donor_mode}" if use_donor else ""
    print(f"DONE {len(files)} pages in {time.time()-t0:.0f}s ({donor_pages} donor-composited){mode_note}")


def _parse_args(argv):
    ap = argparse.ArgumentParser(description="Batch manga text removal with optional donor compositing.")
    ap.add_argument("indir")
    ap.add_argument("outdir")
    ap.add_argument("tile", nargs="?", type=int, default=512)
    ap.add_argument("regions_dir", nargs="?", default=None)
    ap.add_argument("pages_spec", nargs="?", default=None)
    ap.add_argument("--donor-dir", default=None, help="registered donor plates (from donor_align.py)")
    ap.add_argument("--donor-mode", choices=("off", "free-only", "translate", "auto"), default="off")
    ap.add_argument("--force-lama", action="store_true", help="ignore donor; pure LaMa-on-RAW")
    return ap.parse_args(argv[1:])


if __name__ == "__main__":
    a = _parse_args(sys.argv)
    main(a.indir, a.outdir, a.tile, a.regions_dir, a.pages_spec,
         donor_dir=a.donor_dir, donor_mode=a.donor_mode, force_lama=a.force_lama)