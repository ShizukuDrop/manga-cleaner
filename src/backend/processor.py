import os
import cv2
import numpy as np
from src.backend.ai_manager import AIManager
from src.utils.logger import logger

#/////////////////////////////////#
#    DYNAMIC ROI CLEANING ENGINE  #
#/////////////////////////////////#

class ImageProcessor:
    @staticmethod
    def run_ocr_logic(cv_img, language="ENG"):
        engine = AIManager.get_ocr()
        if not engine: return np.zeros(cv_img.shape[:2], dtype=np.uint8)

        h, w = cv_img.shape[:2]
        ph, pw = ((h + 31) // 32 * 32), ((w + 31) // 32 * 32)
        pad_h, pad_w = ph - h, pw - w
        
        padded = cv2.copyMakeBorder(cv_img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=[0,0,0])
        img_data = padded.astype(np.float32) / 255.0
        img_data = np.transpose(img_data, (2, 0, 1))[np.newaxis, :]

        outputs = engine.run(img_data)
        heatmap = outputs[0][0][0]
        heatmap = heatmap[0:h, 0:w]
        
        mask = (heatmap > 0.3).astype(np.uint8) * 255
        
        #/////////////////////////////////////////////#
        #   SIZE-ADAPTIVE DILATION (per text block)    #
        #/////////////////////////////////////////////#
        # Per-text-block adaptive dilation: k = max(floor, glyph*factor).
        #  - floor (~4% page width): the heatmap under-covers glyphs, so EVERY
        #    text needs this minimum to fully clean (else it ghosts) — validated
        #    on bubble/body text.
        #  - glyph*factor: thick title strokes (incl. their glow) get engulfed
        #    automatically, no per-page tuning. glyph size ~ min bbox dim.
        floor = max(3, int(w * float(os.environ.get("MC_DIL_FLOOR", "0.04"))))
        factor = float(os.environ.get("MC_DIL_FACTOR", "1.0"))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # Adaptive per-blob dilation grouped by kernel size. The per-blob
        # cv2.dilate(MORPH_ELLIPSE k x k) loop was ~95% of the page time on
        # 9600px-wide pages (500-900 non-separable 385x385 dilations, ~6-10 min
        # single-core). Dilation distributes over union, so blobs sharing a k
        # are dilated once as one mask; a Euclidean distance transform gives the
        # same result up to <=1px at the rim (the +0.5 radius makes it a strict
        # superset of the discrete ellipse kernel) in O(page pixels).
        out = np.zeros((h, w), dtype=np.uint8)
        groups = {}
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 5:
                continue
            k = max(floor, int(min(bw, bh) * factor))
            if k % 2 == 0: k += 1
            groups.setdefault(k, []).append(i)
        for k, idxs in groups.items():
            r = k // 2
            lut = np.zeros(n, dtype=np.uint8)
            lut[idxs] = 255
            gm = lut[labels]
            gx0 = min(int(stats[i][0]) for i in idxs)
            gy0 = min(int(stats[i][1]) for i in idxs)
            gx1 = max(int(stats[i][0] + stats[i][2]) for i in idxs)
            gy1 = max(int(stats[i][1] + stats[i][3]) for i in idxs)
            x0, y0 = max(0, gx0 - r), max(0, gy0 - r)
            x1, y1 = min(w, gx1 + r), min(h, gy1 + r)
            m = gm[y0:y1, x0:x1]
            dist = cv2.distanceTransform((m == 0).astype(np.uint8) * 255, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            out[y0:y1, x0:x1] |= (dist <= r + 0.5).astype(np.uint8) * 255

        mask = out
        logger.info(f"[+] OCR Mask Ready: adaptive (floor {floor}px, factor {factor}, {n-1} blobs)")
        return mask

    @staticmethod
    def run_clean_logic(cv_img, mask_img, max_tile_size, progress_callback=None):
        engine = AIManager.get_lama()
        if not engine: return cv_img, []

        h, w = cv_img.shape[:2]
        output = cv_img.copy()
        history = []
        if mask_img.max() == 0:
            return output, history

        #/////////////////////////////////////////////#
        #   FULL-MASK GRID TILING (covers everything)  #
        #/////////////////////////////////////////////#
        # The old code inpainted ONE max_tile_size tile centered on each blob,
        # so on hi-res pages (Pixiv originals are 2-4K) large text regions only
        # had their CENTER cleaned. Instead, sweep an overlapping grid over the
        # whole page and inpaint every tile that contains masked text -> full
        # coverage edge-to-edge, and each tile carries lots of background context
        # so LaMa reconstructs (no gray blotches). Composite back ONLY the text
        # pixels, leaving the surrounding art untouched -> no seams.
        T = max(256, max_tile_size)
        step = max(64, T - T // 4)                      # ~25% overlap
        tiles = [(y, x) for y in range(0, max(1, h - 1), step)
                        for x in range(0, max(1, w - 1), step)]
        for n, (ty, tx) in enumerate(tiles):
            y2 = min(h, ty + T); x2 = min(w, tx + T)
            y1 = max(0, y2 - T); x1 = max(0, x2 - T)
            tile_mask = mask_img[y1:y2, x1:x2]
            if progress_callback: progress_callback(int((n + 1) / len(tiles) * 100))
            if tile_mask.max() == 0:                    # no text here -> skip
                continue

            tile_img = cv_img[y1:y2, x1:x2]
            th, tw = tile_img.shape[:2]

            #/////////////////////////////////#
            #     SNAP-TO-8 PADDING LOGIC     #
            #/////////////////////////////////#
            ph, pw = ((th + 7) // 8 * 8), ((tw + 7) // 8 * 8)
            pad_h, pad_w = ph - th, pw - tw

            inp_img = cv2.copyMakeBorder(tile_img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            inp_img = inp_img.astype(np.float32) / 255.0
            inp_img = np.transpose(inp_img, (2, 0, 1))[np.newaxis, :]

            inp_mask = cv2.copyMakeBorder(tile_mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            inp_mask = (inp_mask > 127).astype(np.float32)[np.newaxis, np.newaxis, :]

            res = engine.run({'image': inp_img, 'mask': inp_mask})[0][0]
            res = np.clip(np.transpose(res, (1, 2, 0)) * 255, 0, 255).astype(np.uint8)
            res = res[0:th, 0:tw]

            m = tile_mask > 127                         # only the text pixels
            history.append((x1, y1, output[y1:y2, x1:x2].copy()))
            roi = output[y1:y2, x1:x2]
            roi[m] = res[m]

        return output, history