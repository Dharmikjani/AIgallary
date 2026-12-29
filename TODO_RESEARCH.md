# DJ Gallery — Research & Performance TO-DO

> Related open architectural debates live in [REVIEW_POINTS.md](REVIEW_POINTS.md).  
> Below are pipeline optimization candidates intentionally **deferred for controlled research & benchmarking** rather than changed blindly.

---

## 1. Smart Zoom Tiles (`2×1` / `1×2` / `2×2` Extra SCRFD Passes)

- **Where:** `web/ai_engine.py` (`process_frame`), `app/src/main/java/com/djgallery/app/ai/FaceEngine.kt` (`extractFacesFromFrame`)
- **Current behavior:** Automatically triggers extra overlapping SCRFD tile passes on high-res photos (`max(w, h) >= 960`) when `>= 3` faces with a small face (`< 75px`) or `>= 6` faces are detected.
- **Cost:** `+215 ms` to `+433.5 ms` per group photo on `SCRFD-2.5G` (higher on `SCRFD-10G`).
- **Research questions to test:**
  1. On a real sample of 50 wedding / family group photos, how many **additional true faces** does Smart Zoom recover compared to single-pass `640×640`?
  2. How many **false positives or tile-edge duplicates** does it introduce even with IoM suppression?
  3. Should Smart Zoom become an explicit **"High-Recall (Small Faces)" toggle** (default OFF for fast scans, ON for final archive scans), or stay automatic with a higher resolution threshold (e.g. `max(w, h) >= 1600`)?

---

## 2. Sideways / Rotated Face Detection (Replacing Heuristic `±90°` Retry)

- **Where:** `web/ai_engine.py` (`maybe_retry_sideways_align`), `app/src/main/java/com/djgallery/app/ai/FaceEngine.kt` (`retrySidewaysAlign`)
- **Current behavior:** Whenever a face box has `width / height > 1.25`, crops a local patch and runs **2 extra full SCRFD passes** (`+90°` and `-90°`). Normal tilted/profile/edge-clipped faces can also trigger this unnecessarily.
- **Why not just tweak the threshold?** Tightening `ar > 1.40` is a heuristic band-aid, not an industry-grade orientation pipeline.
- **Industry-grade approaches to research:**
  1. **Landmark-vector angle estimation (zero extra detector pass):** Compute the in-plane roll angle directly from the 5 SCRFD keypoints returned on Pass 1 (`atan2(re.y - le.y, re.x - le.x)` and nose-to-eye-midpoint vector) to decide whether the head is actually lying `±90°` / upside-down (`180°`).
  2. **Tiny 4-class orientation classifier (0° / 90° / 180° / 270°):** A lightweight ONNX head (~200–500 KB, `< 1 ms`) run on suspect crops or full thumbnails (same approach used in modern camera/gallery apps before detection).
  3. **Benchmark false-trigger rate:** Measure on 200 real detections how many times `ar > 1.25` fires vs how many times it actually upgrades a truly sideways face.

---

## 3. Horizontal Flip TTA on `AdaFace IR-101`

- **Where:** `web/ai_engine.py` (`process_frame`), `app/src/main/java/com/djgallery/app/ai/FaceEngine.kt` (`extractFacesFromFrame`)
- **Current behavior:** Selective Flip TTA is already enabled for `fast_mbf` (`w600k_mbf`, skipping crisp frontal faces), while `extreme_adaface` (`adaface_ir_101`) runs Flip TTA on **100% of faces**.
- **Important prior context:** Previous testing showed that skipping Flip TTA did **not** save as much total wall-clock time as expected (because decoding + detection + I/O dominate per-photo latency more than embedding on some configurations).
- **Research plan (only change if data justifies it):**
  1. Measure **isolated embedding ms/face** AND **end-to-end photos/sec** on both PC (`CPUExecutionProvider` / OpenVINO) and Galaxy M14 5G for `AdaFace` with Flip TTA = `Always ON` vs `Selective` vs `OFF`.
  2. Measure **Same/Different pair ROC & False Merge Rate** (see Point #4 in `REVIEW_POINTS.md`) on tough faces (side-profile, glasses, dark lighting) before changing the default.
