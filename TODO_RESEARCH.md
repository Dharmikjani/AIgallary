# DJ Gallery — Research & Performance TO-DO

> Related open architectural debates live in [REVIEW_POINTS.md](REVIEW_POINTS.md).  
> Below are pipeline optimization candidates intentionally **deferred for controlled research & benchmarking** rather than changed blindly.

---

## 1. Smart Zoom Tiles (`2×1` / `1×2` / `2×2` Extra SCRFD Passes)

- **Where:** `web/ai_engine.py` (`process_frame`), `app/src/main/java/com/djgallery/app/ai/FaceEngine.kt` (`extractFacesFromFrame`)
- **Current behavior:** Automatically triggers extra overlapping SCRFD tile passes on high-res photos (`max(w, h) >= 960`) when `>= 3` faces with a small face (`< 75px`) or `>= 6` faces are detected.
- **Update (2026-12-31):** Android `FaceEngine.kt` now **pre-filters** invalid tiny/low-confidence junk detections (`< 22px`, or `< 28px && score < 0.58`) before deciding `needsZoom`, logs per-phase timing `[det= zoom= side= emb=]` in `logcat`, and exposes **"Small faces boost (Smart Zoom)"** as an **opt-in toggle (default OFF)** in Settings (still enabled on 10G `retryZeroFaces`). Live M14 5G logs showed Smart Zoom took **`893–925 ms`** (~46–52% of group-photo work time) vs `414–587 ms` main detection and `316–397 ms` embedding.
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

---

## 4. XNNPACK on `w600k_mbf` Embedder Only / ONNX Runtime Upgrade

- **Where:** `app/src/main/java/com/djgallery/app/ai/OnnxSessionConfig.kt`, `gradle/libs.versions.toml`
- **Context:** XNNPACK EP was disabled globally in commit `0ae5d8d` because ORT `1.20.0` crashed natively (`SIGABRT`) inside `SCRFD` `createSession`.
- **Research plan:**
  1. Benchmark enabling XNNPACK **only on the embedder (`w600k_mbf`)** while keeping `SCRFD` on the safe CPU EP.
  2. Check newer `onnxruntime-android` releases (`1.21+`) to see whether the SCRFD XNNPACK `SIGABRT` is fixed.
  3. Always verify cold session creation + 50 real photos on Galaxy M14 5G (`SM_M146B`) before keeping enabled.

---

## 5. `w600k_mbf` INT8 Quantization (ARMv8.2 `dotprod` Speedup)

- **Where:** `app/src/main/assets/models/w600k_mbf.onnx`
- **Why interesting:** Unlike `AdaFace IR-101` (`~260 MB`), `w600k_mbf` is only `13.6 MB` FP32. Galaxy M14 5G's Cortex-A78 big cores support ARMv8.2-A `SDOT` (`dotprod`), so calibrated QDQ/INT8 quantization could significantly speed up group photos (`faces = 4–7`).
- **Research plan:**
  1. Quantize offline on PC using 200–500 real aligned face crops (static INT8 / QDQ calibration).
  2. Measure cosine similarity drift between FP32 and INT8 embeddings on real pairs (target: mean sim `>= 0.995`, negligible ROC change).
  3. Benchmark real ms/face on Galaxy M14 5G before shipping.

---

## 6. Mini 30–50 Pair Accuracy Check (Lighter Version of Review Point #4)

- **Where:** Related to `REVIEW_POINTS.md` Point #4
- **Goal:** Build a compact labeled set of **30–50 tricky real pairs** (siblings/lookalikes, glasses, beard, dim light, side angles) instead of 200 pairs so we can measure real False Merge Rate / Recall when comparing `Fast MBF (v3)` vs `AdaFace (v2)` and `Mirror Check ON/OFF`.

---

## 7. Post-Scan `reclusterAll()` Speed & Memory Check on Phone

- **Where:** `FaceClusteringManager.kt`, related to `REVIEW_POINTS.md` Point #1
- **Goal:** Once the current full gallery scan finishes on Galaxy M14 5G, measure actual `reclusterAll()` runtime and peak RAM usage on the full dataset (`v3`) to confirm whether Android clustering needs vectorization/pre-filtering or is already fast enough.

---

## 8. Git Sync (`origin/main`)

- **Status:** Pending user approval — commit and push the latest thermal `45°C` stop rule, Settings UI redesign, and Smart Zoom/timing/prefetch/live-stats polish pack so home and office laptops stay in sync.
