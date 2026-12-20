# DJ Gallery — Technical Review & Improvement Points (10 Points)

> **Context & Target Constraints:**
> - **Use case:** Personal offline gallery (100% offline)
> - **Scale:** Up to ~45k photos on laptop (`web/`), ~12k photos on phone (`app/`)
> - **APK size limit:** < 500 MB
> - **Workflow:** Fast scan during development/iteration → one-time full-accuracy scan once finalized
> - **Parity:** Keep Web and Android feature-aligned

---

## Point 1 — Data Loss on Model Switch (`Fast v3` → `Extreme v2`)
- **Problem:** UI states *"Each recognizer keeps its own vector space so embeddings never mix"*, but:
  - `web/server.py` (`DELETE FROM faces WHERE media_id = ?`) deletes **all** existing faces for a media item when re-scanning under another `model_version` (and `ON DELETE CASCADE` wipes `negative_constraints` too).
  - Android `FaceEngine.kt` (`deleteAutoFacesForMedia`) only checks `isManualBox = 0`, not `modelVersion` — wiping `SOURCE_USER_CONFIRMED` and rejected/named associations from the previous model version.
- **Solution:**
  1. Scope deletes to `model_version`: `DELETE FROM faces WHERE media_id = ? AND model_version = ? AND assignment_source = 0`.
  2. Add **IoU-based label transfer** (`IoU >= 0.65`) when upgrading `v3 -> v2` so user-confirmed names, `person_id`, and `negative_constraints` migrate automatically.

---

## Point 2 — `O(N²)` Clustering Bottleneck at 45k Photos
- **Problem:**
  - `web/clusterer.py` (`merge_close_unnamed_clusters`, lines 276–280) runs a pure-Python `O(N²)` pairwise loop (`for i in range(len(ids)): for j in range(i + 1, len(ids)):`). At 45k photos (~100k+ faces, 15k–25k clusters), this explodes into billions of dot products.
  - Android `MultiAnchorClusterer.kt` has the same `O(N²)` loop and loads all embeddings via `getAllActiveFaces()` into memory at once.
- **Solution:**
  - Web: Use vectorized NumPy matrix multiplication (`A @ B.T`) or FAISS / `hnswlib` approximate nearest neighbors.
  - Android: Use flat contiguous `FloatBuffer` / chunked batches and a centroid top-K pre-filter (run full top-3 consensus only on top-20 candidate clusters).

---

## Point 3 — Missed Small/Back-Row Faces vs Samsung Gallery
- **Problem:**
  - `ScrfdDetector` pads/scales every image to `640×640` (and images are pre-scaled to `1024px`). Back-row faces in 12 MP / 4000×3000 group photos shrink to ~12–18 px.
  - `FaceEngine` drops `< 22px` (and `< 28px && score < 0.58`) detections before embedding.
- **Solution:**
  - Add an optional **High-Recall / Group-Photo Pass** for the final Extreme scan: run `2×2` overlapping tiles (or higher detector resolution) when `width >= 2000` or `>= 3` faces are detected.
  - Make tiny/blurry thresholds configurable (`Strict / Balanced / Max Recall`).

---

## Point 4 — No Labeled Ground-Truth Evaluation Benchmark
- **Problem:**
  - Only `t1.ppm` exists in tests. Strictness thresholds (`0.56 / 0.46 / 0.38`), `Flip TTA`, `AdaFace vs w600k_mbf`, `VIDEO_DEDUP_SIM = 0.62`, and blur gates are tuned without quantitative metrics.
- **Solution:**
  - Build a small offline golden test set (~100–200 labeled pairs from real photos: same person across years/glasses/angles, siblings/lookalikes, kids, low-light).
  - Add `scripts/eval_threshold.py` to measure Precision, Recall, False Merge Rate, and Split Rate before changing thresholds.

---

## Point 5 — Two Implementations (Python + Kotlin) Without Shared Parity Tests
- **Problem:** Alignment, quality scoring, multi-anchor clustering, top-3 consensus, `dHash`, and video keyframe logic are maintained twice (Python and Kotlin) with no shared test vectors — risking silent drift.
- **Solution:**
  - Create a shared `tests/golden_vectors.json` (embeddings, anchors, negative constraints, expected clusters, `dHash`, video timestamps) executed by both `pytest` and Android `JUnit`.

---

## Point 6 — No Backup / Export for User Curation (Single Point of Failure)
- **Problem:** 100% offline with zero export/import of person names, cover choices, manual tags, and `negative_constraints`. A corrupted DB, accidental uninstall, or phone switch loses all manual curation.
- **Solution:**
  - Add JSON Export / Import keyed by durable media identifiers (`dHash` + `relativePath` + `dateTakenMs`) rather than volatile DB row IDs.

---

## Point 7 — `persons` Table Lacks `model_version` (Orphaned Named People)
- **Problem:** `faces` tracks `modelVersion`, but `persons` does not (`PersonDao.kt` & `web/db.py`). Naming `"Rahul"` in `Fast (v3)` and switching to `Extreme (v2)` hides `"Rahul"` (0 faces in `v2`) and creates a duplicate unnamed person in `v2`, leaving the `v3` `"Rahul"` row orphaned.
- **Solution:** Scope `persons` by `model_version` or preserve/reuse `person_id` across versions via Point #1's IoU label transfer.

---

## Point 8 — APK Near 500 MB Limit & Double Storage Usage (~620+ MB on Phone)
- **Problem:**
  - `assets/models/` holds ~294 MB (`noCompress += "onnx"`) + native `.so` (~30–40 MB) = ~330–350 MB APK.
  - `FaceEngine.ensureAssetCopiedToDisk()` copies those ~291 MB models again into `context.filesDir`, consuming ~620+ MB total on Galaxy M14 5G.
- **Solution:**
  1. Restrict release `abiFilters` in `app/build.gradle.kts` to `"arm64-v8a"` (drops unnecessary `x86_64` libs).
  2. Evaluate FP16 quantized `AdaFace IR-101` (~130 MB vs 260 MB) to halve APK size, disk copy, and RAM.

---

## Point 9 — Unchunked SQLite `IN (:ids)` Queries (999-Parameter Crash Risk)
- **Problem:** `updateFacesAssignment` uses `chunked(500)`, but `mergePersons` (`reassignAllPersonFaces`, `moveNegativeConstraints`, `deleteNegativeConstraintsForPersons`, `deletePersons`), `splitFacesToNewPerson`, and `MediaDao.setFavorite` / `setTrashed` do not. Bulk actions on 1,000+ items will throw `SQLiteException: too many SQL variables`.
- **Solution:** Wrap every `IN (...)` DAO batch call in `chunked(450)`.

---

## Point 10 — Vertical Video Rotation & `dHash` False-Match Edge Cases
- **Problem:**
  1. **Web Video Rotation:** `cv2.VideoCapture` in `web/ai_engine.py` may decode vertical phone `.mp4`/`.mov` clips rotated 90° if rotation metadata isn't applied, causing SCRFD to miss faces.
  2. **`dHash` Duplicate Shortcut:** Matching only on `dHash` + aspect ratio risks false-positive face copying between two unrelated dark/low-texture photos with identical `dHash`.
- **Solution:**
  1. Ensure `cv2.VideoCapture` respects/applies video rotation metadata (`CAP_PROP_ORIENTATION_AUTO` / metadata rotation).
  2. Require `size_bytes` (or fast partial file hash) match in addition to `dHash` + aspect ratio before cloning faces.
