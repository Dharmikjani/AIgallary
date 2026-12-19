# Changelog

All notable changes to **DJ Gallery** are documented in this file.

## [1.0.0] — 2026-12-20

### Added
- Native Android gallery in Kotlin + Jetpack Compose with Samsung One UI–inspired AMOLED Dark / Light / System themes.
- 100% offline face grouping stack (**`MODEL_VERSION = 2`**):
  - `SCRFD-10G` (`det_10g.onnx`) default **Extreme** detector and `SCRFD-2.5G` (`scrfd_2.5g_bnkps.onnx`) optional **Balanced** detector.
  - `AdaFace IR-101` (`adaface_ir_101.onnx`) 512-D recognizer with verified **BGR** channel ordering and **Horizontal Flip TTA**.
  - RAM-safe disk-path ONNX loading with atomic streaming copy (`.part` rename + cleanup on error).
  - Multi-anchor clustering (up to 12 diverse anchors: 6 user-locked Tier-1 + farthest-point Tier-2) and top-3 consensus scoring (`0.70 / 0.20 / 0.10`).
  - Enhanced **Merge People** with instant auto-pull of matching 1-photo unnamed clusters.
  - Enhanced **"Not This Person"** with negative constraints, **5-second Undo Snackbar**, and similar wrong-face removal dialog.
  - `FaceScanCoordinator` + `FaceScanForegroundService` (single-start FGS, `NotificationManager.notify()` updates, scoped 30-min `PARTIAL_WAKE_LOCK`, `onTimeout` handoff to `FaceIndexWorker`).
- Smart Cleanup screen with box-averaged 64-bit `dHash` near-duplicate grouping and Laplacian sharpness recommendations.
- Non-destructive Photo Editor saving edited copies to `Pictures/DJ Gallery Edits`.
- `scripts/download_models.py` with SHA-256 verification for reproducible builds without committing >100 MB ONNX weights.
- `.gitattributes`, GitHub issue templates, `CONTRIBUTING.md`, and Android CI workflow.

### Fixed
- `ImageDecoder` `inJustDecodeBounds = true` early return preventing photos from decoding.
- `MediaDao.upsertAll` switched to `@Upsert` to avoid cascading deletion of face rows.
- `MediaDao` progress/pending queries now filter by `faceScanModelVersion` and `resetAllFaceScans()` resets `faceScanModelVersion = 0`.
- `MultiAnchorClusterer` isolates embeddings by `FaceEngine.MODEL_VERSION` to prevent cross-model comparisons.
- `FaceScanForegroundService` avoids repeated `startForegroundService()` calls during scanning and removes the notification immediately on Pause.
- `MainActivity` Undo Snackbar race condition fixed with exact 5-second timeout.
