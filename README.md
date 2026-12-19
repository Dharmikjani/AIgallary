# DJ Gallery

A native Android gallery inspired by Samsung One UI with **100% offline, high-accuracy face grouping** — built in Kotlin, Jetpack Compose, Room, Media3, Coil, and ONNX Runtime.

> **Privacy First:** `AndroidManifest.xml` declares **no `INTERNET` permission**. Original photos are never modified or deleted without the Android OS `MediaStore` confirmation dialog (`createFavoriteRequest`, `createTrashRequest`, `createDeleteRequest`).

---

## Features

- **Pictures, Albums & Search:** Date-grouped grid with pinch-to-zoom columns (`3–5`), day-level selection, fast-scroll month/year scrubber, smart albums (Favorites, Videos, Trash, Smart Cleanup), album sorting, copy-to-album, and non-destructive clutter filtering.
- **Full-Screen Viewer & Editor:** Smooth swipe pager with pinch-to-zoom, swipe-down dismiss, swipe-up EXIF details, video mute toggle (Media3), interactive face boxes (`• Tag` / `✓`), manual drag-box face tagging, set-as-cover, and non-destructive rotate/flip/crop/adjustments saved as a copy in `Pictures/DJ Gallery Edits`.
- **Smart Cleanup:** Offline box-averaged 64-bit `dHash` duplicate/burst grouping with Laplacian sharpness recommendations.
- **Offline Face Grouping (`MODEL_VERSION = 2`):**
  - **Extreme Accuracy Stack:** `SCRFD-10G` (`det_10g.onnx`) + `AdaFace IR-101` (`adaface_ir_101.onnx`, **BGR** preprocessing) + **Horizontal Flip TTA**.
  - **Balanced Detector Option:** `SCRFD-2.5G` (`scrfd_2.5g_bnkps.onnx`) paired with `AdaFace IR-101` + Flip TTA.
  - **Multi-Anchor Clustering:** Up to **12 diverse anchors per person** (up to 6 user-locked Tier-1 + farthest-point diversity Tier-2) with **top-3 consensus scoring** (`0.70 / 0.20 / 0.10`) to resist single noisy outliers while keeping user-confirmed tags authoritative.
  - **Smarter Merge & Reject:** Merging clusters refreshes anchors and auto-pulls matching 1-photo unnamed auto clusters; **"Not This Person"** writes negative constraints, shows a **5-second Undo Snackbar**, and prompts with visually similar wrong faces remaining in the cluster.
  - **Background Scanning:** In-app instant scan coordinator with live `photos/s` & ETA metrics, foreground `dataSync` service notification (`NotificationManager.notify` updates without repeated `startForegroundService` churn), scoped 30-min `PARTIAL_WAKE_LOCK`, and WorkManager fallback.
  - **RAM-Safe Model Loading:** Uncompressed `.onnx` assets are stream-copied once (64 KB buffer, atomic `.part` rename) to `context.filesDir/models/` and loaded by file path to avoid ~250 MB Java heap spikes.

---

## Verified Face Pipeline Metrics (`t1.ppm`, 1280×886, JVM)

| Config | `maxPair` (distinct, ↓ better) | `darkSelf` (78% bright, ↑ better) | `flipSelf` | Margin (`darkSelf - maxPair`) |
|---|---|---|---|---|
| `AdaFace IR-101` RGB, no TTA | `0.1776` | `0.9979` | `0.9803` | `0.8203` |
| `AdaFace IR-101` BGR, no TTA | `0.1740` | `0.9988` | `0.9778` | `0.8248` |
| `AdaFace IR-101` RGB, Flip TTA | `0.1776` | `0.9986` | `1.0000` | `0.8210` |
| **`AdaFace IR-101` BGR, Flip TTA (active)** | **`0.1706`** | **`0.9991`** | **`1.0000`** | **`0.8284`** |

- **`SCRFD-10G`:** Detected `6` faces in `499 ms` on JVM.
- **`StrictnessLevel` thresholds:** `Strict = 0.56`, `Balanced = 0.46`, `Broad = 0.38` (comfortably centered between `0.1706` and `0.9991`).
- *Note:* Exact runtime on physical devices (e.g., Galaxy M14 5G / Exynos 1330) is heavier than `EdgeFace-XS` and should be benchmarked on-device.

---

## Setup & Build

### Prerequisites
- Android Studio / JDK **17**
- Android SDK **34** (`compileSdk = 34`, `minSdk = 26`, `targetSdk = 34`)
- Python **3.8+** (for downloading ONNX weights)

### 1. Clone & Download ONNX Models
Large `.onnx` weights are excluded via `.gitignore` because `adaface_ir_101.onnx` (`248.6 MB`) exceeds GitHub's 100 MB file limit. Download and SHA-256 verify them with:

```bash
python scripts/download_models.py
```

This places the following files in `app/src/main/assets/models/`:
- `det_10g.onnx` (`16,923,827` bytes)
- `scrfd_2.5g_bnkps.onnx` (`3,290,207` bytes)
- `adaface_ir_101.onnx` (`260,704,652` bytes)

### 2. Run Tests & Build APK

```bash
# Windows (PowerShell)
.\gradlew.bat testDebugUnitTest assembleDebug

# macOS / Linux
./gradlew testDebugUnitTest assembleDebug
```

Output debug APK: `app/build/outputs/apk/debug/app-debug.apk` (~`332 MB` due to uncompressed ONNX weights; allow ~700 MB–1 GB free storage on device for APK + first-run internal model copy).

---

## Architecture

```text
app/src/main/java/com/djgallery/app/
├── DJGalleryApplication.kt        # App container & tuned Coil ImageLoader
├── MainActivity.kt                # Edge-to-edge navigation, MediaStore intents, 5s Undo snackbar
├── ai/
│   ├── FaceEngine.kt              # Disk-path model copy/loading, MODEL_VERSION = 2, BGR + Flip TTA
│   ├── ScrfdDetector.kt           # SCRFD-10G / SCRFD-2.5G 5-keypoint ONNX detector
│   ├── EdgeFaceEmbedder.kt        # 512-D L2-normalized ONNX embedder (BGR/RGB + Flip TTA)
│   ├── FaceAligner.kt             # Umeyama 2D similarity 112x112 alignment & quality gate
│   ├── MultiAnchorClusterer.kt    # 12-anchor diversity, top-3 consensus, merge auto-pull, undo
│   ├── ImageDecoder.kt            # Safe EXIF-aware downscaled decoding
│   ├── FaceScanCoordinator.kt     # Instant in-app scan loop with live rate & ETA
│   ├── FaceScanForegroundService.kt # Single-start dataSync FGS + WakeLock + notify updates
│   ├── FaceIndexWorker.kt         # WorkManager fallback (charging constraint / timeout handoff)
│   └── PerceptualHash.kt          # 64-bit box-averaged dHash & burst/duplicate grouping
├── data/
│   ├── local/                     # Room database, DAOs, entities, FloatArray EmbeddingCodec
│   ├── media/                     # MediaStoreScanner, MediaRepository, ExifReader
│   └── prefs/                     # AppPreferences (Extreme/Balanced modes, strictness, theme)
└── ui/
    ├── GalleryViewModel.kt        # State flows & user actions
    ├── components/                # MediaGrid, FaceCropTransformation, SimilarWrongFacesDialog
    ├── screens/                   # Pictures, Albums, People, PersonDetail, Viewer, Editor, Cleanup, Search, Settings
    └── theme/                     # One UI–inspired Material 3 AMOLED Dark / Light themes
```

---

## Upgrading from `MODEL_VERSION = 1`

`MODEL_VERSION` is bumped to `2` for `AdaFace IR-101`. `MediaDao` and `MultiAnchorClusterer` isolate embeddings by `modelVersion` so old `EdgeFace-XS` vectors and new `AdaFace IR-101` vectors are never compared against each other. For the cleanest transition after installing over a v1 build, run **Settings → Rescan All** (or uninstall and fresh install).
