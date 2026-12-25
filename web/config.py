from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent
DATA_DIR = WEB_ROOT / "data"
THUMBS_DIR = DATA_DIR / "thumbs"
FACE_CROPS_DIR = DATA_DIR / "face_crops"
DB_PATH = DATA_DIR / "gallery.db"
STATIC_DIR = WEB_ROOT / "static"

# Search locations for existing ONNX models so we never duplicate ~280 MB on disk.
MODEL_SEARCH_DIRS = [
    WEB_ROOT / "models",
    WEB_ROOT.parent / "app" / "src" / "main" / "assets" / "models",
]

# Each recognizer gets its own model_version so embedding spaces NEVER mix.
RECOGNIZER_PROFILES = {
    "fast_mbf": {
        "label": "Fast (w600k_mbf)",
        "description": "SCRFD + w600k_mbf (~34× faster embedding)",
        "filename": "w600k_mbf.onnx",
        "use_bgr": False,
        "model_version": 3,
    },
    "extreme_adaface": {
        "label": "Extreme (AdaFace IR-101)",
        "description": "SCRFD + AdaFace IR-101 (max accuracy, slow on CPU)",
        "filename": "adaface_ir_101.onnx",
        "use_bgr": True,
        "model_version": 2,
    },
}

DETECTOR_FILES = {
    "extreme": "det_10g.onnx",
    "balanced": "scrfd_2.5g_bnkps.onnx",
}

STRICTNESS_LEVELS = {
    "strict": {"label": "Strict", "assign": 0.56, "merge": 0.62},
    "balanced": {"label": "Balanced", "assign": 0.46, "merge": 0.54},
    "broad": {"label": "Broad", "assign": 0.38, "merge": 0.46},
}

# Per-recognizer calibrated thresholds (w600k_mbf v3 vs AdaFace IR-101 v2 have different cosine spreads)
MODEL_THRESHOLDS = {
    3: {  # Fast (w600k_mbf, RGB) — calibrated on 584-photo labeled eval (82,910 diff / 4,661 same pairs)
        "strict": {"assign": 0.42, "merge": 0.48},
        "balanced": {"assign": 0.36, "merge": 0.42},
        "broad": {"assign": 0.30, "merge": 0.36},
        "snn_min_sim": 0.28,
        "same_photo_allow_sim": 0.60,
        "margin_min": 0.03,
        "event_burst_bonus": 0.03,
    },
    2: {  # Extreme (AdaFace IR-101, BGR) — calibrated on 390 real solo faces (71,909 diff / 3,946 same pairs)
        "strict": {"assign": 0.38, "merge": 0.44},
        "balanced": {"assign": 0.32, "merge": 0.38},
        "broad": {"assign": 0.28, "merge": 0.34},
        "snn_min_sim": 0.26,
        "same_photo_allow_sim": 0.60,
        "margin_min": 0.03,
        "event_burst_bonus": 0.03,
    },
}

CORE_PHOTO_MIN_QUALITY = 0.42
CORE_VIDEO_MIN_QUALITY = 0.50
CORE_MIN_DET_SCORE = 0.58   # SCRFD bottom ~5% weak/occluded detections become attach-only
CORE_MAX_BBOX_AR = 1.20     # Wide/tilted/edge-clipped face boxes (normal median=0.75, p95=1.00) become attach-only
WEAK_ATTACH_THRESHOLD_BONUS = 0.08  # Stricter threshold for weak/tilted Stage-2 attach to prevent sink magnets
EVENT_BURST_WINDOW_MS = 120_000  # 2 minutes
SNN_TOP_K = 20
SNN_COS_WEIGHT = 0.72
SNN_JACCARD_WEIGHT = 0.28


def get_model_thresholds(model_version: int, strictness: str) -> dict:
    m = MODEL_THRESHOLDS.get(model_version, MODEL_THRESHOLDS[3])
    lv = m.get(strictness, m["balanced"])
    return {
        "assign": float(lv["assign"]),
        "merge": float(lv["merge"]),
        "snn_min_sim": float(m["snn_min_sim"]),
        "same_photo_allow_sim": float(m["same_photo_allow_sim"]),
        "margin_min": float(m["margin_min"]),
        "event_burst_bonus": float(m["event_burst_bonus"]),
    }

IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".heic", ".heif", ".gif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".3gp"}
ALL_EXTS = IMAGE_EXTS | VIDEO_EXTS

CLUTTER_KEYWORDS = (
    "screenshot", "screenshots", "screen_", "screen shot",
    "whatsapp images", "memes", "meme", "receipt", "bill",
    "invoice", "document", "scan", "download",
)

MAX_VIDEO_KEYFRAMES = 6
VIDEO_DEDUP_SIM = 0.62
MAX_ANCHORS_PER_PERSON = 12
MAX_LOCKED_ANCHORS = 6
SIMILAR_WRONG_THRESHOLD = 0.44


def get_recognizer_profile(profile_key: str) -> dict:
    return RECOGNIZER_PROFILES.get(profile_key, RECOGNIZER_PROFILES["fast_mbf"])


def active_model_version(profile_key: str) -> int:
    return int(get_recognizer_profile(profile_key)["model_version"])


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    FACE_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)


def resolve_model_path(filename: str) -> Path:
    for d in MODEL_SEARCH_DIRS:
        candidate = d / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Model '{filename}' not found. Searched: "
        + ", ".join(str(d) for d in MODEL_SEARCH_DIRS)
    )


def active_models_dir() -> str:
    for d in MODEL_SEARCH_DIRS:
        if (d / "adaface_ir_101.onnx").is_file():
            return str(d)
    return str(MODEL_SEARCH_DIRS[-1])
