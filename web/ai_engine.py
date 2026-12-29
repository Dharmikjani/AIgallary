import gc
import io
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

try:
    from turbojpeg import TJPF_BGR, TurboJPEG  # type: ignore

    _TURBOJPEG = TurboJPEG()
except Exception:
    TJPF_BGR = None
    _TURBOJPEG = None

from config import (
    DATA_DIR,
    DETECTOR_FILES,
    MAX_VIDEO_KEYFRAMES,
    VIDEO_DEDUP_SIM,
    get_recognizer_profile,
    resolve_model_path,
)

# Exact InsightFace ArcFace 112x112 5-point reference landmarks
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    left: float
    top: float
    right: float
    bottom: float
    score: float
    keypoints: np.ndarray  # (5, 2) float32


@dataclass
class ExtractedFace:
    left_norm: float
    top_norm: float
    right_norm: float
    bottom_norm: float
    det_score: float
    quality_score: float
    embedding: np.ndarray  # (512,) float32 L2-normalized
    aligned_bgr: np.ndarray  # (112, 112, 3) uint8
    crop_bgr: np.ndarray  # padded face crop for UI avatar
    video_timestamp_ms: Optional[int] = None


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = vec.astype(np.float32, copy=False)
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return v
    return v / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _recommended_intra_threads() -> int:
    """Use physical core count (clamped 1..4) to avoid HT contention on Intel laptops."""
    logical = os.cpu_count() or 4
    physical = logical // 2 if logical >= 6 else logical
    return max(1, min(4, physical))


def _openvino_cache_dir() -> str:
    d = DATA_DIR / "ov_cache"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return str(d)


def preferred_ort_providers(model_path: str = "") -> List:
    """
    Per-model benchmarked execution provider selection (Intel Ice Lake 4C/8T):
      - SCRFD-2.5G: ORT CPU (97.6ms vs OV-CPU 179.9ms / OV-GPU 351.5ms)
      - SCRFD-10G:  OV-GPU-FP16 (248.6ms) -> OV-CPU (272.4ms) -> ORT-CPU (350.2ms)
      - Embedders (w600k_mbf / AdaFace): OV-CPU (14.8ms, 2.01x faster, max_diff=0.0) -> ORT-CPU (29.8ms)
    Override globally via env var DJ_OPENVINO_DEVICE=CPU|GPU|OFF.
    """
    available = set(ort.get_available_providers())
    override = os.environ.get("DJ_OPENVINO_DEVICE", "").strip().upper()
    name = Path(model_path).name.lower() if model_path else ""

    providers: List = []
    if "OpenVINOExecutionProvider" in available and override != "OFF":
        ov_cache = _openvino_cache_dir()
        if override == "GPU":
            providers.append(("OpenVINOExecutionProvider", {"device_type": "GPU", "precision": "FP16", "cache_dir": ov_cache}))
            providers.append(("OpenVINOExecutionProvider", {"device_type": "CPU", "cache_dir": ov_cache}))
        elif override == "CPU":
            providers.append(("OpenVINOExecutionProvider", {"device_type": "CPU", "cache_dir": ov_cache}))
        else:
            # Auto benchmark-tuned routing per model
            if "scrfd_2.5g" in name:
                # ORT-CPU beats both OV-CPU and OV-GPU on lightweight SCRFD-2.5G
                pass
            elif "det_10g" in name:
                providers.append(("OpenVINOExecutionProvider", {"device_type": "GPU", "precision": "FP16", "cache_dir": ov_cache}))
                providers.append(("OpenVINOExecutionProvider", {"device_type": "CPU", "cache_dir": ov_cache}))
            else:
                # Static-shape embedders fly on OV-CPU (AVX-512/VNNI, bit-exact 0.00000 diff)
                providers.append(("OpenVINOExecutionProvider", {"device_type": "CPU", "cache_dir": ov_cache}))
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def build_ort_session(model_path: str, num_threads: int = 4) -> ort.InferenceSession:
    """Create a tuned ONNX Runtime session with graceful provider-by-provider fallback."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(4, num_threads))
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for cand in preferred_ort_providers(model_path):
        try:
            sess_providers = [cand, "CPUExecutionProvider"] if cand != "CPUExecutionProvider" else ["CPUExecutionProvider"]
            return ort.InferenceSession(model_path, sess_options=opts, providers=sess_providers)
        except Exception:
            continue
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _apply_exif_orientation(img_bgr: np.ndarray, orient: int) -> np.ndarray:
    if orient == 2:
        return cv2.flip(img_bgr, 1)
    if orient == 3:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    if orient == 4:
        return cv2.flip(img_bgr, 0)
    if orient == 5:
        return cv2.transpose(img_bgr)
    if orient == 6:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if orient == 7:
        return cv2.flip(cv2.transpose(img_bgr), 0)
    if orient == 8:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img_bgr


def _gray_thumb_32(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def _dynamic_video_keyframes(duration_ms: int, max_frames: int = MAX_VIDEO_KEYFRAMES) -> int:
    if duration_ms <= 0:
        return 1
    if duration_ms < 4000:
        return min(max_frames, 3)
    if duration_ms < 10000:
        return min(max_frames, 4)
    return max_frames


_JPEG_EXTS = {".jpg", ".jpeg", ".jfif"}


def _fast_jpeg_header_from_bytes(raw: bytes) -> Tuple[int, int, int]:
    """Read (width, height, exif_orientation) lazily from in-memory JPEG bytes without decoding pixels."""
    with Image.open(io.BytesIO(raw)) as img:
        w, h = img.size
        orient = 1
        try:
            exif = img.getexif()
            if exif:
                orient = int(exif.get(274, 1) or 1)
        except Exception:
            orient = 1
        return w, h, orient


def load_image_bgr(path: str, max_dim: int = 1024) -> Optional[np.ndarray]:
    """
    Single-open EXIF-safe image loader returning BGR uint8 ndarray downscaled to max_dim.
    Reads JPEG bytes once from disk and reuses the in-memory buffer across EXIF header parsing,
    PyTurboJPEG / OpenCV IMREAD_REDUCED_COLOR_*, and Pillow fallback — avoiding 2–3 disk opens.
    """
    ext = Path(path).suffix.lower()
    raw: Optional[bytes] = None
    if ext in _JPEG_EXTS:
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
            w, h, orient = _fast_jpeg_header_from_bytes(raw)
            max_side = max(w, h)
            if max_side > 0:
                if _TURBOJPEG is not None and TJPF_BGR is not None:
                    if max_side >= max_dim * 4:
                        sf = (1, 4)
                    elif max_side >= max_dim * 2:
                        sf = (1, 2)
                    else:
                        sf = (1, 1)
                    bgr = _TURBOJPEG.decode(raw, pixel_format=TJPF_BGR, scaling_factor=sf)
                    if bgr is not None and bgr.size > 0:
                        bgr = _apply_exif_orientation(bgr, orient)
                        bh, bw = bgr.shape[:2]
                        if max(bw, bh) > max_dim:
                            sc = max_dim / float(max(bw, bh))
                            bgr = cv2.resize(
                                bgr,
                                (max(1, int(round(bw * sc))), max(1, int(round(bh * sc)))),
                                interpolation=cv2.INTER_AREA,
                            )
                        return bgr
                elif orient == 1:
                    if max_side >= max_dim * 4:
                        flag = cv2.IMREAD_REDUCED_COLOR_4
                    elif max_side >= max_dim * 2:
                        flag = cv2.IMREAD_REDUCED_COLOR_2
                    else:
                        flag = cv2.IMREAD_COLOR
                    raw_buf = np.frombuffer(raw, dtype=np.uint8)
                    bgr = cv2.imdecode(raw_buf, flag)
                    if bgr is not None and bgr.size > 0:
                        bh, bw = bgr.shape[:2]
                        if max(bw, bh) > max_dim:
                            sc = max_dim / float(max(bw, bh))
                            bgr = cv2.resize(
                                bgr,
                                (max(1, int(round(bw * sc))), max(1, int(round(bh * sc)))),
                                interpolation=cv2.INTER_AREA,
                            )
                        return bgr
        except Exception:
            pass

    try:
        src: Any = io.BytesIO(raw) if raw is not None else path
        with Image.open(src) as img:
            try:
                img.draft("RGB", (max_dim, max_dim))
            except Exception:
                pass
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            max_side = max(w, h)
            if max_side > max_dim:
                scale = max_dim / float(max_side)
                img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BILINEAR)
            rgb = np.asarray(img, dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


SIDEWAYS_AR_RETRY_THRESH = 1.25


def maybe_retry_sideways_align(
    detector: "ScrfdDetector",
    img_bgr: np.ndarray,
    det: DetectedFace,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    If a still-photo detection is unusually wide/horizontal (ar > 1.25, typically sideways/lying),
    rotate a padded local crop ±90° and re-detect. Keep the upright alignment only if it yields
    a taller face box (ar <= 1.15) with comparable or higher confidence.
    Returns (aligned_112_bgr, best_det_score, kps_used_for_quality).
    """
    bw = max(1.0, det.right - det.left)
    bh = max(1.0, det.bottom - det.top)
    default_aligned = align_face_112(img_bgr, det.keypoints)
    if (bw / bh) <= SIDEWAYS_AR_RETRY_THRESH:
        return default_aligned, det.score, det.keypoints

    h, w = img_bgr.shape[:2]
    cx = (det.left + det.right) * 0.5
    cy = (det.top + det.bottom) * 0.5
    side = max(bw, bh) * 1.9
    x1 = max(0, int(round(cx - side * 0.5)))
    y1 = max(0, int(round(cy - side * 0.5)))
    x2 = min(w, int(round(cx + side * 0.5)))
    y2 = min(h, int(round(cy + side * 0.5)))
    patch = img_bgr[y1:y2, x1:x2]
    if patch.size == 0 or min(patch.shape[:2]) < 32:
        return default_aligned, det.score, det.keypoints

    best_score = det.score
    best_aligned = default_aligned
    best_kps = det.keypoints
    for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        rotated = cv2.rotate(patch, rot_code)
        cands = detector.detect(rotated, score_thresh=0.45, nms_thresh=0.40)
        if not cands:
            continue
        top = cands[0]
        rbw = max(1.0, top.right - top.left)
        rbh = max(1.0, top.bottom - top.top)
        rar = rbw / rbh
        if rar <= 1.15 and top.score >= max(0.50, det.score - 0.05):
            if best_aligned is default_aligned or top.score > best_score:
                best_aligned = align_face_112(rotated, top.keypoints)
                best_score = top.score
                best_kps = top.keypoints
    return best_aligned, best_score, best_kps


def align_face_112(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Umeyama 2D similarity (scale, rotation, tx, ty) matching FaceAligner.kt."""
    src = kps.astype(np.float64)
    dst = ARCFACE_DST.astype(np.float64)

    mean_s = src.mean(axis=0)
    mean_d = dst.mean(axis=0)
    cs = src - mean_s
    cd = dst - mean_d

    var_s = float(np.sum(cs * cs))
    if not np.isfinite(var_s) or var_s < 1e-6:
        return cv2.resize(img_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)

    num_a = float(np.sum(cd[:, 0] * cs[:, 0] + cd[:, 1] * cs[:, 1]))
    num_b = float(np.sum(cd[:, 1] * cs[:, 0] - cd[:, 0] * cs[:, 1]))
    a = num_a / var_s
    b = num_b / var_s
    tx = mean_d[0] - (a * mean_s[0] - b * mean_s[1])
    ty = mean_d[1] - (b * mean_s[0] + a * mean_s[1])

    mat = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)
    return cv2.warpAffine(img_bgr, mat, (112, 112), borderValue=0)


def padded_face_crop(img_bgr: np.ndarray, left: float, top: float, right: float, bottom: float, out_size: int = 224) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    bw = max(8.0, right - left)
    bh = max(8.0, bottom - top)
    cx = (left + right) * 0.5
    cy = (top + bottom) * 0.5
    side = max(bw, bh) * 1.48
    x1 = max(0, int(round(cx - side * 0.5)))
    y1 = max(0, int(round(cy - side * 0.52)))
    x2 = min(w, int(round(cx + side * 0.5)))
    y2 = min(h, int(round(cy + side * 0.48)))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img_bgr
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_LINEAR)


def compute_laplacian_var(aligned_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(aligned_bgr[16:96, 16:96], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def compute_quality_score(
    aligned_bgr: np.ndarray,
    bw: float,
    bh: float,
    det_score: float,
    kps: np.ndarray,
    lap_var: Optional[float] = None,
) -> float:
    min_dim = min(bw, bh)
    size_score = max(0.0, min(1.0, (min_dim - 20.0) / 76.0))

    if lap_var is None:
        lap_var = compute_laplacian_var(aligned_bgr)
    sharpness_score = max(0.0, min(1.0, lap_var / 400.0))

    le, re, nose = kps[0], kps[1], kps[2]
    eye_dist = max(1.0, abs(float(re[0] - le[0])))
    dl = abs(float(nose[0] - le[0]))
    dr = abs(float(re[0] - nose[0]))
    ratio = min(dl, dr) / max(1.0, max(dl, dr))
    eye_slope = abs(float(re[1] - le[1])) / eye_dist
    pose_score = max(0.2, min(1.0, ratio * 0.8 + (1.0 - max(0.0, min(1.0, eye_slope))) * 0.2))

    det_norm = max(0.0, min(1.0, (det_score - 0.35) / 0.60))
    return max(0.0, min(1.0, det_norm * 0.30 + size_score * 0.30 + sharpness_score * 0.25 + pose_score * 0.15))


class ScrfdDetector:
    INPUT_SIZE = 640
    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, model_path: str, num_threads: int = 4):
        self.session = build_ort_session(model_path, num_threads=num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.active_provider = self.session.get_providers()[0]
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_centers(self, feat_w: int, feat_h: int, stride: int) -> np.ndarray:
        key = (feat_w, feat_h, stride)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        ys, xs = np.mgrid[0:feat_h, 0:feat_w]
        centers = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) * float(stride)
        centers = np.repeat(centers, self.NUM_ANCHORS, axis=0)
        self._anchor_cache[key] = centers
        return centers

    def detect(self, img_bgr: np.ndarray, score_thresh: float = 0.45, nms_thresh: float = 0.40) -> List[DetectedFace]:
        h, w = img_bgr.shape[:2]
        if w <= 0 or h <= 0:
            return []

        det_scale = min(self.INPUT_SIZE / float(w), self.INPUT_SIZE / float(h))
        nw = max(1, min(self.INPUT_SIZE, int(round(w * det_scale))))
        nh = max(1, min(self.INPUT_SIZE, int(round(h * det_scale))))

        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((self.INPUT_SIZE, self.INPUT_SIZE, 3), dtype=np.uint8)
        padded[:nh, :nw, :] = resized
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        scores_map, bboxes_map, kps_map = {}, {}, {}
        for arr in outputs:
            if arr.ndim < 2:
                continue
            rows, cols = arr.shape[-2], arr.shape[-1]
            stride = {12800: 8, 3200: 16, 800: 32}.get(rows)
            if stride is None:
                continue
            flat = arr.reshape(rows, cols)
            if cols == 1:
                scores_map[stride] = flat[:, 0]
            elif cols == 4:
                bboxes_map[stride] = flat
            elif cols == 10:
                kps_map[stride] = flat

        candidates: List[DetectedFace] = []
        fw = float(w)
        fh = float(h)
        inv_scale = 1.0 / det_scale
        for stride in self.STRIDES:
            if stride not in scores_map or stride not in bboxes_map or stride not in kps_map:
                continue
            scores = scores_map[stride]
            keep = np.flatnonzero(scores >= score_thresh)
            if keep.size == 0:
                continue
            centers = self._get_centers(self.INPUT_SIZE // stride, self.INPUT_SIZE // stride, stride)
            ck = centers[keep]
            bk = bboxes_map[stride][keep] * float(stride)
            x1s = np.clip((ck[:, 0] - bk[:, 0]) * inv_scale, 0.0, fw)
            y1s = np.clip((ck[:, 1] - bk[:, 1]) * inv_scale, 0.0, fh)
            x2s = np.clip((ck[:, 0] + bk[:, 2]) * inv_scale, 0.0, fw)
            y2s = np.clip((ck[:, 1] + bk[:, 3]) * inv_scale, 0.0, fh)
            valid_mask = (x2s > x1s + 2.0) & (y2s > y1s + 2.0)
            if not np.any(valid_mask):
                continue

            v_idx = np.flatnonzero(valid_mask)
            kp_raw = kps_map[stride][keep[v_idx]].reshape(-1, 5, 2) * float(stride)
            ck_v = ck[v_idx][:, None, :]
            kp_out = (ck_v + kp_raw) * inv_scale
            sc_v = scores[keep[v_idx]].tolist()
            x1_l = x1s[v_idx].tolist()
            y1_l = y1s[v_idx].tolist()
            x2_l = x2s[v_idx].tolist()
            y2_l = y2s[v_idx].tolist()
            for m in range(len(sc_v)):
                candidates.append(
                    DetectedFace(x1_l[m], y1_l[m], x2_l[m], y2_l[m], float(sc_v[m]), kp_out[m].astype(np.float32, copy=False))
                )

        return self._nms(candidates, nms_thresh)

    @staticmethod
    def _nms(boxes: List[DetectedFace], iou_thresh: float, iom_thresh: float = 0.0) -> List[DetectedFace]:
        if len(boxes) <= 1:
            return boxes
        if iom_thresh <= 0.0 and hasattr(cv2, "dnn") and hasattr(cv2.dnn, "NMSBoxes"):
            rects = [[float(b.left), float(b.top), float(b.right - b.left), float(b.bottom - b.top)] for b in boxes]
            scores = [float(b.score) for b in boxes]
            idxs = cv2.dnn.NMSBoxes(rects, scores, 0.0, float(iou_thresh))
            if len(idxs) == 0:
                return []
            flat = np.asarray(idxs).reshape(-1).tolist()
            kept = [boxes[i] for i in flat]
            kept.sort(key=lambda b: b.score, reverse=True)
            return kept
        boxes = sorted(boxes, key=lambda b: b.score, reverse=True)
        suppressed = [False] * len(boxes)
        kept: List[DetectedFace] = []
        for i, a in enumerate(boxes):
            if suppressed[i]:
                continue
            kept.append(a)
            area_a = max(1e-6, (a.right - a.left) * (a.bottom - a.top))
            for j in range(i + 1, len(boxes)):
                if suppressed[j]:
                    continue
                b = boxes[j]
                ix1 = max(a.left, b.left)
                iy1 = max(a.top, b.top)
                ix2 = min(a.right, b.right)
                iy2 = min(a.bottom, b.bottom)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                area_b = max(1e-6, (b.right - b.left) * (b.bottom - b.top))
                iou = inter / max(1e-6, area_a + area_b - inter)
                iom = inter / min(area_a, area_b)
                if iou > iou_thresh or (iom_thresh > 0.0 and iom > iom_thresh):
                    suppressed[j] = True
        return kept


class AdaFaceEmbedder:
    """512-D L2-normalized AdaFace IR-101 embedder (BGR channel order + Horizontal Flip TTA)."""

    def __init__(self, model_path: str, use_bgr: bool = True, enable_flip_tta: bool = True, num_threads: int = 4):
        self.session = build_ort_session(model_path, num_threads=num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.active_provider = self.session.get_providers()[0]
        self.use_bgr = use_bgr
        self.enable_flip_tta = enable_flip_tta

    def _run_single(self, aligned_bgr: np.ndarray) -> np.ndarray:
        img = aligned_bgr if self.use_bgr else cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        arr = (img.astype(np.float32) / 127.5) - 1.0
        blob = arr.transpose(2, 0, 1)[None, ...]
        out = self.session.run(None, {self.input_name: blob})[0][0]
        return l2_normalize(out)

    def embed(self, aligned_bgr: np.ndarray, use_flip_tta: Optional[bool] = None) -> np.ndarray:
        orig = self._run_single(aligned_bgr)
        do_flip = self.enable_flip_tta if use_flip_tta is None else bool(use_flip_tta)
        if not do_flip:
            return orig
        flipped = self._run_single(cv2.flip(aligned_bgr, 1))
        return l2_normalize(orig + flipped)


class FaceEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._detector: Optional[ScrfdDetector] = None
        self._detector_mode: Optional[str] = None
        self._embedder: Optional[AdaFaceEmbedder] = None
        self._embedder_profile: Optional[str] = None
        self._threads = _recommended_intra_threads()

    def ensure_loaded(
        self,
        model_mode: str = "extreme",
        recognizer_profile: str = "fast_mbf",
        enable_flip_tta: bool = True,
    ) -> None:
        mode = model_mode if model_mode in DETECTOR_FILES else "extreme"
        prof = get_recognizer_profile(recognizer_profile)
        prof_key = f"{recognizer_profile}:{'tta' if enable_flip_tta else 'notta'}"
        with self._lock:
            if self._detector is None or self._detector_mode != mode:
                # Release old session before creating a new one so DirectML/CPU RAM does not double
                self._detector = None
                gc.collect()
                det_path = resolve_model_path(DETECTOR_FILES[mode])
                self._detector = ScrfdDetector(str(det_path), num_threads=self._threads)
                self._detector_mode = mode
            if self._embedder is None or self._embedder_profile != prof_key:
                self._embedder = None
                gc.collect()
                emb_path = resolve_model_path(prof["filename"])
                self._embedder = AdaFaceEmbedder(
                    str(emb_path),
                    use_bgr=bool(prof["use_bgr"]),
                    enable_flip_tta=bool(enable_flip_tta),
                    num_threads=self._threads,
                )
                self._embedder_profile = prof_key

    def process_frame(
        self,
        img_bgr: np.ndarray,
        model_mode: str = "extreme",
        recognizer_profile: str = "fast_mbf",
        enable_flip_tta: bool = True,
        video_timestamp_ms: Optional[int] = None,
        score_thresh: float = 0.45,
    ) -> List[ExtractedFace]:
        self.ensure_loaded(model_mode, recognizer_profile, enable_flip_tta)
        assert self._detector is not None and self._embedder is not None

        h, w = img_bgr.shape[:2]
        dets = self._detector.detect(img_bgr, score_thresh=score_thresh, nms_thresh=0.40)

        # Adaptive SAHI Smart Zoom Pass:
        # Run overlapping tiles only on high-res group/crowd shots with small faces.
        # Uses 2x1 horizontal tiles on wide landscapes / 1x2 vertical on tall portraits (half the cost of 2x2).
        min_det_dim = min((min(d.right - d.left, d.bottom - d.top) for d in dets), default=999.0)
        needs_zoom = (
            video_timestamp_ms is None
            and max(w, h) >= 960
            and ((len(dets) >= 3 and min_det_dim < 75.0) or len(dets) >= 6)
        )
        if needs_zoom:
            ar = w / float(max(1, h))
            if ar >= 1.35:
                # 2 overlapping horizontal tiles (60% width x full height)
                tw = max(1, int(round(w * 0.60)))
                th = h
                offsets = [(0, 0), (max(0, w - tw), 0)]
            elif ar <= (1.0 / 1.35):
                # 2 overlapping vertical tiles (full width x 60% height)
                tw = w
                th = max(1, int(round(h * 0.60)))
                offsets = [(0, 0), (0, max(0, h - th))]
            else:
                # Near-square crowd photo: 2x2 overlapping tiles
                tw = max(1, int(round(w * 0.55)))
                th = max(1, int(round(h * 0.55)))
                offsets = [
                    (0, 0),
                    (max(0, w - tw), 0),
                    (0, max(0, h - th)),
                    (max(0, w - tw), max(0, h - th)),
                ]
            combined = list(dets)
            for ox, oy in offsets:
                tile = img_bgr[oy : oy + th, ox : ox + tw]
                if tile.size == 0:
                    continue
                tile_dets = self._detector.detect(tile, score_thresh=score_thresh, nms_thresh=0.40)
                for td in tile_dets:
                    shifted_kps = td.keypoints + np.array([ox, oy], dtype=np.float32)
                    combined.append(
                        DetectedFace(
                            left=max(0.0, min(float(w), td.left + ox)),
                            top=max(0.0, min(float(h), td.top + oy)),
                            right=max(0.0, min(float(w), td.right + ox)),
                            bottom=max(0.0, min(float(h), td.bottom + oy)),
                            score=td.score,
                            keypoints=shifted_kps,
                        )
                    )
            # Use IoU + IoM (Intersection over Minimum) so tile-clipped duplicate faces are always suppressed
            dets = ScrfdDetector._nms(combined, iou_thresh=0.35, iom_thresh=0.55)

        is_extreme_rec = recognizer_profile == "extreme_adaface"
        results: List[ExtractedFace] = []
        for d in dets:
            bw = d.right - d.left
            bh = d.bottom - d.top
            min_dim = min(bw, bh)
            if bw < 22.0 or bh < 22.0:
                continue
            # Drop tiny low-confidence background faces BEFORE alignment/embedding to save CPU
            if min_dim < 28.0 and d.score < 0.58:
                continue
            if video_timestamp_ms is None:
                aligned, eff_score, eff_kps = maybe_retry_sideways_align(self._detector, img_bgr, d)
            else:
                aligned, eff_score, eff_kps = align_face_112(img_bgr, d.keypoints), d.score, d.keypoints
            lap_var = compute_laplacian_var(aligned)
            # Drop extreme smeared/unrecognizable blobs before expensive embedding
            if lap_var < 12.0 and min_dim < 42.0:
                continue
            quality = compute_quality_score(aligned, bw, bh, eff_score, eff_kps, lap_var=lap_var)
            # Selective Flip TTA: always ON for Extreme AdaFace; for Fast MBF skip on crisp frontal shots
            if not enable_flip_tta:
                do_flip = False
            elif is_extreme_rec:
                do_flip = True
            else:
                is_crisp_frontal = (
                    min_dim >= 64.0
                    and quality >= 0.65
                    and eff_score >= 0.80
                    and (bw / max(1.0, bh)) <= 0.90
                )
                do_flip = not is_crisp_frontal
            emb = self._embedder.embed(aligned, use_flip_tta=do_flip)
            crop = padded_face_crop(img_bgr, d.left, d.top, d.right, d.bottom)
            results.append(
                ExtractedFace(
                    left_norm=max(0.0, min(1.0, d.left / float(w))),
                    top_norm=max(0.0, min(1.0, d.top / float(h))),
                    right_norm=max(0.0, min(1.0, d.right / float(w))),
                    bottom_norm=max(0.0, min(1.0, d.bottom / float(h))),
                    det_score=eff_score,
                    quality_score=quality,
                    embedding=emb,
                    aligned_bgr=aligned,
                    crop_bgr=crop,
                    video_timestamp_ms=video_timestamp_ms,
                )
            )
        return results

    def process_image_file(
        self,
        path: str,
        model_mode: str = "extreme",
        recognizer_profile: str = "fast_mbf",
        enable_flip_tta: bool = True,
    ) -> Tuple[Optional[np.ndarray], List[ExtractedFace]]:
        img_bgr = load_image_bgr(path, max_dim=1024)
        if img_bgr is None:
            return None, []
        return img_bgr, self.process_frame(
            img_bgr,
            model_mode=model_mode,
            recognizer_profile=recognizer_profile,
            enable_flip_tta=enable_flip_tta,
        )

    def process_video_file(
        self,
        path: str,
        model_mode: str = "extreme",
        recognizer_profile: str = "fast_mbf",
        enable_flip_tta: bool = True,
        max_frames: int = MAX_VIDEO_KEYFRAMES,
    ) -> Tuple[int, int, int, Optional[np.ndarray], List[ExtractedFace]]:
        """Samples up to max_frames keyframes from a video and deduplicates same-person faces."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return 0, 0, 0, None, []
        try:
            # Respect vertical phone video rotation metadata (.mp4/.mov) when supported by OpenCV
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                try:
                    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                except Exception:
                    pass
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            valid_fps = math.isfinite(fps) and fps > 0.0
            duration_ms = int((frame_count / fps) * 1000) if valid_fps and frame_count > 0 else 0

            if frame_count <= 0:
                sample_indices = [0]
            else:
                target_max = _dynamic_video_keyframes(duration_ms, max_frames)
                n = min(target_max, max(1, frame_count))
                if n == 1:
                    sample_indices = [frame_count // 2]
                else:
                    start = int(frame_count * 0.08)
                    end = int(frame_count * 0.92)
                    sample_indices = [
                        int(round(start + (end - start) * i / (n - 1)))
                        for i in range(n)
                    ]

            thumb_bgr: Optional[np.ndarray] = None
            raw_faces: List[ExtractedFace] = []
            last_processed_thumb: Optional[np.ndarray] = None
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                h, w = frame.shape[:2]
                if max(w, h) > 1024:
                    sc = 1024.0 / float(max(w, h))
                    frame = cv2.resize(frame, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
                if thumb_bgr is None:
                    thumb_bgr = frame.copy()
                # Smart keyframe skip: avoid running SCRFD + embedder on near-identical still shots
                curr_thumb = _gray_thumb_32(frame)
                if last_processed_thumb is not None:
                    mean_diff = float(np.mean(cv2.absdiff(curr_thumb, last_processed_thumb)))
                    if mean_diff < 6.0:
                        continue
                last_processed_thumb = curr_thumb
                ts_ms = int((idx / fps) * 1000) if valid_fps else 0
                raw_faces.extend(
                    self.process_frame(
                        frame,
                        model_mode=model_mode,
                        recognizer_profile=recognizer_profile,
                        enable_flip_tta=enable_flip_tta,
                        video_timestamp_ms=ts_ms,
                    )
                )

            # Deduplicate same person appearing across multiple video keyframes (keep highest quality)
            deduped: List[ExtractedFace] = []
            for face in sorted(raw_faces, key=lambda f: f.quality_score, reverse=True):
                if any(cosine_similarity(face.embedding, kept.embedding) >= VIDEO_DEDUP_SIM for kept in deduped):
                    continue
                deduped.append(face)
            return duration_ms, width, height, thumb_bgr, deduped
        finally:
            cap.release()
