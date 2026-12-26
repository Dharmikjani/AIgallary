import gc
import math
import os
import threading
from dataclasses import dataclass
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

from config import (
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


def preferred_ort_providers() -> List[str]:
    """Use DirectML GPU provider when installed (Windows), safely falling back to CPU."""
    available = set(ort.get_available_providers())
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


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


def load_image_bgr(path: str, max_dim: int = 1024) -> Optional[np.ndarray]:
    """EXIF-safe image loader returning BGR uint8 ndarray downscaled to max_dim (with JPEG draft fast decode)."""
    try:
        with Image.open(path) as img:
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
    if var_s < 1e-6:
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
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, num_threads))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = preferred_ort_providers()
        try:
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.active_provider = self.session.get_providers()[0]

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
        for stride in self.STRIDES:
            if stride not in scores_map or stride not in bboxes_map or stride not in kps_map:
                continue
            scores = scores_map[stride]
            bboxes = bboxes_map[stride]
            kps = kps_map[stride]
            feat_w = self.INPUT_SIZE // stride
            feat_h = self.INPUT_SIZE // stride

            # Vectorized anchor grid matching ScrfdDetector.kt
            ys, xs = np.mgrid[0:feat_h, 0:feat_w]
            centers = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) * stride
            centers = np.repeat(centers, self.NUM_ANCHORS, axis=0)

            keep = np.where(scores >= score_thresh)[0]
            for idx in keep:
                cx, cy = float(centers[idx, 0]), float(centers[idx, 1])
                b = bboxes[idx] * stride
                x1 = max(0.0, min(float(w), (cx - float(b[0])) / det_scale))
                y1 = max(0.0, min(float(h), (cy - float(b[1])) / det_scale))
                x2 = max(0.0, min(float(w), (cx + float(b[2])) / det_scale))
                y2 = max(0.0, min(float(h), (cy + float(b[3])) / det_scale))
                if x2 <= x1 + 2.0 or y2 <= y1 + 2.0:
                    continue
                kp_raw = kps[idx].reshape(5, 2) * stride
                kp_out = np.stack([(cx + kp_raw[:, 0]) / det_scale, (cy + kp_raw[:, 1]) / det_scale], axis=1).astype(np.float32)
                candidates.append(DetectedFace(x1, y1, x2, y2, float(scores[idx]), kp_out))

        return self._nms(candidates, nms_thresh)

    @staticmethod
    def _nms(boxes: List[DetectedFace], iou_thresh: float, iom_thresh: float = 0.0) -> List[DetectedFace]:
        if len(boxes) <= 1:
            return boxes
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
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, num_threads))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = preferred_ort_providers()
        try:
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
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

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        orig = self._run_single(aligned_bgr)
        if not self.enable_flip_tta:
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
        self._threads = max(1, min(4, os.cpu_count() or 4))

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
    ) -> List[ExtractedFace]:
        self.ensure_loaded(model_mode, recognizer_profile, enable_flip_tta)
        assert self._detector is not None and self._embedder is not None

        h, w = img_bgr.shape[:2]
        dets = self._detector.detect(img_bgr, score_thresh=0.45, nms_thresh=0.40)

        # Smart Zoom Pass (2-Step Detection): only for confirmed group photos (>= 3 faces)
        # Run 2x2 overlapping tiles (55% size) to catch tiny back-row faces without slowing normal photos.
        if video_timestamp_ms is None and len(dets) >= 3 and max(w, h) >= 800:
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
                tile_dets = self._detector.detect(tile, score_thresh=0.45, nms_thresh=0.40)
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
            emb = self._embedder.embed(aligned)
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
            duration_ms = int((frame_count / fps) * 1000) if fps > 0 and frame_count > 0 else 0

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
                ts_ms = int((idx / fps) * 1000) if fps > 0 else 0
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
