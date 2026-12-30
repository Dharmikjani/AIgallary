import mimetypes
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urlparse

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ai_engine import FaceEngine, load_image_bgr
from cleanup import compute_dhash, compute_sharpness, group_near_duplicates
from vector_lab import (
    get_duplicate_cluster_pairs,
    get_face_metric_radar,
    get_face_universe,
    get_people_galaxy,
    get_person_outliers,
    get_raw_faces_space,
    get_threshold_histogram,
    get_universe_island,
    invalidate_vector_lab_cache,
)
from photo_universe import (
    compare_two_photos,
    get_photo_cosmos,
    get_photo_metric_radar,
)
from clusterer import (
    IncrementalClusterCache,
    assign_new_faces_incremental,
    get_same_photo_duplicates,
    get_smart_pair_suggestions,
    merge_persons,
    recluster_all,
    reject_cluster_pair,
    reject_faces_from_person,
    undo_rejection,
)
from config import (
    ALL_EXTS,
    CLUTTER_KEYWORDS,
    FACE_CROPS_DIR,
    RECOGNIZER_PROFILES,
    STATIC_DIR,
    THUMBS_DIR,
    VIDEO_EXTS,
    active_model_version,
    active_models_dir,
    ensure_dirs,
)
from db import (
    DB_WRITE_LOCK,
    connect,
    delete_empty_unnamed_persons,
    encode_vec,
    get_settings,
    init_db,
    now_ms,
    set_setting,
)

init_db()
ensure_dirs()

app = FastAPI(title="DJ Gallery Desktop", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _extract_host(host_header: str) -> str:
    raw = (host_header or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end > 0 else raw.strip("[]")
    return raw.split(":", 1)[0]


def _format_date_label(ms: Any) -> str:
    try:
        val = float(ms) / 1000.0
        if val < 0 or val > 32503680000:  # clamp out pre-1970 / post-3000 corrupt timestamps on Windows
            return "Unknown date"
        return datetime.fromtimestamp(val).strftime("%b %d, %Y")
    except (OSError, OverflowError, ValueError, TypeError):
        return "Unknown date"


@app.middleware("http")
async def localhost_csrf_guard(request: Request, call_next):
    host = _extract_host(request.headers.get("host") or "")
    if host and host not in {"127.0.0.1", "localhost", "::1", "testserver"}:
        return JSONResponse(status_code=403, content={"detail": "Forbidden host"})
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        sec_site = (request.headers.get("sec-fetch-site") or "").lower()
        if sec_site == "cross-site":
            return JSONResponse(status_code=403, content={"detail": "Cross-site request blocked"})
        origin = (request.headers.get("origin") or "").strip().lower()
        if origin:
            parsed = urlparse(origin)
            ohost = (parsed.hostname or "").lower()
            if parsed.scheme not in ("http", "https") or ohost not in {"127.0.0.1", "localhost", "::1"}:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin request blocked"})
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache"
    return response

engine = FaceEngine()


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _load_transfer_candidates(conn: sqlite3.Connection, media_id: int, active_model_ver: int) -> list[dict[str, Any]]:
    """Load existing labeled faces from OTHER model_versions so upgrades (v3 -> v2) preserve user curation."""
    rows = conn.execute(
        """
        SELECT f.face_id, f.left_norm, f.top_norm, f.right_norm, f.bottom_norm,
               f.person_id, f.assignment_source, f.video_timestamp_ms,
               p.name AS person_name
        FROM faces f
        LEFT JOIN persons p ON f.person_id = p.person_id
        WHERE f.media_id = ?
          AND f.model_version != ?
          AND f.is_ignored = 0
          AND (f.assignment_source != 0 OR p.name IS NOT NULL)
        """,
        (media_id, active_model_ver),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        blocked = [
            int(br["blocked_person_id"])
            for br in conn.execute(
                "SELECT blocked_person_id FROM negative_constraints WHERE face_id = ?",
                (int(r["face_id"]),),
            ).fetchall()
        ]
        out.append({
            "box": (float(r["left_norm"]), float(r["top_norm"]), float(r["right_norm"]), float(r["bottom_norm"])),
            "person_id": int(r["person_id"]) if r["person_id"] is not None else None,
            "assignment_source": int(r["assignment_source"]),
            "has_name": r["person_name"] is not None,
            "video_timestamp_ms": r["video_timestamp_ms"],
            "blocked_person_ids": blocked,
        })
    return out


def _match_transfer_label(
    candidates: list[dict[str, Any]],
    box: tuple[float, float, float, float],
    video_timestamp_ms: Optional[int],
    iou_thresh: float = 0.65,
) -> Optional[dict[str, Any]]:
    best: Optional[dict[str, Any]] = None
    best_iou = iou_thresh
    for c in candidates:
        if video_timestamp_ms is not None and c["video_timestamp_ms"] is not None:
            if abs(int(video_timestamp_ms) - int(c["video_timestamp_ms"])) > 1500:
                continue
        iou = _box_iou(box, c["box"])
        if iou >= best_iou:
            best_iou = iou
            best = c
    return best


class ScanController:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.running = False
        self.phase = "idle"
        self.message = "Ready"
        self.processed = 0
        self.total = 0
        self.faces_found = 0
        self.photos_per_sec = 0.0
        self.eta_text: Optional[str] = None
        self.last_error: Optional[str] = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "phase": self.phase,
                "message": self.message,
                "processed": self.processed,
                "total": self.total,
                "faces_found": self.faces_found,
                "photos_per_sec": round(self.photos_per_sec, 2),
                "eta_text": self.eta_text,
                "last_error": self.last_error,
            }

    def pause(self) -> None:
        self._stop_event.set()
        with self._lock:
            if self.running:
                self.message = "Pausing..."

    def pause_and_wait(self, timeout: float = 15.0) -> bool:
        self.pause()
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        with self._lock:
            return not self.running

    def start(self, auto_refresh: bool = False) -> bool:
        with self._lock:
            if self.running:
                return False
            self._stop_event.clear()
            self.running = True
            self.last_error = None
            self.phase = "indexing" if auto_refresh else "loading"
            self.message = "Refreshing folders..." if auto_refresh else "Loading ONNX models..."
            self.processed = 0
            self.faces_found = 0
            self.photos_per_sec = 0.0
            self.eta_text = None
            self._thread = threading.Thread(target=self._run, args=(auto_refresh,), daemon=True)
            self._thread.start()
            return True

    def start_retry_zero_faces(self, score_thresh: float = 0.38) -> bool:
        with self._lock:
            if self.running:
                return False
            self._stop_event.clear()
            self.running = True
            self.last_error = None
            self.phase = "loading"
            self.message = "Loading SCRFD-10G for 0-face retry..."
            self.processed = 0
            self.total = 0
            self.faces_found = 0
            self.photos_per_sec = 0.0
            self.eta_text = None
            self._thread = threading.Thread(target=self._run_retry_zero_faces, args=(score_thresh,), daemon=True)
            self._thread.start()
            return True

    def _run_retry_zero_faces(self, score_thresh: float = 0.38) -> None:
        conn = connect()
        try:
            s = get_settings(conn)
            prof_key = s["recognizer_profile"]
            model_ver = active_model_version(prof_key)
            flip_tta = bool(s["flip_tta"])
            rows = conn.execute(
                """
                SELECT m.media_id, m.path, m.file_name
                FROM media_items m
                WHERE m.face_scan_status = 1
                  AND m.is_video = 0
                  AND NOT EXISTS (
                      SELECT 1 FROM faces f
                      WHERE f.media_id = m.media_id
                        AND f.is_ignored = 0
                        AND f.model_version = ?
                  )
                ORDER BY m.date_taken_ms DESC, m.media_id DESC
                """,
                (model_ver,),
            ).fetchall()
            total = len(rows)
            if total == 0:
                with self._lock:
                    self.phase = "idle"
                    self.message = "No 0-face photos to retry"
                return

            engine.ensure_loaded("extreme", prof_key, flip_tta)
            start_t = time.monotonic()
            new_face_ids: List[int] = []
            processed = 0
            with self._lock:
                self.phase = "scanning"
                self.total = total

            for row in rows:
                if self._stop_event.is_set():
                    break
                media_id = int(row["media_id"])
                path = row["path"]
                if os.path.isfile(path):
                    try:
                        img_bgr = load_image_bgr(path, max_dim=1024)
                        if img_bgr is not None:
                            extracted = engine.process_frame(
                                img_bgr,
                                model_mode="extreme",
                                recognizer_profile=prof_key,
                                enable_flip_tta=flip_tta,
                                score_thresh=score_thresh,
                            )
                            if extracted:
                                with DB_WRITE_LOCK:
                                    for f in extracted:
                                        cur = conn.execute(
                                            """
                                            INSERT INTO faces (
                                                media_id, left_norm, top_norm, right_norm, bottom_norm,
                                                det_score, quality_score, embedding, person_id,
                                                assignment_source, is_ignored, model_version, video_timestamp_ms
                                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0, ?, NULL)
                                            """,
                                            (
                                                media_id,
                                                f.left_norm, f.top_norm, f.right_norm, f.bottom_norm,
                                                f.det_score, f.quality_score, encode_vec(f.embedding), model_ver,
                                            ),
                                        )
                                        fid = int(cur.lastrowid)
                                        cv2.imwrite(str(FACE_CROPS_DIR / f"{fid}.jpg"), f.crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                                        new_face_ids.append(fid)
                                    conn.commit()
                    except Exception as exc:
                        with self._lock:
                            self.last_error = f"Retry skipped {row['file_name']}: {exc}"

                processed += 1
                elapsed = max(0.5, time.monotonic() - start_t)
                pps = processed / elapsed
                rem = max(0, total - processed)
                with self._lock:
                    self.processed = processed
                    self.faces_found = len(new_face_ids)
                    self.photos_per_sec = pps
                    self.eta_text = _format_eta(rem, pps)
                    self.message = f"10G Retry {row['file_name']}"

            if new_face_ids and not self._stop_event.is_set():
                with self._lock:
                    self.phase = "grouping"
                    self.message = f"Grouping {len(new_face_ids)} newly found faces..."
                with DB_WRITE_LOCK:
                    inc_cache = IncrementalClusterCache(conn, model_ver)
                    assign_new_faces_incremental(conn, new_face_ids, s["strictness"], model_ver, cache=inc_cache)

            with self._lock:
                self.phase = "paused" if self._stop_event.is_set() else "idle"
                self.message = f"10G retry paused ({len(new_face_ids)} found)" if self._stop_event.is_set() else f"10G retry done (+{len(new_face_ids)} faces)"
                self.eta_text = None
        except Exception as exc:
            with self._lock:
                self.phase = "error"
                self.last_error = str(exc)
                self.message = f"10G retry failed: {exc}"
        finally:
            conn.close()
            with self._lock:
                self.running = False

    def _run(self, auto_refresh: bool = False) -> None:
        conn = connect()
        try:
            if auto_refresh and not self._stop_event.is_set():
                folder_rows = conn.execute("SELECT folder_id, path FROM folders").fetchall()
                for fr in folder_rows:
                    if self._stop_event.is_set():
                        break
                    p = Path(fr["path"])
                    if p.is_dir():
                        index_folder_files(int(fr["folder_id"]), p)
                with self._lock:
                    self.phase = "loading"
                    self.message = "Loading ONNX models..."

            if self._stop_event.is_set():
                return

            s = get_settings(conn)
            prof_key = s["recognizer_profile"]
            model_ver = active_model_version(prof_key)
            flip_tta = bool(s["flip_tta"])
            det_mode = s["model_mode"]
            engine.ensure_loaded(det_mode, prof_key, flip_tta)

            start_t = time.monotonic()
            total_new_faces = 0
            processed = 0
            pending_total = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM media_items
                    WHERE face_scan_status = 0
                       OR (face_scan_status = 1 AND face_scan_model_version != ?)
                    """,
                    (model_ver,),
                ).fetchone()[0]
            )
            bulk_scan_mode = pending_total > 200
            # Avoid decoding 50k+ embeddings into RAM when bulk scan skips incremental clustering
            inc_cache = None if bulk_scan_mode else IncrementalClusterCache(conn, model_ver)

            def _prep_still(item_path: str):
                """CPU/IO prep executed on prefetch worker threads to overlap with ONNX inference."""
                img = load_image_bgr(item_path, max_dim=1024)
                if img is None:
                    return None
                h_i, w_i = img.shape[:2]
                target = 360
                if max(w_i, h_i) > target:
                    sc = target / float(max(w_i, h_i))
                    thumb = cv2.resize(
                        img,
                        (max(1, int(round(w_i * sc))), max(1, int(round(h_i * sc)))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    thumb = img
                # dHash(360) is bit-exact with dHash(1024) and ~8.6x faster;
                # keep sharpness(img) at 1024->512 so scores stay scale-consistent with existing DB rows.
                return img, thumb, compute_dhash(thumb), compute_sharpness(img), w_i, h_i

            def _write_jpeg(out_path: str, img_arr, quality: int) -> None:
                try:
                    cv2.imwrite(out_path, img_arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
                except Exception:
                    pass

            def _copy_file(src_p: str, dst_p: str) -> None:
                try:
                    if os.path.isfile(src_p):
                        shutil.copy2(src_p, dst_p)
                except Exception:
                    pass

            prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dj-prefetch")
            writer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dj-writer")
            try:
                while not self._stop_event.is_set():
                    s = get_settings(conn)
                    batch = conn.execute(
                        """
                        SELECT * FROM media_items
                        WHERE (face_scan_status = 0
                           OR (face_scan_status = 1 AND face_scan_model_version != ?))
                        ORDER BY date_taken_ms DESC, media_id DESC
                        LIMIT 50
                        """,
                        (model_ver,),
                    ).fetchall()
                    if not batch:
                        pending_total = 0
                        break

                    with self._lock:
                        self.phase = "scanning"
                        self.total = processed + max(pending_total, len(batch))

                    # Sliding-window prefetch (keeps <= 6 decoded frames in RAM at any instant)
                    prefetch_window = 6
                    futures: dict[int, Any] = {}
                    for p_idx in range(min(prefetch_window, len(batch))):
                        pr = batch[p_idx]
                        if not bool(pr["is_video"]) and not (bool(pr["is_clutter"]) and s["skip_clutter"]):
                            pp = pr["path"]
                            if os.path.isfile(pp):
                                futures[p_idx] = prefetch_pool.submit(_prep_still, pp)

                    batch_new_ids: List[int] = []
                    uncommitted = 0
                    for batch_idx, row in enumerate(batch):
                        # Submit next prefetch ahead of current item
                        ahead = batch_idx + prefetch_window
                        if ahead < len(batch):
                            ar = batch[ahead]
                            if not bool(ar["is_video"]) and not (bool(ar["is_clutter"]) and s["skip_clutter"]):
                                ap = ar["path"]
                                if os.path.isfile(ap):
                                    futures[ahead] = prefetch_pool.submit(_prep_still, ap)

                        if self._stop_event.is_set():
                            break
                        media_id = int(row["media_id"])
                        path = row["path"]
                        is_video = bool(row["is_video"])
                        is_clutter = bool(row["is_clutter"])
                        mtime = float(row["mtime_sec"])

                        if not os.path.isfile(path):
                            with DB_WRITE_LOCK:
                                conn.execute("DELETE FROM media_items WHERE media_id = ?", (media_id,))
                                uncommitted += 1
                            pending_total = max(0, pending_total - 1)
                            continue

                        if (is_video and not s["include_videos"]) or (is_clutter and s["skip_clutter"]):
                            with DB_WRITE_LOCK:
                                conn.execute(
                                    "UPDATE media_items SET face_scan_status = 2, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                    (model_ver, mtime, media_id),
                                )
                                uncommitted += 1
                            processed += 1
                            pending_total = max(0, pending_total - 1)
                            if uncommitted >= 16:
                                with DB_WRITE_LOCK:
                                    conn.commit()
                                uncommitted = 0
                            continue

                        try:
                            size_bytes = int(row["size_bytes"] or 0)
                            extracted = []
                            img_bgr = None
                            prepped = None
                            if batch_idx in futures:
                                fut = futures.pop(batch_idx)
                                prepped = fut.result()

                            if is_video:
                                dur_ms, vw, vh, thumb_bgr, extracted = engine.process_video_file(
                                    path,
                                    model_mode=det_mode,
                                    recognizer_profile=prof_key,
                                    enable_flip_tta=flip_tta,
                                )
                                if thumb_bgr is not None:
                                    dhash = compute_dhash(thumb_bgr)
                                    sharp = compute_sharpness(thumb_bgr)
                                    writer_pool.submit(_write_jpeg, str(THUMBS_DIR / f"{media_id}.jpg"), thumb_bgr, 84)
                                    with DB_WRITE_LOCK:
                                        conn.execute(
                                            "UPDATE media_items SET duration_ms=?, width=?, height=?, dhash=?, sharpness=? WHERE media_id=?",
                                            (dur_ms, vw, vh, dhash, sharp, media_id),
                                        )
                                        uncommitted += 1
                                elif not extracted:
                                    # Unreadable/unsupported codec video must be flagged as ERROR instead of silently SCANNED
                                    with DB_WRITE_LOCK:
                                        conn.execute(
                                            "UPDATE media_items SET face_scan_status = 3, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                            (model_ver, mtime, media_id),
                                        )
                                        uncommitted += 1
                                    processed += 1
                                    pending_total = max(0, pending_total - 1)
                                    continue
                            else:
                                if prepped is None:
                                    prepped = _prep_still(path)
                                if prepped is None:
                                    with DB_WRITE_LOCK:
                                        conn.execute(
                                            "UPDATE media_items SET face_scan_status = 3, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                            (model_ver, mtime, media_id),
                                        )
                                        uncommitted += 1
                                    processed += 1
                                    pending_total = max(0, pending_total - 1)
                                    continue
                                img_bgr, thumb_arr, dhash, sharp, w, h = prepped
                                writer_pool.submit(_write_jpeg, str(THUMBS_DIR / f"{media_id}.jpg"), thumb_arr, 84)

                                with DB_WRITE_LOCK:
                                    # Preserve other model versions and user-confirmed/manual faces!
                                    transfer_cands = _load_transfer_candidates(conn, media_id, model_ver)
                                    conn.execute(
                                        "DELETE FROM faces WHERE media_id = ? AND model_version = ? AND assignment_source = 0",
                                        (media_id, model_ver),
                                    )
                                    conn.execute(
                                        "UPDATE media_items SET width=?, height=?, dhash=?, sharpness=? WHERE media_id=?",
                                        (w, h, dhash, sharp, media_id),
                                    )

                                # Exact duplicate skip: require non-zero dHash + size_bytes + aspect ratio match
                                dup_row = None
                                if dhash != 0 and size_bytes > 0:
                                    dup_row = conn.execute(
                                        """
                                        SELECT media_id, width, height FROM media_items
                                        WHERE face_scan_status = 1
                                          AND face_scan_model_version = ?
                                          AND is_video = 0
                                          AND dhash = ?
                                          AND size_bytes = ?
                                          AND media_id != ?
                                        LIMIT 1
                                        """,
                                        (model_ver, dhash, size_bytes, media_id),
                                    ).fetchone()

                                if dup_row is not None and abs((w / max(1, h)) - (int(dup_row["width"] or w) / max(1, int(dup_row["height"] or h)))) < 0.02:
                                    src_faces = conn.execute(
                                        "SELECT * FROM faces WHERE media_id = ? AND model_version = ? AND is_ignored = 0",
                                        (int(dup_row["media_id"]), model_ver),
                                    ).fetchall()
                                    existing_locked = conn.execute(
                                        "SELECT left_norm, top_norm, right_norm, bottom_norm FROM faces WHERE media_id = ? AND model_version = ? AND assignment_source != 0",
                                        (media_id, model_ver),
                                    ).fetchall()
                                    with DB_WRITE_LOCK:
                                        for sf in src_faces:
                                            sf_box = (float(sf["left_norm"]), float(sf["top_norm"]), float(sf["right_norm"]), float(sf["bottom_norm"]))
                                            if any(_box_iou(sf_box, (float(el["left_norm"]), float(el["top_norm"]), float(el["right_norm"]), float(el["bottom_norm"]))) >= 0.65 for el in existing_locked):
                                                continue
                                            cur = conn.execute(
                                                """
                                                INSERT INTO faces (
                                                    media_id, left_norm, top_norm, right_norm, bottom_norm,
                                                    det_score, quality_score, embedding, person_id,
                                                    assignment_source, is_ignored, model_version, video_timestamp_ms
                                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0, ?, NULL)
                                                """,
                                                (
                                                    media_id,
                                                    sf["left_norm"], sf["top_norm"], sf["right_norm"], sf["bottom_norm"],
                                                    sf["det_score"], sf["quality_score"], sf["embedding"], model_ver,
                                                ),
                                            )
                                            new_fid = int(cur.lastrowid)
                                            writer_pool.submit(
                                                _copy_file,
                                                str(FACE_CROPS_DIR / f"{sf['face_id']}.jpg"),
                                                str(FACE_CROPS_DIR / f"{new_fid}.jpg"),
                                            )
                                            batch_new_ids.append(new_fid)
                                            total_new_faces += 1
                                        conn.execute(
                                            "UPDATE media_items SET face_scan_status = 1, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                            (model_ver, mtime, media_id),
                                        )
                                        uncommitted += 1
                                    processed += 1
                                    pending_total = max(0, pending_total - 1)
                                    elapsed = max(0.5, time.monotonic() - start_t)
                                    pps = processed / elapsed
                                    with self._lock:
                                        self.processed = processed
                                        self.faces_found = total_new_faces
                                        self.photos_per_sec = pps
                                        self.eta_text = _format_eta(pending_total, pps)
                                        self.message = f"Skipped dup {row['file_name']}"
                                    if uncommitted >= 16:
                                        with DB_WRITE_LOCK:
                                            conn.commit()
                                        uncommitted = 0
                                    continue

                                extracted = engine.process_frame(
                                    img_bgr,
                                    model_mode=det_mode,
                                    recognizer_profile=prof_key,
                                    enable_flip_tta=flip_tta,
                                )

                            with DB_WRITE_LOCK:
                                if is_video:
                                    transfer_cands = _load_transfer_candidates(conn, media_id, model_ver)
                                    conn.execute(
                                        "DELETE FROM faces WHERE media_id = ? AND model_version = ? AND assignment_source = 0",
                                        (media_id, model_ver),
                                    )
                                for f in extracted:
                                    matched_prev = _match_transfer_label(
                                        transfer_cands,
                                        (f.left_norm, f.top_norm, f.right_norm, f.bottom_norm),
                                        f.video_timestamp_ms,
                                    )
                                    init_pid = matched_prev["person_id"] if matched_prev is not None else None
                                    init_src = (
                                        matched_prev["assignment_source"]
                                        if (matched_prev is not None and matched_prev["assignment_source"] != 0)
                                        else 0
                                    )
                                    cur = conn.execute(
                                        """
                                        INSERT INTO faces (
                                            media_id, left_norm, top_norm, right_norm, bottom_norm,
                                            det_score, quality_score, embedding, person_id,
                                            assignment_source, is_ignored, model_version, video_timestamp_ms
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                                        """,
                                        (
                                            media_id,
                                            f.left_norm,
                                            f.top_norm,
                                            f.right_norm,
                                            f.bottom_norm,
                                            f.det_score,
                                            f.quality_score,
                                            encode_vec(f.embedding),
                                            init_pid,
                                            init_src,
                                            model_ver,
                                            f.video_timestamp_ms,
                                        ),
                                    )
                                    fid = int(cur.lastrowid)
                                    if matched_prev is not None:
                                        for bpid in matched_prev["blocked_person_ids"]:
                                            conn.execute(
                                                "INSERT OR IGNORE INTO negative_constraints (face_id, blocked_person_id) VALUES (?, ?)",
                                                (fid, bpid),
                                            )
                                    writer_pool.submit(_write_jpeg, str(FACE_CROPS_DIR / f"{fid}.jpg"), f.crop_bgr, 90)
                                    if init_src == 0:
                                        batch_new_ids.append(fid)
                                    total_new_faces += 1

                                conn.execute(
                                    "UPDATE media_items SET face_scan_status = 1, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                    (model_ver, mtime, media_id),
                                )
                                uncommitted += 1
                        except Exception as exc:
                            with DB_WRITE_LOCK:
                                conn.execute(
                                    "UPDATE media_items SET face_scan_status = 3, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                    (model_ver, mtime, media_id),
                                )
                                uncommitted += 1
                            with self._lock:
                                self.last_error = f"Skipped {row['file_name']}: {exc}"

                        processed += 1
                        pending_total = max(0, pending_total - 1)
                        if uncommitted >= 16:
                            with DB_WRITE_LOCK:
                                conn.commit()
                            uncommitted = 0

                        elapsed = max(0.5, time.monotonic() - start_t)
                        pps = processed / elapsed
                        eta = _format_eta(pending_total, pps)
                        with self._lock:
                            self.processed = processed
                            self.faces_found = total_new_faces
                            self.photos_per_sec = pps
                            self.eta_text = eta
                            self.message = f"Scanning {row['file_name']}"

                    # Flush any remaining batch commits safely
                    if uncommitted > 0:
                        with DB_WRITE_LOCK:
                            conn.commit()
                        uncommitted = 0

                    # Cancel unused prefetched futures if stopped mid-batch
                    for fut in futures.values():
                        fut.cancel()

                    # Skip slow mid-scan incremental clustering during bulk scans (> 200 items);
                    # final recluster_all() runs cleanly once at the end.
                    if batch_new_ids and not self._stop_event.is_set() and not bulk_scan_mode:
                        with DB_WRITE_LOCK:
                            assign_new_faces_incremental(conn, batch_new_ids, s["strictness"], model_ver, cache=inc_cache)
            finally:
                prefetch_pool.shutdown(wait=False, cancel_futures=True)
                writer_pool.shutdown(wait=True)

            if total_new_faces > 0 and not self._stop_event.is_set():
                with self._lock:
                    self.phase = "grouping"
                    self.message = "Clustering faces..."
                with DB_WRITE_LOCK:
                    recluster_all(conn, get_settings(conn)["strictness"], model_ver)

            with self._lock:
                self.phase = "paused" if self._stop_event.is_set() else "idle"
                self.message = "Paused" if self._stop_event.is_set() else "Up to date"
                self.eta_text = None
        except Exception as exc:
            with self._lock:
                self.phase = "error"
                self.last_error = str(exc)
                self.message = f"Scan failed: {exc}"
        finally:
            conn.close()
            with self._lock:
                self.running = False


scanner = ScanController()


def _format_eta(remaining: int, pps: float) -> Optional[str]:
    if remaining <= 0 or pps <= 0.05:
        return None
    secs = max(1, int(remaining / pps))
    if secs < 60:
        return f"~{secs}s left"
    if secs < 3600:
        return f"~{secs // 60}m {secs % 60}s left"
    return f"~{secs // 3600}h {(secs % 3600) // 60}m left"


def _save_thumb(media_id: int, img_bgr) -> None:
    h, w = img_bgr.shape[:2]
    target = 360
    if max(w, h) > target:
        sc = target / float(max(w, h))
        t = cv2.resize(img_bgr, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    else:
        t = img_bgr
    cv2.imwrite(str(THUMBS_DIR / f"{media_id}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 84])


def _is_clutter_path(path: Path) -> bool:
    low = str(path).lower()
    return any(k in low for k in CLUTTER_KEYWORDS)


def index_folder_files(folder_id: int, folder_path: Path) -> int:
    with DB_WRITE_LOCK:
        return _index_folder_files_impl(folder_id, folder_path)


def _read_exif_date_ms(fpath: Path, fallback_mtime_sec: float) -> int:
    """Extract real camera EXIF DateTimeOriginal/Digitized/DateTime, falling back to mtime."""
    try:
        from PIL import Image

        with Image.open(str(fpath)) as img:
            exif = img.getexif()
            if exif:
                raw = None
                try:
                    ifd = exif.get_ifd(0x8769)
                    if ifd:
                        raw = ifd.get(36867) or ifd.get(36868)
                except Exception:
                    pass
                if not raw:
                    raw = exif.get(36867) or exif.get(36868) or exif.get(306)
                if raw:
                    s = str(raw).strip().replace("\x00", "")
                    if len(s) >= 19:
                        dt = datetime.strptime(s[:19], "%Y:%m:%d %H:%M:%S")
                        if 1995 <= dt.year <= 2035:
                            return int(dt.timestamp() * 1000)
    except Exception:
        pass
    return int(fallback_mtime_sec * 1000)


def _index_folder_files_impl(folder_id: int, folder_path: Path) -> int:
    conn = connect()
    added = 0
    try:
        for root, _, files in os.walk(folder_path):
            for fname in files:
                fpath = Path(root) / fname
                ext = fpath.suffix.lower()
                if ext not in ALL_EXTS:
                    continue
                try:
                    stat = fpath.stat()
                except OSError:
                    continue
                is_video = 1 if ext in VIDEO_EXTS else 0
                album_name = fpath.parent.name or folder_path.name
                existing = conn.execute("SELECT media_id, mtime_sec FROM media_items WHERE path = ?", (str(fpath),)).fetchone()
                if existing is None:
                    date_ms = int(stat.st_mtime * 1000) if is_video else _read_exif_date_ms(fpath, stat.st_mtime)
                    clutter = 1 if _is_clutter_path(fpath) else 0
                    conn.execute(
                        """
                        INSERT INTO media_items (
                            folder_id, path, file_name, album_name, is_video,
                            size_bytes, date_taken_ms, mtime_sec, is_clutter,
                            face_scan_status, face_scan_model_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)
                        """,
                        (folder_id, str(fpath), fname, album_name, is_video, stat.st_size, date_ms, stat.st_mtime, clutter),
                    )
                    added += 1
                elif stat.st_mtime > float(existing["mtime_sec"]) + 1.0:
                    date_ms = int(stat.st_mtime * 1000) if is_video else _read_exif_date_ms(fpath, stat.st_mtime)
                    conn.execute(
                        "UPDATE media_items SET size_bytes=?, mtime_sec=?, date_taken_ms=?, dhash=NULL, sharpness=NULL, face_scan_status=0, face_scan_model_version=0 WHERE media_id=?",
                        (stat.st_size, stat.st_mtime, date_ms, existing["media_id"]),
                    )
        conn.commit()
    finally:
        conn.close()
    return added


# --- Pydantic Models ---
class FolderIn(BaseModel):
    path: str
    label: Optional[str] = None


class RenameIn(BaseModel):
    name: Optional[str] = None


class MergeIn(BaseModel):
    source_ids: List[int]
    target_id: int


class RejectIn(BaseModel):
    face_ids: List[int]
    person_id: int
    suggest_similar: bool = True


class UndoIn(BaseModel):
    snapshot: dict[str, Any]


class CoverIn(BaseModel):
    face_id: Optional[int] = None
    media_id: Optional[int] = None


class ReassignIn(BaseModel):
    face_id: int
    previous_person_id: Optional[int] = None
    target_person_id: Optional[int] = None
    new_name: Optional[str] = None


class SplitIn(BaseModel):
    face_ids: List[int]
    old_person_id: Optional[int] = None
    new_name: Optional[str] = None


class IgnoreIn(BaseModel):
    face_ids: List[int]


class PairRejectIn(BaseModel):
    person_a: int
    person_b: int


class ScanStartIn(BaseModel):
    recognizer_profile: Optional[str] = None
    model_mode: Optional[str] = None
    flip_tta: Optional[bool] = None
    include_videos: Optional[bool] = None


class TrashIn(BaseModel):
    media_ids: List[int]


class SettingsIn(BaseModel):
    strictness: Optional[str] = None
    model_mode: Optional[str] = None
    recognizer_profile: Optional[str] = None
    flip_tta: Optional[bool] = None
    include_videos: Optional[bool] = None
    skip_clutter: Optional[bool] = None
    hide_single: Optional[bool] = None
    hide_clutter_timeline: Optional[bool] = None
    theme: Optional[str] = None


# --- Routes ---
@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/overview")
def api_overview():
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        total = conn.execute("SELECT COUNT(*) FROM media_items").fetchone()[0]
        scanned = conn.execute(
            "SELECT COUNT(*) FROM media_items WHERE face_scan_status = 1 AND face_scan_model_version = ?",
            (model_ver,),
        ).fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM media_items WHERE face_scan_status = 0 OR (face_scan_status = 1 AND face_scan_model_version != ?)",
            (model_ver,),
        ).fetchone()[0]
        errors = conn.execute("SELECT COUNT(*) FROM media_items WHERE face_scan_status = 3").fetchone()[0]
        faces_count = conn.execute(
            "SELECT COUNT(*) FROM faces WHERE is_ignored = 0 AND model_version = ?",
            (model_ver,),
        ).fetchone()[0]
        people_count = conn.execute(
            """
            SELECT COUNT(DISTINCT p.person_id) FROM persons p
            INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0 AND f.model_version = ?
            WHERE p.is_hidden = 0
            """,
            (model_ver,),
        ).fetchone()[0]
        folders = [dict(r) for r in conn.execute("SELECT * FROM folders ORDER BY added_at_ms DESC").fetchall()]
        return {
            "settings": s,
            "profiles": RECOGNIZER_PROFILES,
            "models_dir": active_models_dir(),
            "progress": {
                "total": total,
                "scanned": scanned,
                "pending": pending,
                "errors": errors,
                "faces": faces_count,
                "people": people_count,
            },
            "scan": scanner.status(),
            "folders": folders,
        }
    finally:
        conn.close()


@app.post("/api/folders/pick")
def api_pick_folder():
    try:
        # Run tkinter in an isolated subprocess so Tcl never crashes or leaks inside FastAPI threads
        script = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r=tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "p=filedialog.askdirectory(title='Select photo/video folder (Read-Only)'); "
            "r.destroy(); print(p or '', end='')"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=180)
        chosen = (proc.stdout or "").strip()
        if not chosen:
            return {"cancelled": True, "path": None}
        return {"cancelled": False, "path": os.path.normpath(chosen)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Folder picker failed: {exc}")


@app.post("/api/folders")
def api_add_folder(payload: FolderIn):
    p = Path(payload.path.strip()).expanduser()
    if not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder does not exist: {p}")
    norm = str(p.resolve())
    label = (payload.label or p.name or norm).strip()
    conn = connect()
    try:
        existing = conn.execute("SELECT folder_id FROM folders WHERE path = ?", (norm,)).fetchone()
        if existing:
            folder_id = int(existing["folder_id"])
        else:
            cur = conn.execute(
                "INSERT INTO folders (path, label, added_at_ms) VALUES (?, ?, ?)",
                (norm, label, now_ms()),
            )
            folder_id = int(cur.lastrowid)
            conn.commit()
    finally:
        conn.close()
    added = index_folder_files(folder_id, Path(norm))
    return {"folder_id": folder_id, "path": norm, "added_items": added}


_CLEANUP_CACHE_LOCK = threading.Lock()
_cleanup_cache: dict[str, Any] = {"key": None, "groups": []}


def _invalidate_cleanup_cache() -> None:
    with _CLEANUP_CACHE_LOCK:
        _cleanup_cache["key"] = None
        _cleanup_cache["groups"] = []


@app.delete("/api/folders/{folder_id}")
def api_remove_folder(folder_id: int):
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before removing a folder.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            conn.execute("DELETE FROM folders WHERE folder_id = ?", (folder_id,))
            delete_empty_unnamed_persons(conn)
            conn.commit()
            _invalidate_cleanup_cache()
            invalidate_vector_lab_cache()
            return {"ok": True}
        finally:
            conn.close()


@app.post("/api/folders/refresh")
def api_refresh_folders():
    conn = connect()
    try:
        rows = conn.execute("SELECT folder_id, path FROM folders").fetchall()
    finally:
        conn.close()
    total_added = 0
    for r in rows:
        p = Path(r["path"])
        if p.is_dir():
            total_added += index_folder_files(int(r["folder_id"]), p)
    return {"added_items": total_added}


@app.post("/api/scan/start")
def api_scan_start(payload: Optional[ScanStartIn] = None):
    if scanner.status()["running"]:
        return {"started": False, "added_items": 0, "scan": scanner.status()}
    if payload is not None:
        with DB_WRITE_LOCK:
            conn = connect()
            try:
                prev = get_settings(conn)
                if payload.recognizer_profile in RECOGNIZER_PROFILES:
                    set_setting(conn, "recognizer_profile", payload.recognizer_profile)
                if payload.model_mode in ("extreme", "balanced"):
                    set_setting(conn, "model_mode", payload.model_mode)
                if payload.flip_tta is not None:
                    set_setting(conn, "flip_tta", payload.flip_tta)
                if payload.include_videos is not None:
                    if payload.include_videos and not prev["include_videos"]:
                        conn.execute("UPDATE media_items SET face_scan_status = 0 WHERE face_scan_status = 2 AND is_video = 1")
                        conn.commit()
                    set_setting(conn, "include_videos", payload.include_videos)
            finally:
                conn.close()
    started = scanner.start(auto_refresh=True)
    return {"started": started, "added_items": 0, "scan": scanner.status()}


@app.post("/api/scan/pause")
def api_scan_pause():
    scanner.pause()
    return {"scan": scanner.status()}


@app.post("/api/scan/rescan")
def api_scan_rescan():
    stopped = scanner.pause_and_wait(timeout=15.0)
    if not stopped:
        raise HTTPException(status_code=409, detail="Active scan did not stop in time; please try again.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            conn.execute("UPDATE media_items SET face_scan_status = 0, face_scan_model_version = 0")
            conn.commit()
        finally:
            conn.close()
    _invalidate_cleanup_cache()
    scanner.start(auto_refresh=True)
    return {"ok": True}


@app.post("/api/scan/retry-zero-faces")
def api_scan_retry_zero_faces(score_thresh: float = Query(default=0.38, ge=0.20, le=0.60)):
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="A scan is already running. Please wait or pause first.")
    started = scanner.start_retry_zero_faces(score_thresh=score_thresh)
    return {"started": started, "score_thresh": score_thresh, "scan": scanner.status()}


@app.post("/api/recluster")
def api_recluster():
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before re-clustering.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            s = get_settings(conn)
            recluster_all(conn, s["strictness"], active_model_version(s["recognizer_profile"]))
            invalidate_vector_lab_cache()
            return {"ok": True, "strictness": s["strictness"]}
        finally:
            conn.close()


@app.post("/api/settings")
def api_update_settings(payload: SettingsIn):
    valid_strictness = {"strict", "balanced", "broad"}
    valid_model_modes = {"extreme", "balanced"}
    valid_themes = {"dark", "light", "system"}
    if payload.strictness is not None and payload.strictness not in valid_strictness:
        raise HTTPException(status_code=400, detail=f"Invalid strictness: {payload.strictness}")
    if payload.model_mode is not None and payload.model_mode not in valid_model_modes:
        raise HTTPException(status_code=400, detail=f"Invalid model_mode: {payload.model_mode}")
    if payload.recognizer_profile is not None and payload.recognizer_profile not in RECOGNIZER_PROFILES:
        raise HTTPException(status_code=400, detail=f"Invalid recognizer_profile: {payload.recognizer_profile}")
    if payload.theme is not None and payload.theme not in valid_themes:
        raise HTTPException(status_code=400, detail=f"Invalid theme: {payload.theme}")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            prev = get_settings(conn)
            updates = payload.model_dump(exclude_none=True)
            if updates.get("include_videos") is True and not prev["include_videos"]:
                conn.execute("UPDATE media_items SET face_scan_status = 0 WHERE face_scan_status = 2 AND is_video = 1")
            if updates.get("skip_clutter") is False and prev["skip_clutter"]:
                conn.execute("UPDATE media_items SET face_scan_status = 0 WHERE face_scan_status = 2 AND is_clutter = 1")
            for k, v in updates.items():
                set_setting(conn, k, v)
            return get_settings(conn)
        finally:
            conn.close()


@app.get("/api/media")
def api_media(
    album: Optional[str] = None,
    favorite: Optional[bool] = None,
    video: Optional[bool] = None,
    no_faces: Optional[bool] = None,
    hide_clutter: bool = False,
    q: Optional[str] = None,
    person_ids: Optional[str] = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=1000),
):
    conn = connect()
    try:
        clauses = []
        params: list[Any] = []
        if album:
            clauses.append("m.album_name = ?")
            params.append(album)
        if favorite is True:
            clauses.append("m.is_favorite = 1")
        if video is True:
            clauses.append("m.is_video = 1")
        if hide_clutter:
            clauses.append("m.is_clutter = 0")
        model_ver = active_model_version(get_settings(conn)["recognizer_profile"])
        if no_faces is True:
            clauses.append(
                "m.face_scan_status = 1 AND m.is_video = 0 AND NOT EXISTS ("
                "SELECT 1 FROM faces fn WHERE fn.media_id = m.media_id AND fn.is_ignored = 0 AND fn.model_version = ?)"
            )
            params.append(model_ver)
        if person_ids:
            parsed_pids = sorted({int(x.strip()) for x in person_ids.split(",") if x.strip().isdigit()})
            for pid in parsed_pids:
                clauses.append(
                    "EXISTS (SELECT 1 FROM faces fp WHERE fp.media_id = m.media_id AND fp.is_ignored = 0 AND fp.model_version = ? AND fp.person_id = ?)"
                )
                params.extend([model_ver, pid])
        if q:
            like = f"%{q.strip()}%"
            clauses.append(
                "(m.file_name LIKE ? OR m.album_name LIKE ? OR EXISTS ("
                "SELECT 1 FROM faces fx INNER JOIN persons px ON px.person_id = fx.person_id "
                "WHERE fx.media_id = m.media_id AND fx.is_ignored = 0 AND fx.model_version = ? AND px.name LIKE ?))"
            )
            params.extend([like, like, model_ver, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = conn.execute(f"SELECT COUNT(*) FROM media_items m {where}", params).fetchone()[0]
        sql = f"""
            SELECT m.*,
                   (SELECT COUNT(*) FROM faces f WHERE f.media_id = m.media_id AND f.is_ignored = 0 AND f.model_version = ?) AS face_count
            FROM media_items m
            {where}
            ORDER BY m.date_taken_ms DESC, m.media_id DESC
            LIMIT ? OFFSET ?
        """
        rows = conn.execute(sql, [model_ver, *params, limit, offset]).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "media_id": r["media_id"],
                    "file_name": r["file_name"],
                    "album_name": r["album_name"],
                    "path": r["path"],
                    "is_video": bool(r["is_video"]),
                    "duration_ms": r["duration_ms"],
                    "width": r["width"],
                    "height": r["height"],
                    "size_bytes": r["size_bytes"],
                    "date_label": _format_date_label(r["date_taken_ms"]),
                    "is_favorite": bool(r["is_favorite"]),
                    "is_clutter": bool(r["is_clutter"]),
                    "face_count": r["face_count"],
                    "face_scan_status": r["face_scan_status"],
                }
            )
        return {
            "items": out,
            "total": total,
            "offset": offset,
            "has_more": (offset + len(out)) < total,
        }
    finally:
        conn.close()


@app.post("/api/media/{media_id}/favorite")
def api_toggle_favorite(media_id: int):
    conn = connect()
    try:
        row = conn.execute("SELECT is_favorite FROM media_items WHERE media_id = ?", (media_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Media not found")
        nxt = 0 if row["is_favorite"] else 1
        conn.execute("UPDATE media_items SET is_favorite = ? WHERE media_id = ?", (nxt, media_id))
        conn.commit()
        return {"media_id": media_id, "is_favorite": bool(nxt)}
    finally:
        conn.close()


@app.get("/api/media/{media_id}/faces")
def api_media_faces(media_id: int):
    conn = connect()
    try:
        model_ver = active_model_version(get_settings(conn)["recognizer_profile"])
        rows = conn.execute(
            """
            SELECT f.face_id, f.media_id, f.left_norm, f.top_norm, f.right_norm, f.bottom_norm,
                   f.det_score, f.quality_score, f.person_id, f.assignment_source,
                   f.video_timestamp_ms, p.name AS person_name
            FROM faces f
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.media_id = ? AND f.is_ignored = 0 AND f.model_version = ?
            ORDER BY f.video_timestamp_ms ASC, f.left_norm ASC
            """,
            (media_id, model_ver),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/api/albums")
def api_albums():
    conn = connect()
    try:
        rows = conn.execute(
            """
            SELECT album_name,
                   COUNT(*) AS item_count,
                   (SELECT m2.media_id FROM media_items m2 WHERE m2.album_name = media_items.album_name ORDER BY m2.date_taken_ms DESC LIMIT 1) AS cover_id,
                   MAX(date_taken_ms) AS latest_ms
            FROM media_items
            GROUP BY album_name
            ORDER BY latest_ms DESC
            """
        ).fetchall()
        favs = conn.execute("SELECT COUNT(*) FROM media_items WHERE is_favorite = 1").fetchone()[0]
        vids = conn.execute("SELECT COUNT(*) FROM media_items WHERE is_video = 1").fetchone()[0]
        model_ver = active_model_version(get_settings(conn)["recognizer_profile"])
        no_faces = conn.execute(
            """
            SELECT COUNT(*) FROM media_items m
            WHERE m.face_scan_status = 1
              AND m.is_video = 0
              AND NOT EXISTS (
                  SELECT 1 FROM faces f
                  WHERE f.media_id = m.media_id AND f.is_ignored = 0 AND f.model_version = ?
              )
            """,
            (model_ver,),
        ).fetchone()[0]
        return {
            "favorites_count": favs,
            "videos_count": vids,
            "no_faces_count": no_faces,
            "albums": [dict(r) for r in rows],
        }
    finally:
        conn.close()


@app.get("/api/people")
def api_people(
    hide_single: bool = False,
    include_hidden: bool = False,
    sort: str = "photos",
    q: Optional[str] = None,
):
    conn = connect()
    try:
        model_ver = active_model_version(get_settings(conn)["recognizer_profile"])
        min_count = 2 if hide_single else 1
        order_sql = {
            "name": "p.is_pinned DESC, (p.name IS NULL) ASC, LOWER(COALESCE(p.name, '')) ASC, photo_count DESC",
            "photos": "p.is_pinned DESC, (p.name IS NOT NULL) DESC, photo_count DESC",
        }.get(sort, "p.is_pinned DESC, (p.name IS NOT NULL) DESC, photo_count DESC")
        hidden_sql = "" if include_hidden else "WHERE p.is_hidden = 0"
        rows = conn.execute(
            f"""
            SELECT p.person_id, p.name, p.is_hidden, p.is_pinned,
                   COUNT(DISTINCT f.media_id) AS photo_count,
                   COALESCE(
                       (SELECT f2.face_id FROM faces f2 WHERE f2.face_id = p.cover_face_id AND f2.person_id = p.person_id AND f2.is_ignored = 0 AND f2.model_version = ? LIMIT 1),
                       (SELECT f3.face_id FROM faces f3 WHERE f3.person_id = p.person_id AND f3.is_ignored = 0 AND f3.model_version = ? ORDER BY f3.quality_score DESC LIMIT 1)
                   ) AS cover_face_id
            FROM persons p
            INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0 AND f.model_version = ?
            {hidden_sql}
            GROUP BY p.person_id
            HAVING photo_count >= ? OR p.name IS NOT NULL
            ORDER BY {order_sql}
            """,
            (model_ver, model_ver, model_ver, min_count),
        ).fetchall()
        out = [dict(r) for r in rows]
        if q:
            ql = q.strip().lower()
            out = [p for p in out if (p["name"] or "unnamed").lower().find(ql) >= 0]
        return out
    finally:
        conn.close()


@app.get("/api/people/single-review")
def api_single_review():
    conn = connect()
    try:
        model_ver = active_model_version(get_settings(conn)["recognizer_profile"])
        rows = conn.execute(
            """
            SELECT p.person_id, p.name, COUNT(DISTINCT f.media_id) AS photo_count,
                   MAX(f.face_id) AS cover_face_id
            FROM persons p
            INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0 AND f.model_version = ?
            WHERE p.is_hidden = 0 AND p.name IS NULL
            GROUP BY p.person_id
            HAVING photo_count = 1
            ORDER BY p.created_at_ms DESC
            LIMIT 120
            """,
            (model_ver,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/api/people/same-photo-review")
def api_same_photo_review():
    conn = connect()
    try:
        s = get_settings(conn)
        return get_same_photo_duplicates(conn, active_model_version(s["recognizer_profile"]))
    finally:
        conn.close()


@app.post("/api/faces/confirm")
def api_confirm_faces(payload: IgnoreIn):
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="No faces specified")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            for fid in payload.face_ids:
                conn.execute(
                    "UPDATE faces SET assignment_source = 1 WHERE face_id = ? AND person_id IS NOT NULL",
                    (fid,),
                )
            conn.commit()
            return {"ok": True, "count": len(payload.face_ids)}
        finally:
            conn.close()


@app.get("/api/people/pair-review")
def api_pair_review():
    conn = connect()
    try:
        s = get_settings(conn)
        return get_smart_pair_suggestions(
            conn, s["strictness"], active_model_version(s["recognizer_profile"]), limit=20
        )
    finally:
        conn.close()


@app.post("/api/people/pair-reject")
def api_pair_reject(payload: PairRejectIn):
    if int(payload.person_a) == int(payload.person_b):
        raise HTTPException(status_code=400, detail="Cannot reject a person against themselves.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            a_ok = conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (payload.person_a,)).fetchone()
            b_ok = conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (payload.person_b,)).fetchone()
            if not a_ok or not b_ok:
                raise HTTPException(status_code=404, detail="One or both persons not found.")
            reject_cluster_pair(conn, payload.person_a, payload.person_b)
            invalidate_vector_lab_cache()
            return {"ok": True}
        finally:
            conn.close()


@app.get("/api/people/{person_id}")
def api_person_detail(person_id: int):
    conn = connect()
    try:
        p = conn.execute("SELECT * FROM persons WHERE person_id = ?", (person_id,)).fetchone()
        if not p:
            raise HTTPException(status_code=404, detail="Person not found")
        model_ver = active_model_version(get_settings(conn)["recognizer_profile"])
        rows = conn.execute(
            """
            SELECT m.*,
                   f.face_id, f.video_timestamp_ms, f.quality_score, f.assignment_source
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            WHERE f.person_id = ? AND f.is_ignored = 0 AND f.model_version = ?
            GROUP BY m.media_id
            ORDER BY m.date_taken_ms DESC
            """,
            (person_id, model_ver),
        ).fetchall()
        items = []
        for r in rows:
            items.append(
                {
                    "media_id": r["media_id"],
                    "file_name": r["file_name"],
                    "album_name": r["album_name"],
                    "is_video": bool(r["is_video"]),
                    "duration_ms": r["duration_ms"],
                    "date_label": _format_date_label(r["date_taken_ms"]),
                    "is_favorite": bool(r["is_favorite"]),
                    "face_id": r["face_id"],
                    "video_timestamp_ms": r["video_timestamp_ms"],
                    "assignment_source": r["assignment_source"],
                }
            )
        return {"person": dict(p), "media": items}
    finally:
        conn.close()


@app.post("/api/people/{person_id}/rename")
def api_rename_person(person_id: int, payload: RenameIn):
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            exists = conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (person_id,)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail="Person not found")
            clean = payload.name.strip() if payload.name else None
            if clean == "":
                clean = None
            conn.execute("UPDATE persons SET name = ? WHERE person_id = ?", (clean, person_id))
            conn.commit()
            invalidate_vector_lab_cache()
            return {"ok": True, "name": clean}
        finally:
            conn.close()


@app.post("/api/people/{person_id}/pin")
def api_pin_person(person_id: int):
    conn = connect()
    try:
        row = conn.execute("SELECT is_pinned FROM persons WHERE person_id = ?", (person_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Person not found")
        nxt = 0 if row["is_pinned"] else 1
        conn.execute("UPDATE persons SET is_pinned = ? WHERE person_id = ?", (nxt, person_id))
        conn.commit()
        return {"is_pinned": bool(nxt)}
    finally:
        conn.close()


@app.post("/api/people/{person_id}/hide")
def api_hide_person(person_id: int):
    conn = connect()
    try:
        row = conn.execute("SELECT is_hidden FROM persons WHERE person_id = ?", (person_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Person not found")
        nxt = 0 if row["is_hidden"] else 1
        conn.execute("UPDATE persons SET is_hidden = ? WHERE person_id = ?", (nxt, person_id))
        conn.commit()
        return {"is_hidden": bool(nxt)}
    finally:
        conn.close()


@app.post("/api/people/{person_id}/cover")
def api_set_cover(person_id: int, payload: CoverIn):
    conn = connect()
    try:
        fid = payload.face_id
        if fid is not None:
            valid = conn.execute(
                "SELECT face_id FROM faces WHERE face_id = ? AND person_id = ? AND is_ignored = 0 LIMIT 1",
                (fid, person_id),
            ).fetchone()
            fid = int(valid["face_id"]) if valid else None
        elif payload.media_id is not None:
            row = conn.execute(
                "SELECT face_id FROM faces WHERE media_id = ? AND person_id = ? AND is_ignored = 0 LIMIT 1",
                (payload.media_id, person_id),
            ).fetchone()
            fid = int(row["face_id"]) if row else None
        if fid is None:
            raise HTTPException(status_code=404, detail="Face not found for person")
        conn.execute("UPDATE persons SET cover_face_id = ? WHERE person_id = ?", (fid, person_id))
        conn.commit()
        invalidate_vector_lab_cache()
        return {"ok": True, "cover_face_id": fid}
    finally:
        conn.close()


@app.post("/api/faces/reassign")
def api_reassign_face(payload: ReassignIn):
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            face_row = conn.execute("SELECT 1 FROM faces WHERE face_id = ?", (payload.face_id,)).fetchone()
            if not face_row:
                raise HTTPException(status_code=404, detail="Face not found")
            target_id = payload.target_person_id
            if target_id is not None:
                if not conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (target_id,)).fetchone():
                    raise HTTPException(status_code=404, detail="Target person not found")
            else:
                clean = payload.new_name.strip() if payload.new_name else None
                cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (?, ?)", (clean or None, now_ms()))
                target_id = int(cur.lastrowid)
            if payload.previous_person_id is not None and payload.previous_person_id != target_id:
                conn.execute(
                    "INSERT OR IGNORE INTO negative_constraints (face_id, blocked_person_id) VALUES (?, ?)",
                    (payload.face_id, payload.previous_person_id),
                )
            conn.execute("UPDATE faces SET person_id = ?, assignment_source = 1 WHERE face_id = ?", (target_id, payload.face_id))
            delete_empty_unnamed_persons(conn)
            conn.commit()
            invalidate_vector_lab_cache()
            return {"ok": True, "person_id": target_id}
        finally:
            conn.close()


@app.post("/api/faces/split")
def api_split_faces(payload: SplitIn):
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="No faces specified")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            clean = payload.new_name.strip() if payload.new_name else None
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (?, ?)", (clean or None, now_ms()))
            new_pid = int(cur.lastrowid)
            for fid in payload.face_ids:
                if payload.old_person_id is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO negative_constraints (face_id, blocked_person_id) VALUES (?, ?)",
                        (fid, payload.old_person_id),
                    )
                conn.execute("UPDATE faces SET person_id = ?, assignment_source = 1 WHERE face_id = ?", (new_pid, fid))
            delete_empty_unnamed_persons(conn)
            conn.commit()
            return {"ok": True, "person_id": new_pid, "count": len(payload.face_ids)}
        finally:
            conn.close()


@app.post("/api/faces/ignore")
def api_ignore_faces(payload: IgnoreIn):
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="No faces specified")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            for fid in payload.face_ids:
                conn.execute(
                    "UPDATE faces SET is_ignored = 1, person_id = NULL WHERE face_id = ?",
                    (fid,),
                )
            delete_empty_unnamed_persons(conn)
            conn.commit()
            return {"ok": True, "count": len(payload.face_ids)}
        finally:
            conn.close()


@app.post("/api/media/{media_id}/reveal")
def api_reveal_media(media_id: int):
    conn = connect()
    try:
        row = conn.execute("SELECT path FROM media_items WHERE media_id = ?", (media_id,)).fetchone()
    finally:
        conn.close()
    if not row or not os.path.isfile(row["path"]):
        raise HTTPException(status_code=404, detail="File not found")
    try:
        subprocess.Popen(["explorer", "/select,", os.path.normpath(row["path"])])
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


def _move_to_recycle_bin(path: str) -> None:
    """Safely send a file to the Windows Recycle Bin (never permanently deletes)."""
    norm = os.path.normpath(path)
    if sys.platform != "win32":
        raise RuntimeError("Recycle Bin move is only supported on Windows.")
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", wintypes.WORD),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    op = SHFILEOPSTRUCTW()
    op.wFunc = FO_DELETE
    op.pFrom = norm + "\0\0"
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc != 0 or op.fAnyOperationsAborted:
        raise RuntimeError(f"SHFileOperationW failed (code={rc})")


@app.post("/api/media/trash")
def api_trash_media(payload: TrashIn):
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before moving files to Recycle Bin.")
    if not payload.media_ids:
        raise HTTPException(status_code=400, detail="No media IDs specified")
    trashed = 0
    errors: list[str] = []
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            for mid in sorted({int(x) for x in payload.media_ids}):
                row = conn.execute("SELECT path FROM media_items WHERE media_id = ?", (mid,)).fetchone()
                if not row:
                    continue
                fpath = row["path"]
                if os.path.isfile(fpath):
                    try:
                        _move_to_recycle_bin(fpath)
                    except Exception as exc:
                        errors.append(f"{os.path.basename(fpath)}: {exc}")
                        continue
                face_ids = [int(r["face_id"]) for r in conn.execute("SELECT face_id FROM faces WHERE media_id = ?", (mid,)).fetchall()]
                conn.execute("DELETE FROM media_items WHERE media_id = ?", (mid,))
                tp = THUMBS_DIR / f"{mid}.jpg"
                if tp.is_file():
                    try:
                        tp.unlink()
                    except OSError:
                        pass
                for fid in face_ids:
                    cp = FACE_CROPS_DIR / f"{fid}.jpg"
                    if cp.is_file():
                        try:
                            cp.unlink()
                        except OSError:
                            pass
                trashed += 1
            delete_empty_unnamed_persons(conn)
            conn.commit()
            invalidate_vector_lab_cache()
        finally:
            conn.close()
    if trashed > 0:
        _invalidate_cleanup_cache()
    return {"ok": len(errors) == 0, "trashed": trashed, "errors": errors}


_LAST_MERGE_SNAPSHOT: Optional[dict[str, Any]] = None


class PairActionItem(BaseModel):
    person_a: int
    person_b: int


class BulkPairActionIn(BaseModel):
    action: str  # "merge" | "reject"
    pairs: List[PairActionItem]


def _capture_merge_snapshot(conn: sqlite3.Connection, person_ids: list[int], model_ver: int) -> dict[str, Any]:
    pids = sorted({int(x) for x in person_ids})
    if not pids:
        return {"persons": [], "faces": [], "pairs": []}
    ph = ",".join("?" for _ in pids)
    persons = [
        dict(r)
        for r in conn.execute(
            f"SELECT person_id, name, is_hidden, is_pinned, cover_face_id, created_at_ms FROM persons WHERE person_id IN ({ph})",
            pids,
        ).fetchall()
    ]
    # Capture ALL faces across ALL model versions so undo never leaves inactive-model faces merged
    faces = [
        (int(r["face_id"]), int(r["person_id"]), int(r["assignment_source"]))
        for r in conn.execute(
            f"SELECT face_id, person_id, assignment_source FROM faces WHERE person_id IN ({ph})",
            pids,
        ).fetchall()
    ]
    return {"persons": persons, "faces": faces, "pairs": []}


def _append_pulled_to_snapshot(snap: dict[str, Any], pulled_states: list[dict[str, Any]]) -> None:
    seen_pids = {int(p["person_id"]) for p in snap["persons"]}
    seen_fids = {int(f[0]) for f in snap["faces"]}
    for ps in pulled_states:
        p = ps.get("person")
        if p and int(p["person_id"]) not in seen_pids:
            snap["persons"].append(p)
            seen_pids.add(int(p["person_id"]))
        fid = int(ps["face_id"])
        if fid not in seen_fids:
            snap["faces"].append((fid, int(ps["person_id"]), int(ps["assignment_source"])))
            seen_fids.add(fid)


@app.post("/api/people/merge")
def api_merge_people(payload: MergeIn):
    global _LAST_MERGE_SNAPSHOT
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before merging people.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            if not conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (payload.target_id,)).fetchone():
                raise HTTPException(status_code=404, detail="Target person not found")
            valid_sources = [
                int(sid) for sid in payload.source_ids
                if int(sid) != int(payload.target_id)
                and conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (int(sid),)).fetchone()
            ]
            if not valid_sources:
                raise HTTPException(status_code=404, detail="No valid source persons found to merge")
            s = get_settings(conn)
            mv = active_model_version(s["recognizer_profile"])
            snap = _capture_merge_snapshot(conn, [*valid_sources, payload.target_id], mv)
            snap["pairs"] = [(min(sid, int(payload.target_id)), max(sid, int(payload.target_id))) for sid in valid_sources]
            res = merge_persons(conn, valid_sources, payload.target_id, s["strictness"], mv)
            _append_pulled_to_snapshot(snap, res.pop("pulled_states", []))
            _LAST_MERGE_SNAPSHOT = snap
            invalidate_vector_lab_cache()
            res["undo_available"] = True
            return res
        finally:
            conn.close()


@app.post("/api/people/bulk-pair-action")
def api_bulk_pair_action(payload: BulkPairActionIn):
    global _LAST_MERGE_SNAPSHOT
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before editing people.")
    if payload.action not in ("merge", "reject"):
        raise HTTPException(status_code=400, detail="action must be 'merge' or 'reject'")
    if not payload.pairs:
        return {"ok": True, "processed": 0, "undo_available": _LAST_MERGE_SNAPSHOT is not None}

    with DB_WRITE_LOCK:
        conn = connect()
        try:
            s = get_settings(conn)
            mv = active_model_version(s["recognizer_profile"])
            if payload.action == "reject":
                cnt = 0
                for item in payload.pairs:
                    if int(item.person_a) == int(item.person_b):
                        continue
                    reject_cluster_pair(conn, int(item.person_a), int(item.person_b))
                    cnt += 1
                invalidate_vector_lab_cache()
                return {"ok": True, "processed": cnt, "undo_available": _LAST_MERGE_SNAPSHOT is not None}

            # Bulk merge safely with transitive Union-Find (always preferring named -> larger root!)
            involved = sorted({int(x) for item in payload.pairs for x in (item.person_a, item.person_b)})
            ph = ",".join("?" for _ in involved)
            meta_rows = conn.execute(
                f"""
                SELECT p.person_id, (p.name IS NOT NULL) AS is_named,
                       (SELECT COUNT(*) FROM faces f WHERE f.person_id = p.person_id AND f.is_ignored = 0) AS fcnt
                FROM persons p WHERE p.person_id IN ({ph})
                """,
                involved,
            ).fetchall()
            rank_map = {int(r["person_id"]): (int(r["is_named"]), int(r["fcnt"])) for r in meta_rows}
            snap = _capture_merge_snapshot(conn, involved, mv)
            snap["pairs"] = [(min(int(it.person_a), int(it.person_b)), max(int(it.person_a), int(it.person_b))) for it in payload.pairs if int(it.person_a) != int(it.person_b)]

            parent = {pid: pid for pid in involved}
            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for item in payload.pairs:
                ra, rb = find(int(item.person_a)), find(int(item.person_b))
                if ra != rb:
                    if rank_map.get(rb, (0, 0)) > rank_map.get(ra, (0, 0)):
                        parent[ra] = rb
                    else:
                        parent[rb] = ra

            groups: dict[int, list[int]] = {}
            for pid in involved:
                groups.setdefault(find(pid), []).append(pid)

            merged_pairs = 0
            for root_id, members in groups.items():
                sources = [m for m in members if m != root_id]
                if not sources:
                    continue
                res = merge_persons(conn, sources, root_id, s["strictness"], mv)
                _append_pulled_to_snapshot(snap, res.get("pulled_states", []))
                merged_pairs += len(sources)
            _LAST_MERGE_SNAPSHOT = snap
            invalidate_vector_lab_cache()
            return {"ok": True, "processed": merged_pairs, "undo_available": True}
        finally:
            conn.close()


@app.post("/api/people/undo-merge")
def api_undo_merge():
    global _LAST_MERGE_SNAPSHOT
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before undoing a merge.")
    with DB_WRITE_LOCK:
        snap = _LAST_MERGE_SNAPSHOT
        if not snap or not snap.get("persons"):
            raise HTTPException(status_code=404, detail="No recent merge to undo.")
        conn = connect()
        try:
            for p in snap["persons"]:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO persons (person_id, name, is_hidden, is_pinned, cover_face_id, created_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (p["person_id"], p["name"], p["is_hidden"], p["is_pinned"], p["cover_face_id"], p["created_at_ms"]),
                )
            if snap["faces"]:
                conn.executemany(
                    "UPDATE faces SET person_id = ?, assignment_source = ? WHERE face_id = ?",
                    [(pid, src, fid) for (fid, pid, src) in snap["faces"]],
                )
            for a, b in snap.get("pairs", []):
                conn.execute("INSERT OR IGNORE INTO cluster_rejections (person_a, person_b) VALUES (?, ?)", (a, b))
            conn.commit()
            _LAST_MERGE_SNAPSHOT = None
            invalidate_vector_lab_cache()
            return {"ok": True, "restored_persons": len(snap["persons"]), "restored_faces": len(snap["faces"])}
        finally:
            conn.close()


@app.post("/api/faces/reject")
def api_reject_faces(payload: RejectIn):
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before rejecting faces.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            if not conn.execute("SELECT 1 FROM persons WHERE person_id = ?", (payload.person_id,)).fetchone():
                raise HTTPException(status_code=404, detail="Person not found")
            s = get_settings(conn)
            res = reject_faces_from_person(
                conn,
                payload.face_ids,
                payload.person_id,
                s["strictness"],
                active_model_version(s["recognizer_profile"]),
                payload.suggest_similar,
            )
            invalidate_vector_lab_cache()
            return res
        finally:
            conn.close()


@app.post("/api/faces/undo")
def api_undo_reject(payload: UndoIn):
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before undoing.")
    with DB_WRITE_LOCK:
        conn = connect()
        try:
            undo_rejection(conn, payload.snapshot)
            return {"ok": True}
        finally:
            conn.close()


@app.get("/api/cleanup")
def api_cleanup():
    conn = connect()
    try:
        sig_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(MAX(media_id), 0) AS max_id,
                   COALESCE(SUM(size_bytes), 0) AS sum_sz,
                   ROUND(COALESCE(SUM(sharpness), 0), 1) AS sum_sharp
            FROM media_items
            WHERE is_video = 0 AND dhash IS NOT NULL AND dhash != 0
            """
        ).fetchone()
        cache_key = (
            int(sig_row["cnt"]),
            int(sig_row["max_id"]),
            int(sig_row["sum_sz"]),
            float(sig_row["sum_sharp"]),
        )
        with _CLEANUP_CACHE_LOCK:
            if _cleanup_cache["key"] == cache_key:
                return {"groups": _cleanup_cache["groups"]}

        rows = conn.execute(
            """
            SELECT media_id, file_name, album_name, size_bytes, dhash, sharpness, width, height
            FROM media_items
            WHERE is_video = 0 AND dhash IS NOT NULL AND dhash != 0
            """
        ).fetchall()
    finally:
        conn.close()

    items = [dict(r) for r in rows]
    groups = group_near_duplicates(items, max_distance=6, thumbs_dir=THUMBS_DIR)
    with _CLEANUP_CACHE_LOCK:
        _cleanup_cache["key"] = cache_key
        _cleanup_cache["groups"] = groups
    return {"groups": groups}


@app.get("/api/vector-lab/galaxy")
def api_vector_lab_galaxy(
    min_photos: int = Query(default=5, ge=1, le=500),
    max_people: int = Query(default=250, ge=10, le=600),
    edge_min_sim: Optional[float] = Query(default=None, ge=0.10, le=0.95),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_people_galaxy(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            min_photos=min_photos,
            max_people=max_people,
            edge_min_sim=edge_min_sim,
        )
    finally:
        conn.close()


@app.get("/api/vector-lab/person/{person_id}")
def api_vector_lab_person(
    person_id: int,
    max_faces: int = Query(default=800, ge=20, le=2000),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_person_outliers(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            person_id=person_id,
            max_faces=max_faces,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Person not found")
    finally:
        conn.close()


@app.get("/api/vector-lab/histogram")
def api_vector_lab_histogram():
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_threshold_histogram(conn, model_ver=model_ver, strictness=s["strictness"])
    finally:
        conn.close()


@app.get("/api/vector-lab/duplicates")
def api_vector_lab_duplicates(
    min_photos: int = Query(default=5, ge=1, le=500),
    min_sim: float = Query(default=0.55, ge=0.30, le=0.99),
    limit: int = Query(default=120, ge=10, le=300),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_duplicate_cluster_pairs(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            min_photos=min_photos,
            min_sim=min_sim,
            limit=limit,
        )
    finally:
        conn.close()


@app.get("/api/vector-lab/universe")
def api_vector_lab_universe(
    min_photos: int = Query(default=2, ge=1, le=500),
    max_people: int = Query(default=260, ge=12, le=550),
    layout: str = Query(default="umap"),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_face_universe(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            min_photos=min_photos,
            max_people=max_people,
            layout=layout,
        )
    finally:
        conn.close()


@app.get("/api/vector-lab/universe/island/{person_id}")
def api_vector_lab_universe_island(
    person_id: int,
    max_faces: int = Query(default=240, ge=20, le=500),
    neighbor_faces: int = Query(default=36, ge=0, le=64),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_universe_island(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            person_id=person_id,
            max_faces=max_faces,
            neighbor_faces=neighbor_faces,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Person not found")
    finally:
        conn.close()


@app.get("/api/vector-lab/raw-faces")
def api_vector_lab_raw_faces(
    mode: str = Query(default="raw_pca"),
    max_faces: int = Query(default=750, ge=50, le=2000),
    dim_x: int = Query(default=0, ge=0, le=2048),
    dim_y: int = Query(default=1, ge=0, le=2048),
    dim_z: int = Query(default=2, ge=0, le=2048),
    person_id: Optional[int] = Query(default=None),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_raw_faces_space(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            mode=mode,
            max_faces=max_faces,
            dim_x=dim_x,
            dim_y=dim_y,
            dim_z=dim_z,
            person_id=person_id,
        )
    finally:
        conn.close()


@app.get("/api/vector-lab/face-radar/{face_id}")
def api_vector_lab_face_radar(
    face_id: int,
    limit: int = Query(default=140, ge=24, le=280),
    include_far: bool = Query(default=False),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_face_metric_radar(
            conn,
            model_ver=model_ver,
            strictness=s["strictness"],
            face_id=face_id,
            limit=limit,
            include_far=include_far,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Face not found")
    finally:
        conn.close()


@app.get("/api/photo-universe/cosmos")
def api_photo_universe_cosmos(
    max_photos: int = Query(default=240, ge=40, le=420),
    group_filter: str = Query(default="all"),
    album: str = Query(default=""),
    layout: str = Query(default="umap"),
    year_from: Optional[int] = Query(default=None),
    year_to: Optional[int] = Query(default=None),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_photo_cosmos(
            conn,
            model_ver=model_ver,
            max_photos=max_photos,
            group_filter=group_filter,
            album=album,
            layout=layout,
            year_from=year_from,
            year_to=year_to,
        )
    finally:
        conn.close()


@app.get("/api/photo-universe/radar/{media_id}")
def api_photo_universe_radar(
    media_id: int,
    limit: int = Query(default=120, ge=20, le=220),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return get_photo_metric_radar(
            conn,
            model_ver=model_ver,
            media_id=media_id,
            limit=limit,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Photo has no indexed faces")
    finally:
        conn.close()


@app.get("/api/photo-universe/compare")
def api_photo_universe_compare(
    media_a: int = Query(...),
    media_b: int = Query(...),
):
    conn = connect()
    try:
        s = get_settings(conn)
        model_ver = active_model_version(s["recognizer_profile"])
        return compare_two_photos(conn, model_ver=model_ver, media_a=media_a, media_b=media_b)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    finally:
        conn.close()


@app.post("/api/media/backfill-exif")
def api_backfill_exif():
    """Metadata-only pass: update date_taken_ms from real camera EXIF DateTimeOriginal without rescanning faces."""
    t0 = time.perf_counter()
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT media_id, path, date_taken_ms, mtime_sec FROM media_items WHERE is_video = 0"
        ).fetchall()
    finally:
        conn.close()

    updates: list[tuple[int, int]] = []
    checked = 0
    for r in rows:
        p = Path(r["path"])
        if not p.is_file():
            continue
        checked += 1
        exif_ms = _read_exif_date_ms(p, float(r["mtime_sec"]))
        cur_ms = int(r["date_taken_ms"] or 0)
        if abs(exif_ms - cur_ms) > 60_000 and exif_ms != int(float(r["mtime_sec"]) * 1000):
            updates.append((exif_ms, int(r["media_id"])))

    if updates:
        with DB_WRITE_LOCK:
            conn = connect()
            try:
                conn.executemany("UPDATE media_items SET date_taken_ms = ? WHERE media_id = ?", updates)
                conn.commit()
            finally:
                conn.close()

    return {"checked": checked, "updated": len(updates), "ms": round((time.perf_counter() - t0) * 1000.0, 1)}


@app.get("/api/curation/export")
def api_export_curation():
    """Export durable person names, flags, confirmed/manual assignments & rejections as portable JSON."""
    conn = connect()
    try:
        persons_rows = conn.execute(
            "SELECT person_id, name, is_hidden, is_pinned, cover_face_id FROM persons WHERE name IS NOT NULL OR is_pinned = 1 OR is_hidden = 1"
        ).fetchall()
        persons_out = [
            {
                "name": r["name"],
                "is_hidden": bool(r["is_hidden"]),
                "is_pinned": bool(r["is_pinned"]),
            }
            for r in persons_rows
            if r["name"]
        ]

        face_rows = conn.execute(
            """
            SELECT f.face_id, f.left_norm, f.top_norm, f.right_norm, f.bottom_norm,
                   f.assignment_source, f.is_ignored, f.video_timestamp_ms, f.model_version,
                   p.name AS person_name,
                   m.file_name, m.size_bytes, m.dhash, m.date_taken_ms
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.assignment_source != 0 OR p.name IS NOT NULL OR f.is_ignored = 1
            """
        ).fetchall()

        # Batch-load all negative constraints once to eliminate N+1 SQL queries on large libraries
        blocked_by_face: dict[int, list[str]] = {}
        for br in conn.execute(
            """
            SELECT nc.face_id, p.name
            FROM negative_constraints nc
            INNER JOIN persons p ON p.person_id = nc.blocked_person_id
            WHERE p.name IS NOT NULL
            """
        ).fetchall():
            blocked_by_face.setdefault(int(br["face_id"]), []).append(str(br["name"]))

        labels_out = []
        for fr in face_rows:
            blocked_names = blocked_by_face.get(int(fr["face_id"]), [])
            if not fr["person_name"] and not blocked_names and not fr["is_ignored"] and fr["assignment_source"] == 0:
                continue
            labels_out.append({
                "file_name": fr["file_name"],
                "size_bytes": int(fr["size_bytes"] or 0),
                "dhash": int(fr["dhash"]) if fr["dhash"] is not None else None,
                "date_taken_ms": int(fr["date_taken_ms"] or 0),
                "box": [
                    round(float(fr["left_norm"]), 4),
                    round(float(fr["top_norm"]), 4),
                    round(float(fr["right_norm"]), 4),
                    round(float(fr["bottom_norm"]), 4),
                ],
                "video_timestamp_ms": fr["video_timestamp_ms"],
                "person_name": fr["person_name"],
                "assignment_source": int(fr["assignment_source"]),
                "is_ignored": bool(fr["is_ignored"]),
                "blocked_person_names": blocked_names,
            })

        return {
            "schema_version": 1,
            "exported_at_ms": now_ms(),
            "persons": persons_out,
            "labels": labels_out,
        }
    finally:
        conn.close()


@app.post("/api/curation/import")
def api_import_curation(payload: dict[str, Any]):
    """Restore exported curation JSON onto matching media items (durable match by dhash+size or file_name+size)."""
    if scanner.status()["running"]:
        raise HTTPException(status_code=409, detail="Pause the active scan before importing curation backup.")
    with DB_WRITE_LOCK:
        return _import_curation_impl(payload)


def _import_curation_impl(payload: dict[str, Any]):
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Backup payload must be a JSON object.")
    persons_in = payload.get("persons") or []
    labels_in = payload.get("labels") or []
    if not isinstance(persons_in, list) or not isinstance(labels_in, list):
        raise HTTPException(status_code=400, detail="'persons' and 'labels' must be JSON arrays.")
    for p in persons_in:
        if not isinstance(p, dict):
            raise HTTPException(status_code=400, detail="Each entry in 'persons' must be an object.")
    for lb in labels_in:
        if not isinstance(lb, dict):
            raise HTTPException(status_code=400, detail="Each entry in 'labels' must be an object.")
        if lb.get("size_bytes") is not None:
            try:
                int(lb["size_bytes"])
            except (ValueError, TypeError):
                raise HTTPException(status_code=400, detail="Invalid 'size_bytes' in backup label.")
        box = lb.get("box")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4:
                raise HTTPException(status_code=400, detail="Invalid 'box' array in backup label.")
            try:
                [float(v) for v in box]
            except (ValueError, TypeError):
                raise HTTPException(status_code=400, detail="Non-numeric coordinates in backup label 'box'.")
    conn = connect()
    try:

        def ensure_person(name: str, is_hidden: bool = False, is_pinned: bool = False) -> int:
            row = conn.execute("SELECT person_id FROM persons WHERE name = ? LIMIT 1", (name,)).fetchone()
            if row:
                pid = int(row["person_id"])
                if is_hidden or is_pinned:
                    conn.execute(
                        "UPDATE persons SET is_hidden = MAX(is_hidden, ?), is_pinned = MAX(is_pinned, ?) WHERE person_id = ?",
                        (1 if is_hidden else 0, 1 if is_pinned else 0, pid),
                    )
                return pid
            cur = conn.execute(
                "INSERT INTO persons (name, is_hidden, is_pinned, created_at_ms) VALUES (?, ?, ?, ?)",
                (name, 1 if is_hidden else 0, 1 if is_pinned else 0, now_ms()),
            )
            return int(cur.lastrowid)

        restored_persons = 0
        for p in persons_in:
            nm = (p.get("name") or "").strip()
            if nm:
                ensure_person(nm, bool(p.get("is_hidden")), bool(p.get("is_pinned")))
                restored_persons += 1

        restored_labels = 0
        for lb in labels_in:
            dhash = lb.get("dhash")
            size_bytes = int(lb.get("size_bytes") or 0)
            fname = lb.get("file_name") or ""
            m_row = None
            if dhash is not None and dhash != 0 and size_bytes > 0:
                m_row = conn.execute(
                    "SELECT media_id FROM media_items WHERE dhash = ? AND size_bytes = ? LIMIT 1",
                    (int(dhash), size_bytes),
                ).fetchone()
            if m_row is None and fname and size_bytes > 0:
                m_row = conn.execute(
                    "SELECT media_id FROM media_items WHERE file_name = ? AND size_bytes = ? LIMIT 1",
                    (fname, size_bytes),
                ).fetchone()
            if m_row is None:
                continue

            box = lb.get("box") or []
            if len(box) != 4:
                continue
            target_box = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            ts_ms = lb.get("video_timestamp_ms")

            face_candidates = conn.execute(
                "SELECT face_id, left_norm, top_norm, right_norm, bottom_norm, video_timestamp_ms FROM faces WHERE media_id = ?",
                (int(m_row["media_id"]),),
            ).fetchall()
            matched_fids = []
            for fc in face_candidates:
                if ts_ms is not None and fc["video_timestamp_ms"] is not None:
                    if abs(int(ts_ms) - int(fc["video_timestamp_ms"])) > 1500:
                        continue
                iou = _box_iou(
                    target_box,
                    (float(fc["left_norm"]), float(fc["top_norm"]), float(fc["right_norm"]), float(fc["bottom_norm"])),
                )
                if iou >= 0.65:
                    matched_fids.append(int(fc["face_id"]))

            if not matched_fids:
                continue

            p_name = (lb.get("person_name") or "").strip()
            pid = ensure_person(p_name) if p_name else None
            is_ignored = bool(lb.get("is_ignored"))
            src = int(lb.get("assignment_source") or 0)
            blocked_names = lb.get("blocked_person_names") or []

            for fid in matched_fids:
                if is_ignored:
                    conn.execute("UPDATE faces SET is_ignored = 1, person_id = NULL WHERE face_id = ?", (fid,))
                elif pid is not None:
                    conn.execute(
                        "UPDATE faces SET person_id = ?, assignment_source = MAX(assignment_source, ?) WHERE face_id = ?",
                        (pid, max(1, src), fid),
                    )
                for bname in blocked_names:
                    clean_b = (bname or "").strip()
                    if clean_b:
                        bpid = ensure_person(clean_b)
                        conn.execute(
                            "INSERT OR IGNORE INTO negative_constraints (face_id, blocked_person_id) VALUES (?, ?)",
                            (fid, bpid),
                        )
            restored_labels += len(matched_fids)

        conn.commit()
        return {"ok": True, "restored_persons": restored_persons, "restored_labels": restored_labels}
    finally:
        conn.close()


@app.get("/thumb/{media_id}")
def get_thumb(media_id: int):
    tp = THUMBS_DIR / f"{media_id}.jpg"
    if tp.is_file():
        return FileResponse(str(tp), media_type="image/jpeg")
    conn = connect()
    try:
        row = conn.execute("SELECT path, is_video FROM media_items WHERE media_id = ?", (media_id,)).fetchone()
    finally:
        conn.close()
    if not row or not os.path.isfile(row["path"]):
        raise HTTPException(status_code=404, detail="Media missing")
    if row["is_video"]:
        cap = cv2.VideoCapture(row["path"])
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            try:
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            except Exception:
                pass
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            _save_thumb(media_id, frame)
            return FileResponse(str(tp), media_type="image/jpeg")
    else:
        img = load_image_bgr(row["path"], max_dim=480)
        if img is not None:
            _save_thumb(media_id, img)
            return FileResponse(str(tp), media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Thumbnail unavailable")


@app.get("/face/{face_id}")
def get_face_crop(face_id: int):
    fp = FACE_CROPS_DIR / f"{face_id}.jpg"
    if fp.is_file():
        return FileResponse(str(fp), media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Face crop missing")


@app.get("/file/{media_id}")
def get_full_file(media_id: int):
    conn = connect()
    try:
        row = conn.execute("SELECT path FROM media_items WHERE media_id = ?", (media_id,)).fetchone()
    finally:
        conn.close()
    if not row or not os.path.isfile(row["path"]):
        raise HTTPException(status_code=404, detail="File not found")
    fpath = row["path"]
    ext = Path(fpath).suffix.lower()
    if ext in {".heic", ".heif"}:
        # Browsers on Windows rarely render HEIC natively; serve a crisp JPEG preview
        img = load_image_bgr(fpath, max_dim=2048)
        if img is not None:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                from fastapi.responses import Response

                return Response(content=buf.tobytes(), media_type="image/jpeg")
    explicit_mimes = {
        ".webp": "image/webp",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".jfif": "image/jpeg",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".mov": "video/quicktime",
        ".3gp": "video/3gpp",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
    }
    mime = explicit_mimes.get(ext) or mimetypes.guess_type(fpath)[0]
    return FileResponse(fpath, media_type=mime or "application/octet-stream")


if __name__ == "__main__":
    print(f"DJ Gallery Desktop running on http://127.0.0.1:8765 (models: {active_models_dir()})")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
