import mimetypes
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ai_engine import FaceEngine, load_image_bgr, load_image_bgr
from cleanup import compute_dhash, compute_sharpness, group_near_duplicates
from clusterer import (
    assign_new_faces_incremental,
    merge_persons,
    recluster_all,
    reject_faces_from_person,
    undo_rejection,
)
from config import (
    ALL_EXTS,
    CLUTTER_KEYWORDS,
    FACE_CROPS_DIR,
    IMAGE_EXTS,
    RECOGNIZER_PROFILES,
    STATIC_DIR,
    THUMBS_DIR,
    VIDEO_EXTS,
    active_model_version,
    active_models_dir,
    ensure_dirs,
    get_recognizer_profile,
)
from db import (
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

engine = FaceEngine()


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

    def start(self) -> bool:
        with self._lock:
            if self.running:
                return False
            self._stop_event.clear()
            self.running = True
            self.last_error = None
            self.phase = "loading"
            self.message = "Loading ONNX models..."
            self.processed = 0
            self.faces_found = 0
            self.photos_per_sec = 0.0
            self.eta_text = None
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return True

    def _run(self) -> None:
        conn = connect()
        try:
            s = get_settings(conn)
            prof_key = s["recognizer_profile"]
            model_ver = active_model_version(prof_key)
            flip_tta = bool(s["flip_tta"])
            det_mode = s["model_mode"]
            engine.ensure_loaded(det_mode, prof_key, flip_tta)

            start_t = time.monotonic()
            total_new_faces = 0
            processed = 0

            while not self._stop_event.is_set():
                s = get_settings(conn)
                pending_count = conn.execute(
                    """
                    SELECT COUNT(*) FROM media_items
                    WHERE face_scan_status = 0
                       OR (face_scan_status = 1 AND face_scan_model_version != ?)
                    """,
                    (model_ver,),
                ).fetchone()[0]
                if pending_count == 0:
                    break

                batch = conn.execute(
                    """
                    SELECT * FROM media_items
                    WHERE face_scan_status = 0
                       OR (face_scan_status = 1 AND face_scan_model_version != ?)
                    ORDER BY date_taken_ms DESC
                    LIMIT 12
                    """,
                    (model_ver,),
                ).fetchall()
                if not batch:
                    break

                with self._lock:
                    self.phase = "scanning"
                    self.total = processed + pending_count

                batch_new_ids: List[int] = []
                for row in batch:
                    if self._stop_event.is_set():
                        break
                    media_id = int(row["media_id"])
                    path = row["path"]
                    is_video = bool(row["is_video"])
                    is_clutter = bool(row["is_clutter"])
                    mtime = float(row["mtime_sec"])

                    if not os.path.isfile(path):
                        conn.execute("DELETE FROM media_items WHERE media_id = ?", (media_id,))
                        conn.commit()
                        continue

                    if (is_video and not s["include_videos"]) or (is_clutter and s["skip_clutter"]):
                        conn.execute(
                            "UPDATE media_items SET face_scan_status = 2, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                            (model_ver, mtime, media_id),
                        )
                        conn.commit()
                        processed += 1
                        continue

                    try:
                        conn.execute("DELETE FROM faces WHERE media_id = ?", (media_id,))
                        extracted = []
                        if is_video:
                            dur_ms, vw, vh, thumb_bgr, extracted = engine.process_video_file(
                                path,
                                model_mode=det_mode,
                                recognizer_profile=prof_key,
                                enable_flip_tta=flip_tta,
                            )
                            if thumb_bgr is not None:
                                _save_thumb(media_id, thumb_bgr)
                                dhash = compute_dhash(thumb_bgr)
                                sharp = compute_sharpness(thumb_bgr)
                                conn.execute(
                                    "UPDATE media_items SET duration_ms=?, width=?, height=?, dhash=?, sharpness=? WHERE media_id=?",
                                    (dur_ms, vw, vh, dhash, sharp, media_id),
                                )
                        else:
                            img_bgr = load_image_bgr(path, max_dim=1024)
                            if img_bgr is None:
                                conn.execute(
                                    "UPDATE media_items SET face_scan_status = 3, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                    (model_ver, mtime, media_id),
                                )
                                conn.commit()
                                processed += 1
                                continue
                            _save_thumb(media_id, img_bgr)
                            dhash = compute_dhash(img_bgr)
                            sharp = compute_sharpness(img_bgr)
                            h, w = img_bgr.shape[:2]
                            conn.execute(
                                "UPDATE media_items SET width=?, height=?, dhash=?, sharpness=? WHERE media_id=?",
                                (w, h, dhash, sharp, media_id),
                            )

                            # Exact duplicate skip: reuse existing faces/embeddings from an identical scanned image
                            dup_row = None
                            if dhash != 0:
                                dup_row = conn.execute(
                                    """
                                    SELECT media_id, width, height FROM media_items
                                    WHERE face_scan_status = 1
                                      AND face_scan_model_version = ?
                                      AND is_video = 0
                                      AND dhash = ?
                                      AND media_id != ?
                                    LIMIT 1
                                    """,
                                    (model_ver, dhash, media_id),
                                ).fetchone()

                            if dup_row is not None and abs((w / max(1, h)) - (int(dup_row["width"] or w) / max(1, int(dup_row["height"] or h)))) < 0.02:
                                src_faces = conn.execute(
                                    "SELECT * FROM faces WHERE media_id = ? AND model_version = ? AND is_ignored = 0",
                                    (int(dup_row["media_id"]), model_ver),
                                ).fetchall()
                                for sf in src_faces:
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
                                    src_crop = FACE_CROPS_DIR / f"{sf['face_id']}.jpg"
                                    if src_crop.is_file():
                                        try:
                                            import shutil
                                            shutil.copy2(src_crop, FACE_CROPS_DIR / f"{new_fid}.jpg")
                                        except Exception:
                                            pass
                                    batch_new_ids.append(new_fid)
                                    total_new_faces += 1
                                conn.execute(
                                    "UPDATE media_items SET face_scan_status = 1, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                                    (model_ver, mtime, media_id),
                                )
                                conn.commit()
                                processed += 1
                                elapsed = max(0.5, time.monotonic() - start_t)
                                pps = processed / elapsed
                                rem = max(0, pending_count - 1)
                                with self._lock:
                                    self.processed = processed
                                    self.faces_found = total_new_faces
                                    self.photos_per_sec = pps
                                    self.eta_text = _format_eta(rem, pps)
                                    self.message = f"Skipped dup {row['file_name']}"
                                continue

                            extracted = engine.process_frame(
                                img_bgr,
                                model_mode=det_mode,
                                recognizer_profile=prof_key,
                                enable_flip_tta=flip_tta,
                            )

                        for f in extracted:
                            cur = conn.execute(
                                """
                                INSERT INTO faces (
                                    media_id, left_norm, top_norm, right_norm, bottom_norm,
                                    det_score, quality_score, embedding, person_id,
                                    assignment_source, is_ignored, model_version, video_timestamp_ms
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0, ?, ?)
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
                                    model_ver,
                                    f.video_timestamp_ms,
                                ),
                            )
                            fid = int(cur.lastrowid)
                            cv2.imwrite(str(FACE_CROPS_DIR / f"{fid}.jpg"), f.crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            batch_new_ids.append(fid)
                            total_new_faces += 1

                        conn.execute(
                            "UPDATE media_items SET face_scan_status = 1, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                            (model_ver, mtime, media_id),
                        )
                        conn.commit()
                    except Exception as exc:
                        conn.execute(
                            "UPDATE media_items SET face_scan_status = 3, face_scan_model_version = ?, scanned_mtime_sec = ? WHERE media_id = ?",
                            (model_ver, mtime, media_id),
                        )
                        conn.commit()
                        with self._lock:
                            self.last_error = f"Skipped {row['file_name']}: {exc}"

                    processed += 1
                    elapsed = max(0.5, time.monotonic() - start_t)
                    pps = processed / elapsed
                    rem = max(0, pending_count - 1)
                    eta = _format_eta(rem, pps)
                    with self._lock:
                        self.processed = processed
                        self.faces_found = total_new_faces
                        self.photos_per_sec = pps
                        self.eta_text = eta
                        self.message = f"Scanning {row['file_name']}"

                if batch_new_ids and not self._stop_event.is_set():
                    assign_new_faces_incremental(conn, batch_new_ids, s["strictness"], model_ver)

            if total_new_faces > 0 and not self._stop_event.is_set():
                with self._lock:
                    self.phase = "grouping"
                    self.message = "Clustering faces..."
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
                date_ms = int(stat.st_mtime * 1000)
                clutter = 1 if _is_clutter_path(fpath) else 0
                existing = conn.execute("SELECT media_id, mtime_sec FROM media_items WHERE path = ?", (str(fpath),)).fetchone()
                if existing is None:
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
                    conn.execute(
                        "UPDATE media_items SET size_bytes=?, mtime_sec=?, date_taken_ms=?, face_scan_status=0 WHERE media_id=?",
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


class ScanStartIn(BaseModel):
    recognizer_profile: Optional[str] = None
    model_mode: Optional[str] = None
    flip_tta: Optional[bool] = None
    include_videos: Optional[bool] = None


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
        faces_count = conn.execute("SELECT COUNT(*) FROM faces WHERE is_ignored = 0").fetchone()[0]
        people_count = conn.execute(
            """
            SELECT COUNT(DISTINCT p.person_id) FROM persons p
            INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0
            WHERE p.is_hidden = 0
            """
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
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Select photo/video folder (Read-Only)")
        root.destroy()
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


@app.delete("/api/folders/{folder_id}")
def api_remove_folder(folder_id: int):
    conn = connect()
    try:
        conn.execute("DELETE FROM folders WHERE folder_id = ?", (folder_id,))
        delete_empty_unnamed_persons(conn)
        conn.commit()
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
    if payload is not None:
        conn = connect()
        try:
            if payload.recognizer_profile in RECOGNIZER_PROFILES:
                set_setting(conn, "recognizer_profile", payload.recognizer_profile)
            if payload.model_mode in ("extreme", "balanced"):
                set_setting(conn, "model_mode", payload.model_mode)
            if payload.flip_tta is not None:
                set_setting(conn, "flip_tta", payload.flip_tta)
            if payload.include_videos is not None:
                set_setting(conn, "include_videos", payload.include_videos)
        finally:
            conn.close()
    started = scanner.start()
    return {"started": started, "scan": scanner.status()}


@app.post("/api/scan/pause")
def api_scan_pause():
    scanner.pause()
    return {"scan": scanner.status()}


@app.post("/api/scan/rescan")
def api_scan_rescan():
    scanner.pause()
    conn = connect()
    try:
        conn.execute("UPDATE media_items SET face_scan_status = 0, face_scan_model_version = 0")
        conn.commit()
    finally:
        conn.close()
    scanner.start()
    return {"ok": True}


@app.post("/api/recluster")
def api_recluster():
    conn = connect()
    try:
        s = get_settings(conn)
        recluster_all(conn, s["strictness"], active_model_version(s["recognizer_profile"]))
        return {"ok": True, "strictness": s["strictness"]}
    finally:
        conn.close()


@app.post("/api/settings")
def api_update_settings(payload: SettingsIn):
    conn = connect()
    try:
        for k, v in payload.model_dump(exclude_none=True).items():
            set_setting(conn, k, v)
        return get_settings(conn)
    finally:
        conn.close()


@app.get("/api/media")
def api_media(
    album: Optional[str] = None,
    favorite: Optional[bool] = None,
    video: Optional[bool] = None,
    hide_clutter: bool = False,
    q: Optional[str] = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, le=1000),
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
        if q:
            like = f"%{q.strip()}%"
            clauses.append(
                "(m.file_name LIKE ? OR m.album_name LIKE ? OR EXISTS ("
                "SELECT 1 FROM faces fx INNER JOIN persons px ON px.person_id = fx.person_id "
                "WHERE fx.media_id = m.media_id AND fx.is_ignored = 0 AND px.name LIKE ?))"
            )
            params.extend([like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = conn.execute(f"SELECT COUNT(*) FROM media_items m {where}", params).fetchone()[0]
        sql = f"""
            SELECT m.*,
                   (SELECT COUNT(*) FROM faces f WHERE f.media_id = m.media_id AND f.is_ignored = 0) AS face_count
            FROM media_items m
            {where}
            ORDER BY m.date_taken_ms DESC, m.media_id DESC
            LIMIT ? OFFSET ?
        """
        rows = conn.execute(sql, [*params, limit, offset]).fetchall()
        out = []
        for r in rows:
            dt = datetime.fromtimestamp(r["date_taken_ms"] / 1000.0)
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
                    "date_label": dt.strftime("%b %d, %Y"),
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
        rows = conn.execute(
            """
            SELECT f.face_id, f.media_id, f.left_norm, f.top_norm, f.right_norm, f.bottom_norm,
                   f.det_score, f.quality_score, f.person_id, f.assignment_source,
                   f.video_timestamp_ms, p.name AS person_name
            FROM faces f
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.media_id = ? AND f.is_ignored = 0
            ORDER BY f.video_timestamp_ms ASC, f.left_norm ASC
            """,
            (media_id,),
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
        return {
            "favorites_count": favs,
            "videos_count": vids,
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
                       (SELECT f2.face_id FROM faces f2 WHERE f2.face_id = p.cover_face_id AND f2.person_id = p.person_id AND f2.is_ignored = 0 LIMIT 1),
                       (SELECT f3.face_id FROM faces f3 WHERE f3.person_id = p.person_id AND f3.is_ignored = 0 ORDER BY f3.quality_score DESC LIMIT 1)
                   ) AS cover_face_id
            FROM persons p
            INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0
            {hidden_sql}
            GROUP BY p.person_id
            HAVING photo_count >= ? OR p.name IS NOT NULL
            ORDER BY {order_sql}
            """,
            (min_count,),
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
        rows = conn.execute(
            """
            SELECT p.person_id, p.name, COUNT(DISTINCT f.media_id) AS photo_count,
                   MAX(f.face_id) AS cover_face_id
            FROM persons p
            INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0
            WHERE p.is_hidden = 0 AND p.name IS NULL
            GROUP BY p.person_id
            HAVING photo_count = 1
            ORDER BY p.created_at_ms DESC
            LIMIT 120
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/api/people/{person_id}")
def api_person_detail(person_id: int):
    conn = connect()
    try:
        p = conn.execute("SELECT * FROM persons WHERE person_id = ?", (person_id,)).fetchone()
        if not p:
            raise HTTPException(status_code=404, detail="Person not found")
        rows = conn.execute(
            """
            SELECT m.*,
                   f.face_id, f.video_timestamp_ms, f.quality_score, f.assignment_source
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            WHERE f.person_id = ? AND f.is_ignored = 0
            GROUP BY m.media_id
            ORDER BY m.date_taken_ms DESC
            """,
            (person_id,),
        ).fetchall()
        items = []
        for r in rows:
            dt = datetime.fromtimestamp(r["date_taken_ms"] / 1000.0)
            items.append(
                {
                    "media_id": r["media_id"],
                    "file_name": r["file_name"],
                    "album_name": r["album_name"],
                    "is_video": bool(r["is_video"]),
                    "duration_ms": r["duration_ms"],
                    "date_label": dt.strftime("%b %d, %Y"),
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
    conn = connect()
    try:
        clean = payload.name.strip() if payload.name else None
        if clean == "":
            clean = None
        conn.execute("UPDATE persons SET name = ? WHERE person_id = ?", (clean, person_id))
        conn.commit()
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
        if fid is None and payload.media_id is not None:
            row = conn.execute(
                "SELECT face_id FROM faces WHERE media_id = ? AND person_id = ? AND is_ignored = 0 LIMIT 1",
                (payload.media_id, person_id),
            ).fetchone()
            fid = int(row["face_id"]) if row else None
        if fid is None:
            raise HTTPException(status_code=404, detail="Face not found for person")
        conn.execute("UPDATE persons SET cover_face_id = ? WHERE person_id = ?", (fid, person_id))
        conn.commit()
        return {"ok": True, "cover_face_id": fid}
    finally:
        conn.close()


@app.post("/api/faces/reassign")
def api_reassign_face(payload: ReassignIn):
    conn = connect()
    try:
        target_id = payload.target_person_id
        if target_id is None:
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
        return {"ok": True, "person_id": target_id}
    finally:
        conn.close()


@app.post("/api/faces/split")
def api_split_faces(payload: SplitIn):
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="No faces specified")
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


@app.post("/api/people/merge")
def api_merge_people(payload: MergeIn):
    conn = connect()
    try:
        s = get_settings(conn)
        return merge_persons(
            conn, payload.source_ids, payload.target_id, s["strictness"], active_model_version(s["recognizer_profile"])
        )
    finally:
        conn.close()


@app.post("/api/faces/reject")
def api_reject_faces(payload: RejectIn):
    conn = connect()
    try:
        s = get_settings(conn)
        return reject_faces_from_person(
            conn,
            payload.face_ids,
            payload.person_id,
            s["strictness"],
            active_model_version(s["recognizer_profile"]),
            payload.suggest_similar,
        )
    finally:
        conn.close()


@app.post("/api/faces/undo")
def api_undo_reject(payload: UndoIn):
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
        rows = conn.execute(
            """
            SELECT media_id, file_name, album_name, size_bytes, dhash, sharpness, width, height
            FROM media_items
            WHERE is_video = 0 AND dhash IS NOT NULL
            """
        ).fetchall()
        items = [dict(r) for r in rows]
        return {"groups": group_near_duplicates(items, max_distance=8)}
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
    mime, _ = mimetypes.guess_type(row["path"])
    return FileResponse(row["path"], media_type=mime or "application/octet-stream")


if __name__ == "__main__":
    print(f"DJ Gallery Desktop running on http://127.0.0.1:8765 (models: {active_models_dir()})")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
