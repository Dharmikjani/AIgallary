import sqlite3
import threading
import time
from typing import Any

import numpy as np

from config import DB_PATH, active_model_version, ensure_dirs

_LOCK = threading.RLock()
DB_WRITE_LOCK = _LOCK


def connect() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db() -> None:
    with _LOCK:
        conn = connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS folders (
                    folder_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT UNIQUE NOT NULL,
                    label TEXT NOT NULL,
                    added_at_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS media_items (
                    media_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    folder_id INTEGER REFERENCES folders(folder_id) ON DELETE CASCADE,
                    path TEXT UNIQUE NOT NULL,
                    file_name TEXT NOT NULL,
                    album_name TEXT NOT NULL,
                    is_video INTEGER NOT NULL DEFAULT 0,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    date_taken_ms INTEGER NOT NULL,
                    mtime_sec REAL NOT NULL,
                    is_favorite INTEGER NOT NULL DEFAULT 0,
                    is_clutter INTEGER NOT NULL DEFAULT 0,
                    dhash INTEGER,
                    sharpness REAL,
                    face_scan_status INTEGER NOT NULL DEFAULT 0,
                    face_scan_model_version INTEGER NOT NULL DEFAULT 0,
                    scanned_mtime_sec REAL NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_media_date ON media_items(date_taken_ms DESC);
                CREATE INDEX IF NOT EXISTS idx_media_album ON media_items(album_name);
                CREATE INDEX IF NOT EXISTS idx_media_scan ON media_items(face_scan_status, face_scan_model_version);

                CREATE TABLE IF NOT EXISTS persons (
                    person_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    is_hidden INTEGER NOT NULL DEFAULT 0,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    cover_face_id INTEGER,
                    created_at_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS faces (
                    face_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_id INTEGER NOT NULL REFERENCES media_items(media_id) ON DELETE CASCADE,
                    left_norm REAL NOT NULL,
                    top_norm REAL NOT NULL,
                    right_norm REAL NOT NULL,
                    bottom_norm REAL NOT NULL,
                    det_score REAL NOT NULL,
                    quality_score REAL NOT NULL,
                    embedding BLOB NOT NULL,
                    person_id INTEGER REFERENCES persons(person_id) ON DELETE SET NULL,
                    assignment_source INTEGER NOT NULL DEFAULT 0,
                    is_ignored INTEGER NOT NULL DEFAULT 0,
                    model_version INTEGER NOT NULL DEFAULT 2,
                    video_timestamp_ms INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_faces_media ON faces(media_id);
                CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id, is_ignored);

                CREATE TABLE IF NOT EXISTS negative_constraints (
                    face_id INTEGER NOT NULL REFERENCES faces(face_id) ON DELETE CASCADE,
                    blocked_person_id INTEGER NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
                    PRIMARY KEY (face_id, blocked_person_id)
                );

                CREATE TABLE IF NOT EXISTS cluster_rejections (
                    person_a INTEGER NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
                    person_b INTEGER NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
                    PRIMARY KEY (person_a, person_b)
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            defaults = {
                "strictness": "balanced",
                "model_mode": "extreme",
                "recognizer_profile": "fast_mbf",
                "flip_tta": "1",
                "include_videos": "0",
                "skip_clutter": "0",
                "hide_single": "0",
                "hide_clutter_timeline": "0",
                "theme": "dark",
            }
            for k, v in defaults.items():
                conn.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))
            conn.commit()
        finally:
            conn.close()


def encode_vec(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def decode_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def get_settings(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    raw = {r["key"]: r["value"] for r in rows}
    profile = raw.get("recognizer_profile", "fast_mbf")
    return {
        "strictness": raw.get("strictness", "balanced"),
        "model_mode": raw.get("model_mode", "extreme"),
        "recognizer_profile": profile,
        "flip_tta": raw.get("flip_tta", "1") == "1",
        "include_videos": raw.get("include_videos", "0") == "1",
        "skip_clutter": raw.get("skip_clutter", "0") == "1",
        "hide_single": raw.get("hide_single", "0") == "1",
        "hide_clutter_timeline": raw.get("hide_clutter_timeline", "0") == "1",
        "theme": raw.get("theme", "dark"),
        "model_version": active_model_version(profile),
    }


def set_setting(conn: sqlite3.Connection, key: str, value: Any) -> None:
    if isinstance(value, bool):
        s = "1" if value else "0"
    else:
        s = str(value)
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, s),
    )
    conn.commit()


def delete_empty_unnamed_persons(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        DELETE FROM persons
        WHERE name IS NULL
          AND person_id NOT IN (
              SELECT DISTINCT person_id FROM faces
              WHERE person_id IS NOT NULL AND is_ignored = 0
          )
        """
    )


def now_ms() -> int:
    return int(time.time() * 1000)
