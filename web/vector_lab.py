import datetime
import itertools
import sqlite3
import threading
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from config import MODEL_THRESHOLDS, get_model_thresholds
from db import decode_vec

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}
_EMB_CACHE: dict[str, Any] = {"key": None, "mat": None, "row_by_fid": {}, "dim": 512}
_INVALIDATE_HOOKS: list[Any] = []


def register_invalidate_hook(fn: Any) -> None:
    if fn not in _INVALIDATE_HOOKS:
        _INVALIDATE_HOOKS.append(fn)


def invalidate_vector_lab_cache(clear_embeddings: bool = False) -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
        if clear_embeddings:
            _EMB_CACHE.update({"key": None, "mat": None, "row_by_fid": {}, "dim": 512})
    for hook in list(_INVALIDATE_HOOKS):
        try:
            hook()
        except Exception:
            pass


def _get_shared_embeddings(conn: sqlite3.Connection, model_ver: int) -> tuple[np.ndarray, dict[int, int], int]:
    """
    Shared L2-normalized embedding matrix cached across all Vector Lab views.
    Keyed solely by immutable face table signature (model_version, active_count, max_face_id)
    so renames, pins, hides, covers, merges, splits, and tab switches NEVER re-decode SQLite BLOBs.
    """
    sig_row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(face_id), 0) FROM faces WHERE model_version = ? AND is_ignored = 0",
        (model_ver,),
    ).fetchone()
    emb_key = (int(model_ver), int(sig_row[0]), int(sig_row[1]))
    with _CACHE_LOCK:
        if _EMB_CACHE["key"] == emb_key and _EMB_CACHE["mat"] is not None:
            return _EMB_CACHE["mat"], _EMB_CACHE["row_by_fid"], int(_EMB_CACHE["dim"])

    rows = conn.execute(
        "SELECT face_id, embedding FROM faces WHERE model_version = ? AND is_ignored = 0 ORDER BY face_id",
        (model_ver,),
    ).fetchall()
    fids: list[int] = []
    vecs: list[np.ndarray] = []
    dim = 512
    for r in rows:
        blob = r["embedding"]
        if not blob or (len(blob) % 4) != 0:
            continue
        v = decode_vec(blob)
        if v.size == 0:
            continue
        if not vecs:
            dim = int(v.size)
        elif int(v.size) != dim:
            continue
        fids.append(int(r["face_id"]))
        vecs.append(v)

    if not vecs:
        mat = np.zeros((0, dim), dtype=np.float32)
        row_by_fid: dict[int, int] = {}
    else:
        mat = _l2_normalize_rows(np.vstack(vecs).astype(np.float32, copy=False))
        row_by_fid = {fid: i for i, fid in enumerate(fids)}

    with _CACHE_LOCK:
        _EMB_CACHE["key"] = emb_key
        _EMB_CACHE["mat"] = mat
        _EMB_CACHE["row_by_fid"] = row_by_fid
        _EMB_CACHE["dim"] = dim
    return mat, row_by_fid, dim


def _db_sig(conn: sqlite3.Connection, model_ver: int) -> tuple:
    frow = conn.execute(
        """
        SELECT COUNT(*), COALESCE(SUM(COALESCE(person_id, 0)), 0), COALESCE(SUM(assignment_source), 0)
        FROM faces WHERE model_version = ? AND is_ignored = 0
        """,
        (model_ver,),
    ).fetchone()
    prow = conn.execute(
        """
        SELECT COUNT(*), COALESCE(SUM(is_hidden), 0), COALESCE(SUM(is_pinned), 0),
               COALESCE(SUM(COALESCE(cover_face_id, 0)), 0)
        FROM persons
        """
    ).fetchone()
    named_sig = tuple(
        (int(r[0]), str(r[1]))
        for r in conn.execute("SELECT person_id, name FROM persons WHERE name IS NOT NULL ORDER BY person_id").fetchall()
    )
    rej = conn.execute("SELECT COUNT(*) FROM cluster_rejections").fetchone()[0]
    return (
        model_ver,
        int(frow[0]), int(frow[1]), int(frow[2]),
        int(prow[0]), int(prow[1]), int(prow[2]), int(prow[3]),
        hash(named_sig),
        int(rej),
    )


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return mat / norms


def _l2_normalize_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n >= 1e-8 else v


def compute_pca_3d(vectors: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """
    Exact 3D PCA projection via NumPy (zero external dependencies, 100% offline).
    Returns (coords_3d in [-1, 1], [pc1_pct, pc2_pct, pc3_pct]).
    """
    n = int(vectors.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), [0.0, 0.0, 0.0]
    if n == 1:
        return np.zeros((1, 3), dtype=np.float32), [100.0, 0.0, 0.0]

    X = vectors.astype(np.float32, copy=False)
    Xc = X - X.mean(axis=0, keepdims=True)

    if n <= 800:
        u, s, _ = np.linalg.svd(Xc, full_matrices=False)
        k = min(3, s.shape[0])
        coords = np.zeros((n, 3), dtype=np.float32)
        coords[:, :k] = u[:, :k] * s[:k]
        vars_all = (s.astype(np.float64) ** 2)
    else:
        cov = (Xc.T @ Xc).astype(np.float64)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order[:3]].astype(np.float32)
        coords = (Xc @ evecs).astype(np.float32)
        vars_all = evals

    total_var = float(np.sum(vars_all))
    pct = [0.0, 0.0, 0.0]
    if total_var > 1e-12:
        for i in range(min(3, len(vars_all))):
            pct[i] = round(float(vars_all[i] / total_var * 100.0), 1)

    max_abs = float(np.max(np.abs(coords)))
    if max_abs > 1e-6:
        coords = coords / max_abs
    return coords, pct


def _load_person_meta_and_stats(conn: sqlite3.Connection, model_ver: int, min_photos: int = 2) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT p.person_id, p.name, p.is_hidden, p.is_pinned,
               COUNT(DISTINCT f.media_id) AS photo_count,
               COUNT(f.face_id) AS face_count,
               COALESCE(
                   (SELECT f2.face_id FROM faces f2 WHERE f2.face_id = p.cover_face_id AND f2.person_id = p.person_id AND f2.is_ignored = 0 AND f2.model_version = ? LIMIT 1),
                   (SELECT f3.face_id FROM faces f3 WHERE f3.person_id = p.person_id AND f3.is_ignored = 0 AND f3.model_version = ? ORDER BY f3.quality_score DESC LIMIT 1)
               ) AS cover_face_id
        FROM persons p
        INNER JOIN faces f ON f.person_id = p.person_id AND f.is_ignored = 0 AND f.model_version = ?
        GROUP BY p.person_id
        HAVING photo_count >= ?
        ORDER BY p.is_pinned DESC, photo_count DESC
        """,
        (model_ver, model_ver, model_ver, min_photos),
    ).fetchall()
    return [dict(r) for r in rows]


def get_people_galaxy(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    min_photos: int = 5,
    max_people: int = 250,
    edge_min_sim: Optional[float] = None,
) -> dict[str, Any]:
    """Build 3D PCA centroid galaxy + cosine/rejected network edges for top clusters."""
    t0 = time.perf_counter()
    sig = _db_sig(conn, model_ver)
    th = get_model_thresholds(model_ver, strictness)
    eff_edge_min = float(edge_min_sim) if edge_min_sim is not None else max(0.20, th["snn_min_sim"] - 0.02)
    cache_key = ("galaxy", sig, strictness, int(min_photos), int(max_people), round(eff_edge_min, 3))
    with _CACHE_LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    total_clusters_all = int(
        conn.execute(
            "SELECT COUNT(DISTINCT person_id) FROM faces WHERE model_version = ? AND is_ignored = 0 AND person_id IS NOT NULL",
            (model_ver,),
        ).fetchone()[0]
    )
    meta_all = _load_person_meta_and_stats(conn, model_ver, min_photos=max(1, min_photos))
    meta = meta_all[:max(10, min(600, max_people))]
    person_picker = [
        {
            "person_id": int(r["person_id"]),
            "name": r["name"] or f"Person #{r['person_id']}",
            "photo_count": int(r["photo_count"]),
            "cover_face_id": r["cover_face_id"],
        }
        for r in meta_all[:250]
    ]

    if not meta:
        out = {
            "nodes": [],
            "edges": [],
            "person_picker": person_picker,
            "explained_variance": [0.0, 0.0, 0.0],
            "thresholds": th,
            "strictness": strictness,
            "model_version": model_ver,
            "total_clusters_all": total_clusters_all,
            "matching_clusters": 0,
            "edge_min_sim": eff_edge_min,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return out

    pids = [int(r["person_id"]) for r in meta]
    pid_set = set(pids)
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}

    # Reuse shared in-memory normalized embedding matrix (metadata-only SQLite read!)
    emb_mat, row_by_fid, emb_dim = _get_shared_embeddings(conn, model_ver)
    idx_by_pid: dict[int, list[int]] = {pid: [] for pid in pids}
    for start in range(0, len(pids), 400):
        chunk = pids[start : start + 400]
        ph = ",".join("?" for _ in chunk)
        frows = conn.execute(
            f"SELECT face_id, person_id FROM faces WHERE model_version = ? AND is_ignored = 0 AND person_id IN ({ph})",
            [model_ver, *chunk],
        ).fetchall()
        for fr in frows:
            ri = row_by_fid.get(int(fr["face_id"]))
            if ri is not None:
                idx_by_pid[int(fr["person_id"])].append(ri)

    centroids = np.zeros((len(pids), emb_dim), dtype=np.float32)
    cohesions: list[float] = []
    min_sims: list[float] = []
    for i, pid in enumerate(pids):
        idxs = idx_by_pid.get(pid)
        if not idxs:
            cohesions.append(0.0)
            min_sims.append(0.0)
            continue
        mat = emb_mat[idxs]
        c = _l2_normalize_vec(mat.mean(axis=0))
        centroids[i] = c
        sims = mat @ c
        cohesions.append(round(float(np.mean(sims)), 4))
        min_sims.append(round(float(np.min(sims)), 4))

    coords, var_pct = compute_pca_3d(centroids)
    # 2D PCA coordinates as well (for deterministic Force-Network initial layout)
    sim_mat = centroids @ centroids.T
    np.fill_diagonal(sim_mat, -2.0)

    # Load rejected pairs touching selected persons
    rejected_pairs: set[tuple[int, int]] = set()
    rej_rows = conn.execute("SELECT person_a, person_b FROM cluster_rejections").fetchall()
    for rr in rej_rows:
        pa, pb = int(rr["person_a"]), int(rr["person_b"])
        if pa in pid_set and pb in pid_set:
            rejected_pairs.add((min(pa, pb), max(pa, pb)))

    nodes: list[dict[str, Any]] = []
    for i, r in enumerate(meta):
        pid = pids[i]
        nn_idx = int(np.argmax(sim_mat[i]))
        nn_sim = float(sim_mat[i, nn_idx]) if len(pids) > 1 else 0.0
        nn_pid = pids[nn_idx] if len(pids) > 1 else None
        nn_name = (meta[nn_idx]["name"] or f"Person #{nn_pid}") if nn_pid is not None else None
        nodes.append(
            {
                "person_id": pid,
                "name": r["name"] or f"Person #{pid}",
                "is_named": bool(r["name"]),
                "is_hidden": bool(r["is_hidden"]),
                "is_pinned": bool(r["is_pinned"]),
                "photo_count": int(r["photo_count"]),
                "face_count": int(r["face_count"]),
                "cover_face_id": r["cover_face_id"],
                "x": round(float(coords[i, 0]), 5),
                "y": round(float(coords[i, 1]), 5),
                "z": round(float(coords[i, 2]), 5),
                "cohesion": cohesions[i],
                "min_sim": min_sims[i],
                "nearest_pid": nn_pid,
                "nearest_name": nn_name,
                "nearest_sim": round(max(-1.0, nn_sim), 4),
            }
        )

    # Build network edges: all rejected + top 450 cosine similarity edges >= eff_edge_min
    cand_edges: list[tuple[float, int, int]] = []
    n = len(pids)
    if n >= 2:
        iu, ju = np.where(np.triu(sim_mat, k=1) >= eff_edge_min)
        if iu.size > 0:
            vals = sim_mat[iu, ju]
            if vals.size > 450:
                top_k = np.argpartition(vals, -450)[-450:]
                iu, ju, vals = iu[top_k], ju[top_k], vals[top_k]
            for a_i, b_i, sv in zip(iu.tolist(), ju.tolist(), vals.tolist()):
                cand_edges.append((float(sv), pids[a_i], pids[b_i]))
            cand_edges.sort(key=lambda t: t[0], reverse=True)

    edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for pa, pb in sorted(rejected_pairs):
        ai, bi = pid_to_idx[pa], pid_to_idx[pb]
        sv = float(sim_mat[ai, bi])
        seen_pairs.add((pa, pb))
        edges.append({"a": pa, "b": pb, "sim": round(sv, 4), "kind": "rejected"})

    for sv, pa, pb in cand_edges:
        key = (min(pa, pb), max(pa, pb))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        if sv >= th["merge"]:
            kind = "merge_candidate"
        elif sv >= th["assign"]:
            kind = "borderline"
        else:
            kind = "weak"
        edges.append({"a": pa, "b": pb, "sim": round(sv, 4), "kind": kind})

    # Add cohesion-sorted warning list for quick outlier jumping
    low_cohesion_picker = sorted(
        [
            {
                "person_id": nd["person_id"],
                "name": nd["name"],
                "photo_count": nd["photo_count"],
                "cohesion": nd["cohesion"],
                "min_sim": nd["min_sim"],
            }
            for nd in nodes
            if nd["photo_count"] >= 5
        ],
        key=lambda x: x["cohesion"],
    )[:20]

    result = {
        "nodes": nodes,
        "edges": edges,
        "person_picker": person_picker,
        "low_cohesion_alerts": low_cohesion_picker,
        "explained_variance": var_pct,
        "thresholds": th,
        "strictness": strictness,
        "model_version": model_ver,
        "total_clusters_all": total_clusters_all,
        "matching_clusters": len(meta_all),
        "edge_min_sim": eff_edge_min,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _CACHE_LOCK:
        if len(_CACHE) > 24:
            _CACHE.clear()
        _CACHE[cache_key] = result
    return result


def get_person_outliers(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    person_id: int,
    max_faces: int = 800,
) -> dict[str, Any]:
    """3D PCA projection of a single person's faces to spot outliers, mixed people, and same-photo conflicts."""
    t0 = time.perf_counter()
    th = get_model_thresholds(model_ver, strictness)
    prow = conn.execute(
        "SELECT person_id, name, is_hidden, is_pinned FROM persons WHERE person_id = ?",
        (person_id,),
    ).fetchone()
    if not prow:
        raise KeyError(f"Person {person_id} not found")

    # Fetch metadata only; slice vectors directly from shared embedding cache
    emb_mat, row_by_fid, _ = _get_shared_embeddings(conn, model_ver)
    rows = conn.execute(
        """
        SELECT f.face_id, f.media_id, f.det_score, f.quality_score, f.assignment_source,
               m.file_name, m.is_video, m.date_taken_ms
        FROM faces f
        INNER JOIN media_items m ON m.media_id = f.media_id
        WHERE f.person_id = ? AND f.is_ignored = 0 AND f.model_version = ?
        """,
        (person_id, model_ver),
    ).fetchall()
    rows = [r for r in rows if int(r["face_id"]) in row_by_fid]

    if not rows:
        return {
            "person": {
                "person_id": int(prow["person_id"]),
                "name": prow["name"] or f"Person #{person_id}",
                "is_named": bool(prow["name"]),
            },
            "stats": {
                "total_faces": 0,
                "shown_faces": 0,
                "mean_sim": 0.0,
                "min_sim": 0.0,
                "p10_sim": 0.0,
                "outlier_count": 0,
                "same_photo_conflicts": 0,
            },
            "explained_variance": [0.0, 0.0, 0.0],
            "thresholds": th,
            "strictness": strictness,
            "faces": [],
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # Count same-photo collisions (still photos only)
    media_counts: dict[int, int] = {}
    for r in rows:
        if not bool(r["is_video"]):
            mid = int(r["media_id"])
            media_counts[mid] = media_counts.get(mid, 0) + 1

    mat = emb_mat[[row_by_fid[int(r["face_id"])] for r in rows]]
    centroid = _l2_normalize_vec(mat.mean(axis=0))
    sims = mat @ centroid

    n = len(rows)
    outlier_thresh = float(th["assign"] - 0.02)
    conflict_flags = [(not bool(r["is_video"])) and media_counts.get(int(r["media_id"]), 0) > 1 for r in rows]

    # If > max_faces, keep ALL lowest-sim outliers + ALL same-photo conflicts + evenly sampled rest
    if n > max_faces:
        order_sim = np.argsort(sims)
        keep_set: set[int] = set(order_sim[: min(260, max_faces // 2)].tolist())
        for idx, cf in enumerate(conflict_flags):
            if cf and len(keep_set) < max_faces:
                keep_set.add(idx)
        rem_slots = max_faces - len(keep_set)
        if rem_slots > 0:
            others = [int(i) for i in order_sim if int(i) not in keep_set]
            step = max(1.0, len(others) / float(rem_slots))
            pos = 0.0
            while len(keep_set) < max_faces and int(pos) < len(others):
                keep_set.add(others[int(pos)])
                pos += step
        keep_idx = sorted(keep_set)
    else:
        keep_idx = list(range(n))

    kept_mat = mat[keep_idx]
    coords, var_pct = compute_pca_3d(kept_mat)

    faces_out: list[dict[str, Any]] = []
    for pos, orig_i in enumerate(keep_idx):
        r = rows[orig_i]
        sv = float(sims[orig_i])
        faces_out.append(
            {
                "face_id": int(r["face_id"]),
                "media_id": int(r["media_id"]),
                "file_name": r["file_name"],
                "is_video": bool(r["is_video"]),
                "date_taken_ms": int(r["date_taken_ms"] or 0),
                "det_score": round(float(r["det_score"]), 3),
                "quality_score": round(float(r["quality_score"]), 3),
                "assignment_source": int(r["assignment_source"]),
                "sim": round(sv, 4),
                "is_outlier": sv < outlier_thresh,
                "same_photo_conflict": conflict_flags[orig_i],
                "x": round(float(coords[pos, 0]), 5),
                "y": round(float(coords[pos, 1]), 5),
                "z": round(float(coords[pos, 2]), 5),
            }
        )
    # Sort lowest similarity first so inspector list immediately surfaces worst outliers
    faces_out.sort(key=lambda f: f["sim"])

    return {
        "person": {
            "person_id": int(prow["person_id"]),
            "name": prow["name"] or f"Person #{person_id}",
            "is_named": bool(prow["name"]),
        },
        "stats": {
            "total_faces": n,
            "shown_faces": len(faces_out),
            "mean_sim": round(float(np.mean(sims)), 4),
            "min_sim": round(float(np.min(sims)), 4),
            "p10_sim": round(float(np.percentile(sims, 10)), 4),
            "outlier_count": int(np.sum(sims < outlier_thresh)),
            "outlier_thresh": round(outlier_thresh, 3),
            "same_photo_conflicts": sum(1 for c in conflict_flags if c),
        },
        "explained_variance": var_pct,
        "thresholds": th,
        "strictness": strictness,
        "faces": faces_out,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _summarize_dist(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.asarray(vals, dtype=np.float32)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "p05": round(float(np.percentile(arr, 5)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def get_threshold_histogram(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
) -> dict[str, Any]:
    """
    Compute real 512-D cosine similarity distributions to calibrate thresholds visually:
      - Intra-cluster (leave-one-out face -> own person centroid)
      - Inter-cluster nearest neighbor (hardest false-merge boundary between different centroids)
      - Same-photo conflicts (still photo pairs sharing same person_id: mirrors ~0.9 vs wrong merges ~0.3-0.5)
      - Rejected cluster pairs (user-blocked pairs)
    """
    t0 = time.perf_counter()
    sig = _db_sig(conn, model_ver)
    cache_key = ("histogram", sig, strictness)
    with _CACHE_LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    th = get_model_thresholds(model_ver, strictness)
    m_cfg = MODEL_THRESHOLDS.get(model_ver, MODEL_THRESHOLDS[3])

    # Fetch metadata only; reuse shared L2-normalized embedding matrix
    emb_mat, row_by_fid, _ = _get_shared_embeddings(conn, model_ver)
    rows = conn.execute(
        """
        SELECT f.face_id, f.person_id, f.media_id, m.is_video
        FROM faces f
        INNER JOIN media_items m ON m.media_id = f.media_id
        WHERE f.model_version = ? AND f.is_ignored = 0 AND f.person_id IS NOT NULL
        """,
        (model_ver,),
    ).fetchall()

    vecs_by_pid: dict[int, list[np.ndarray]] = {}
    same_photo_groups: dict[tuple[int, int], list[np.ndarray]] = {}
    for r in rows:
        ri = row_by_fid.get(int(r["face_id"]))
        if ri is None:
            continue
        pid = int(r["person_id"])
        mid = int(r["media_id"])
        v = emb_mat[ri]
        vecs_by_pid.setdefault(pid, []).append(v)
        if not bool(r["is_video"]):
            same_photo_groups.setdefault((mid, pid), []).append(v)

    # 1. Intra-cluster leave-one-out similarities (capped at ~5000 sampled faces for speed)
    rng = np.random.default_rng(42)
    intra_sims: list[float] = []
    centroids_list: list[tuple[int, np.ndarray]] = []
    multi_pids = [pid for pid, vl in vecs_by_pid.items() if len(vl) >= 2]
    for pid, vl in vecs_by_pid.items():
        mat = np.vstack(vl)
        sum_v = mat.sum(axis=0)
        c = _l2_normalize_vec(sum_v)
        centroids_list.append((pid, c))

    per_person_cap = max(3, 5000 // max(1, len(multi_pids)))
    for pid in multi_pids:
        vl = vecs_by_pid[pid]
        mat = np.vstack(vl)
        sum_v = mat.sum(axis=0)
        if len(vl) > per_person_cap:
            idxs = rng.choice(len(vl), size=per_person_cap, replace=False)
        else:
            idxs = range(len(vl))
        for i in idxs:
            v = mat[i]
            loo = _l2_normalize_vec(sum_v - v)
            intra_sims.append(float(np.dot(v, loo)))

    # 2. Inter-cluster nearest neighbor similarities (top 450 biggest clusters)
    centroids_list.sort(key=lambda pair: len(vecs_by_pid[pair[0]]), reverse=True)
    top_c = centroids_list[:450]
    inter_nn_sims: list[float] = []
    inter_pid_to_vec: dict[int, np.ndarray] = {pid: c for pid, c in centroids_list}
    if len(top_c) >= 2:
        cmat = np.vstack([c for _, c in top_c])
        smat = cmat @ cmat.T
        np.fill_diagonal(smat, -2.0)
        nn_vals = np.max(smat, axis=1)
        inter_nn_sims = [float(x) for x in nn_vals.tolist()]

    # 3. Same-photo conflict pairwise similarities
    same_photo_sims: list[float] = []
    for vl in same_photo_groups.values():
        if len(vl) < 2:
            continue
        # Record minimum pairwise sim per conflicted photo (worst mismatch)
        min_s = 1.0
        for i in range(min(len(vl), 6)):
            for j in range(i + 1, min(len(vl), 6)):
                s = float(np.dot(vl[i], vl[j]))
                if s < min_s:
                    min_s = s
        same_photo_sims.append(min_s)

    # 4. User-rejected cluster pair similarities
    rejected_sims: list[float] = []
    for rr in conn.execute("SELECT person_a, person_b FROM cluster_rejections").fetchall():
        va = inter_pid_to_vec.get(int(rr["person_a"]))
        vb = inter_pid_to_vec.get(int(rr["person_b"]))
        if va is not None and vb is not None:
            rejected_sims.append(float(np.dot(va, vb)))

    # Build normalized 44-bin histogram from -0.10 to 1.00
    lo, hi, n_bins = -0.10, 1.00, 44
    edges = np.linspace(lo, hi, n_bins + 1)

    def _hist_pct(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0] * n_bins
        counts, _ = np.histogram(np.clip(vals, lo, hi), bins=edges)
        tot = float(max(1, counts.sum()))
        return [round(float(c / tot * 100.0), 2) for c in counts.tolist()]

    def _hist_raw(vals: list[float]) -> list[int]:
        if not vals:
            return [0] * n_bins
        counts, _ = np.histogram(np.clip(vals, lo, hi), bins=edges)
        return [int(c) for c in counts.tolist()]

    intra_below_assign = (
        round(sum(1 for x in intra_sims if x < th["assign"]) / float(len(intra_sims)) * 100.0, 2)
        if intra_sims
        else 0.0
    )
    inter_above_assign = (
        round(sum(1 for x in inter_nn_sims if x >= th["assign"]) / float(len(inter_nn_sims)) * 100.0, 2)
        if inter_nn_sims
        else 0.0
    )
    same_photo_suspicious = sum(1 for x in same_photo_sims if x < float(m_cfg["same_photo_allow_sim"]))

    result = {
        "bin_edges": [round(float(x), 4) for x in edges.tolist()],
        "series": {
            "intra_pct": _hist_pct(intra_sims),
            "intra_raw": _hist_raw(intra_sims),
            "inter_nn_pct": _hist_pct(inter_nn_sims),
            "inter_nn_raw": _hist_raw(inter_nn_sims),
            "same_photo_pct": _hist_pct(same_photo_sims),
            "same_photo_raw": _hist_raw(same_photo_sims),
            "rejected_raw": _hist_raw(rejected_sims),
        },
        "stats": {
            "intra": _summarize_dist(intra_sims),
            "inter_nn": _summarize_dist(inter_nn_sims),
            "same_photo": _summarize_dist(same_photo_sims),
            "rejected": _summarize_dist(rejected_sims),
            "intra_below_assign_pct": intra_below_assign,
            "inter_above_assign_pct": inter_above_assign,
            "same_photo_suspicious_count": same_photo_suspicious,
        },
        "markers": [
            {"label": "SNN min", "value": float(m_cfg["snn_min_sim"]), "color": "#64748b"},
            {"label": "Broad", "value": float(m_cfg["broad"]["assign"]), "color": "#f59e0b"},
            {"label": "Balanced", "value": float(m_cfg["balanced"]["assign"]), "color": "#2384ff"},
            {"label": "Strict", "value": float(m_cfg["strict"]["assign"]), "color": "#22c55e"},
            {"label": "Same-photo allow", "value": float(m_cfg["same_photo_allow_sim"]), "color": "#ef4444"},
        ],
        "thresholds": th,
        "strictness": strictness,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _CACHE_LOCK:
        if len(_CACHE) > 24:
            _CACHE.clear()
        _CACHE[cache_key] = result
    return result


_COLLAGE_HINT_WORDS = ("collage", "b612", "picsart", "grid", "mirror", "split", "picjoin", "photoframe")


def get_duplicate_cluster_pairs(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    min_photos: int = 5,
    min_sim: float = 0.55,
    limit: int = 120,
) -> dict[str, Any]:
    """
    Human-friendly duplicate cluster pairs list sorted by highest 512-D cosine similarity.
    Includes exact count & sample filenames of still-photo clashes explaining WHY auto-merge skipped them.
    """
    t0 = time.perf_counter()
    sig = _db_sig(conn, model_ver)
    th = get_model_thresholds(model_ver, strictness)
    cache_key = ("dups", sig, strictness, int(min_photos), round(float(min_sim), 3), int(limit))
    with _CACHE_LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    meta = _load_person_meta_and_stats(conn, model_ver, min_photos=max(1, min_photos))[:500]
    if len(meta) < 2:
        return {
            "pairs": [],
            "total_above_min": 0,
            "thresholds": th,
            "strictness": strictness,
            "model_version": model_ver,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    pids = [int(r["person_id"]) for r in meta]
    meta_by_id = {int(r["person_id"]): r for r in meta}
    pid_set = set(pids)

    # Fetch metadata only; reuse shared L2-normalized embedding matrix
    emb_mat, row_by_fid, emb_dim = _get_shared_embeddings(conn, model_ver)
    idx_by_pid: dict[int, list[int]] = {pid: [] for pid in pids}
    still_media_by_pid: dict[int, dict[int, list[tuple[str, np.ndarray]]]] = {pid: {} for pid in pids}
    for start in range(0, len(pids), 350):
        chunk = pids[start : start + 350]
        ph = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"""
            SELECT f.face_id, f.person_id, f.media_id, m.is_video, m.file_name
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            WHERE f.model_version = ? AND f.is_ignored = 0 AND f.person_id IN ({ph})
            """,
            [model_ver, *chunk],
        ).fetchall()
        for r in rows:
            ri = row_by_fid.get(int(r["face_id"]))
            if ri is None:
                continue
            pid = int(r["person_id"])
            idx_by_pid[pid].append(ri)
            if not bool(r["is_video"]):
                mid = int(r["media_id"])
                still_media_by_pid[pid].setdefault(mid, []).append((r["file_name"], emb_mat[ri]))

    centroids = np.zeros((len(pids), emb_dim), dtype=np.float32)
    for i, pid in enumerate(pids):
        idxs = idx_by_pid[pid]
        if idxs:
            centroids[i] = _l2_normalize_vec(emb_mat[idxs].mean(axis=0))

    sim_mat = centroids @ centroids.T
    np.fill_diagonal(sim_mat, -2.0)

    rejected: set[tuple[int, int]] = set()
    for rr in conn.execute("SELECT person_a, person_b FROM cluster_rejections").fetchall():
        pa, pb = int(rr["person_a"]), int(rr["person_b"])
        if pa in pid_set and pb in pid_set:
            rejected.add((min(pa, pb), max(pa, pb)))

    iu, ju = np.where(np.triu(sim_mat, k=1) >= float(min_sim))
    raw_pairs: list[tuple[float, int, int]] = []
    for ai, bi in zip(iu.tolist(), ju.tolist()):
        pa, pb = pids[ai], pids[bi]
        if (min(pa, pb), max(pa, pb)) in rejected:
            continue
        raw_pairs.append((float(sim_mat[ai, bi]), pa, pb))
    raw_pairs.sort(key=lambda t: (t[0], meta_by_id[t[1]]["photo_count"] + meta_by_id[t[2]]["photo_count"]), reverse=True)

    allow_sim = float(th["same_photo_allow_sim"])
    out_pairs: list[dict[str, Any]] = []
    for sv, pa, pb in raw_pairs[:limit]:
        ma, mb = meta_by_id[pa], meta_by_id[pb]
        # Keep the named or larger cluster as default "keep" target
        if (mb["name"] and not ma["name"]) or (bool(ma["name"]) == bool(mb["name"]) and mb["photo_count"] > ma["photo_count"]):
            pa, pb = pb, pa
            ma, mb = mb, ma

        map_a = still_media_by_pid[pa]
        map_b = still_media_by_pid[pb]
        shared_mids = set(map_a.keys()) & set(map_b.keys())
        clashes: list[tuple[float, int, str]] = []
        for mid in shared_mids:
            for fn_a, va in map_a[mid]:
                for _, vb in map_b[mid]:
                    ps = float(np.dot(va, vb))
                    if ps < allow_sim:
                        clashes.append((ps, mid, fn_a))
        clashes.sort(key=lambda x: x[0])
        collage_hits = sum(
            1 for _, _, fn in clashes if any(w in str(fn).lower() for w in _COLLAGE_HINT_WORDS)
        )
        if clashes:
            reason = "collage_likely" if collage_hits > 0 else "same_photo_blocked"
        else:
            reason = "no_clash"

        out_pairs.append(
            {
                "person_a": pa,
                "name_a": ma["name"] or f"Person #{pa}",
                "is_named_a": bool(ma["name"]),
                "photo_count_a": int(ma["photo_count"]),
                "cover_a": ma["cover_face_id"],
                "person_b": pb,
                "name_b": mb["name"] or f"Person #{pb}",
                "is_named_b": bool(mb["name"]),
                "photo_count_b": int(mb["photo_count"]),
                "cover_b": mb["cover_face_id"],
                "similarity": round(sv, 4),
                "shared_photos": len(shared_mids),
                "clash_count": len(clashes),
                "collage_hits": collage_hits,
                "worst_clash_sim": round(clashes[0][0], 3) if clashes else None,
                "sample_clashes": [
                    {"media_id": mid, "file_name": fn, "sim": round(ps, 3)}
                    for ps, mid, fn in clashes[:3]
                ],
                "reason": reason,
            }
        )

    result = {
        "pairs": out_pairs,
        "total_above_min": len(raw_pairs),
        "thresholds": th,
        "strictness": strictness,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _CACHE_LOCK:
        if len(_CACHE) > 24:
            _CACHE.clear()
        _CACHE[cache_key] = result
    return result


def _safe_year(ms: Any) -> Optional[int]:
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return None
    if v < 631152000000.0 or v > 2524608000000.0:
        return None
    try:
        return datetime.datetime.utcfromtimestamp(v / 1000.0).year
    except (OverflowError, OSError, ValueError):
        return None


def _pca_basis_3d(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Return (coords_3d, mean_vec, evecs_Dx3, explained_pct)."""
    n = int(vectors.shape[0])
    d = int(vectors.shape[1]) if vectors.ndim == 2 else 512
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((1, d), dtype=np.float32), np.zeros((d, 3), dtype=np.float32), [0.0, 0.0, 0.0]
    X = vectors.astype(np.float32, copy=False)
    mean_v = X.mean(axis=0, keepdims=True)
    if n == 1:
        return np.zeros((1, 3), dtype=np.float32), mean_v, np.zeros((d, 3), dtype=np.float32), [100.0, 0.0, 0.0]
    Xc = X - mean_v
    if n <= 600:
        u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(3, s.shape[0])
        coords = np.zeros((n, 3), dtype=np.float32)
        coords[:, :k] = u[:, :k] * s[:k]
        evecs = np.zeros((d, 3), dtype=np.float32)
        evecs[:, :k] = vt[:k].T
        vars_all = s.astype(np.float64) ** 2
    else:
        cov = (Xc.T @ Xc).astype(np.float64)
        evals, evecs_f = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs_f[:, order[:3]].astype(np.float32)
        coords = (Xc @ evecs).astype(np.float32)
        vars_all = evals
    total_var = float(np.sum(vars_all))
    pct = [0.0, 0.0, 0.0]
    if total_var > 1e-12:
        for i in range(min(3, len(vars_all))):
            pct[i] = round(float(vars_all[i] / total_var * 100.0), 1)
    return coords, mean_v, evecs, pct


def _fibonacci_sphere(n: int, radius: float = 0.85) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    idx = np.arange(n, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / max(1.0, float(n)))
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.cos(phi)
    z = np.sin(phi) * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float32) * radius


def compute_knn_umap_3d(vectors: np.ndarray, k: int = 10, n_iter: int = 85) -> tuple[np.ndarray, list[float]]:
    """
    Deterministic pure-NumPy non-linear 3D manifold layout (PCA-init + cosine k-NN attraction
    + soft inverse-square repulsion). Separates islands far more cleanly than linear PCA while
    requiring zero external packages.
    """
    n = int(vectors.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), [0.0, 0.0, 0.0]
    raw_pca, _, _, pct = _pca_basis_3d(vectors)
    if n <= 2:
        max_abs = float(np.max(np.abs(raw_pca)))
        if max_abs > 1e-6:
            return raw_pca / max_abs, pct
        return _fibonacci_sphere(n, 0.45), pct

    V = _l2_normalize_rows(vectors.astype(np.float32, copy=False))
    p_scale = float(np.percentile(np.linalg.norm(raw_pca, axis=1), 95))
    if p_scale < 1e-5:
        coords = _fibonacci_sphere(n, 0.75)
    else:
        coords = (raw_pca / p_scale) * 0.85 + _fibonacci_sphere(n, 0.04)

    S = np.clip(V @ V.T, -1.0, 1.0)
    np.fill_diagonal(S, -1.0)
    k_eff = max(1, min(k, n - 1))
    nn_idx = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff]
    W_raw = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    nn_sim = np.clip(S[rows, nn_idx], 0.0, 1.0)
    W_raw[rows, nn_idx] = 0.25 + (nn_sim ** 2) * 1.4
    W = 0.5 * (W_raw + W_raw.T)
    is_nbr = W > 0.0
    not_nbr = ~is_nbr
    np.fill_diagonal(not_nbr, False)
    target_d = (0.14 + 0.62 * (1.0 - np.clip(S, 0.0, 1.0))).astype(np.float32)
    rep_scale = float(1.1 / max(10.0, float(n)))
    iters = n_iter if n <= 380 else min(n_iter, 55)

    for step in range(iters):
        t = step / max(1, iters - 1)
        lr = 0.42 * (1.0 - 0.82 * t)
        diff = coords[:, None, :] - coords[None, :, :]  # (n, n, 3)
        dist_sq = np.sum(diff * diff, axis=2) + 1e-4
        dist = np.sqrt(dist_sq)

        force_mag = np.zeros((n, n), dtype=np.float32)
        if np.any(is_nbr):
            force_mag[is_nbr] = -W[is_nbr] * (dist[is_nbr] - target_d[is_nbr]) / dist[is_nbr]
        force_mag[not_nbr] = rep_scale / (dist_sq[not_nbr] + 0.14)

        grad = np.sum(force_mag[:, :, None] * diff, axis=1)
        radii = np.linalg.norm(coords, axis=1, keepdims=True)
        too_far = np.maximum(0.0, radii - 1.15)
        grad -= coords * (too_far * 0.6)

        g_norm = np.linalg.norm(grad, axis=1, keepdims=True)
        max_step = 0.095 * (1.0 - 0.65 * t)
        scale = np.minimum(lr, max_step / np.maximum(g_norm, 1e-6))
        coords = coords + grad * scale
        coords -= coords.mean(axis=0, keepdims=True)

    radii = np.linalg.norm(coords, axis=1)
    r_ref = float(np.percentile(radii, 96)) if n >= 8 else float(np.max(radii))
    if r_ref > 1e-5:
        coords = coords / r_ref
    radii = np.linalg.norm(coords, axis=1)
    over = radii > 1.22
    if np.any(over):
        coords[over] = coords[over] * (1.22 / radii[over, None])
    return coords.astype(np.float32), pct


def get_face_universe(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    min_photos: int = 2,
    max_people: int = 260,
    layout: str = "umap",
) -> dict[str, Any]:
    """
    Build the 3D Face Universe:
      - Non-linear cosine k-NN 3D islands (or linear PCA for comparison).
      - Exact 512-D top neighbors per island (zero 3D compression error).
      - Co-occurrence social gravity links computed in O(N) Python.
      - Era/year span + quality + video count + deep cosmic background starfield.
    """
    t0 = time.perf_counter()
    eff_layout = "pca" if layout == "pca" else "umap"
    eff_min = max(1, min(500, int(min_photos)))
    eff_max = max(12, min(550, int(max_people)))
    sig = _db_sig(conn, model_ver)
    th = get_model_thresholds(model_ver, strictness)
    cache_key = ("universe", sig, strictness, eff_min, eff_max, eff_layout)
    with _CACHE_LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    total_people_all = int(
        conn.execute(
            "SELECT COUNT(DISTINCT person_id) FROM faces WHERE model_version = ? AND is_ignored = 0 AND person_id IS NOT NULL",
            (model_ver,),
        ).fetchone()[0]
    )
    total_faces_all = int(
        conn.execute(
            "SELECT COUNT(*) FROM faces WHERE model_version = ? AND is_ignored = 0",
            (model_ver,),
        ).fetchone()[0]
    )
    meta_all = _load_person_meta_and_stats(conn, model_ver, min_photos=eff_min)
    meta = meta_all[:eff_max]
    search_index = [
        {
            "person_id": int(r["person_id"]),
            "name": r["name"] or f"Person #{r['person_id']}",
            "is_named": bool(r["name"]),
            "photo_count": int(r["photo_count"]),
            "cover_face_id": r["cover_face_id"],
        }
        for r in meta_all[:550]
    ]

    if not meta:
        return {
            "nodes": [],
            "stars": [],
            "search_index": search_index,
            "co_edges": [],
            "year_range": [None, None],
            "layout": eff_layout,
            "explained_variance": [0.0, 0.0, 0.0],
            "total_people_all": total_people_all,
            "total_faces_all": total_faces_all,
            "matching_people": 0,
            "thresholds": th,
            "strictness": strictness,
            "model_version": model_ver,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    pids = [int(r["person_id"]) for r in meta]
    pid_set = set(pids)
    emb_mat, row_by_fid, emb_dim = _get_shared_embeddings(conn, model_ver)

    idx_by_pid: dict[int, list[int]] = {pid: [] for pid in pids}
    years_by_pid: dict[int, list[int]] = defaultdict(list)
    qual_sum: dict[int, float] = defaultdict(float)
    qual_cnt: dict[int, int] = defaultdict(int)
    vid_cnt: dict[int, int] = defaultdict(int)
    media_people: dict[int, set[int]] = defaultdict(set)

    for start in range(0, len(pids), 400):
        chunk = pids[start : start + 400]
        ph = ",".join("?" for _ in chunk)
        frows = conn.execute(
            f"""
            SELECT f.face_id, f.person_id, f.media_id, f.quality_score, m.date_taken_ms, m.is_video
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            WHERE f.model_version = ? AND f.is_ignored = 0 AND f.person_id IN ({ph})
            """,
            [model_ver, *chunk],
        ).fetchall()
        for fr in frows:
            pid = int(fr["person_id"])
            ri = row_by_fid.get(int(fr["face_id"]))
            if ri is not None:
                idx_by_pid[pid].append(ri)
            qual_sum[pid] += float(fr["quality_score"] or 0.0)
            qual_cnt[pid] += 1
            if fr["is_video"]:
                vid_cnt[pid] += 1
            yr = _safe_year(fr["date_taken_ms"])
            if yr is not None:
                years_by_pid[pid].append(yr)
            media_people[int(fr["media_id"])].add(pid)

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    for mpids in media_people.values():
        if len(mpids) < 2 or len(mpids) > 28:
            continue
        for a, b in itertools.combinations(sorted(mpids), 2):
            pair_counts[(a, b)] += 1

    co_by_pid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    co_edges: list[dict[str, Any]] = []
    for (a, b), cnt in sorted(pair_counts.items(), key=lambda kv: -kv[1]):
        if cnt < 2:
            break
        co_by_pid[a].append((b, cnt))
        co_by_pid[b].append((a, cnt))
        if len(co_edges) < 420:
            co_edges.append({"a": a, "b": b, "count": cnt})

    centroids = np.zeros((len(pids), emb_dim), dtype=np.float32)
    cohesions: list[float] = []
    min_sims: list[float] = []
    for i, pid in enumerate(pids):
        idxs = idx_by_pid.get(pid)
        if not idxs:
            cohesions.append(0.0)
            min_sims.append(0.0)
            continue
        mat = emb_mat[idxs]
        c = _l2_normalize_vec(mat.mean(axis=0))
        centroids[i] = c
        sims = mat @ c
        cohesions.append(round(float(np.mean(sims)), 3))
        min_sims.append(round(float(np.min(sims)), 3))

    _, mean_v, evecs, pct = _pca_basis_3d(centroids)
    if eff_layout == "pca":
        coords, pct = compute_pca_3d(centroids)
    else:
        coords, _ = compute_knn_umap_3d(centroids, k=10, n_iter=85)

    sim_mat = np.clip(centroids @ centroids.T, -1.0, 1.0)
    np.fill_diagonal(sim_mat, -2.0)

    rej_pairs: set[tuple[int, int]] = set()
    for r in conn.execute("SELECT person_a, person_b FROM cluster_rejections").fetchall():
        pa, pb = int(r["person_a"]), int(r["person_b"])
        if pa in pid_set and pb in pid_set:
            rej_pairs.add((min(pa, pb), max(pa, pb)))

    all_years: list[int] = []
    nodes: list[dict[str, Any]] = []
    for i, r in enumerate(meta):
        pid = pids[i]
        yrs = sorted(years_by_pid.get(pid, []))
        if yrs:
            all_years.extend((yrs[0], yrs[-1]))
        top_n_idx = np.argsort(-sim_mat[i])[:6]
        top_neighbors = []
        for j in top_n_idx:
            sv = float(sim_mat[i, j])
            if sv <= -1.5:
                continue
            npid = pids[int(j)]
            top_neighbors.append(
                {
                    "person_id": npid,
                    "sim": round(sv, 3),
                    "rejected": (min(pid, npid), max(pid, npid)) in rej_pairs,
                }
            )
        co_list = [
            {"person_id": opid, "count": cnt}
            for opid, cnt in sorted(co_by_pid.get(pid, []), key=lambda x: -x[1])[:5]
        ]
        qc = max(1, qual_cnt[pid])
        nodes.append(
            {
                "person_id": pid,
                "name": r["name"] or f"Person #{pid}",
                "is_named": bool(r["name"]),
                "is_pinned": bool(r["is_pinned"]),
                "is_hidden": bool(r["is_hidden"]),
                "photo_count": int(r["photo_count"]),
                "face_count": int(r["face_count"]),
                "video_face_count": int(vid_cnt[pid]),
                "cover_face_id": r["cover_face_id"],
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "z": round(float(coords[i, 2]), 4),
                "cohesion": cohesions[i],
                "min_sim": min_sims[i],
                "avg_quality": round(float(qual_sum[pid] / qc), 3),
                "first_year": yrs[0] if yrs else None,
                "last_year": yrs[-1] if yrs else None,
                "median_year": yrs[len(yrs) // 2] if yrs else None,
                "top_neighbors": top_neighbors,
                "co_people": co_list,
            }
        )

    stars: list[list[float]] = []
    extra_rows = conn.execute(
        """
        SELECT f.face_id, f.person_id
        FROM faces f
        WHERE f.model_version = ? AND f.is_ignored = 0 AND f.person_id IS NOT NULL
        GROUP BY f.person_id
        ORDER BY MAX(f.quality_score) DESC
        LIMIT 1400
        """,
        (model_ver,),
    ).fetchall()
    extra_vecs: list[np.ndarray] = []
    for er in extra_rows:
        if int(er["person_id"]) in pid_set:
            continue
        ri = row_by_fid.get(int(er["face_id"]))
        if ri is not None:
            extra_vecs.append(emb_mat[ri])
            if len(extra_vecs) >= 650:
                break
    if extra_vecs and evecs.size > 0:
        emat = np.vstack(extra_vecs).astype(np.float32, copy=False)
        ec = (emat - mean_v) @ evecs
        enorm = float(np.percentile(np.linalg.norm(ec, axis=1), 95)) if ec.shape[0] > 4 else 1.0
        if enorm > 1e-5:
            ec = (ec / enorm) * 1.15
        er = np.linalg.norm(ec, axis=1, keepdims=True)
        ec = np.where(er < 0.35, ec * 1.8, ec)
        stars = [
            [round(float(ec[i, 0]), 3), round(float(ec[i, 1]), 3), round(float(ec[i, 2]), 3)]
            for i in range(ec.shape[0])
        ]

    year_range = [min(all_years), max(all_years)] if all_years else [None, None]
    result = {
        "nodes": nodes,
        "stars": stars,
        "search_index": search_index,
        "co_edges": co_edges,
        "year_range": year_range,
        "layout": eff_layout,
        "explained_variance": pct,
        "total_people_all": total_people_all,
        "total_faces_all": total_faces_all,
        "matching_people": len(meta_all),
        "thresholds": th,
        "strictness": strictness,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _CACHE_LOCK:
        if len(_CACHE) > 24:
            _CACHE.clear()
        _CACHE[cache_key] = result
    return result


def get_universe_island(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    person_id: int,
    max_faces: int = 240,
    neighbor_faces: int = 36,
) -> dict[str, Any]:
    """
    Fly inside one person's private 3D Star Cluster:
      - Core faces sit at center (radius proportional to 1 - sim_to_centroid).
      - Outliers float visibly toward the outer rim.
      - Foreign nearest-neighbor faces (true 512-D across ALL 50k+ faces!) orbit outside the shell.
    """
    t0 = time.perf_counter()
    sig = _db_sig(conn, model_ver)
    th = get_model_thresholds(model_ver, strictness)
    eff_max = max(20, min(500, int(max_faces)))
    eff_nbr = max(0, min(64, int(neighbor_faces)))
    cache_key = ("island", sig, strictness, int(person_id), eff_max, eff_nbr)
    with _CACHE_LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    prow = conn.execute(
        "SELECT person_id, name, is_hidden, is_pinned, cover_face_id FROM persons WHERE person_id = ?",
        (person_id,),
    ).fetchone()
    if not prow:
        raise KeyError(f"Person {person_id} not found")

    emb_mat, row_by_fid, _ = _get_shared_embeddings(conn, model_ver)
    fid_by_row = {ri: fid for fid, ri in row_by_fid.items()}

    frows = conn.execute(
        """
        SELECT f.face_id, f.media_id, f.quality_score, f.det_score, f.assignment_source,
               f.video_timestamp_ms, m.file_name, m.date_taken_ms, m.is_video
        FROM faces f
        INNER JOIN media_items m ON m.media_id = f.media_id
        WHERE f.person_id = ? AND f.model_version = ? AND f.is_ignored = 0
        ORDER BY m.date_taken_ms ASC
        """,
        (person_id, model_ver),
    ).fetchall()
    valid_rows = [r for r in frows if int(r["face_id"]) in row_by_fid]
    total_faces = len(valid_rows)
    if total_faces == 0:
        return {
            "person": {
                "person_id": int(prow["person_id"]),
                "name": prow["name"] or f"Person #{prow['person_id']}",
                "is_named": bool(prow["name"]),
                "cover_face_id": prow["cover_face_id"],
                "total_faces": 0,
                "cohesion": 0.0,
            },
            "faces": [],
            "neighbors": [],
            "year_range": [None, None],
            "thresholds": th,
            "strictness": strictness,
            "model_version": model_ver,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    all_idxs = [row_by_fid[int(r["face_id"])] for r in valid_rows]
    all_mat = emb_mat[all_idxs]
    centroid = _l2_normalize_vec(all_mat.mean(axis=0))
    all_sims = np.clip(all_mat @ centroid, -1.0, 1.0)
    cohesion = float(np.mean(all_sims))

    if total_faces <= eff_max:
        picked = list(range(total_faces))
    else:
        chosen: set[int] = set()
        n_out = max(12, int(eff_max * 0.30))
        n_best = max(12, int(eff_max * 0.25))
        for idx in np.argsort(all_sims)[:n_out]:
            chosen.add(int(idx))
        qual_order = sorted(range(total_faces), key=lambda i: -float(valid_rows[i]["quality_score"] or 0.0))
        for idx in qual_order:
            if len(chosen) >= n_out + n_best:
                break
            chosen.add(idx)
        step = max(1.0, total_faces / max(1, eff_max - len(chosen)))
        pos = 0.0
        while len(chosen) < eff_max and int(pos) < total_faces:
            chosen.add(int(pos))
            pos += step
        for idx in range(total_faces):
            if len(chosen) >= eff_max:
                break
            chosen.add(idx)
        picked = sorted(chosen)

    p_rows = [valid_rows[i] for i in picked]
    p_mat = all_mat[picked]
    p_sims = all_sims[picked]
    p_fids_set = {int(r["face_id"]) for r in valid_rows}

    foreign_items: list[dict[str, Any]] = []
    foreign_vecs: list[np.ndarray] = []
    if eff_nbr > 0 and emb_mat.shape[0] > total_faces:
        global_sims = emb_mat @ centroid
        top_k = min(emb_mat.shape[0], total_faces + eff_nbr * 8 + 40)
        cand_rows = np.argpartition(-global_sims, top_k - 1)[:top_k]
        cand_rows = cand_rows[np.argsort(-global_sims[cand_rows])]
        cand_fids = [fid_by_row[int(ri)] for ri in cand_rows if fid_by_row.get(int(ri)) not in p_fids_set]
        cand_fids = cand_fids[: max(eff_nbr * 6, 120)]
        meta_by_fid: dict[int, sqlite3.Row] = {}
        for start in range(0, len(cand_fids), 300):
            chunk = cand_fids[start : start + 300]
            ph = ",".join("?" for _ in chunk)
            mrows = conn.execute(
                f"""
                SELECT f.face_id, f.person_id, f.media_id, f.quality_score, f.det_score,
                       f.video_timestamp_ms, m.file_name, m.date_taken_ms, m.is_video,
                       p.name AS person_name
                FROM faces f
                INNER JOIN media_items m ON m.media_id = f.media_id
                LEFT JOIN persons p ON p.person_id = f.person_id
                WHERE f.face_id IN ({ph}) AND f.is_ignored = 0 AND (f.person_id IS NULL OR f.person_id != ?)
                """,
                [*chunk, person_id],
            ).fetchall()
            for mr in mrows:
                meta_by_fid[int(mr["face_id"])] = mr
        per_person_cap: dict[int, int] = defaultdict(int)
        for fid in cand_fids:
            mr = meta_by_fid.get(fid)
            if not mr:
                continue
            opid = int(mr["person_id"]) if mr["person_id"] is not None else -1
            if opid > 0 and per_person_cap[opid] >= 3:
                continue
            ri = row_by_fid[fid]
            sim_val = float(global_sims[ri])
            if sim_val < max(0.18, th["snn_min_sim"] - 0.14):
                break
            per_person_cap[opid] += 1
            foreign_vecs.append(emb_mat[ri])
            foreign_items.append(
                {
                    "face_id": fid,
                    "person_id": opid if opid > 0 else None,
                    "person_name": mr["person_name"] or (f"Person #{opid}" if opid > 0 else "Unassigned"),
                    "media_id": int(mr["media_id"]),
                    "file_name": mr["file_name"] or "",
                    "date_taken_ms": mr["date_taken_ms"],
                    "year": _safe_year(mr["date_taken_ms"]),
                    "is_video": bool(mr["is_video"]),
                    "video_timestamp_ms": mr["video_timestamp_ms"],
                    "quality_score": round(float(mr["quality_score"] or 0.0), 3),
                    "det_score": round(float(mr["det_score"] or 0.0), 3),
                    "sim": round(sim_val, 3),
                    "is_foreign": True,
                }
            )
            if len(foreign_items) >= eff_nbr:
                break

    n_p = len(p_rows)
    n_f = len(foreign_items)
    p_raw, _, evecs, _ = _pca_basis_3d(p_mat)
    p_dir = p_raw.copy()
    p_norm = np.linalg.norm(p_dir, axis=1, keepdims=True)
    fallback_sphere = _fibonacci_sphere(n_p, 1.0)
    p_dir = np.where(p_norm > 1e-5, p_dir / np.maximum(p_norm, 1e-5), fallback_sphere)
    p_radii = 0.06 + 0.78 * np.clip((1.0 - p_sims) / 0.58, 0.0, 1.0)
    p_coords = p_dir * p_radii[:, None]

    if n_p >= 3:
        for _ in range(18):
            diff = p_coords[:, None, :] - p_coords[None, :, :]
            d2 = np.sum(diff * diff, axis=2) + 1e-4
            np.fill_diagonal(d2, 999.0)
            rep = (0.008 / (d2 + 0.04)) * (d2 < 0.16)
            grad = np.sum(rep[:, :, None] * diff, axis=1)
            p_coords = p_coords + np.clip(grad, -0.05, 0.05)
            rn = np.linalg.norm(p_coords, axis=1, keepdims=True)
            p_coords = np.where(rn > 1e-5, p_coords * (p_radii[:, None] / np.maximum(rn, 1e-5)), p_coords)

    f_coords = np.zeros((n_f, 3), dtype=np.float32)
    if n_f > 0:
        f_mat = np.vstack(foreign_vecs).astype(np.float32, copy=False)
        if evecs.size > 0:
            f_dir = (f_mat - centroid[None, :]) @ evecs
        else:
            f_dir = _fibonacci_sphere(n_f, 1.0)
        fn = np.linalg.norm(f_dir, axis=1, keepdims=True)
        fb = _fibonacci_sphere(n_f, 1.0)
        f_dir = np.where(fn > 1e-5, f_dir / np.maximum(fn, 1e-5), fb)
        f_sims = np.array([it["sim"] for it in foreign_items], dtype=np.float32)
        f_radii = 0.96 + 0.30 * np.clip((0.75 - f_sims) / 0.55, 0.0, 1.0)
        f_coords = f_dir * f_radii[:, None]
        combined_mat = np.vstack([p_mat, f_mat])
    else:
        combined_mat = p_mat

    combined_fids = [int(r["face_id"]) for r in p_rows] + [it["face_id"] for it in foreign_items]
    local_sim = np.clip(combined_mat @ combined_mat.T, -1.0, 1.0)
    np.fill_diagonal(local_sim, -2.0)

    all_years: list[int] = []
    faces_out: list[dict[str, Any]] = []
    for i, r in enumerate(p_rows):
        yr = _safe_year(r["date_taken_ms"])
        if yr is not None:
            all_years.append(yr)
        nbr_idx = np.argsort(-local_sim[i])[:6]
        top_nbrs = [
            {"face_id": combined_fids[int(j)], "sim": round(float(local_sim[i, j]), 3), "is_foreign": int(j) >= n_p}
            for j in nbr_idx
            if float(local_sim[i, j]) > -1.5
        ]
        faces_out.append(
            {
                "face_id": int(r["face_id"]),
                "media_id": int(r["media_id"]),
                "file_name": r["file_name"] or "",
                "date_taken_ms": r["date_taken_ms"],
                "year": yr,
                "is_video": bool(r["is_video"]),
                "video_timestamp_ms": r["video_timestamp_ms"],
                "quality_score": round(float(r["quality_score"] or 0.0), 3),
                "det_score": round(float(r["det_score"] or 0.0), 3),
                "is_locked": int(r["assignment_source"] or 0) != 0,
                "sim": round(float(p_sims[i]), 3),
                "x": round(float(p_coords[i, 0]), 4),
                "y": round(float(p_coords[i, 1]), 4),
                "z": round(float(p_coords[i, 2]), 4),
                "is_foreign": False,
                "top_neighbors": top_nbrs,
            }
        )

    for k_idx, it in enumerate(foreign_items):
        row_i = n_p + k_idx
        nbr_idx = np.argsort(-local_sim[row_i])[:6]
        it["top_neighbors"] = [
            {"face_id": combined_fids[int(j)], "sim": round(float(local_sim[row_i, j]), 3), "is_foreign": int(j) >= n_p}
            for j in nbr_idx
            if float(local_sim[row_i, j]) > -1.5
        ]
        it["x"] = round(float(f_coords[k_idx, 0]), 4)
        it["y"] = round(float(f_coords[k_idx, 1]), 4)
        it["z"] = round(float(f_coords[k_idx, 2]), 4)

    p_cover = prow["cover_face_id"] or faces_out[int(np.argmax(p_sims))]["face_id"]
    p5 = float(np.percentile(all_sims, 5)) if total_faces >= 5 else float(np.min(all_sims))
    outlier_thresh = round(max(0.20, min(th["snn_min_sim"], p5)), 3)

    result = {
        "person": {
            "person_id": int(prow["person_id"]),
            "name": prow["name"] or f"Person #{prow['person_id']}",
            "is_named": bool(prow["name"]),
            "is_pinned": bool(prow["is_pinned"]),
            "cover_face_id": p_cover,
            "total_faces": total_faces,
            "shown_faces": n_p,
            "cohesion": round(cohesion, 3),
            "outlier_thresh": outlier_thresh,
        },
        "faces": faces_out,
        "neighbors": foreign_items,
        "year_range": [min(all_years), max(all_years)] if all_years else [None, None],
        "thresholds": th,
        "strictness": strictness,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _CACHE_LOCK:
        if len(_CACHE) > 24:
            _CACHE.clear()
        _CACHE[cache_key] = result
    return result


def _pair_distance_fidelity(vectors: np.ndarray, coords_3d: np.ndarray, max_samples: int = 140) -> float:
    """Honest Pearson correlation r between exact 512-D cosine distance and plotted 3D Euclidean distance."""
    n = int(vectors.shape[0])
    if n < 4:
        return 1.0
    if n > max_samples:
        step = np.linspace(0, n - 1, max_samples).astype(np.int64)
        V = vectors[step]
        C = coords_3d[step]
    else:
        V = vectors
        C = coords_3d
    tri = np.triu_indices(V.shape[0], k=1)
    true_d = np.clip(1.0 - (V @ V.T), 0.0, 2.0)[tri]
    diff = C[:, None, :] - C[None, :, :]
    d3 = np.sqrt(np.sum(diff * diff, axis=2))[tri]
    if np.std(true_d) < 1e-6 or np.std(d3) < 1e-6:
        return 0.0
    return round(float(np.corrcoef(true_d, d3)[0, 1]), 3)


def get_raw_faces_space(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    mode: str = "raw_pca",
    max_faces: int = 750,
    dim_x: int = 0,
    dim_y: int = 1,
    dim_z: int = 2,
    person_id: Optional[int] = None,
) -> dict[str, Any]:
    """
    Pure, untouched individual-face 3D vector views (ZERO k-NN, ZERO repulsion, ZERO centroids):
      - raw_pca:  exact linear (PC1, PC2, PC3) shadow of raw L2-normalized 512-D face vectors.
      - raw_axes: literal untouched raw coordinates (vec[dim_x], vec[dim_y], vec[dim_z]).
    Uniformly scaled across all 3 axes solely to fit inside [-1, 1] without distorting axis ratios.
    """
    t0 = time.perf_counter()
    eff_mode = "raw_axes" if mode == "raw_axes" else "raw_pca"
    eff_max = max(50, min(2000, int(max_faces)))
    emb_mat, row_by_fid, emb_dim = _get_shared_embeddings(conn, model_ver)
    dx = max(0, min(emb_dim - 1, int(dim_x)))
    dy = max(0, min(emb_dim - 1, int(dim_y)))
    dz = max(0, min(emb_dim - 1, int(dim_z)))

    sig = _db_sig(conn, model_ver)
    cache_key = ("raw_faces", sig, eff_mode, eff_max, dx, dy, dz, person_id)
    with _CACHE_LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    total_faces_all = int(emb_mat.shape[0])
    if total_faces_all == 0:
        return {
            "faces": [],
            "mode": eff_mode,
            "dims": [dx, dy, dz],
            "emb_dim": emb_dim,
            "top_var_dims": [0, 1, 2],
            "explained_variance": [0.0, 0.0, 0.0],
            "distance_fidelity": 1.0,
            "total_faces_all": 0,
            "shown_faces": 0,
            "scale_factor": 1.0,
            "year_range": [None, None],
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    if person_id is not None:
        rows = conn.execute(
            """
            SELECT f.face_id, f.media_id, f.person_id, f.quality_score, f.video_timestamp_ms,
                   m.file_name, m.date_taken_ms, m.is_video, p.name AS person_name
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.model_version = ? AND f.is_ignored = 0 AND f.person_id = ?
            ORDER BY f.quality_score DESC
            LIMIT ?
            """,
            (model_ver, int(person_id), eff_max),
        ).fetchall()
    else:
        # Stratified draw favoring high-quality faces from diverse people so real clusters are visible
        rows = conn.execute(
            """
            SELECT f.face_id, f.media_id, f.person_id, f.quality_score, f.video_timestamp_ms,
                   m.file_name, m.date_taken_ms, m.is_video, p.name AS person_name
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.model_version = ? AND f.is_ignored = 0
            ORDER BY (CASE WHEN p.name IS NOT NULL THEN 0 ELSE 1 END) ASC, f.quality_score DESC
            LIMIT ?
            """,
            (model_ver, min(eff_max * 3, 6000)),
        ).fetchall()
        # Cap per person so 1 huge cluster doesn't drown out everyone else in the untouched view
        picked_rows = []
        per_p: dict[int, int] = defaultdict(int)
        cap = max(8, eff_max // 28)
        for r in rows:
            pid = int(r["person_id"]) if r["person_id"] is not None else -1
            if pid > 0 and per_p[pid] >= cap:
                continue
            per_p[pid] += 1
            picked_rows.append(r)
            if len(picked_rows) >= eff_max:
                break
        rows = picked_rows

    valid = [r for r in rows if int(r["face_id"]) in row_by_fid]
    if not valid:
        return {
            "faces": [],
            "mode": eff_mode,
            "dims": [dx, dy, dz],
            "emb_dim": emb_dim,
            "top_var_dims": [0, 1, 2],
            "explained_variance": [0.0, 0.0, 0.0],
            "distance_fidelity": 1.0,
            "total_faces_all": total_faces_all,
            "shown_faces": 0,
            "scale_factor": 1.0,
            "year_range": [None, None],
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    idxs = [row_by_fid[int(r["face_id"])] for r in valid]
    X = emb_mat[idxs].astype(np.float32, copy=False)

    # Top raw dimensions by true variance across these faces (for 1-click Raw Axes exploration)
    col_vars = np.var(X, axis=0)
    top_var_dims = [int(i) for i in np.argsort(-col_vars)[:8]]

    if eff_mode == "raw_axes":
        raw_coords = X[:, [dx, dy, dz]].copy()
        pct = [
            round(float(col_vars[dx] / max(1e-12, float(np.sum(col_vars))) * 100.0), 2),
            round(float(col_vars[dy] / max(1e-12, float(np.sum(col_vars))) * 100.0), 2),
            round(float(col_vars[dz] / max(1e-12, float(np.sum(col_vars))) * 100.0), 2),
        ]
        max_abs = float(np.max(np.abs(raw_coords)))
        scale_factor = max_abs if max_abs > 1e-6 else 1.0
        coords = raw_coords / scale_factor
    else:
        raw_coords, _, _, pct = _pca_basis_3d(X)
        max_abs = float(np.max(np.abs(raw_coords)))
        scale_factor = max_abs if max_abs > 1e-6 else 1.0
        coords = raw_coords / scale_factor

    fidelity = _pair_distance_fidelity(X, coords)
    all_years: list[int] = []
    faces_out: list[dict[str, Any]] = []
    for i, r in enumerate(valid):
        yr = _safe_year(r["date_taken_ms"])
        if yr is not None:
            all_years.append(yr)
        pid = int(r["person_id"]) if r["person_id"] is not None else None
        faces_out.append(
            {
                "face_id": int(r["face_id"]),
                "media_id": int(r["media_id"]),
                "person_id": pid,
                "person_name": r["person_name"] or (f"Person #{pid}" if pid is not None else "Unassigned"),
                "is_named": bool(r["person_name"]),
                "file_name": r["file_name"] or "",
                "date_taken_ms": r["date_taken_ms"],
                "year": yr,
                "is_video": bool(r["is_video"]),
                "video_timestamp_ms": r["video_timestamp_ms"],
                "quality_score": round(float(r["quality_score"] or 0.0), 3),
                "x": round(float(coords[i, 0]), 5),
                "y": round(float(coords[i, 1]), 5),
                "z": round(float(coords[i, 2]), 5),
                "raw_x": round(float(raw_coords[i, 0]), 5),
                "raw_y": round(float(raw_coords[i, 1]), 5),
                "raw_z": round(float(raw_coords[i, 2]), 5),
            }
        )

    result = {
        "faces": faces_out,
        "mode": eff_mode,
        "dims": [dx, dy, dz],
        "emb_dim": emb_dim,
        "top_var_dims": top_var_dims,
        "explained_variance": pct,
        "distance_fidelity": fidelity,
        "total_faces_all": total_faces_all,
        "shown_faces": len(faces_out),
        "scale_factor": round(scale_factor, 5),
        "year_range": [min(all_years), max(all_years)] if all_years else [None, None],
        "strictness": strictness,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _CACHE_LOCK:
        if len(_CACHE) > 24:
            _CACHE.clear()
        _CACHE[cache_key] = result
    return result


def get_face_metric_radar(
    conn: sqlite3.Connection,
    model_ver: int,
    strictness: str,
    face_id: int,
    limit: int = 140,
    include_far: bool = False,
) -> dict[str, Any]:
    """
    Exact 512-D Metric Radar centered on ONE face at EXACT (0, 0, 0):
      - Searches ALL faces in the entire library (60k+) via exact dot product.
      - Every returned face sits at EXACT 3D radius r = cosine_dist = (1 - sim) (ZERO radial distortion!).
      - Pure PCA direction around the target vector (ZERO repulsion changing radii!).
    """
    t0 = time.perf_counter()
    eff_limit = max(24, min(280, int(limit)))
    emb_mat, row_by_fid, _ = _get_shared_embeddings(conn, model_ver)
    if face_id not in row_by_fid:
        raise KeyError(f"Face {face_id} not found for model version {model_ver}")

    fid_by_row = {ri: fid for fid, ri in row_by_fid.items()}
    t_row = row_by_fid[face_id]
    t_vec = emb_mat[t_row]
    all_sims = np.clip(emb_mat @ t_vec, -1.0, 1.0)
    all_sims[t_row] = -2.0
    total_faces = int(emb_mat.shape[0])

    if total_faces <= 1:
        picked_rows = np.array([], dtype=np.int64)
    elif include_far and total_faces > eff_limit:
        n_near = int(eff_limit * 0.72)
        n_far = eff_limit - n_near
        near_idx = np.argpartition(-all_sims, min(n_near, total_faces - 1) - 1)[:n_near]
        near_set = set(int(x) for x in near_idx) | {t_row}
        # Evenly sample across similarity spectrum so outer d=0.4..0.9 shells are visible
        order = np.argsort(-all_sims)
        rem = [int(i) for i in order if int(i) not in near_set]
        if rem:
            step = np.linspace(0, len(rem) - 1, min(n_far, len(rem))).astype(np.int64)
            far_idx = np.array([rem[int(s)] for s in step], dtype=np.int64)
            picked_rows = np.concatenate([near_idx, far_idx])
        else:
            picked_rows = near_idx
    else:
        k = min(eff_limit, total_faces - 1)
        picked_rows = np.argpartition(-all_sims, k - 1)[:k]

    if picked_rows.size > 0:
        picked_rows = picked_rows[np.argsort(-all_sims[picked_rows])]

    query_fids = [face_id] + [fid_by_row[int(ri)] for ri in picked_rows]
    meta_by_fid: dict[int, sqlite3.Row] = {}
    for start in range(0, len(query_fids), 350):
        chunk = query_fids[start : start + 350]
        ph = ",".join("?" for _ in chunk)
        mrows = conn.execute(
            f"""
            SELECT f.face_id, f.media_id, f.person_id, f.quality_score, f.video_timestamp_ms,
                   m.file_name, m.date_taken_ms, m.is_video, p.name AS person_name
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.face_id IN ({ph})
            """,
            chunk,
        ).fetchall()
        for mr in mrows:
            meta_by_fid[int(mr["face_id"])] = mr

    t_meta = meta_by_fid.get(face_id)
    if not t_meta:
        raise KeyError(f"Face {face_id} metadata missing")
    t_pid = int(t_meta["person_id"]) if t_meta["person_id"] is not None else None
    target_obj = {
        "face_id": face_id,
        "media_id": int(t_meta["media_id"]),
        "person_id": t_pid,
        "person_name": t_meta["person_name"] or (f"Person #{t_pid}" if t_pid is not None else "Unassigned"),
        "is_named": bool(t_meta["person_name"]),
        "file_name": t_meta["file_name"] or "",
        "date_taken_ms": t_meta["date_taken_ms"],
        "year": _safe_year(t_meta["date_taken_ms"]),
        "is_video": bool(t_meta["is_video"]),
        "video_timestamp_ms": t_meta["video_timestamp_ms"],
        "quality_score": round(float(t_meta["quality_score"] or 0.0), 3),
        "sim": 1.0,
        "cosine_dist": 0.0,
        "angle_deg": 0.0,
        "chord_dist": 0.0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "is_target": True,
        "same_person": True,
    }

    faces_out: list[dict[str, Any]] = []
    same_cnt = 0
    diff_cnt = 0
    if picked_rows.size > 0:
        rel = emb_mat[picked_rows] - t_vec[None, :]
        _, _, evecs, _ = _pca_basis_3d(rel)
        dirs = (rel @ evecs) if evecs.size > 0 else _fibonacci_sphere(int(picked_rows.size), 1.0)
        dn = np.linalg.norm(dirs, axis=1, keepdims=True)
        fb = _fibonacci_sphere(int(picked_rows.size), 1.0)
        dirs = np.where(dn > 1e-5, dirs / np.maximum(dn, 1e-5), fb)

        # EXACT radius = true 512-D cosine distance (1 - sim) — NO repulsion, NO distortion!
        for i, ri in enumerate(picked_rows):
            fid = fid_by_row[int(ri)]
            mr = meta_by_fid.get(fid)
            if not mr:
                continue
            sv = float(np.clip(all_sims[int(ri)], -1.0, 1.0))
            cos_d = 1.0 - sv
            # Keep radius exact to cosine_dist (clamped only against negative/degenerate 0)
            rad = max(0.0, min(1.5, cos_d))
            ang = float(np.degrees(np.arccos(sv)))
            chord = float(np.sqrt(max(0.0, 2.0 * (1.0 - sv))))
            pid = int(mr["person_id"]) if mr["person_id"] is not None else None
            is_same = (t_pid is not None and pid == t_pid)
            if is_same:
                same_cnt += 1
            else:
                diff_cnt += 1
            faces_out.append(
                {
                    "face_id": fid,
                    "media_id": int(mr["media_id"]),
                    "person_id": pid,
                    "person_name": mr["person_name"] or (f"Person #{pid}" if pid is not None else "Unassigned"),
                    "is_named": bool(mr["person_name"]),
                    "file_name": mr["file_name"] or "",
                    "date_taken_ms": mr["date_taken_ms"],
                    "year": _safe_year(mr["date_taken_ms"]),
                    "is_video": bool(mr["is_video"]),
                    "video_timestamp_ms": mr["video_timestamp_ms"],
                    "quality_score": round(float(mr["quality_score"] or 0.0), 3),
                    "sim": round(sv, 4),
                    "cosine_dist": round(cos_d, 4),
                    "angle_deg": round(ang, 1),
                    "chord_dist": round(chord, 4),
                    "x": round(float(dirs[i, 0] * rad), 5),
                    "y": round(float(dirs[i, 1] * rad), 5),
                    "z": round(float(dirs[i, 2] * rad), 5),
                    "is_target": False,
                    "same_person": is_same,
                }
            )

    return {
        "target": target_obj,
        "faces": faces_out,
        "ring_guides": [0.2, 0.4, 0.6, 0.8],
        "same_count": same_cnt,
        "diff_count": diff_cnt,
        "searched_faces": total_faces,
        "include_far": bool(include_far),
        "strictness": strictness,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
