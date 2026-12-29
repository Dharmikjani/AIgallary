import sqlite3
import threading
import time
from typing import Any, Optional

import numpy as np

from config import MODEL_THRESHOLDS, get_model_thresholds
from db import decode_vec

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}
_EMB_CACHE: dict[str, Any] = {"key": None, "mat": None, "row_by_fid": {}, "dim": 512}


def invalidate_vector_lab_cache(clear_embeddings: bool = False) -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
        if clear_embeddings:
            _EMB_CACHE.update({"key": None, "mat": None, "row_by_fid": {}, "dim": 512})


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
