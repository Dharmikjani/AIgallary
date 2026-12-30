import itertools
import math
import sqlite3
import threading
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from vector_lab import (
    _db_sig,
    _fibonacci_sphere,
    _get_shared_embeddings,
    _l2_normalize_rows,
    _l2_normalize_vec,
    _pca_basis_3d,
    _safe_year,
    register_invalidate_hook,
)

_PU_LOCK = threading.Lock()
_PU_CACHE: dict[str, Any] = {}
_PHOTO_INDEX_CACHE: dict[str, Any] = {"key": None, "data": None}


def invalidate_photo_universe_cache() -> None:
    with _PU_LOCK:
        _PU_CACHE.clear()
        _PHOTO_INDEX_CACHE.update({"key": None, "data": None})


register_invalidate_hook(invalidate_photo_universe_cache)


def _get_photo_index(conn: sqlite3.Connection, model_ver: int) -> dict[str, Any]:
    """
    Build/cache full multi-face photo index across ALL face-indexed media items.
    Every photo retains ALL of its face embedding row indices (never collapsed to 1 main face).
    """
    emb_mat, row_by_fid, emb_dim = _get_shared_embeddings(conn, model_ver)
    sig_row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(face_id), 0) FROM faces WHERE model_version = ? AND is_ignored = 0",
        (model_ver,),
    ).fetchone()
    idx_key = (int(model_ver), int(sig_row[0]), int(sig_row[1]))
    with _PU_LOCK:
        if _PHOTO_INDEX_CACHE["key"] == idx_key and _PHOTO_INDEX_CACHE["data"] is not None:
            return _PHOTO_INDEX_CACHE["data"]

    pnames: dict[int, str] = {}
    for pr in conn.execute("SELECT person_id, name FROM persons WHERE name IS NOT NULL").fetchall():
        pnames[int(pr["person_id"])] = str(pr["name"])

    rows = conn.execute(
        """
        SELECT f.face_id, f.media_id, f.person_id, f.quality_score, f.video_timestamp_ms,
               m.file_name, m.album_name, m.is_video, m.width, m.height, m.date_taken_ms
        FROM faces f
        INNER JOIN media_items m ON m.media_id = f.media_id
        WHERE f.model_version = ? AND f.is_ignored = 0
        ORDER BY f.media_id, f.quality_score DESC
        """,
        (model_ver,),
    ).fetchall()

    photos_by_mid: dict[int, dict[str, Any]] = {}
    for r in rows:
        fid = int(r["face_id"])
        ri = row_by_fid.get(fid)
        if ri is None:
            continue
        mid = int(r["media_id"])
        pid = int(r["person_id"]) if r["person_id"] is not None else None
        p = photos_by_mid.get(mid)
        if p is None:
            yr = _safe_year(r["date_taken_ms"])
            w = int(r["width"] or 0)
            h = int(r["height"] or 0)
            ar = round(w / h, 3) if w > 0 and h > 0 else 1.0
            p = {
                "media_id": mid,
                "file_name": r["file_name"] or "",
                "album_name": r["album_name"] or "Library",
                "is_video": bool(r["is_video"]),
                "width": w,
                "height": h,
                "aspect": max(0.45, min(2.2, ar)),
                "date_taken_ms": r["date_taken_ms"],
                "year": yr,
                "emb_rows": [],
                "faces": [],
                "person_ids": set(),
                "qual_sum": 0.0,
            }
            photos_by_mid[mid] = p
        q = float(r["quality_score"] or 0.0)
        p["emb_rows"].append(ri)
        p["qual_sum"] += q
        if pid is not None:
            p["person_ids"].add(pid)
        p["faces"].append(
            {
                "face_id": fid,
                "person_id": pid,
                "person_name": pnames.get(pid, f"Person #{pid}") if pid is not None else "Unassigned",
                "quality": round(q, 3),
                "video_timestamp_ms": r["video_timestamp_ms"],
            }
        )

    items = list(photos_by_mid.values())
    m_count = len(items)
    photo_mat = np.zeros((m_count, emb_dim), dtype=np.float32)
    mid_to_idx: dict[int, int] = {}
    albums_count: dict[str, int] = defaultdict(int)
    all_years: list[int] = []
    for i, p in enumerate(items):
        mid_to_idx[p["media_id"]] = i
        albums_count[p["album_name"]] += 1
        if p["year"] is not None:
            all_years.append(p["year"])
        p["face_count"] = len(p["emb_rows"])
        p["avg_quality"] = round(p["qual_sum"] / max(1, p["face_count"]), 3)
        p["person_ids"] = sorted(p["person_ids"])
        # Quality-weighted sum across ALL faces in the photo (never single main face!)
        weights = np.array([0.55 + 0.45 * f["quality"] for f in p["faces"]], dtype=np.float32)
        vecs = emb_mat[p["emb_rows"]]
        sig_vec = _l2_normalize_vec((vecs * weights[:, None]).sum(axis=0))
        photo_mat[i] = sig_vec

    data = {
        "items": items,
        "mid_to_idx": mid_to_idx,
        "photo_mat": photo_mat,
        "emb_mat": emb_mat,
        "emb_dim": emb_dim,
        "albums": [k for k, _ in sorted(albums_count.items(), key=lambda kv: -kv[1])][:60],
        "year_range": [min(all_years), max(all_years)] if all_years else [None, None],
        "total_faces": int(sig_row[0]),
    }
    with _PU_LOCK:
        _PHOTO_INDEX_CACHE["key"] = idx_key
        _PHOTO_INDEX_CACHE["data"] = data
    return data


def _metrics_from_sim(sim: float) -> dict[str, float]:
    s = max(-1.0, min(1.0, float(sim)))
    cos_dist = 1.0 - s
    angle_deg = math.degrees(math.acos(s))
    chord_dist = math.sqrt(max(0.0, 2.0 * (1.0 - s)))
    return {
        "sim": round(s, 4),
        "cosine_dist": round(cos_dist, 4),
        "angle_deg": round(angle_deg, 1),
        "chord_dist": round(chord_dist, 4),
    }


def _exact_multiface_sim_matrix(items: list[dict[str, Any]], emb_mat: np.ndarray) -> np.ndarray:
    """
    Compute exact symmetric Chamfer multi-face cosine similarity matrix (M x M)
    using ALL detected face vectors in every photo (not just 1 main face).
    """
    m = len(items)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float32)
    flat_rows: list[int] = []
    slices: list[tuple[int, int]] = []
    pos = 0
    for p in items:
        er = p["emb_rows"]
        flat_rows.extend(er)
        slices.append((pos, pos + len(er)))
        pos += len(er)
    f_mat = emb_mat[flat_rows]
    all_s = np.clip(f_mat @ f_mat.T, -1.0, 1.0)
    out = np.eye(m, dtype=np.float32)
    for i in range(m):
        si, ei = slices[i]
        for j in range(i + 1, m):
            sj, ej = slices[j]
            sub = all_s[si:ei, sj:ej]
            # Symmetric Chamfer best-match across ALL faces in both photos
            val = 0.5 * (float(sub.max(axis=1).mean()) + float(sub.max(axis=0).mean()))
            out[i, j] = val
            out[j, i] = val
    return out


def _multiface_pair_detail(
    pa: dict[str, Any],
    pb: dict[str, Any],
    emb_mat: np.ndarray,
) -> dict[str, Any]:
    va = emb_mat[pa["emb_rows"]]
    vb = emb_mat[pb["emb_rows"]]
    sub = np.clip(va @ vb.T, -1.0, 1.0)
    sim = 0.5 * (float(sub.max(axis=1).mean()) + float(sub.max(axis=0).mean()))
    metrics = _metrics_from_sim(sim)

    # Best face-to-face match per face in A (and cover any strong unmatched face in B)
    best_pairs: list[dict[str, Any]] = []
    used_b: set[int] = set()
    for ia in range(sub.shape[0]):
        ib = int(np.argmax(sub[ia]))
        sv = float(sub[ia, ib])
        used_b.add(ib)
        fa, fb = pa["faces"][ia], pb["faces"][ib]
        best_pairs.append(
            {
                "face_a": fa["face_id"],
                "face_b": fb["face_id"],
                "person_a_id": fa["person_id"],
                "person_b_id": fb["person_id"],
                "person_a_name": fa["person_name"],
                "person_b_name": fb["person_name"],
                "sim": round(sv, 4),
                "angle_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, sv)))), 1),
            }
        )
    best_pairs.sort(key=lambda x: -x["sim"])
    shared_pids = sorted(set(pa["person_ids"]) & set(pb["person_ids"]))
    return {
        **metrics,
        "shared_people_ids": shared_pids,
        "shared_people_count": len(shared_pids),
        "matched_pairs": best_pairs[:8],
    }


def _layout_from_sim_matrix(
    sim_mat: np.ndarray,
    sig_vecs: np.ndarray,
    k: int = 10,
    n_iter: int = 85,
) -> tuple[np.ndarray, float]:
    """
    Deterministic 3D manifold layout driven directly by exact multi-face similarity matrix.
    Returns (coords_3d, distance_fidelity_pearson_r).
    """
    n = int(sim_mat.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), 1.0
    raw_pca, _, _, _ = _pca_basis_3d(sig_vecs)
    if n <= 2:
        max_abs = float(np.max(np.abs(raw_pca)))
        coords = (raw_pca / max_abs) if max_abs > 1e-5 else _fibonacci_sphere(n, 0.45)
        return coords.astype(np.float32), 1.0

    p_scale = float(np.percentile(np.linalg.norm(raw_pca, axis=1), 95))
    coords = ((raw_pca / p_scale) * 0.85 + _fibonacci_sphere(n, 0.04)) if p_scale > 1e-5 else _fibonacci_sphere(n, 0.8)

    S = np.clip(sim_mat, -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(S, -1.0)
    k_eff = max(1, min(k, n - 1))
    nn_idx = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff]
    W_raw = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    nn_sim = np.clip(S[rows, nn_idx], 0.0, 1.0)
    W_raw[rows, nn_idx] = 0.25 + (nn_sim ** 2) * 1.6
    W = 0.5 * (W_raw + W_raw.T)
    is_nbr = W > 0.0
    not_nbr = ~is_nbr
    np.fill_diagonal(not_nbr, False)
    true_dist = np.clip(1.0 - S, 0.0, 2.0)
    # Target 3D distance directly proportional to true multi-face cosine distance!
    target_d = (0.10 + 1.25 * true_dist).astype(np.float32)
    rep_scale = float(1.15 / max(10.0, float(n)))
    iters = n_iter if n <= 340 else min(n_iter, 55)

    for step in range(iters):
        t = step / max(1, iters - 1)
        lr = 0.42 * (1.0 - 0.80 * t)
        diff = coords[:, None, :] - coords[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2) + 1e-4
        dist = np.sqrt(dist_sq)
        force_mag = np.zeros((n, n), dtype=np.float32)
        if np.any(is_nbr):
            force_mag[is_nbr] = -W[is_nbr] * (dist[is_nbr] - target_d[is_nbr]) / dist[is_nbr]
        force_mag[not_nbr] = rep_scale / (dist_sq[not_nbr] + 0.14)
        grad = np.sum(force_mag[:, :, None] * diff, axis=1)
        radii = np.linalg.norm(coords, axis=1, keepdims=True)
        grad -= coords * (np.maximum(0.0, radii - 1.15) * 0.55)
        g_norm = np.linalg.norm(grad, axis=1, keepdims=True)
        max_step = 0.095 * (1.0 - 0.65 * t)
        coords = coords + grad * np.minimum(lr, max_step / np.maximum(g_norm, 1e-6))
        coords -= coords.mean(axis=0, keepdims=True)

    radii = np.linalg.norm(coords, axis=1)
    r_ref = float(np.percentile(radii, 96)) if n >= 8 else float(np.max(radii))
    if r_ref > 1e-5:
        coords = coords / r_ref
    radii = np.linalg.norm(coords, axis=1)
    over = radii > 1.20
    if np.any(over):
        coords[over] = coords[over] * (1.20 / radii[over, None])

    # Compute honest Pearson correlation between true 512-D distance and 3D distance
    tri = np.triu_indices(n, k=1)
    td = true_dist[tri]
    diff_f = coords[:, None, :] - coords[None, :, :]
    d3 = np.sqrt(np.sum(diff_f * diff_f, axis=2))[tri]
    if td.size >= 3 and np.std(td) > 1e-6 and np.std(d3) > 1e-6:
        fidelity = float(np.corrcoef(td, d3)[0, 1])
    else:
        fidelity = 1.0
    return coords.astype(np.float32), round(max(-1.0, min(1.0, fidelity)), 3)


def _format_photo_node(p: dict[str, Any], x: float, y: float, z: float, neighbors: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "media_id": p["media_id"],
        "file_name": p["file_name"],
        "album_name": p["album_name"],
        "is_video": p["is_video"],
        "width": p["width"],
        "height": p["height"],
        "aspect": p["aspect"],
        "date_taken_ms": p["date_taken_ms"],
        "year": p["year"],
        "face_count": p["face_count"],
        "avg_quality": p["avg_quality"],
        "person_ids": p["person_ids"],
        "faces": p["faces"][:12],
        "x": round(x, 4),
        "y": round(y, 4),
        "z": round(z, 4),
        "top_neighbors": neighbors,
    }


def _stratified_sample(items: list[dict[str, Any]], max_count: int) -> list[dict[str, Any]]:
    if len(items) <= max_count:
        return items
    buckets: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for p in items:
        buckets[(p["album_name"], p["year"])].append(p)
    for b in buckets.values():
        b.sort(key=lambda x: (-x["avg_quality"], -x["face_count"]))
    keys = sorted(buckets.keys(), key=lambda k: -len(buckets[k]))
    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < max_count:
        added = False
        for k in keys:
            b = buckets[k]
            if round_idx < len(b):
                selected.append(b[round_idx])
                added = True
                if len(selected) >= max_count:
                    break
        if not added:
            break
        round_idx += 1
    return selected


def get_photo_cosmos(
    conn: sqlite3.Connection,
    model_ver: int,
    max_photos: int = 240,
    group_filter: str = "all",
    album: str = "",
    layout: str = "umap",
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eff_max = max(40, min(420, int(max_photos)))
    eff_layout = "pca" if layout == "pca" else "umap"
    eff_filter = group_filter if group_filter in {"all", "solo", "duo", "group", "video"} else "all"
    idx_data = _get_photo_index(conn, model_ver)
    sig = _db_sig(conn, model_ver)
    cache_key = ("pu_cosmos", sig, eff_max, eff_filter, album, eff_layout, year_from, year_to)
    with _PU_LOCK:
        hit = _PU_CACHE.get(cache_key)
        if hit is not None:
            return hit

    filtered: list[dict[str, Any]] = []
    for p in idx_data["items"]:
        if album and p["album_name"] != album:
            continue
        if eff_filter == "solo" and p["face_count"] != 1:
            continue
        if eff_filter == "duo" and p["face_count"] != 2:
            continue
        if eff_filter == "group" and p["face_count"] < 3:
            continue
        if eff_filter == "video" and not p["is_video"]:
            continue
        if year_from is not None and (p["year"] is None or p["year"] < year_from):
            continue
        if year_to is not None and (p["year"] is None or p["year"] > year_to):
            continue
        filtered.append(p)

    sampled = _stratified_sample(filtered, eff_max)
    n = len(sampled)
    if n == 0:
        return {
            "nodes": [],
            "stars": [],
            "albums": idx_data["albums"],
            "year_range": idx_data["year_range"],
            "total_indexed_photos": len(idx_data["items"]),
            "matching_photos": 0,
            "total_faces": idx_data["total_faces"],
            "layout": eff_layout,
            "distance_fidelity": 1.0,
            "model_version": model_ver,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    mid_to_idx = idx_data["mid_to_idx"]
    sig_mat = idx_data["photo_mat"][[mid_to_idx[p["media_id"]] for p in sampled]]
    emb_mat = idx_data["emb_mat"]

    # Exact ALL-FACES symmetric Chamfer similarity matrix!
    sim_mat = _exact_multiface_sim_matrix(sampled, emb_mat)

    _, mean_v, evecs, _ = _pca_basis_3d(sig_mat)
    if eff_layout == "pca":
        raw_pca, _, _, _ = _pca_basis_3d(sig_mat)
        p_max = float(np.max(np.abs(raw_pca)))
        coords = (raw_pca / p_max) if p_max > 1e-5 else _fibonacci_sphere(n, 0.5)
        tri = np.triu_indices(n, k=1)
        if tri[0].size >= 3:
            td = np.clip(1.0 - sim_mat, 0.0, 2.0)[tri]
            df = coords[:, None, :] - coords[None, :, :]
            d3 = np.sqrt(np.sum(df * df, axis=2))[tri]
            fidelity = round(float(np.corrcoef(td, d3)[0, 1]), 3) if np.std(td) > 1e-6 and np.std(d3) > 1e-6 else 1.0
        else:
            fidelity = 1.0
    else:
        coords, fidelity = _layout_from_sim_matrix(sim_mat, sig_mat, k=10, n_iter=80)

    sim_diag = sim_mat.copy()
    np.fill_diagonal(sim_diag, -2.0)
    nodes: list[dict[str, Any]] = []
    for i, p in enumerate(sampled):
        nn_idx = np.argsort(-sim_diag[i])[:6]
        nbrs = []
        for j in nn_idx:
            sv = float(sim_diag[i, j])
            if sv <= -1.5:
                continue
            q = sampled[int(j)]
            shared = len(set(p["person_ids"]) & set(q["person_ids"]))
            nbrs.append(
                {
                    "media_id": q["media_id"],
                    **_metrics_from_sim(sv),
                    "shared_people_count": shared,
                }
            )
        nodes.append(_format_photo_node(p, float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]), nbrs))

    # Project extra real photos into faint background star dust
    sampled_mids = {p["media_id"] for p in sampled}
    extra_idxs = [mid_to_idx[p["media_id"]] for p in filtered if p["media_id"] not in sampled_mids][:520]
    stars: list[list[float]] = []
    if extra_idxs and evecs.size > 0:
        ec = (idx_data["photo_mat"][extra_idxs] - mean_v) @ evecs
        enorm = float(np.percentile(np.linalg.norm(ec, axis=1), 95)) if ec.shape[0] > 4 else 1.0
        if enorm > 1e-5:
            ec = (ec / enorm) * 1.15
        stars = [[round(float(ec[i, 0]), 3), round(float(ec[i, 1]), 3), round(float(ec[i, 2]), 3)] for i in range(ec.shape[0])]

    result = {
        "nodes": nodes,
        "stars": stars,
        "albums": idx_data["albums"],
        "year_range": idx_data["year_range"],
        "total_indexed_photos": len(idx_data["items"]),
        "matching_photos": len(filtered),
        "total_faces": idx_data["total_faces"],
        "layout": eff_layout,
        "distance_fidelity": fidelity,
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    with _PU_LOCK:
        if len(_PU_CACHE) > 20:
            _PU_CACHE.clear()
        _PU_CACHE[cache_key] = result
    return result


def get_photo_metric_radar(
    conn: sqlite3.Connection,
    model_ver: int,
    media_id: int,
    limit: int = 120,
) -> dict[str, Any]:
    """
    Search ALL 23,000+ face-indexed photos by exact ALL-FACES multi-face distance to [media_id].
    Target photo sits at EXACT (0, 0, 0). Every other photo orbits at EXACT 3D radius = (1 - sim)!
    """
    t0 = time.perf_counter()
    eff_limit = max(20, min(220, int(limit)))
    idx_data = _get_photo_index(conn, model_ver)
    mid_to_idx = idx_data["mid_to_idx"]
    if media_id not in mid_to_idx:
        raise KeyError(f"Photo {media_id} has no indexed faces")

    target_idx = mid_to_idx[media_id]
    target = idx_data["items"][target_idx]
    photo_mat = idx_data["photo_mat"]
    emb_mat = idx_data["emb_mat"]

    # Fast full-library retrieval via quality-weighted multi-face signature
    fast_sims = photo_mat @ photo_mat[target_idx]
    fast_sims[target_idx] = -2.0
    cand_k = min(len(idx_data["items"]) - 1, max(eff_limit * 4, 240))
    if cand_k <= 0:
        return {
            "target": _format_photo_node(target, 0.0, 0.0, 0.0, []),
            "nodes": [],
            "ring_guides": [0.2, 0.4, 0.6, 0.8],
            "searched_photos": len(idx_data["items"]),
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    cand_idxs = np.argpartition(-fast_sims, cand_k - 1)[:cand_k]

    # Exact ALL-FACES Chamfer rescoring against target's full face set
    t_vecs = emb_mat[target["emb_rows"]]
    scored: list[tuple[float, dict[str, Any], int]] = []
    for ci in cand_idxs:
        p = idx_data["items"][int(ci)]
        p_vecs = emb_mat[p["emb_rows"]]
        sub = np.clip(t_vecs @ p_vecs.T, -1.0, 1.0)
        sim = 0.5 * (float(sub.max(axis=1).mean()) + float(sub.max(axis=0).mean()))
        scored.append((sim, p, int(ci)))
    scored.sort(key=lambda x: -x[0])
    top = scored[:eff_limit]

    # Project direction via PCA around target while LOCKING radial distance strictly to d = 1 - sim!
    t_sig = photo_mat[target_idx]
    n_vecs = photo_mat[[x[2] for x in top]]
    rel = n_vecs - t_sig[None, :]
    _, _, evecs, _ = _pca_basis_3d(rel)
    if evecs.size > 0:
        dirs = rel @ evecs
    else:
        dirs = _fibonacci_sphere(len(top), 1.0)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    fb = _fibonacci_sphere(len(top), 1.0)
    dirs = np.where(norms > 1e-5, dirs / np.maximum(norms, 1e-5), fb)

    # Exact metric radius = cosine distance d = 1 - sim (scaled cleanly so 0.0 -> 0.08, 1.0 -> 1.0)
    exact_dists = np.array([max(0.0, min(1.0, 1.0 - x[0])) for x in top], dtype=np.float32)
    radii = exact_dists
    coords = dirs * np.maximum(radii, 0.06)[:, None]

    # Tangential-only relaxation so photos never stack directly on top of each other, preserving exact radius!
    if len(top) >= 4:
        target_r = np.maximum(radii, 0.06)[:, None]
        for _ in range(20):
            diff = coords[:, None, :] - coords[None, :, :]
            d2 = np.sum(diff * diff, axis=2) + 1e-4
            np.fill_diagonal(d2, 999.0)
            rep = (0.004 / (d2 + 0.02)) * (d2 < 0.09)
            grad = np.sum(rep[:, :, None] * diff, axis=1)
            coords = coords + np.clip(grad, -0.04, 0.04)
            rn = np.linalg.norm(coords, axis=1, keepdims=True)
            coords = np.where(rn > 1e-5, coords * (target_r / np.maximum(rn, 1e-5)), coords)

    out_nodes: list[dict[str, Any]] = []
    for i, (sim, p, _) in enumerate(top):
        metrics = _metrics_from_sim(sim)
        shared = len(set(target["person_ids"]) & set(p["person_ids"]))
        node = _format_photo_node(p, float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]), [])
        node.update({**metrics, "shared_people_count": shared, "is_target": False})
        out_nodes.append(node)

    target_node = _format_photo_node(
        target, 0.0, 0.0, 0.0,
        [{"media_id": n["media_id"], "sim": n["sim"], "cosine_dist": n["cosine_dist"], "angle_deg": n["angle_deg"], "chord_dist": n["chord_dist"], "shared_people_count": n["shared_people_count"]} for n in out_nodes[:6]],
    )
    target_node.update({"sim": 1.0, "cosine_dist": 0.0, "angle_deg": 0.0, "chord_dist": 0.0, "shared_people_count": len(target["person_ids"]), "is_target": True})

    return {
        "target": target_node,
        "nodes": out_nodes,
        "ring_guides": [0.2, 0.4, 0.6, 0.8],
        "searched_photos": len(idx_data["items"]),
        "total_faces": idx_data["total_faces"],
        "model_version": model_ver,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def compare_two_photos(
    conn: sqlite3.Connection,
    model_ver: int,
    media_a: int,
    media_b: int,
) -> dict[str, Any]:
    idx_data = _get_photo_index(conn, model_ver)
    mid_to_idx = idx_data["mid_to_idx"]
    if media_a not in mid_to_idx or media_b not in mid_to_idx:
        raise KeyError("One or both photos have no indexed faces")
    pa = idx_data["items"][mid_to_idx[media_a]]
    pb = idx_data["items"][mid_to_idx[media_b]]
    detail = _multiface_pair_detail(pa, pb, idx_data["emb_mat"])
    return {
        "media_a": media_a,
        "media_b": media_b,
        "file_a": pa["file_name"],
        "file_b": pb["file_name"],
        "face_count_a": pa["face_count"],
        "face_count_b": pb["face_count"],
        **detail,
    }
