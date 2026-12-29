import math
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ai_engine import cosine_similarity, l2_normalize
from config import (
    CORE_MAX_BBOX_AR,
    CORE_MIN_DET_SCORE,
    CORE_PHOTO_MIN_QUALITY,
    CORE_VIDEO_MIN_QUALITY,
    EVENT_BURST_WINDOW_MS,
    MAX_ANCHORS_PER_PERSON,
    MAX_LOCKED_ANCHORS,
    SIMILAR_WRONG_THRESHOLD,
    SNN_COS_WEIGHT,
    SNN_JACCARD_WEIGHT,
    SNN_TOP_K,
    WEAK_ATTACH_THRESHOLD_BONUS,
    get_model_thresholds,
)
from db import decode_vec, delete_empty_unnamed_persons, now_ms

DIVERSITY_MAX_SIM = 0.88
MIN_ANCHOR_QUALITY = 0.28


@dataclass
class ClusterAnchor:
    embedding: np.ndarray
    is_locked: bool
    quality_score: float


@dataclass
class ClusterFace:
    face_id: int
    embedding: np.ndarray
    quality_score: float
    person_id: Optional[int]
    is_locked: bool
    is_ignored: bool
    media_id: int = 0
    is_video: bool = False
    date_taken_ms: int = 0
    det_score: float = 1.0
    bbox_ar: float = 0.75


def _is_core_eligible(cf: ClusterFace) -> bool:
    """Reject weak/occluded or wide/tilted/edge-clipped detections from Stage-1 core & merge."""
    return cf.det_score >= CORE_MIN_DET_SCORE and cf.bbox_ar <= CORE_MAX_BBOX_AR


@dataclass
class ClusterPerson:
    person_id: int
    is_named: bool
    anchors: List[ClusterAnchor]
    centroid: Optional[np.ndarray] = None
    photo_media_ids: Optional[Set[int]] = None
    photo_media_embs: Optional[Dict[int, List[np.ndarray]]] = None
    media_times: Optional[List[int]] = None


def compute_weighted_centroid(faces: List[ClusterFace]) -> Optional[np.ndarray]:
    """Quality-weighted L2-normalized spherical mean prototype (vMF centroid)."""
    active = [f for f in faces if not f.is_ignored]
    if not active:
        return None
    acc = np.zeros_like(active[0].embedding, dtype=np.float32)
    for f in active:
        w = max(0.15, float(f.quality_score))
        if f.is_locked:
            w *= 1.5
        acc += f.embedding * w
    return l2_normalize(acc)


def select_diverse_anchors(faces: List[ClusterFace]) -> List[ClusterAnchor]:
    active = [f for f in faces if not f.is_ignored]
    if not active:
        return []

    selected: List[ClusterAnchor] = []
    used_ids: Set[int] = set()

    # Tier 1: diverse user-locked / confirmed anchors
    locked_pool = sorted([f for f in active if f.is_locked], key=lambda f: f.quality_score, reverse=True)
    for c in locked_pool:
        if len(selected) >= MAX_LOCKED_ANCHORS:
            break
        if any(cosine_similarity(a.embedding, c.embedding) > 0.94 for a in selected):
            continue
        selected.append(ClusterAnchor(c.embedding, True, c.quality_score))
        used_ids.add(c.face_id)

    # Tier 2: farthest-point diversity across quality-gated faces (prefer still photos over video frames)
    remaining = sorted(
        [f for f in active if f.face_id not in used_ids and (f.is_locked or f.quality_score >= MIN_ANCHOR_QUALITY)],
        key=lambda f: (0 if f.is_video else 1, f.quality_score),
        reverse=True,
    )
    if not selected and remaining:
        best = remaining.pop(0)
        selected.append(ClusterAnchor(best.embedding, best.is_locked, best.quality_score))
        used_ids.add(best.face_id)

    while len(selected) < MAX_ANCHORS_PER_PERSON and remaining:
        best_idx = -1
        best_score = -1e9
        for i, cand in enumerate(remaining):
            max_sim = max(cosine_similarity(a.embedding, cand.embedding) for a in selected)
            if max_sim > DIVERSITY_MAX_SIM and not cand.is_locked:
                continue
            photo_bonus = 0.05 if not cand.is_video else 0.0
            gain = (1.0 - max_sim) * 0.72 + cand.quality_score * 0.28 + photo_bonus
            if gain > best_score:
                best_score = gain
                best_idx = i
        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(ClusterAnchor(chosen.embedding, chosen.is_locked, chosen.quality_score))
        used_ids.add(chosen.face_id)

    if not selected:
        top = sorted(active, key=lambda f: f.quality_score, reverse=True)[:3]
        return [ClusterAnchor(f.embedding, f.is_locked, f.quality_score) for f in top]
    return selected


def _build_cluster_person(pid: int, is_named: bool, faces: List[ClusterFace]) -> ClusterPerson:
    photo_media_embs: Dict[int, List[np.ndarray]] = {}
    media_times: List[int] = []
    for f in faces:
        if f.is_ignored:
            continue
        if f.date_taken_ms > 0:
            media_times.append(f.date_taken_ms)
        if not f.is_video and f.media_id > 0:
            photo_media_embs.setdefault(f.media_id, []).append(f.embedding)
    return ClusterPerson(
        person_id=pid,
        is_named=is_named,
        anchors=select_diverse_anchors(faces),
        centroid=compute_weighted_centroid(faces),
        photo_media_ids=set(photo_media_embs.keys()),
        photo_media_embs=photo_media_embs,
        media_times=media_times[-40:],
    )


def _same_photo_violated(
    cand_emb: np.ndarray,
    cand_media_id: int,
    cand_is_video: bool,
    person: ClusterPerson,
    same_photo_allow_sim: float,
) -> bool:
    """Smart Same-Photo Constraint: block siblings/friends in same photo unless very high sim (collage/mirror)."""
    if cand_is_video or cand_media_id <= 0 or not person.photo_media_embs:
        return False
    other_embs = person.photo_media_embs.get(cand_media_id)
    if not other_embs:
        return False
    return any(cosine_similarity(cand_emb, oe) < same_photo_allow_sim for oe in other_embs)


def _clusters_violate_same_photo(
    faces_a: List[ClusterFace],
    faces_b: List[ClusterFace],
    same_photo_allow_sim: float,
) -> bool:
    photos_a: Dict[int, List[np.ndarray]] = {}
    for f in faces_a:
        if not f.is_video and f.media_id > 0:
            photos_a.setdefault(f.media_id, []).append(f.embedding)
    if not photos_a:
        return False
    for fb in faces_b:
        if fb.is_video or fb.media_id <= 0:
            continue
        embs_a = photos_a.get(fb.media_id)
        if embs_a and any(cosine_similarity(ea, fb.embedding) < same_photo_allow_sim for ea in embs_a):
            return True
    return False


def find_best_matching_person(
    embedding: np.ndarray,
    persons: List[ClusterPerson],
    blocked_person_ids: Set[int],
    threshold: float,
    cand_media_id: int = 0,
    cand_is_video: bool = False,
    cand_date_ms: int = 0,
    same_photo_allow_sim: float = 0.72,
    margin_min: float = 0.0,
    event_burst_bonus: float = 0.0,
) -> Optional[int]:
    best_pid: Optional[int] = None
    best_score = -1.0
    second_score = -1.0
    best_is_locked = False

    for person in persons:
        if person.person_id in blocked_person_ids or not person.anchors:
            continue
        if _same_photo_violated(embedding, cand_media_id, cand_is_video, person, same_photo_allow_sim):
            continue

        s1 = s2 = s3 = -1.0
        best_locked = -1.0
        for anchor in person.anchors:
            sim = cosine_similarity(embedding, anchor.embedding)
            if anchor.is_locked and sim > best_locked:
                best_locked = sim
            if sim > s1:
                s3, s2, s1 = s2, s1, sim
            elif sim > s2:
                s3, s2 = s2, sim
            elif sim > s3:
                s3 = sim

        c2 = max(0.0, s2)
        c3 = max(0.0, s3)
        used_locked = best_locked >= threshold
        if used_locked:
            score = best_locked + (0.01 if person.is_named else 0.0)
        elif len(person.anchors) >= 3:
            score = s1 * 0.70 + c2 * 0.20 + c3 * 0.10
        elif len(person.anchors) == 2:
            score = s1 * 0.80 + c2 * 0.20
        else:
            score = s1

        # Gentle event-burst temporal bonus when taken within ±2 minutes in a different item
        if event_burst_bonus > 0.0 and cand_date_ms > 0 and person.media_times:
            if any(abs(cand_date_ms - t) <= EVENT_BURST_WINDOW_MS for t in person.media_times):
                score += event_burst_bonus

        if score > best_score:
            second_score = best_score
            best_score = score
            best_pid = person.person_id
            best_is_locked = used_locked
        elif score > second_score:
            second_score = score

    if best_pid is None or best_score < threshold:
        return None

    # Margin / ambiguity gate: avoid poisoning clusters when 2 people score nearly identically
    if margin_min > 0.0 and not best_is_locked and best_score < threshold + 0.08:
        if second_score >= threshold - 0.04 and (best_score - second_score) < margin_min:
            return None
    return best_pid


def _load_constraints(conn: sqlite3.Connection) -> Dict[int, Set[int]]:
    blocked: Dict[int, Set[int]] = {}
    for row in conn.execute("SELECT face_id, blocked_person_id FROM negative_constraints"):
        blocked.setdefault(int(row["face_id"]), set()).add(int(row["blocked_person_id"]))
    return blocked


def _load_cluster_rejections(conn: sqlite3.Connection) -> Set[Tuple[int, int]]:
    pairs: Set[Tuple[int, int]] = set()
    try:
        for row in conn.execute("SELECT person_a, person_b FROM cluster_rejections"):
            a, b = int(row["person_a"]), int(row["person_b"])
            pairs.add((min(a, b), max(a, b)))
    except sqlite3.OperationalError:
        pass
    return pairs


def _row_to_cf(row: sqlite3.Row, model_version: int) -> Optional[ClusterFace]:
    if int(row["model_version"]) != model_version:
        return None
    emb = decode_vec(row["embedding"])
    if emb.size == 0:
        return None
    keys = row.keys()
    det_score = float(row["det_score"]) if "det_score" in keys else 1.0
    bbox_ar = 0.75
    if "media_width" in keys and "media_height" in keys:
        mw = float(row["media_width"] or 0.0)
        mh = float(row["media_height"] or 0.0)
        if mw > 0.0 and mh > 0.0:
            bw = max(1e-6, float(row["right_norm"] - row["left_norm"]) * mw)
            bh = max(1e-6, float(row["bottom_norm"] - row["top_norm"]) * mh)
            bbox_ar = bw / bh
    return ClusterFace(
        face_id=int(row["face_id"]),
        embedding=emb,
        quality_score=float(row["quality_score"]),
        person_id=int(row["person_id"]) if row["person_id"] is not None else None,
        is_locked=int(row["assignment_source"]) != 0,
        is_ignored=int(row["is_ignored"]) != 0,
        media_id=int(row["media_id"]) if "media_id" in keys else 0,
        is_video=bool(row["is_video"]) if "is_video" in keys else False,
        date_taken_ms=int(row["date_taken_ms"] or 0) if "date_taken_ms" in keys else 0,
        det_score=det_score,
        bbox_ar=bbox_ar,
    )


def _fetch_faces_with_media(conn: sqlite3.Connection, model_version: int) -> List[sqlite3.Row]:
    return conn.execute(
        """
        SELECT f.*, m.is_video, m.date_taken_ms, m.width AS media_width, m.height AS media_height
        FROM faces f
        INNER JOIN media_items m ON m.media_id = f.media_id
        WHERE f.is_ignored = 0 AND f.model_version = ?
        """,
        (model_version,),
    ).fetchall()


def _build_snn_graph_and_chinese_whispers(
    faces: List[ClusterFace],
    seed_labels: List[int],
    pinned_mask: List[bool],
    blocked_map: Dict[int, Set[int]],
    cluster_rejections: Set[Tuple[int, int]],
    snn_min_sim: float,
    merge_edge_thresh: float,
    same_photo_allow_sim: float,
    event_burst_bonus: float,
    top_k: int = SNN_TOP_K,
    iterations: int = 12,
) -> List[int]:
    """
    Phase 2 SOTA Graph Clustering:
    1) Chunked NumPy BLAS top-K cosine neighbor graph (memory-lean at 45k photos)
    2) Shared Nearest Neighbors (SNN Jaccard) re-ranked affinity
    3) Order-independent Chinese Whispers community detection honoring:
       - Pinned user-confirmed / named identities
       - Smart Same-Photo Constraint (blocks siblings, allows collages/mirrors)
       - Negative constraints & cluster rejections
    """
    n = len(faces)
    if n <= 1:
        return list(seed_labels)

    mat = np.stack([f.embedding for f in faces], axis=0).astype(np.float32)
    k = min(top_k, n - 1)

    nbr_indices: List[np.ndarray] = []
    nbr_sims: List[np.ndarray] = []
    block_size = 256
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        sims = mat[i0:i1] @ mat.T
        for r in range(i1 - i0):
            sims[r, i0 + r] = -1.0  # exclude self
            row_s = sims[r]
            if k < n - 1:
                top_idx = np.argpartition(row_s, -k)[-k:]
                top_idx = top_idx[np.argsort(row_s[top_idx])[::-1]]
            else:
                top_idx = np.argsort(row_s)[::-1]
            nbr_indices.append(top_idx)
            nbr_sims.append(row_s[top_idx])

    nbr_sets: List[Set[int]] = [
        {int(idx) for idx, s in zip(idxs, ss) if float(s) >= snn_min_sim}
        for idxs, ss in zip(nbr_indices, nbr_sims)
    ]

    # Build weighted symmetric adjacency with SNN Jaccard re-ranking
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        fi = faces[i]
        set_i = nbr_sets[i]
        for idx_j, cos_s in zip(nbr_indices[i], nbr_sims[i]):
            j = int(idx_j)
            cs = float(cos_s)
            if cs < snn_min_sim:
                break
            fj = faces[j]
            # Smart Same-Photo Constraint
            if (not fi.is_video and not fj.is_video and fi.media_id > 0 and fi.media_id == fj.media_id):
                if cs < same_photo_allow_sim:
                    continue
            # Explicit face negative constraints against pinned seeds
            if pinned_mask[j] and seed_labels[j] in blocked_map.get(fi.face_id, set()):
                continue
            if pinned_mask[i] and seed_labels[i] in blocked_map.get(fj.face_id, set()):
                continue
            if pinned_mask[i] and pinned_mask[j]:
                a, b = seed_labels[i], seed_labels[j]
                if (min(a, b), max(a, b)) in cluster_rejections:
                    continue

            set_j = nbr_sets[j]
            union_sz = len(set_i | set_j)
            jaccard = (len(set_i & set_j) / union_sz) if union_sz > 0 else 0.0
            burst = (
                event_burst_bonus
                if (fi.media_id != fj.media_id and fi.date_taken_ms > 0 and fj.date_taken_ms > 0
                    and abs(fi.date_taken_ms - fj.date_taken_ms) <= EVENT_BURST_WINDOW_MS)
                else 0.0
            )
            affinity = SNN_COS_WEIGHT * cs + SNN_JACCARD_WEIGHT * jaccard + burst
            if cs >= merge_edge_thresh or affinity >= merge_edge_thresh - 0.04:
                adj[i].append((j, affinity))

    # Index ALL still-photo faces by media_id so same-photo conflict catches even low-sim (< snn_min_sim) pairs!
    still_photo_members: Dict[int, List[int]] = {}
    for idx_f, f in enumerate(faces):
        if not f.is_video and f.media_id > 0:
            still_photo_members.setdefault(f.media_id, []).append(idx_f)

    labels = list(seed_labels)
    order = sorted(range(n), key=lambda idx: faces[idx].quality_score, reverse=True)
    for _ in range(iterations):
        changed = 0
        for i in order:
            if pinned_mask[i] or not adj[i]:
                continue
            fi = faces[i]
            blocked_i = blocked_map.get(fi.face_id, set())
            weights: Dict[int, float] = {}
            for j, w in adj[i]:
                lb = labels[j]
                if lb in blocked_i:
                    continue
                weights[lb] = weights.get(lb, 0.0) + w
            if not weights:
                continue
            # Try highest-weighted labels in order, skipping any that violate Smart Same-Photo Constraint
            same_peers = still_photo_members.get(fi.media_id, []) if (not fi.is_video and fi.media_id > 0) else []
            for best_lb, _ in sorted(weights.items(), key=lambda kv: kv[1], reverse=True):
                if best_lb == labels[i]:
                    break
                conflict = False
                for j in same_peers:
                    if j == i or labels[j] != best_lb:
                        continue
                    if cosine_similarity(fi.embedding, faces[j].embedding) < same_photo_allow_sim:
                        conflict = True
                        break
                if not conflict:
                    labels[i] = best_lb
                    changed += 1
                    break
        if changed == 0:
            break
    return labels


class IncrementalClusterCache:
    """In-memory cluster state kept during a scan so each batch avoids reloading all faces from SQLite."""

    def __init__(self, conn: sqlite3.Connection, model_version: int):
        self.model_version = model_version
        all_rows = _fetch_faces_with_media(conn, model_version)
        self.blocked_map: Dict[int, Set[int]] = _load_constraints(conn)
        person_rows = conn.execute("SELECT * FROM persons").fetchall()
        self.named_map: Dict[int, bool] = {int(p["person_id"]): p["name"] is not None for p in person_rows}
        self.faces_by_person: Dict[int, List[ClusterFace]] = {}
        for r in all_rows:
            cf = _row_to_cf(r, model_version)
            if cf is not None and cf.person_id is not None:
                self.faces_by_person.setdefault(cf.person_id, []).append(cf)
        self.cluster_persons: List[ClusterPerson] = [
            _build_cluster_person(
                int(p["person_id"]),
                self.named_map[int(p["person_id"])],
                self.faces_by_person.get(int(p["person_id"]), []),
            )
            for p in person_rows
        ]
        self.cp_index: Dict[int, int] = {cp.person_id: i for i, cp in enumerate(self.cluster_persons)}


def assign_new_faces_incremental(
    conn: sqlite3.Connection,
    new_face_ids: List[int],
    strictness: str,
    model_version: int,
    cache: Optional[IncrementalClusterCache] = None,
) -> None:
    if not new_face_ids:
        return
    cfg = get_model_thresholds(model_version, strictness)
    if cache is None or cache.model_version != model_version:
        state = IncrementalClusterCache(conn, model_version)
    else:
        state = cache

    # Fetch ONLY the newly inserted faces (instead of reloading the entire 30k+ table!)
    decoded: Dict[int, ClusterFace] = {}
    for i in range(0, len(new_face_ids), 400):
        chunk = [int(x) for x in new_face_ids[i : i + 400]]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"""
            SELECT f.*, m.is_video, m.date_taken_ms, m.width AS media_width, m.height AS media_height
            FROM faces f
            INNER JOIN media_items m ON m.media_id = f.media_id
            WHERE f.is_ignored = 0 AND f.model_version = ? AND f.face_id IN ({placeholders})
            """,
            [model_version, *chunk],
        ).fetchall()
        for r in rows:
            cf = _row_to_cf(r, model_version)
            if cf is not None:
                decoded[cf.face_id] = cf
        # Refresh negative constraints only for transferred new faces
        nc_rows = conn.execute(
            f"SELECT face_id, blocked_person_id FROM negative_constraints WHERE face_id IN ({placeholders})",
            chunk,
        ).fetchall()
        for nr in nc_rows:
            state.blocked_map.setdefault(int(nr["face_id"]), set()).add(int(nr["blocked_person_id"]))

    for fid in new_face_ids:
        cf = decoded.get(fid)
        if cf is None or cf.is_ignored:
            continue
        matched = find_best_matching_person(
            embedding=cf.embedding,
            persons=state.cluster_persons,
            blocked_person_ids=state.blocked_map.get(fid, set()),
            threshold=cfg["assign"],
            cand_media_id=cf.media_id,
            cand_is_video=cf.is_video,
            cand_date_ms=cf.date_taken_ms,
            same_photo_allow_sim=cfg["same_photo_allow_sim"],
            margin_min=cfg["margin_min"],
            event_burst_bonus=cfg["event_burst_bonus"],
        )
        if matched is None:
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
            target_pid = int(cur.lastrowid)
            state.named_map[target_pid] = False
            new_list = [ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False, cf.media_id, cf.is_video, cf.date_taken_ms, cf.det_score, cf.bbox_ar)]
            state.faces_by_person[target_pid] = new_list
            state.cp_index[target_pid] = len(state.cluster_persons)
            state.cluster_persons.append(_build_cluster_person(target_pid, False, new_list))
        else:
            target_pid = matched
            lst = state.faces_by_person.setdefault(target_pid, [])
            lst.append(ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False, cf.media_id, cf.is_video, cf.date_taken_ms, cf.det_score, cf.bbox_ar))
            idx = state.cp_index[target_pid]
            state.cluster_persons[idx] = _build_cluster_person(target_pid, state.cluster_persons[idx].is_named, lst)
        conn.execute("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", (target_pid, fid))
    conn.commit()


def recluster_all(conn: sqlite3.Connection, strictness: str, model_version: int) -> None:
    """
    SOTA Two-Stage + SNN Graph + Spherical Average-Linkage Clustering:
      Stage 1  : High-quality photo faces + locked/named seeds -> SNN + Chinese Whispers
      Stage 1b : Standalone good video faces (quality >= 0.50) not matched to Stage 1
      Stage 2  : Low-quality photo/video faces attached safely with margin gate & event-burst prior
      Merge    : Vectorized spherical average-linkage cluster merge (no single-anchor snowballing)
    """
    cfg = get_model_thresholds(model_version, strictness)
    all_rows = _fetch_faces_with_media(conn, model_version)
    person_rows = conn.execute("SELECT * FROM persons").fetchall()
    named_map = {int(p["person_id"]): p["name"] is not None for p in person_rows}
    blocked_map = _load_constraints(conn)
    cluster_rejections = _load_cluster_rejections(conn)

    locked_faces: List[ClusterFace] = []
    stage1_photo_auto: List[ClusterFace] = []
    stage1b_video_auto: List[ClusterFace] = []
    stage2_lowq_auto: List[ClusterFace] = []
    core_ids: Set[int] = set()

    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is None:
            continue
        is_named = cf.person_id is not None and named_map.get(cf.person_id, False)
        if (cf.is_locked or is_named) and cf.person_id is not None:
            locked_faces.append(cf)
            core_ids.add(cf.face_id)
        elif not cf.is_video and cf.quality_score >= CORE_PHOTO_MIN_QUALITY and _is_core_eligible(cf):
            stage1_photo_auto.append(cf)
            core_ids.add(cf.face_id)
        elif cf.is_video and cf.quality_score >= CORE_VIDEO_MIN_QUALITY and _is_core_eligible(cf):
            stage1b_video_auto.append(cf)
            core_ids.add(cf.face_id)
        else:
            stage2_lowq_auto.append(cf)

    seeded: Dict[int, List[ClusterFace]] = {}
    for cf in locked_faces:
        seeded.setdefault(cf.person_id, []).append(cf)

    # Helper to assign/cluster a batch of faces with SNN + Chinese Whispers
    def _run_graph_stage(pool: List[ClusterFace], base_seeded: Dict[int, List[ClusterFace]]) -> None:
        if not pool:
            return
        graph_faces: List[ClusterFace] = []
        seed_labels: List[int] = []
        pinned_mask: List[bool] = []
        # Include up to 6 diverse locked/seeded representatives per existing cluster as pinned nodes
        for pid, pfaces in base_seeded.items():
            reps = sorted(pfaces, key=lambda x: (1 if x.is_locked else 0, x.quality_score), reverse=True)[:6]
            for rf in reps:
                graph_faces.append(rf)
                seed_labels.append(pid)
                pinned_mask.append(True)

        next_tmp = -1
        for cf in pool:
            graph_faces.append(cf)
            seed_labels.append(next_tmp)
            pinned_mask.append(False)
            next_tmp -= 1

        out_labels = _build_snn_graph_and_chinese_whispers(
            faces=graph_faces,
            seed_labels=seed_labels,
            pinned_mask=pinned_mask,
            blocked_map=blocked_map,
            cluster_rejections=cluster_rejections,
            snn_min_sim=cfg["snn_min_sim"],
            merge_edge_thresh=cfg["assign"],
            same_photo_allow_sim=cfg["same_photo_allow_sim"],
            event_burst_bonus=cfg["event_burst_bonus"],
        )

        tmp_to_real: Dict[int, int] = {}
        offset = len(graph_faces) - len(pool)
        for k, cf in enumerate(pool):
            lb = out_labels[offset + k]
            if lb >= 0:
                real_pid = lb
            else:
                if lb not in tmp_to_real:
                    cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
                    real_pid = int(cur.lastrowid)
                    tmp_to_real[lb] = real_pid
                    named_map[real_pid] = False
                real_pid = tmp_to_real[lb]
            base_seeded.setdefault(real_pid, []).append(
                ClusterFace(cf.face_id, cf.embedding, cf.quality_score, real_pid, False, False, cf.media_id, cf.is_video, cf.date_taken_ms)
            )

    def _attach_pool_vectorized(
        pool: List[ClusterFace],
        base_seeded: Dict[int, List[ClusterFace]],
        create_new_on_miss: bool,
        threshold_override: Optional[float] = None,
    ) -> List[ClusterFace]:
        """Fast BLAS-shortlisted multi-anchor attachment (handles 10k-100k faces in <1s)."""
        if not pool:
            return []
        attach_thresh = cfg["assign"] if threshold_override is None else float(threshold_override)
        cps = [_build_cluster_person(pid, named_map.get(pid, False), lst) for pid, lst in base_seeded.items() if lst]
        if not cps:
            return list(pool)

        valid_cps = [cp for cp in cps if cp.centroid is not None and cp.anchors]
        if not valid_cps:
            return list(pool)

        centroid_mat = np.stack([cp.centroid for cp in valid_cps], axis=0).astype(np.float32)
        pool_sorted = sorted(pool, key=lambda f: f.quality_score, reverse=True)
        pool_mat = np.stack([f.embedding for f in pool_sorted], axis=0).astype(np.float32)

        unmatched: List[ClusterFace] = []
        top_m = min(20, len(valid_cps))
        block_size = 512
        for i0 in range(0, len(pool_sorted), block_size):
            i1 = min(len(pool_sorted), i0 + block_size)
            sims = pool_mat[i0:i1] @ centroid_mat.T
            for r in range(i1 - i0):
                cf = pool_sorted[i0 + r]
                row_s = sims[r]
                # Fast shortlist: only score full multi-anchor consensus on top-20 centroid hits
                if top_m < len(valid_cps):
                    top_idx = np.argpartition(row_s, -top_m)[-top_m:]
                    candidates = [valid_cps[int(idx)] for idx in top_idx if float(row_s[int(idx)]) >= attach_thresh - 0.14]
                else:
                    candidates = [valid_cps[idx] for idx in range(len(valid_cps)) if float(row_s[idx]) >= attach_thresh - 0.14]

                matched = (
                    find_best_matching_person(
                        embedding=cf.embedding,
                        persons=candidates,
                        blocked_person_ids=blocked_map.get(cf.face_id, set()),
                        threshold=attach_thresh,
                        cand_media_id=cf.media_id,
                        cand_is_video=cf.is_video,
                        cand_date_ms=cf.date_taken_ms,
                        same_photo_allow_sim=cfg["same_photo_allow_sim"],
                        margin_min=cfg["margin_min"],
                        event_burst_bonus=cfg["event_burst_bonus"],
                    )
                    if candidates
                    else None
                )
                if matched is not None:
                    base_seeded.setdefault(matched, []).append(
                        ClusterFace(cf.face_id, cf.embedding, cf.quality_score, matched, False, False, cf.media_id, cf.is_video, cf.date_taken_ms)
                    )
                elif create_new_on_miss:
                    cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
                    target_pid = int(cur.lastrowid)
                    named_map[target_pid] = False
                    base_seeded[target_pid] = [
                        ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False, cf.media_id, cf.is_video, cf.date_taken_ms)
                    ]
                else:
                    unmatched.append(cf)
        return unmatched

    # Stage 1: Clean photo cores
    _run_graph_stage(stage1_photo_auto, seeded)

    # Stage 1b: Attach good video faces to Stage-1 cores; cluster remaining standalone video faces cleanly
    unmatched_video_cores = _attach_pool_vectorized(stage1b_video_auto, seeded, create_new_on_miss=False)
    if unmatched_video_cores:
        _run_graph_stage(unmatched_video_cores, seeded)

    # Stage 2: Attach weak/low-q/tilted/clipped faces safely with stricter threshold
    # so broken crops never swarm around a single outlier face
    _attach_pool_vectorized(
        stage2_lowq_auto,
        seeded,
        create_new_on_miss=True,
        threshold_override=cfg["assign"] + WEAK_ATTACH_THRESHOLD_BONUS,
    )

    # Persist auto assignments in one batch
    updates: List[Tuple[int, int]] = []
    for pid, lst in seeded.items():
        for cf in lst:
            if not cf.is_locked:
                updates.append((pid, cf.face_id))
    if updates:
        conn.executemany("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", updates)

    # Final vectorized spherical average-linkage merge pass over core-backed clusters only
    # (prevents weak/tilted/clipped attach-only faces from chaining or bridging two real people!)
    active_map: Dict[int, ClusterPerson] = {}
    for pid, lst in seeded.items():
        if not lst:
            continue
        core_members = [f for f in lst if f.face_id in core_ids or f.is_locked]
        if core_members:
            active_map[pid] = _build_cluster_person(pid, named_map.get(pid, False), core_members)
    ids = [pid for pid, cp in active_map.items() if cp.centroid is not None and cp.anchors]
    if len(ids) > 1:
        centroids = np.stack([active_map[pid].centroid for pid in ids], axis=0).astype(np.float32)
        is_named_arr = np.array([active_map[pid].is_named for pid in ids], dtype=bool)
        merge_t = cfg["merge"]
        candidate_pairs: List[Tuple[float, int, int]] = []
        block_size = 512
        for i0 in range(0, len(ids), block_size):
            i1 = min(len(ids), i0 + block_size)
            sims = centroids[i0:i1] @ centroids[i0:].T
            rows, cols = np.where(sims >= merge_t - 0.03)
            for r, c in zip(rows.tolist(), cols.tolist()):
                gi, gj = i0 + r, i0 + c
                if gj <= gi or (is_named_arr[gi] and is_named_arr[gj]):
                    continue
                candidate_pairs.append((float(sims[r, c]), gi, gj))

        candidate_pairs.sort(key=lambda t: t[0], reverse=True)
        for cent_sim, gi, gj in candidate_pairs:
            id_a, id_b = ids[gi], ids[gj]
            if id_a not in active_map or id_b not in active_map:
                continue
            if (min(id_a, id_b), max(id_a, id_b)) in cluster_rejections:
                continue
            pa, pb = active_map[id_a], active_map[id_b]
            if pa.is_named and pb.is_named:
                continue
            faces_a, faces_b = seeded.get(id_a, []), seeded.get(id_b, [])
            if any(id_b in blocked_map.get(f.face_id, set()) for f in faces_a) or any(
                id_a in blocked_map.get(f.face_id, set()) for f in faces_b
            ):
                continue
            # Average-linkage check across diverse anchors prevents single-outlier bridging
            pair_sims = [
                cosine_similarity(a.embedding, b.embedding)
                for a in pa.anchors
                for b in pb.anchors
            ]
            pair_sims.sort(reverse=True)
            avg_top = sum(pair_sims[:3]) / max(1, min(3, len(pair_sims)))
            if avg_top < merge_t:
                continue
            # Smart Same-Photo Merge Rule:
            # Block moderate-similarity clashes (protect friends in same photo),
            # but allow ultra-high-confidence splits (>= 0.80 centroid & >= 0.50 top-anchor avg)
            # caused by B612 / PicsArt / COLLAGE multi-panel photos or stray outliers.
            if _clusters_violate_same_photo(faces_a, faces_b, cfg["same_photo_allow_sim"]):
                if not (cent_sim >= 0.80 and avg_top >= 0.50):
                    continue
            target, source = (id_b, id_a) if (pb.is_named and not pa.is_named) else (id_a, id_b)
            _merge_two_db(conn, source, target)
            combined = seeded.get(target, []) + seeded.pop(source, [])
            seeded[target] = combined
            active_map.pop(source, None)
            core_combined = [f for f in combined if f.face_id in core_ids or f.is_locked]
            active_map[target] = _build_cluster_person(target, named_map.get(target, False), core_combined)

    # Post-cluster Outlier Pruning: evict auto-assigned faces that drifted far from their cluster centroid
    # (respects per-model calibrated strictness thresholds so Broad/AdaFace valid matches are kept).
    prune_thresh = max(0.28, float(cfg["assign"]) + 0.04)
    _prune_cluster_outliers(
        conn=conn,
        seeded=seeded,
        core_ids=core_ids,
        blocked_map=blocked_map,
        min_sim_thresh=prune_thresh,
        reassign_thresh=max(0.34, float(cfg["merge"]) + 0.04),
    )

    delete_empty_unnamed_persons(conn)
    refresh_smart_covers(conn, model_version)
    conn.commit()


def _prune_cluster_outliers(
    conn: sqlite3.Connection,
    seeded: Dict[int, List[ClusterFace]],
    core_ids: Set[int],
    blocked_map: Dict[int, Set[int]],
    min_sim_thresh: float = 0.42,
    reassign_thresh: float = 0.48,
) -> int:
    """
    Safely evict clearly mismatched auto-assigned faces (< min_sim_thresh to cluster core centroid)
    from clusters with >= 4 faces. Tries reassigning to a strongly matching cluster (>= reassign_thresh),
    otherwise isolates the face into its own clean 1-photo cluster. Never touches manual/confirmed faces.
    """
    centroids_by_pid: Dict[int, np.ndarray] = {}
    for pid, lst in seeded.items():
        if len(lst) < 2:
            continue
        cores = [f for f in lst if f.face_id in core_ids or f.is_locked]
        ref = cores if len(cores) >= 3 else lst
        mat = np.stack([f.embedding for f in ref], axis=0).astype(np.float32)
        c = mat.mean(axis=0)
        n = float(np.linalg.norm(c))
        if n > 1e-8:
            centroids_by_pid[pid] = c / n

    if not centroids_by_pid:
        return 0

    cand_pids = [pid for pid, lst in seeded.items() if len(lst) >= 3 and pid in centroids_by_pid]
    cand_mat = np.stack([centroids_by_pid[pid] for pid in cand_pids], axis=0).astype(np.float32) if cand_pids else None

    evicted: List[Tuple[int, ClusterFace]] = []
    for pid, lst in list(seeded.items()):
        if len(lst) < 4 or pid not in centroids_by_pid:
            continue
        cent = centroids_by_pid[pid]
        keep: List[ClusterFace] = []
        removed_here: List[ClusterFace] = []
        for cf in lst:
            if cf.is_locked:
                keep.append(cf)
                continue
            sim = float(np.dot(cf.embedding, cent))
            if sim < min_sim_thresh:
                removed_here.append(cf)
            else:
                keep.append(cf)
        if not keep:
            continue
        if removed_here:
            seeded[pid] = keep
            for cf in removed_here:
                evicted.append((pid, cf))

    if not evicted:
        return 0

    updates: List[Tuple[int, int]] = []
    for old_pid, cf in evicted:
        blocked = blocked_map.get(cf.face_id, set())
        target_pid: Optional[int] = None
        if cand_mat is not None and len(cand_pids) > 0:
            sims = cand_mat @ cf.embedding.astype(np.float32, copy=False)
            best_idx = int(np.argmax(sims))
            best_pid = cand_pids[best_idx]
            if best_pid != old_pid and best_pid not in blocked and float(sims[best_idx]) >= reassign_thresh:
                target_pid = best_pid
        if target_pid is None:
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
            target_pid = int(cur.lastrowid)
            seeded[target_pid] = [ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False, cf.media_id, cf.is_video, cf.date_taken_ms)]
        else:
            seeded.setdefault(target_pid, []).append(ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False, cf.media_id, cf.is_video, cf.date_taken_ms))
        updates.append((target_pid, cf.face_id))

    if updates:
        conn.executemany("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", updates)
    return len(updates)


def refresh_smart_covers(conn: sqlite3.Connection, model_version: int) -> int:
    """
    Pick a representative preview avatar per cluster using:
        score = 0.65 * cosine_sim_to_centroid + 0.35 * quality_score
    Prevents a sharp wrong outlier (e.g. 19%-35% match) from becoming a person's preview photo.
    Respects user-chosen cover_face_id on named persons as long as it is valid and matches >= 0.50.
    """
    person_rows = conn.execute("SELECT person_id, name, cover_face_id FROM persons").fetchall()
    existing_cover = {int(r["person_id"]): (r["name"] is not None, r["cover_face_id"]) for r in person_rows}

    face_rows = conn.execute(
        """
        SELECT face_id, person_id, quality_score, embedding
        FROM faces
        WHERE model_version = ? AND is_ignored = 0 AND person_id IS NOT NULL
        """,
        (model_version,),
    ).fetchall()

    by_pid: Dict[int, List[Tuple[int, float, np.ndarray]]] = {}
    for r in face_rows:
        v = decode_vec(r["embedding"]).astype(np.float32)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            v = v / n
        by_pid.setdefault(int(r["person_id"]), []).append((int(r["face_id"]), float(r["quality_score"]), v))

    updates: List[Tuple[int, int]] = []
    for pid, items in by_pid.items():
        if not items:
            continue
        mat = np.stack([t[2] for t in items], axis=0).astype(np.float32)
        cent = mat.mean(axis=0)
        cn = float(np.linalg.norm(cent))
        if cn > 1e-8:
            cent = cent / cn
        sims = mat @ cent

        is_named, cur_cid = existing_cover.get(pid, (False, None))
        if is_named and cur_cid is not None:
            cur_match = [i for i, (fid, _, _) in enumerate(items) if fid == int(cur_cid)]
            if cur_match and float(sims[cur_match[0]]) >= 0.50:
                continue

        # Prefer faces with sim >= 0.55 when available so preview is always clearly the main person
        valid_idxs = [i for i in range(len(items)) if float(sims[i]) >= 0.55]
        pool_idxs = valid_idxs if valid_idxs else list(range(len(items)))
        best_i = max(pool_idxs, key=lambda i: 0.65 * float(sims[i]) + 0.35 * items[i][1])
        best_fid = items[best_i][0]
        if cur_cid != best_fid:
            updates.append((best_fid, pid))

    if updates:
        conn.executemany("UPDATE persons SET cover_face_id = ? WHERE person_id = ?", updates)
    return len(updates)


def _merge_two_db(conn: sqlite3.Connection, source_id: int, target_id: int) -> None:
    conn.execute("UPDATE faces SET person_id = ? WHERE person_id = ?", (target_id, source_id))
    conn.execute(
        "UPDATE OR IGNORE negative_constraints SET blocked_person_id = ? WHERE blocked_person_id = ?",
        (target_id, source_id),
    )
    conn.execute("DELETE FROM negative_constraints WHERE blocked_person_id = ?", (source_id,))
    conn.execute(
        """
        DELETE FROM negative_constraints
        WHERE blocked_person_id = ?
          AND face_id IN (SELECT face_id FROM faces WHERE person_id = ?)
        """,
        (target_id, target_id),
    )
    try:
        conn.execute("DELETE FROM cluster_rejections WHERE person_a = ? OR person_b = ?", (source_id, source_id))
    except sqlite3.OperationalError:
        pass
    conn.execute("DELETE FROM persons WHERE person_id = ?", (source_id,))


def merge_persons(
    conn: sqlite3.Connection,
    source_ids: List[int],
    target_id: int,
    strictness: str,
    model_version: int,
) -> dict:
    cfg = get_model_thresholds(model_version, strictness)
    to_merge = sorted({int(s) for s in source_ids if int(s) != int(target_id)})
    if not to_merge:
        return {"merged_count": 0, "auto_pulled_count": 0}
    for sid in to_merge:
        _merge_two_db(conn, sid, target_id)

    all_rows = _fetch_faces_with_media(conn, model_version)
    person_rows = {int(p["person_id"]): p for p in conn.execute("SELECT * FROM persons").fetchall()}
    blocked_map = _load_constraints(conn)

    by_person: Dict[int, List[ClusterFace]] = {}
    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is not None and cf.person_id is not None:
            by_person.setdefault(cf.person_id, []).append(cf)

    target_cp = _build_cluster_person(
        target_id,
        person_rows.get(target_id, {"name": None})["name"] is not None,
        by_person.get(target_id, []),
    )

    pulled: List[int] = []
    pulled_states: List[dict] = []
    for pid, cfs in by_person.items():
        if pid == target_id or len(cfs) != 1:
            continue
        p = person_rows.get(pid)
        if not p or p["name"] is not None:
            continue
        only = cfs[0]
        if only.is_locked:
            continue
        blocked = blocked_map.get(only.face_id, set())
        if target_id in blocked:
            continue
        if find_best_matching_person(
            only.embedding,
            [target_cp],
            blocked,
            cfg["assign"],
            cand_media_id=only.media_id,
            cand_is_video=only.is_video,
            cand_date_ms=only.date_taken_ms,
            same_photo_allow_sim=cfg["same_photo_allow_sim"],
            event_burst_bonus=cfg["event_burst_bonus"],
        ) == target_id:
            pulled.append(only.face_id)
            pulled_states.append(
                {
                    "face_id": int(only.face_id),
                    "person_id": int(pid),
                    "assignment_source": 0,
                    "person": {
                        "person_id": int(p["person_id"]),
                        "name": p["name"],
                        "is_hidden": int(p["is_hidden"]),
                        "is_pinned": int(p["is_pinned"]),
                        "cover_face_id": p["cover_face_id"],
                        "created_at_ms": int(p["created_at_ms"]),
                    },
                }
            )

    if pulled:
        conn.executemany(
            "UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?",
            [(target_id, fid) for fid in pulled],
        )
    delete_empty_unnamed_persons(conn)
    conn.commit()
    return {"merged_count": len(to_merge), "auto_pulled_count": len(pulled), "pulled_states": pulled_states}


def reject_faces_from_person(
    conn: sqlite3.Connection,
    face_ids: List[int],
    rejected_person_id: int,
    strictness: str,
    model_version: int,
    suggest_similar: bool = True,
) -> dict:
    cfg = get_model_thresholds(model_version, strictness)
    prev_states = []
    rejected_embs: List[np.ndarray] = []

    for fid in face_ids:
        row = conn.execute("SELECT * FROM faces WHERE face_id = ?", (fid,)).fetchone()
        if not row or int(row["model_version"]) != model_version or int(row["is_ignored"]) != 0:
            continue
        prev_states.append(
            {
                "face_id": int(row["face_id"]),
                "previous_person_id": int(row["person_id"]) if row["person_id"] is not None else None,
                "previous_source": int(row["assignment_source"]),
            }
        )
        rejected_embs.append(decode_vec(row["embedding"]))
        conn.execute(
            "INSERT OR IGNORE INTO negative_constraints (face_id, blocked_person_id) VALUES (?, ?)",
            (fid, rejected_person_id),
        )
        conn.execute("UPDATE faces SET person_id = NULL, assignment_source = 0 WHERE face_id = ?", (fid,))

    person_rows = conn.execute("SELECT * FROM persons").fetchall()
    all_rows = _fetch_faces_with_media(conn, model_version)
    by_person: Dict[int, List[ClusterFace]] = {}
    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is not None and cf.person_id is not None:
            by_person.setdefault(cf.person_id, []).append(cf)

    remaining_cp = [
        _build_cluster_person(int(p["person_id"]), p["name"] is not None, by_person.get(int(p["person_id"]), []))
        for p in person_rows
        if by_person.get(int(p["person_id"])) or p["name"] is not None
    ]
    cp_idx_by_pid: Dict[int, int] = {cp.person_id: i for i, cp in enumerate(remaining_cp)}
    blocked_map = _load_constraints(conn)

    for prev in prev_states:
        fid = prev["face_id"]
        row = conn.execute(
            "SELECT f.*, m.is_video, m.date_taken_ms, m.width AS media_width, m.height AS media_height FROM faces f JOIN media_items m ON m.media_id = f.media_id WHERE f.face_id = ?",
            (fid,),
        ).fetchone()
        if not row or int(row["model_version"]) != model_version:
            continue
        cf = _row_to_cf(row, model_version)
        if cf is None:
            continue
        match = find_best_matching_person(
            cf.embedding,
            remaining_cp,
            blocked_map.get(fid, set()),
            cfg["assign"],
            cand_media_id=cf.media_id,
            cand_is_video=cf.is_video,
            cand_date_ms=cf.date_taken_ms,
            same_photo_allow_sim=cfg["same_photo_allow_sim"],
            margin_min=cfg["margin_min"],
        )
        if match is None:
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
            match = int(cur.lastrowid)
            new_cf = ClusterFace(cf.face_id, cf.embedding, cf.quality_score, match, False, False, cf.media_id, cf.is_video, cf.date_taken_ms, cf.det_score, cf.bbox_ar)
            by_person[match] = [new_cf]
            cp_idx_by_pid[match] = len(remaining_cp)
            remaining_cp.append(_build_cluster_person(match, False, by_person[match]))
        else:
            new_cf = ClusterFace(cf.face_id, cf.embedding, cf.quality_score, match, False, False, cf.media_id, cf.is_video, cf.date_taken_ms, cf.det_score, cf.bbox_ar)
            by_person.setdefault(match, []).append(new_cf)
            idx = cp_idx_by_pid.get(match)
            if idx is not None:
                remaining_cp[idx] = _build_cluster_person(match, remaining_cp[idx].is_named, by_person[match])
        conn.execute("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", (match, fid))

    similar = []
    if suggest_similar and rejected_embs:
        still_in = conn.execute(
            "SELECT * FROM faces WHERE person_id = ? AND is_ignored = 0 AND assignment_source = 0 AND model_version = ?",
            (rejected_person_id, model_version),
        ).fetchall()
        for r in still_in:
            emb = decode_vec(r["embedding"])
            best = max(cosine_similarity(emb, re_emb) for re_emb in rejected_embs)
            if best >= SIMILAR_WRONG_THRESHOLD:
                similar.append(
                    {
                        "face_id": int(r["face_id"]),
                        "media_id": int(r["media_id"]),
                        "similarity": round(best, 3),
                    }
                )
        similar.sort(key=lambda x: x["similarity"], reverse=True)

    delete_empty_unnamed_persons(conn)
    conn.commit()
    return {
        "undo_snapshot": {
            "rejected_person_id": rejected_person_id,
            "previous_states": prev_states,
        },
        "similar_wrong_faces": similar[:24],
    }


def undo_rejection(conn: sqlite3.Connection, snapshot: dict) -> None:
    rejected_pid = int(snapshot["rejected_person_id"])
    for prev in snapshot.get("previous_states", []):
        fid = int(prev["face_id"])
        conn.execute(
            "DELETE FROM negative_constraints WHERE face_id = ? AND blocked_person_id = ?",
            (fid, rejected_pid),
        )
        conn.execute(
            "UPDATE faces SET person_id = ?, assignment_source = ? WHERE face_id = ?",
            (prev["previous_person_id"], int(prev["previous_source"]), fid),
        )
    delete_empty_unnamed_persons(conn)
    conn.commit()


def get_same_photo_duplicates(conn: sqlite3.Connection, model_version: int) -> List[dict]:
    """Return all still photos where 2+ faces currently share the same person_id (so user can inspect collages vs errors)."""
    rows = conn.execute(
        """
        SELECT f.face_id, f.media_id, f.person_id, f.embedding, f.assignment_source,
               f.left_norm, f.top_norm, f.right_norm, f.bottom_norm,
               p.name AS person_name, m.file_name, m.date_taken_ms
        FROM faces f
        INNER JOIN media_items m ON m.media_id = f.media_id
        LEFT JOIN persons p ON p.person_id = f.person_id
        WHERE m.is_video = 0
          AND f.is_ignored = 0
          AND f.model_version = ?
          AND f.person_id IS NOT NULL
          AND (f.media_id, f.person_id) IN (
              SELECT f2.media_id, f2.person_id
              FROM faces f2
              INNER JOIN media_items m2 ON m2.media_id = f2.media_id
              WHERE m2.is_video = 0 AND f2.is_ignored = 0 AND f2.model_version = ? AND f2.person_id IS NOT NULL
              GROUP BY f2.media_id, f2.person_id
              HAVING COUNT(*) >= 2
          )
        ORDER BY f.media_id, f.person_id, f.face_id
        """,
        (model_version, model_version),
    ).fetchall()

    groups: Dict[Tuple[int, int], List[sqlite3.Row]] = {}
    for r in rows:
        groups.setdefault((int(r["media_id"]), int(r["person_id"])), []).append(r)

    cfg = get_model_thresholds(model_version, "balanced")
    out: List[dict] = []
    for (mid, pid), g_rows in groups.items():
        embs = [decode_vec(r["embedding"]) for r in g_rows]
        sims = [
            cosine_similarity(embs[i], embs[j])
            for i in range(len(embs))
            for j in range(i + 1, len(embs))
        ]
        min_sim = min(sims) if sims else 0.0
        out.append({
            "media_id": mid,
            "person_id": pid,
            "person_name": g_rows[0]["person_name"] or f"Person #{pid}",
            "file_name": g_rows[0]["file_name"],
            "date_taken_ms": int(g_rows[0]["date_taken_ms"] or 0),
            "min_similarity": round(min_sim, 3),
            "likely_collage": min_sim >= cfg["same_photo_allow_sim"],
            "all_confirmed": all(int(r["assignment_source"]) != 0 for r in g_rows),
            "faces": [
                {
                    "face_id": int(r["face_id"]),
                    "left_norm": float(r["left_norm"]),
                    "top_norm": float(r["top_norm"]),
                    "right_norm": float(r["right_norm"]),
                    "bottom_norm": float(r["bottom_norm"]),
                }
                for r in g_rows
            ],
        })
    # Show lowest similarity (most likely wrong merges) first
    out.sort(key=lambda x: x["min_similarity"])
    return out


def get_smart_pair_suggestions(
    conn: sqlite3.Connection,
    strictness: str,
    model_version: int,
    limit: int = 15,
) -> List[dict]:
    """
    Phase 3 Active Learning Queue (Google Photos style):
    Ranks the highest-impact borderline cluster pairs by similarity * log(size_a * size_b).
    """
    cfg = get_model_thresholds(model_version, strictness)
    all_rows = _fetch_faces_with_media(conn, model_version)
    person_rows = {int(p["person_id"]): p for p in conn.execute("SELECT * FROM persons").fetchall()}
    cluster_rejections = _load_cluster_rejections(conn)

    by_person: Dict[int, List[ClusterFace]] = {}
    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is not None and cf.person_id is not None:
            by_person.setdefault(cf.person_id, []).append(cf)

    # Prefer multi-photo clusters (high impact per tap!)
    pids = [pid for pid, lst in by_person.items() if len(lst) >= 1]
    if len(pids) < 2:
        return []
    pids.sort(key=lambda pid: len(by_person[pid]), reverse=True)
    pids = pids[:600]  # cap for instant response even on 45k libraries

    centroids = []
    sizes = []
    covers = []
    for pid in pids:
        cfs = by_person[pid]
        core_cfs = [f for f in cfs if f.is_locked or _is_core_eligible(f)]
        centroid_source = core_cfs if core_cfs else cfs
        c = compute_weighted_centroid(centroid_source)
        if c is None:
            c = centroid_source[0].embedding
        centroids.append(c)
        sizes.append(len(cfs))
        best_face = max(centroid_source, key=lambda f: f.quality_score)
        covers.append(best_face.face_id)

    mat = np.stack(centroids, axis=0).astype(np.float32)
    low_t = max(0.30, cfg["assign"] - 0.10)
    high_t = min(0.85, cfg["merge"] + 0.06)

    sims = mat @ mat.T
    scored: List[Tuple[float, float, int, int]] = []
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            s = float(sims[i, j])
            if s < low_t or s > high_t:
                continue
            a, b = pids[i], pids[j]
            if (min(a, b), max(a, b)) in cluster_rejections:
                continue
            if _clusters_violate_same_photo(by_person[a], by_person[b], cfg["same_photo_allow_sim"]):
                continue
            impact = s * (1.0 + math.log(max(1, sizes[i] * sizes[j])))
            scored.append((impact, s, i, j))

    scored.sort(key=lambda t: t[0], reverse=True)
    out: List[dict] = []
    for _, s, i, j in scored[:limit]:
        pa, pb = pids[i], pids[j]
        out.append({
            "person_a": pa,
            "name_a": person_rows.get(pa, {"name": None})["name"] or f"Person #{pa}",
            "count_a": sizes[i],
            "cover_face_a": covers[i],
            "person_b": pb,
            "name_b": person_rows.get(pb, {"name": None})["name"] or f"Person #{pb}",
            "count_b": sizes[j],
            "cover_face_b": covers[j],
            "similarity": round(s, 3),
        })
    return out


def reject_cluster_pair(conn: sqlite3.Connection, person_a: int, person_b: int) -> None:
    a, b = min(int(person_a), int(person_b)), max(int(person_a), int(person_b))
    conn.execute(
        "INSERT OR IGNORE INTO cluster_rejections (person_a, person_b) VALUES (?, ?)",
        (a, b),
    )
    conn.commit()
