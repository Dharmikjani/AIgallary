import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ai_engine import cosine_similarity
from config import (
    MAX_ANCHORS_PER_PERSON,
    MAX_LOCKED_ANCHORS,
    SIMILAR_WRONG_THRESHOLD,
    STRICTNESS_LEVELS,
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


@dataclass
class ClusterPerson:
    person_id: int
    is_named: bool
    anchors: List[ClusterAnchor]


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

    # Tier 2: farthest-point diversity across quality-gated faces
    remaining = sorted(
        [f for f in active if f.face_id not in used_ids and (f.is_locked or f.quality_score >= MIN_ANCHOR_QUALITY)],
        key=lambda f: f.quality_score,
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
            gain = (1.0 - max_sim) * 0.72 + cand.quality_score * 0.28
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


def find_best_matching_person(
    embedding: np.ndarray,
    persons: List[ClusterPerson],
    blocked_person_ids: Set[int],
    threshold: float,
) -> Optional[int]:
    best_pid: Optional[int] = None
    best_score = threshold

    for person in persons:
        if person.person_id in blocked_person_ids or not person.anchors:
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
        if best_locked >= threshold:
            score = best_locked + (0.01 if person.is_named else 0.0)
        elif len(person.anchors) >= 3:
            score = s1 * 0.70 + c2 * 0.20 + c3 * 0.10
        elif len(person.anchors) == 2:
            score = s1 * 0.80 + c2 * 0.20
        else:
            score = s1

        if score > best_score:
            best_score = score
            best_pid = person.person_id
    return best_pid


def _load_constraints(conn: sqlite3.Connection) -> Dict[int, Set[int]]:
    blocked: Dict[int, Set[int]] = {}
    for row in conn.execute("SELECT face_id, blocked_person_id FROM negative_constraints"):
        blocked.setdefault(int(row["face_id"]), set()).add(int(row["blocked_person_id"]))
    return blocked


def _row_to_cf(row: sqlite3.Row, model_version: int) -> Optional[ClusterFace]:
    if int(row["model_version"]) != model_version:
        return None
    emb = decode_vec(row["embedding"])
    if emb.size == 0:
        return None
    return ClusterFace(
        face_id=int(row["face_id"]),
        embedding=emb,
        quality_score=float(row["quality_score"]),
        person_id=int(row["person_id"]) if row["person_id"] is not None else None,
        is_locked=int(row["assignment_source"]) != 0,
        is_ignored=int(row["is_ignored"]) != 0,
    )


def _thresholds(strictness: str) -> Tuple[float, float]:
    cfg = STRICTNESS_LEVELS.get(strictness, STRICTNESS_LEVELS["balanced"])
    return float(cfg["assign"]), float(cfg["merge"])


def assign_new_faces_incremental(
    conn: sqlite3.Connection,
    new_face_ids: List[int],
    strictness: str,
    model_version: int,
) -> None:
    if not new_face_ids:
        return
    assign_t, _ = _thresholds(strictness)
    all_rows = conn.execute("SELECT * FROM faces WHERE is_ignored = 0 AND model_version = ?", (model_version,)).fetchall()
    decoded: Dict[int, ClusterFace] = {}
    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is not None:
            decoded[cf.face_id] = cf

    blocked_map = _load_constraints(conn)
    person_rows = conn.execute("SELECT * FROM persons").fetchall()
    named_map = {int(p["person_id"]): p["name"] is not None for p in person_rows}

    faces_by_person: Dict[int, List[ClusterFace]] = {}
    for cf in decoded.values():
        if cf.person_id is not None:
            faces_by_person.setdefault(cf.person_id, []).append(cf)

    cluster_persons: List[ClusterPerson] = [
        ClusterPerson(
            person_id=int(p["person_id"]),
            is_named=named_map[int(p["person_id"])],
            anchors=select_diverse_anchors(faces_by_person.get(int(p["person_id"]), [])),
        )
        for p in person_rows
    ]
    cp_index = {cp.person_id: i for i, cp in enumerate(cluster_persons)}

    for fid in new_face_ids:
        cf = decoded.get(fid)
        if cf is None or cf.is_ignored:
            continue
        matched = find_best_matching_person(cf.embedding, cluster_persons, blocked_map.get(fid, set()), assign_t)
        if matched is None:
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
            target_pid = int(cur.lastrowid)
            new_list = [ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False)]
            faces_by_person[target_pid] = new_list
            cp_index[target_pid] = len(cluster_persons)
            cluster_persons.append(ClusterPerson(target_pid, False, select_diverse_anchors(new_list)))
        else:
            target_pid = matched
            lst = faces_by_person.setdefault(target_pid, [])
            lst.append(ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False))
            idx = cp_index[target_pid]
            cluster_persons[idx] = ClusterPerson(target_pid, cluster_persons[idx].is_named, select_diverse_anchors(lst))
        conn.execute("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", (target_pid, fid))
    conn.commit()


def recluster_all(conn: sqlite3.Connection, strictness: str, model_version: int) -> None:
    assign_t, merge_t = _thresholds(strictness)
    all_rows = conn.execute("SELECT * FROM faces WHERE is_ignored = 0 AND model_version = ?", (model_version,)).fetchall()
    person_rows = conn.execute("SELECT * FROM persons").fetchall()
    named_map = {int(p["person_id"]): p["name"] is not None for p in person_rows}
    blocked_map = _load_constraints(conn)

    seeded: Dict[int, List[ClusterFace]] = {}
    to_assign: List[ClusterFace] = []
    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is None:
            continue
        is_named = cf.person_id is not None and named_map.get(cf.person_id, False)
        if (cf.is_locked or is_named) and cf.person_id is not None:
            seeded.setdefault(cf.person_id, []).append(cf)
        else:
            to_assign.append(ClusterFace(cf.face_id, cf.embedding, cf.quality_score, None, False, False))

    cluster_persons = [
        ClusterPerson(pid, named_map.get(pid, False), select_diverse_anchors(lst))
        for pid, lst in seeded.items()
    ]
    cp_index = {cp.person_id: i for i, cp in enumerate(cluster_persons)}

    to_assign.sort(key=lambda f: f.quality_score, reverse=True)
    updates: List[Tuple[int, int]] = []
    for cf in to_assign:
        matched = find_best_matching_person(cf.embedding, cluster_persons, blocked_map.get(cf.face_id, set()), assign_t)
        if matched is None:
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
            target_pid = int(cur.lastrowid)
            named_map[target_pid] = False
        else:
            target_pid = matched
        updates.append((target_pid, cf.face_id))
        lst = seeded.setdefault(target_pid, [])
        lst.append(ClusterFace(cf.face_id, cf.embedding, cf.quality_score, target_pid, False, False))
        anchors = select_diverse_anchors(lst)
        if target_pid in cp_index:
            idx = cp_index[target_pid]
            cluster_persons[idx] = ClusterPerson(target_pid, named_map.get(target_pid, False), anchors)
        else:
            cp_index[target_pid] = len(cluster_persons)
            cluster_persons.append(ClusterPerson(target_pid, named_map.get(target_pid, False), anchors))

    if updates:
        conn.executemany("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", updates)

    # Merge close unnamed clusters using vectorized NumPy BLAS blocks (fast even at 45k photos)
    active_map = {cp.person_id: cp for cp in cluster_persons if cp.anchors}
    ids = [pid for pid in active_map.keys() if active_map[pid].anchors]
    if len(ids) > 1:
        # Build one contiguous array of up to 6 normalized anchors per cluster + cluster index ranges
        emb_dim = active_map[ids[0]].anchors[0].embedding.shape[0]
        max_anchors = 6
        padded = np.zeros((len(ids), max_anchors, emb_dim), dtype=np.float32)
        is_named_arr = np.zeros(len(ids), dtype=bool)
        for idx, pid in enumerate(ids):
            cp = active_map[pid]
            is_named_arr[idx] = cp.is_named
            for k, anc in enumerate(cp.anchors[:max_anchors]):
                padded[idx, k] = anc.embedding

        flat_anchors = padded.reshape(len(ids) * max_anchors, emb_dim)
        candidate_pairs: List[Tuple[float, int, int]] = []
        block_size = 256
        for i0 in range(0, len(ids), block_size):
            i1 = min(len(ids), i0 + block_size)
            a_block = flat_anchors[i0 * max_anchors : i1 * max_anchors]
            # Multiply against all j >= i0 in BLAS (huge speedup vs pure-Python nested loop)
            b_block = flat_anchors[i0 * max_anchors :]
            sim_raw = a_block @ b_block.T
            n_a = i1 - i0
            n_b = len(ids) - i0
            sim_max = sim_raw.reshape(n_a, max_anchors, n_b, max_anchors).max(axis=(1, 3))
            rows, cols = np.where(sim_max >= merge_t)
            for r, c in zip(rows.tolist(), cols.tolist()):
                gi = i0 + r
                gj = i0 + c
                if gj <= gi:
                    continue
                if is_named_arr[gi] and is_named_arr[gj]:
                    continue
                candidate_pairs.append((float(sim_max[r, c]), gi, gj))

        candidate_pairs.sort(key=lambda t: t[0], reverse=True)
        for _, gi, gj in candidate_pairs:
            id_a = ids[gi]
            id_b = ids[gj]
            if id_a not in active_map or id_b not in active_map:
                continue
            pa, pb = active_map[id_a], active_map[id_b]
            if pa.is_named and pb.is_named:
                continue
            faces_a, faces_b = seeded.get(id_a, []), seeded.get(id_b, [])
            if any(id_b in blocked_map.get(f.face_id, set()) for f in faces_a) or any(
                id_a in blocked_map.get(f.face_id, set()) for f in faces_b
            ):
                continue
            target, source = (id_b, id_a) if (pb.is_named and not pa.is_named) else (id_a, id_b)
            _merge_two_db(conn, source, target)
            combined = seeded.get(target, []) + seeded.pop(source, [])
            seeded[target] = combined
            active_map.pop(source, None)
            active_map[target] = ClusterPerson(target, named_map.get(target, False), select_diverse_anchors(combined))

    delete_empty_unnamed_persons(conn)
    conn.commit()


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
    conn.execute("DELETE FROM persons WHERE person_id = ?", (source_id,))


def merge_persons(
    conn: sqlite3.Connection,
    source_ids: List[int],
    target_id: int,
    strictness: str,
    model_version: int,
) -> dict:
    assign_t, _ = _thresholds(strictness)
    to_merge = sorted({int(s) for s in source_ids if int(s) != int(target_id)})
    if not to_merge:
        return {"merged_count": 0, "auto_pulled_count": 0}
    for sid in to_merge:
        _merge_two_db(conn, sid, target_id)

    all_rows = conn.execute("SELECT * FROM faces WHERE is_ignored = 0 AND model_version = ?", (model_version,)).fetchall()
    person_rows = {int(p["person_id"]): p for p in conn.execute("SELECT * FROM persons").fetchall()}
    blocked_map = _load_constraints(conn)

    by_person: Dict[int, List[sqlite3.Row]] = {}
    for r in all_rows:
        if r["person_id"] is not None:
            by_person.setdefault(int(r["person_id"]), []).append(r)

    target_cfs = [cf for r in by_person.get(target_id, []) if (cf := _row_to_cf(r, model_version)) is not None]
    target_cp = ClusterPerson(
        target_id,
        person_rows.get(target_id, {"name": None})["name"] is not None,
        select_diverse_anchors(target_cfs),
    )

    pulled: List[int] = []
    for pid, rows in by_person.items():
        if pid == target_id or len(rows) != 1:
            continue
        p = person_rows.get(pid)
        if not p or p["name"] is not None:
            continue
        only = rows[0]
        if int(only["assignment_source"]) != 0:
            continue
        fid = int(only["face_id"])
        blocked = blocked_map.get(fid, set())
        if target_id in blocked:
            continue
        emb = decode_vec(only["embedding"])
        if find_best_matching_person(emb, [target_cp], blocked, assign_t) == target_id:
            pulled.append(fid)

    if pulled:
        conn.executemany("UPDATE faces SET person_id = ?, assignment_source = 0 WHERE face_id = ?", [(target_id, fid) for fid in pulled])
    delete_empty_unnamed_persons(conn)
    conn.commit()
    return {"merged_count": len(to_merge), "auto_pulled_count": len(pulled)}


def reject_faces_from_person(
    conn: sqlite3.Connection,
    face_ids: List[int],
    rejected_person_id: int,
    strictness: str,
    model_version: int,
    suggest_similar: bool = True,
) -> dict:
    assign_t, _ = _thresholds(strictness)
    prev_states = []
    rejected_embs: List[np.ndarray] = []

    for fid in face_ids:
        row = conn.execute("SELECT * FROM faces WHERE face_id = ?", (fid,)).fetchone()
        if not row:
            continue
        prev_states.append(
            {
                "face_id": int(row["face_id"]),
                "previous_person_id": int(row["person_id"]) if row["person_id"] is not None else None,
                "previous_source": int(row["assignment_source"]),
            }
        )
        if int(row["model_version"]) == model_version:
            rejected_embs.append(decode_vec(row["embedding"]))
        conn.execute(
            "INSERT OR IGNORE INTO negative_constraints (face_id, blocked_person_id) VALUES (?, ?)",
            (fid, rejected_person_id),
        )
        conn.execute("UPDATE faces SET person_id = NULL, assignment_source = 0 WHERE face_id = ?", (fid,))

    # Build remaining clusters for reassignment
    person_rows = conn.execute("SELECT * FROM persons").fetchall()
    all_rows = conn.execute("SELECT * FROM faces WHERE is_ignored = 0 AND model_version = ?", (model_version,)).fetchall()
    by_person: Dict[int, List[ClusterFace]] = {}
    for r in all_rows:
        cf = _row_to_cf(r, model_version)
        if cf is not None and cf.person_id is not None:
            by_person.setdefault(cf.person_id, []).append(cf)

    remaining_cp = [
        ClusterPerson(int(p["person_id"]), p["name"] is not None, select_diverse_anchors(by_person.get(int(p["person_id"]), [])))
        for p in person_rows
        if by_person.get(int(p["person_id"])) or p["name"] is not None
    ]
    blocked_map = _load_constraints(conn)

    for fid in face_ids:
        row = conn.execute("SELECT * FROM faces WHERE face_id = ?", (fid,)).fetchone()
        if not row or int(row["model_version"]) != model_version:
            continue
        emb = decode_vec(row["embedding"])
        match = find_best_matching_person(emb, remaining_cp, blocked_map.get(fid, set()), assign_t)
        if match is None:
            cur = conn.execute("INSERT INTO persons (name, created_at_ms) VALUES (NULL, ?)", (now_ms(),))
            match = int(cur.lastrowid)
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
