from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Precomputed 8-bit popcount lookup table for fast Hamming distance checks.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# 7 disjoint bit-slices covering all 64 bits (6x9 + 10 = 64).
# By the pigeonhole principle, any pair with Hamming distance <= 6 MUST share >= 1 exact slice.
_HASH_SLICES = (
    (0, 0x1FF),
    (9, 0x1FF),
    (18, 0x1FF),
    (27, 0x1FF),
    (36, 0x1FF),
    (45, 0x1FF),
    (54, 0x3FF),
)


def compute_dhash(img_bgr: np.ndarray) -> int:
    """Box-averaged 64-bit difference hash matching PerceptualHash.kt."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (1 if small[y, x] > small[y, x + 1] else 0)
    # Convert to signed 64-bit int for SQLite INTEGER column
    if bits >= (1 << 63):
        bits -= 1 << 64
    return int(bits)


def compute_sharpness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if max(gray.shape[:2]) > 512:
        sc = 512.0 / float(max(gray.shape[:2]))
        gray = cv2.resize(
            gray,
            (max(1, int(round(gray.shape[1] * sc))), max(1, int(round(gray.shape[0] * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def hamming_distance(a: int, b: int) -> int:
    ua = a & ((1 << 64) - 1)
    ub = b & ((1 << 64) - 1)
    return int((ua ^ ub).bit_count())


def _is_informative_hash(uhash: int) -> bool:
    """Skip all-zero / all-one hashes; low-entropy hashes are double-checked via thumbnail pixels."""
    if uhash == 0 or uhash == ((1 << 64) - 1):
        return False
    return True


def _is_low_entropy_hash(uhash: int) -> bool:
    pop = uhash.bit_count()
    return pop < 6 or pop > 58


def _aspect_ratio_close(a: dict, b: dict, max_rel_diff: float = 0.06) -> bool:
    """Ensure portrait/landscape/wide-screenshot ratios match before grouping."""
    wa, ha = int(a.get("width") or 0), int(a.get("height") or 0)
    wb, hb = int(b.get("width") or 0), int(b.get("height") or 0)
    if wa <= 0 or ha <= 0 or wb <= 0 or hb <= 0:
        return True
    ra = wa / float(ha)
    rb = wb / float(hb)
    return abs(ra - rb) / max(ra, rb) <= max_rel_diff


def _load_thumb_sig(
    media_id: int,
    thumbs_dir: Path,
    cache: dict[int, Optional[tuple[np.ndarray, np.ndarray]]],
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Lazily load a tiny 16x16 RGB vector + zero-mean unit vector for visual verification."""
    if media_id in cache:
        return cache[media_id]
    tp = thumbs_dir / f"{media_id}.jpg"
    if not tp.is_file():
        cache[media_id] = None
        return None
    img = cv2.imread(str(tp), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        cache[media_id] = None
        return None
    small = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    zm = small - float(small.mean())
    norm = float(np.linalg.norm(zm))
    if norm < 1e-3:
        cache[media_id] = None
        return None
    sig = (small, zm / norm)
    cache[media_id] = sig
    return sig


def _visually_verified(
    dist: int,
    sig_a: Optional[tuple[np.ndarray, np.ndarray]],
    sig_b: Optional[tuple[np.ndarray, np.ndarray]],
    strict_low_entropy: bool = False,
) -> bool:
    """Date-independent 2nd-stage verification on 16x16 RGB thumbnail pixels."""
    if sig_a is None or sig_b is None:
        if strict_low_entropy:
            return False
        # Without thumbnail pixels, only accept ultra-tight dHash matches
        return dist <= 2
    vec_a, unit_a = sig_a
    vec_b, unit_b = sig_b
    ncc = float(np.dot(unit_a, unit_b))
    mae = float(np.mean(np.abs(vec_a - vec_b)))
    if strict_low_entropy:
        return ncc >= 0.94 and mae <= 20.0
    if dist <= 4:
        return ncc >= 0.90 and mae <= 30.0
    if dist <= 6:
        return ncc >= 0.94 and mae <= 22.0
    return ncc >= 0.95 and mae <= 18.0


def group_near_duplicates(
    items: list[dict],
    max_distance: int = 6,
    thumbs_dir: Optional[Path] = None,
) -> list[dict]:
    """
    Fast, date-independent near-duplicate & burst grouping:
      1. Filters out degenerate flat/blank hashes (dhash == 0 or extreme popcount).
      2. Uses exact 7-slice pigeonhole bucketing (for max_distance <= 6) instead of blind O(N^2).
      3. Enforces aspect-ratio match so portrait/landscape never mix.
      4. Verifies candidate pairs directly on 16x16 RGB thumbnails (NCC + MAE), never relying on st_mtime.
      5. Uses seed-based complete-link clustering (sorted by sharpness desc) so Union-Find snowball chains never form.
    """
    valid: list[dict] = []
    uhashes: list[int] = []
    for it in items:
        raw = it.get("dhash")
        if raw is None:
            continue
        uh = int(raw) & ((1 << 64) - 1)
        if not _is_informative_hash(uh):
            continue
        valid.append(it)
        uhashes.append(uh)

    n = len(valid)
    if n < 2:
        return []

    # Sort sharpest & largest first so the best photo always acts as the group anchor/keep item
    order = sorted(
        range(n),
        key=lambda i: (float(valid[i].get("sharpness") or 0.0), int(valid[i].get("size_bytes") or 0)),
        reverse=True,
    )
    valid = [valid[i] for i in order]
    uhashes = [uhashes[i] for i in order]

    hashes_u64 = np.asarray(uhashes, dtype=np.uint64)
    byte_mat = hashes_u64.view(np.uint8).reshape(n, 8)

    use_bucketing = max_distance <= 6
    buckets: list[dict[int, list[int]]] = []
    if use_bucketing:
        buckets = [{} for _ in _HASH_SLICES]
        for idx, uh in enumerate(uhashes):
            for s_idx, (shift, mask) in enumerate(_HASH_SLICES):
                key = (uh >> shift) & mask
                buckets[s_idx].setdefault(key, []).append(idx)

    assigned = [False] * n
    thumb_cache: dict[int, Optional[tuple[np.ndarray, np.ndarray]]] = {}
    groups: list[dict] = []

    for i in range(n):
        if assigned[i]:
            continue
        seed = valid[i]
        seed_bytes = byte_mat[i]
        seed_sig = None
        seed_sig_loaded = False

        if use_bucketing:
            uh = uhashes[i]
            cand_set: set[int] = set()
            for s_idx, (shift, mask) in enumerate(_HASH_SLICES):
                key = (uh >> shift) & mask
                for j in buckets[s_idx].get(key, ()):
                    if j > i and not assigned[j]:
                        cand_set.add(j)
            if not cand_set:
                continue
            cand_idx = np.fromiter(cand_set, dtype=np.int32, count=len(cand_set))
        else:
            remaining = [j for j in range(i + 1, n) if not assigned[j]]
            if not remaining:
                continue
            cand_idx = np.asarray(remaining, dtype=np.int32)

        xor = np.bitwise_xor(byte_mat[cand_idx], seed_bytes[None, :])
        dists = _POPCOUNT_LUT[xor].sum(axis=1, dtype=np.uint8)
        hit_mask = dists <= max_distance
        if not np.any(hit_mask):
            continue

        hit_indices = cand_idx[hit_mask].tolist()
        hit_dists = dists[hit_mask].tolist()
        members = [seed]

        for j, dist in sorted(zip(hit_indices, hit_dists), key=lambda pair: (pair[1], pair[0])):
            if assigned[j]:
                continue
            cand = valid[j]
            if not _aspect_ratio_close(seed, cand):
                continue
            low_ent = _is_low_entropy_hash(uhashes[i]) or _is_low_entropy_hash(uhashes[j])
            if thumbs_dir is not None:
                if not seed_sig_loaded:
                    seed_sig = _load_thumb_sig(int(seed["media_id"]), thumbs_dir, thumb_cache)
                    seed_sig_loaded = True
                cand_sig = _load_thumb_sig(int(cand["media_id"]), thumbs_dir, thumb_cache)
                if not _visually_verified(int(dist), seed_sig, cand_sig, strict_low_entropy=low_ent):
                    continue
            else:
                if low_ent or int(dist) > 4:
                    continue
            members.append(cand)
            assigned[j] = True

        if len(members) >= 2:
            assigned[i] = True
            groups.append(
                {
                    "recommended_keep_id": members[0]["media_id"],
                    "items": members,
                }
            )

    groups.sort(key=lambda g: len(g["items"]), reverse=True)
    return groups
