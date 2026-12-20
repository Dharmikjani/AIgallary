import cv2
import numpy as np

# Precomputed 8-bit popcount lookup table for ultra-fast vectorized Hamming distance.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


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


def group_near_duplicates(items: list[dict], max_distance: int = 8) -> list[dict]:
    """Chunked NumPy-vectorized Union-Find clustering of near-identical images by 64-bit dHash."""
    valid = [it for it in items if it.get("dhash") is not None]
    n = len(valid)
    if n < 2:
        return []

    # Pack each signed 64-bit dHash into 8 uint8 bytes (little-endian)
    hashes_u64 = np.fromiter((it["dhash"] & ((1 << 64) - 1) for it in valid), dtype=np.uint64, count=n)
    byte_mat = hashes_u64.view(np.uint8).reshape(n, 8)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    # Compare rows in chunks of 256 to keep RAM usage tiny on 8 GB laptops
    chunk_size = 256
    for i in range(0, n, chunk_size):
        i_end = min(n, i + chunk_size)
        block_a = byte_mat[i:i_end]  # (ca, 8)
        for j in range(i, n, chunk_size):
            j_end = min(n, j + chunk_size)
            block_b = byte_mat[j:j_end]  # (cb, 8)
            xor = np.bitwise_xor(block_a[:, None, :], block_b[None, :, :])  # (ca, cb, 8)
            dists = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)  # (ca, cb)
            if i == j:
                # Only upper triangle within diagonal block
                rows, cols = np.where(np.triu(dists <= max_distance, k=1))
            else:
                rows, cols = np.where(dists <= max_distance)
            for r, c in zip(rows.tolist(), cols.tolist()):
                union(i + r, j + c)

    buckets: dict[int, list[dict]] = {}
    for i, it in enumerate(valid):
        buckets.setdefault(find(i), []).append(it)

    groups = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (m.get("sharpness") or 0.0, m.get("size_bytes") or 0), reverse=True)
        groups.append(
            {
                "recommended_keep_id": members[0]["media_id"],
                "items": members,
            }
        )
    groups.sort(key=lambda g: len(g["items"]), reverse=True)
    return groups
