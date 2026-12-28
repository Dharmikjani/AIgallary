#!/usr/bin/env python3
"""Download and SHA-256 verify the ONNX face models for DJ Gallery.

Models are excluded from Git because `adaface_ir_101.onnx` (~249 MB) exceeds
GitHub's 100 MB per-file limit. Run this script once after cloning:

    python scripts/download_models.py
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "app" / "src" / "main" / "assets" / "models"

MODELS = [
    {
        "name": "det_10g.onnx",
        "url": "https://huggingface.co/ModelsLab/inswapper/resolve/main/det_10g.onnx",
        "size": 16_923_827,
        "sha256": "5838F7FE053675B1C7A08B633DF49E7AF5495CEE0493C7DCF6697200B85B5B91",
    },
    {
        "name": "scrfd_2.5g_bnkps.onnx",
        "url": "https://huggingface.co/OwlMaster/AllFilesRope/resolve/main/scrfd_2.5g_bnkps.onnx",
        "size": 3_290_207,
        "sha256": "BC24BB349491481C3CA793CF89306723162C280CB284C5A5E49DF3760BF5C2CE",
    },
    {
        "name": "adaface_ir_101.onnx",
        "url": "https://huggingface.co/yakhyo/uniface-weights/resolve/main/adaface_ir_101.onnx",
        "size": 260_704_652,
        "sha256": "F2EB07D03DE0AF560A82E1214DF799FEC5E09375D43521E2868F9DC387E5A43E",
    },
    {
        "name": "w600k_mbf.onnx",
        "url": "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/w600k_mbf.onnx",
        "size": 13_616_099,
        "sha256": "9CC6E4A75F0E2BF0B1AED94578F144D15175F357BDC05E815E5C4A02B319EB4F",
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def download_model(entry: dict[str, object]) -> None:
    name = str(entry["name"])
    url = str(entry["url"])
    expected_size = int(entry["size"])
    expected_hash = str(entry["sha256"])
    dest = OUT_DIR / name

    if dest.exists() and dest.stat().st_size == expected_size:
        actual_hash = sha256_file(dest)
        if actual_hash == expected_hash:
            print(f"[SKIP] {name} already present and verified ({expected_size:,} bytes)")
            return
        print(f"[WARN] {name} hash mismatch; re-downloading...")

    tmp = OUT_DIR / f"{name}.part"
    if tmp.exists():
        tmp.unlink()

    print(f"[GET]  {name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "DJGalleryModelDownloader/1.0"})
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or expected_size)
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                pct = (written * 100.0 / total) if total > 0 else 0.0
                print(f"\r       {written / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.0f}%)", end="", flush=True)
        print()
        actual_hash = sha256_file(tmp)
        if written != expected_size or actual_hash != expected_hash:
            raise RuntimeError(
                f"Integrity check failed for {name}: "
                f"size={written} (expected {expected_size}), sha256={actual_hash} (expected {expected_hash})"
            )
        os.replace(tmp, dest)
        print(f"[OK]   {name} verified ({written:,} bytes)")
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for entry in MODELS:
        download_model(entry)
    print("\nAll ONNX models are ready in app/src/main/assets/models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
