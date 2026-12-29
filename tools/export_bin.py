#!/usr/bin/env python3
"""Pack a folder of images into the flat binary the Rust trainer reads.

    python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin --size 64

Layout: magic "FFHQ64B\\0", u32 version=1, u32 count, u32 h, u32 w, u32 c,
then count * h * w * c bytes of uint8 RGB (row-major, HWC).
Needs Pillow (PIL) - the Rust side needs nothing.

Decoding and resizing run on a thread pool (Pillow releases the GIL inside
`open`/`resize`/`tobytes`), images that are already the target size skip the
resize, and the file is written in one sequential pass in sorted path order, so
the output is byte-identical to the single-threaded version.
"""

from __future__ import annotations

import argparse
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def find_images(src: str, limit: int) -> list[Path]:
    """Every image under `src`, sorted by path (os.walk is faster than Path.rglob)."""
    out: list[Path] = []
    for root, _dirs, files in os.walk(src):
        for name in files:
            if os.path.splitext(name)[1].lower() in EXTS:
                out.append(Path(root) / name)
    out.sort()
    return out[:limit] if limit > 0 else out


def load_one(path: Path, size: int) -> bytes:
    """Decode, convert to RGB, resize to `size`, return the raw HWC bytes."""
    with Image.open(path) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BICUBIC)
        return im.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--src", default="data/ffhq64", help="folder of images (searched recursively)")
    ap.add_argument("--dst", default="data/ffhq64.bin")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = all)")
    ap.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="worker threads (0 = 4 x cpu count, capped at 32)",
    )
    a = ap.parse_args()

    files = find_images(a.src, a.limit)
    if not files:
        raise SystemExit(f"no images under {a.src}")

    jobs = a.jobs if a.jobs > 0 else min(32, 4 * (os.cpu_count() or 1))
    dst = Path(a.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = a.size
    frame = size * size * 3
    with open(dst, "wb", buffering=1 << 20) as f:
        f.write(b"FFHQ64B\0")
        f.write(struct.pack("<IIIII", 1, len(files), size, size, 3))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            # map() keeps the sorted path order, so the file is identical run to run
            for i, data in enumerate(pool.map(lambda p: load_one(p, size), files, chunksize=32)):
                if len(data) != frame:
                    raise SystemExit(f"{files[i]}: decoded {len(data)} bytes, expected {frame}")
                f.write(data)
                if (i + 1) % 2000 == 0:
                    print(f"{i + 1}/{len(files)}", flush=True)
    print(f"wrote {dst}: {len(files)} images, {dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
