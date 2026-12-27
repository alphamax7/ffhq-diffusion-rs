#!/usr/bin/env python3
"""Pack a folder of images into the flat binary the Rust trainer reads.

    python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin --size 64

Layout: magic "FFHQ64B\\0", u32 version=1, u32 count, u32 h, u32 w, u32 c,
then count * h * w * c bytes of uint8 RGB (row-major, HWC).
Needs Pillow (PIL) - the Rust side needs nothing.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--src", default="data/ffhq64", help="folder of images (searched recursively)")
    ap.add_argument("--dst", default="data/ffhq64.bin")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = all)")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.src).rglob("*") if p.suffix.lower() in EXTS)
    if a.limit > 0:
        files = files[: a.limit]
    if not files:
        raise SystemExit(f"no images under {a.src}")

    dst = Path(a.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = a.size
    with open(dst, "wb") as f:
        f.write(b"FFHQ64B\0")
        f.write(struct.pack("<IIIII", 1, len(files), size, size, 3))
        for i, p in enumerate(files):
            with Image.open(p) as im:
                im = im.convert("RGB").resize((size, size), Image.BICUBIC)
                f.write(im.tobytes())
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(files)}", flush=True)
    print(f"wrote {dst}: {len(files)} images, {dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
