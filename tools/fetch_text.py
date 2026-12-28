#!/usr/bin/env python3
"""Download a text corpus for the tiny LLM trainer and pack it as byte-level tokens.

Writes `data/text.bin`: the raw UTF-8 bytes of the corpus, one byte per token (vocab 256),
which is what `cargo run --bin llmtrain` reads.

    python tools/fetch_text.py --mb 200
    python tools/fetch_text.py --mb 200 --dataset roneneldan/TinyStories --out data/text.bin

Uses the HuggingFace datasets-server rows API (plain urllib, no dependencies). 100 rows per
request, so ~200 MB of TinyStories is a few thousand requests; the script resumes from the
end of an existing file if you run it again.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co/rows"

try:
    from tqdm import tqdm
except Exception:  # tqdm is optional

    class tqdm:  # type: ignore
        def __init__(self, total=0, unit="", **kw):
            self.total = total
            self.n = 0
            self.t0 = time.time()

        def update(self, k):
            self.n += k
            if self.n % (1 << 20) < k:
                mb = self.n / (1 << 20)
                el = time.time() - self.t0
                print(f"  {mb:7.1f} MB  {mb / max(el, 1e-9):5.2f} MB/s", flush=True)

        def close(self):
            pass


def fetch(offset: int, length: int, dataset: str, config: str, split: str, tries: int = 4):
    q = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"{API}?{q}"
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"request failed at offset {offset}: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/text.bin")
    ap.add_argument("--mb", type=float, default=200.0)
    ap.add_argument("--dataset", default="roneneldan/TinyStories")
    ap.add_argument("--config", default="default")
    ap.add_argument("--split", default="train")
    ap.add_argument("--rows-per-request", type=int, default=100)
    args = ap.parse_args()

    target = int(args.mb * (1 << 20))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    have = os.path.getsize(args.out) if os.path.exists(args.out) else 0
    if have >= target:
        print(f"{args.out} already has {have / (1 << 20):.1f} MB (target {args.mb} MB)")
        return 0
    if have:
        print(f"resuming: {args.out} has {have / (1 << 20):.1f} MB")

    offset = 0
    bar = tqdm(total=target - have, unit="B")
    mode = "ab" if have else "wb"
    written = 0
    with open(args.out, mode) as f:
        while have + written < target:
            data = fetch(offset, args.rows_per_request, args.dataset, args.config, args.split)
            rows = data.get("rows") or []
            if not rows:
                print("no more rows in this split")
                break
            for r in rows:
                text = r["row"].get("text") or ""
                b = text.encode("utf-8", errors="ignore")
                f.write(b)
                written += len(b)
                if have + written >= target:
                    break
            offset += len(rows)
            bar.update(written - bar.n)
            if offset % 5000 == 0:
                f.flush()
    bar.close()
    total = os.path.getsize(args.out)
    print(f"wrote {total / (1 << 20):.1f} MB to {args.out} ({total} byte-level tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
