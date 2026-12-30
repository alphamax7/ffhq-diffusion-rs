#!/usr/bin/env python3
"""Download a text corpus for the tiny LLM trainer and pack it as byte-level tokens.

Writes `data/text.bin`: the raw UTF-8 bytes of the corpus, one byte per token (vocab 256),
which is what `cargo run --bin llmtrain` reads.

    python tools/fetch_text.py --mb 200

Primary source: the plain-text `TinyStories-train.txt` file on HuggingFace, streamed in
1 MB chunks and stopped at the target size (fast, one connection, no rate limit).
Fallback: the datasets-server rows API with retry/backoff (it returns HTTP 429 when
pushed, so it paces itself and retries).

Re-running continues from the size of the existing file (the same source is resumed with
`Range: bytes=<size>-`). `--url` may be repeated to append several plain-text sources in
order; only the first one resumes, the rest are appended from their start:

    python tools/fetch_text.py --mb 4000 --url https://.../a.txt --url https://.../b.txt
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TEXT_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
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
            if self.n // (1 << 20) != (self.n - k) // (1 << 20):
                mb = self.n / (1 << 20)
                el = max(time.time() - self.t0, 1e-9)
                print(f"  {mb:7.1f} MB  {mb / el:5.2f} MB/s", flush=True)

        def close(self):
            pass


def stream_text(url: str, out_path: str, target: int, have: int, skip: int = 0) -> int:
    """Stream a plain-text URL into `out_path` until it holds `target` bytes.

    `have` is what the file already holds; `skip` is how many bytes of *this* source to
    skip (a resume of the same URL sends `Range: bytes=<skip>-`; a second, different
    source starts at 0 and is appended).
    """
    written = 0
    req = urllib.request.Request(url)
    if skip:
        req.add_header("Range", f"bytes={skip}-")
    with urllib.request.urlopen(req, timeout=120) as r, open(out_path, "ab") as f:
        bar = tqdm(total=target - have, unit="B")
        while have + written < target:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            if len(chunk) > target - have - written:
                chunk = chunk[: target - have - written]
            f.write(chunk)
            written += len(chunk)
            bar.update(len(chunk))
        bar.close()
    return written


def fetch_rows(offset: int, length: int, dataset: str, config: str, split: str, tries: int = 8):
    """datasets-server rows API with backoff on 429/5xx."""
    q = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"{API}?{q}"
    delay = 2.0
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise RuntimeError(f"rows API failed at offset {offset} after {tries} tries")


def rows_text(dataset: str, config: str, split: str, out_path: str, target: int, have: int) -> int:
    written = 0
    offset = 0
    bar = tqdm(total=target - have, unit="B")
    with open(out_path, "ab") as f:
        while have + written < target:
            data = fetch_rows(offset, 100, dataset, config, split)
            rows = data.get("rows") or []
            if not rows:
                break
            for r in rows:
                b = (r["row"].get("text") or "").encode("utf-8", errors="ignore")
                f.write(b)
                written += len(b)
                if have + written >= target:
                    break
            offset += len(rows)
            bar.update(written - bar.n)
    bar.close()
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/text.bin")
    ap.add_argument("--mb", type=float, default=200.0)
    ap.add_argument(
        "--url",
        action="append",
        default=None,
        help="plain-text source (streamed); may be repeated to append several sources",
    )
    ap.add_argument("--dataset", default="roneneldan/TinyStories")
    ap.add_argument("--config", default="default")
    ap.add_argument("--split", default="train")
    ap.add_argument("--rows-only", action="store_true", help="skip the plain-text stream")
    args = ap.parse_args()

    target = int(args.mb * (1 << 20))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    have = os.path.getsize(args.out) if os.path.exists(args.out) else 0
    if have >= target:
        print(f"{args.out} already has {have / (1 << 20):.1f} MB (target {args.mb} MB)")
        return 0
    if have:
        print(f"resuming: {args.out} has {have / (1 << 20):.1f} MB")

    urls = args.url or [TEXT_URL]
    written = 0
    if not args.rows_only:
        for i, url in enumerate(urls):
            have = os.path.getsize(args.out) if os.path.exists(args.out) else 0
            if have >= target:
                break
            # only the first source resumes (the file holds its bytes); a later source is
            # a different file, so it is appended from its start
            skip = have if i == 0 else 0
            try:
                print(f"streaming {url}" + (f" (resume at {skip} bytes)" if skip else ""))
                written += stream_text(url, args.out, target, have, skip)
            except Exception as e:  # noqa: BLE001
                print(f"stream failed ({e})")
                if i == 0:
                    break
    have_now = os.path.getsize(args.out) if os.path.exists(args.out) else 0
    if have_now < target:
        print("fetching rows from the datasets-server API")
        rows_text(args.dataset, args.config, args.split, args.out, target, have_now)

    total = os.path.getsize(args.out)
    print(f"wrote {total / (1 << 20):.1f} MB to {args.out} ({total} byte-level tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
