#!/usr/bin/env python3
"""Byte-level BPE for the LLM trainer. Zero dependencies.

    python tools/bpe.py train  --text data/TinyStories-train.txt --out data/bpe --vocab 4096 --mb 40
    python tools/bpe.py encode --text data/TinyStories-train.txt --bpe data/bpe --out data/tokens.u32

`train` learns `vocab - 256` merges on a prefix of the text and writes

    <out>/vocab.bin    "BPEV1" + u32 n + n x (u32 len + raw bytes)
    <out>/merges.bin   "BPEM1" + u32 n + n x (u32 a + u32 b)   (merge i makes token 256 + i)

`encode` turns a text file into a u32 LE token file (4 bytes per token) the trainer reads
with `--vocab N` (N > 256 means the data file is u32 tokens). It is parallel: the file is
split at newlines into ~4 MB ranges and encoded by a worker pool (`--jobs`, default all
cores), each worker with its own word cache.

Pre-tokenization is the GPT-2 pattern (a word plus its leading space, or a run of digits,
punctuation or whitespace), so a merge never crosses a word boundary.

Speed notes:
- `train` keeps the pair counts incrementally (a merge only touches the words that
  contain the pair) and picks the best pair from a lazy max-heap, so a merge costs
  O(log P) instead of an O(P) scan of every pair.
- `encode` runs the regex on bytes (no decode), caches each pre-token's ids as a packed
  bytes blob and joins them (`b''.join`) instead of extending a list of ints, and runs in
  a process pool over 16 MB ranges (`--jobs`).
- pair ranks are keyed by the integer `(a << 20) | b` — no tuple is built per lookup.
"""

import argparse
import heapq
import os
import re
import struct
import sys
from array import array
from collections import Counter, defaultdict

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional
    class tqdm:  # noqa: D101
        def __init__(self, it=None, total=None, unit=None, **kw):
            self.it = it
            self.total = total

        def __iter__(self):
            return iter(self.it) if self.it is not None else iter(())

        def update(self, n=1):
            pass

        def close(self):
            pass

        def set_postfix(self, **kw):
            pass


PAT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
PATB = re.compile(rb"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


# ---------------------------------------------------------------------------- train


def train(text_path, out_dir, vocab_size, mb):
    n_merges = vocab_size - 256
    if n_merges <= 0:
        raise SystemExit("--vocab must be > 256")
    os.makedirs(out_dir, exist_ok=True)

    with open(text_path, "rb") as f:
        raw = f.read(mb * (1 << 20))
    text = raw.decode("utf-8", errors="replace")
    print(f"training on {len(raw) / (1 << 20):.1f} MB of text")

    counts = Counter(PAT.findall(text))
    del text
    words = [list(w.encode("utf-8")) for w in counts]
    freqs = list(counts.values())
    del counts
    print(f"{len(words)} unique pre-tokens, {sum(freqs)} tokens")

    # incremental pair statistics: count, and which words contain the pair
    pair_counts = Counter()
    pair_where = defaultdict(set)
    for i, w in enumerate(words):
        f = freqs[i]
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            pair_where[p].add(i)

    # lazy max-heap: (-count, pair); stale entries are skipped when popped
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges = []
    for step in range(n_merges):
        best = None
        while heap:
            negc, p = heapq.heappop(heap)
            cur = pair_counts.get(p)
            if cur is not None and cur == -negc:
                best = (p, cur)
                break
        if best is None:
            break
        (a, b), cnt = best
        if cnt < 2:
            break
        new_id = 256 + step
        merges.append((a, b))
        touched = set()
        for i in list(pair_where.get((a, b), ())):
            w = words[i]
            f = freqs[i]
            # drop the word's old pairs
            for p in zip(w, w[1:]):
                c = pair_counts.get(p, 0) - f
                if c <= 0:
                    pair_counts.pop(p, None)
                else:
                    pair_counts[p] = c
                touched.add(p)
                s = pair_where.get(p)
                if s is not None:
                    s.discard(i)
                    if not s:
                        pair_where.pop(p, None)
            # merge the pair in this word
            out = []
            j = 0
            while j < len(w):
                if j + 1 < len(w) and w[j] == a and w[j + 1] == b:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(w[j])
                    j += 1
            words[i] = out
            # add the new pairs
            for p in zip(out, out[1:]):
                pair_counts[p] = pair_counts.get(p, 0) + f
                pair_where[p].add(i)
                touched.add(p)
        pair_counts.pop((a, b), None)
        pair_where.pop((a, b), None)
        touched.discard((a, b))
        for p in touched:
            c = pair_counts.get(p)
            if c:
                heapq.heappush(heap, (-c, p))
        # keep the heap from growing without bound on a long run
        if len(heap) > 8 * max(1, len(pair_counts)) + 4096:
            heap = [(-c, p) for p, c in pair_counts.items()]
            heapq.heapify(heap)
        if (step + 1) % 500 == 0:
            print(f"  merge {step + 1}/{n_merges}: ({a},{b}) x{cnt}")

    vocab = [bytes([i]) for i in range(256)]
    for a, b in merges:
        vocab.append(vocab[a] + vocab[b])

    with open(os.path.join(out_dir, "vocab.bin"), "wb") as f:
        f.write(b"BPEV1")
        f.write(struct.pack("<I", len(vocab)))
        for v in vocab:
            f.write(struct.pack("<I", len(v)))
            f.write(v)
    with open(os.path.join(out_dir, "merges.bin"), "wb") as f:
        f.write(b"BPEM1")
        f.write(struct.pack("<I", len(merges)))
        for a, b in merges:
            f.write(struct.pack("<II", a, b))
    print(f"wrote {len(vocab)} tokens, {len(merges)} merges to {out_dir}")


# --------------------------------------------------------------------------- encode


def load_ranks(bpe_dir):
    with open(os.path.join(bpe_dir, "merges.bin"), "rb") as f:
        buf = f.read()
    if buf[:5] != b"BPEM1":
        raise SystemExit("bad merges.bin")
    (n,) = struct.unpack("<I", buf[5:9])
    ranks = {}
    for i in range(n):
        a, b = struct.unpack("<II", buf[9 + i * 8 : 17 + i * 8])
        ranks[(a << 20) | b] = 256 + i  # integer key: no tuple per lookup
    return ranks


def encode_word(w, ranks):
    """Rank-greedy merges of one pre-token (bytes) -> list of ids.

    Index loops and a cached length: `zip(parts, parts[1:])` copied the list and `len()`
    was called per element, which was most of the encode time.
    """
    parts = list(w)
    n = len(parts)
    get = ranks.get
    while n > 1:
        best = -1
        best_rank = 0
        a = parts[0]
        for i in range(1, n):
            b = parts[i]
            rk = get((a << 20) | b)
            if rk is not None and (best < 0 or rk < best_rank):
                best_rank = rk
                best = i - 1
            a = b
        if best < 0:
            break
        a = parts[best]
        b = parts[best + 1]
        out = []
        ap = out.append
        j = 0
        while j < n:
            if j + 1 < n and parts[j] == a and parts[j + 1] == b:
                ap(best_rank)
                j += 2
            else:
                ap(parts[j])
                j += 1
        parts = out
        n = len(out)
    return parts


_W = {}


def _init_worker(bpe_dir, warm=None):
    _W["ranks"] = load_ranks(bpe_dir)
    _W["cache"] = dict(warm) if warm else {}


def _warm_cache(bpe_dir, path, n_words=20000):
    """Encode the most frequent pre-tokens of the file head once, so every worker starts
    with a warm cache (the workers do not share one)."""
    ranks = load_ranks(bpe_dir)
    with open(path, "rb") as f:
        head = f.read(2 << 20)
    counts = Counter(PATB.findall(head))
    cache = {}
    for w, _ in counts.most_common(n_words):
        cache[w] = array("I", encode_word(w, ranks)).tobytes()
    return cache


def _encode_range(job):
    path, start, end = job
    ranks = _W["ranks"]
    cache = _W["cache"]  # word -> packed bytes blob (u32 LE ids)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    blobs = []
    ap = blobs.append
    for w in PATB.findall(data):
        r = cache.get(w)
        if r is None:
            r = array("I", encode_word(w, ranks)).tobytes()
            cache[w] = r
        ap(r)
    return b"".join(blobs)


def ranges_of(path, chunk, limit):
    """Split [0, limit) at newline boundaries into ~chunk-byte ranges."""
    size = os.path.getsize(path)
    if limit:
        size = min(size, limit)
    out = []
    start = 0
    with open(path, "rb") as f:
        while start < size:
            end = min(start + chunk, size)
            if end < size:
                f.seek(end)
                # extend to the end of the line so a pre-token is never split
                tail = f.read(4096)
                nl = tail.find(b"\n")
                end = end + nl + 1 if nl >= 0 else min(size, end + 4096)
            out.append((path, start, min(end, size)))
            start = min(end, size)
    return out


def encode(text_path, bpe_dir, out_path, mb, jobs):
    limit = mb * (1 << 20) if mb else None
    chunk = 16 << 20
    jobs_list = ranges_of(text_path, chunk, limit)
    total_bytes = sum(e - s for _, s, e in jobs_list)

    bar = tqdm(total=total_bytes, unit="B")
    written = 0
    with open(out_path, "wb") as fout:
        warm = _warm_cache(bpe_dir, text_path) if len(jobs_list) > 1 else None
        if jobs <= 1 or len(jobs_list) <= 1:
            _init_worker(bpe_dir, warm)
            for job in jobs_list:
                blob = _encode_range(job)
                fout.write(blob)
                written += len(blob) // 4
                bar.update(job[2] - job[1])
        else:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(
                max_workers=jobs, initializer=_init_worker, initargs=(bpe_dir, warm)
            ) as ex:
                for job, blob in zip(jobs_list, ex.map(_encode_range, jobs_list)):
                    fout.write(blob)
                    written += len(blob) // 4
                    bar.update(job[2] - job[1])
    bar.close()
    print(f"wrote {written} tokens ({written * 4 / (1 << 20):.1f} MB) to {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--text", required=True)
    t.add_argument("--out", required=True, help="directory for vocab.bin and merges.bin")
    t.add_argument("--vocab", type=int, default=4096)
    t.add_argument("--mb", type=int, default=40, help="training sample size in MB")

    e = sub.add_parser("encode")
    e.add_argument("--text", required=True)
    e.add_argument("--bpe", required=True, help="directory with vocab.bin and merges.bin")
    e.add_argument("--out", required=True)
    e.add_argument("--mb", type=int, default=0, help="0 = the whole file")
    e.add_argument(
        "--jobs", type=int, default=os.cpu_count() or 1, help="worker processes (default: all cores)"
    )

    a = ap.parse_args()
    if a.cmd == "train":
        train(a.text, a.out, a.vocab, a.mb)
    else:
        encode(a.text, a.bpe, a.out, a.mb, max(1, a.jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
