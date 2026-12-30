#!/usr/bin/env python3
"""Byte-level BPE for the LLM trainer. Zero dependencies.

    python tools/bpe.py train  --text data/TinyStories-train.txt --out data/bpe --vocab 4096 --mb 40
    python tools/bpe.py encode --text data/TinyStories-train.txt --bpe data/bpe --out data/tokens.u32

`train` learns `vocab - 256` merges on a prefix of the text and writes

    <out>/vocab.bin    "BPEV1" + u32 n + n x (u32 len + raw bytes)
    <out>/merges.bin   "BPEM1" + u32 n + n x (u32 a + u32 b)   (merge i makes token 256 + i)

`encode` turns a text file into a u32 LE token file (4 bytes per token) the trainer reads
with `--vocab N` (N > 256 means the data file is u32 tokens).

Pre-tokenization is the GPT-2 pattern (a word plus its leading space, or a run of digits,
punctuation or whitespace), so a merge never crosses a word boundary.
"""

import argparse
import os
import re
import struct
import sys
from collections import Counter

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


def train(text_path, out_dir, vocab_size, mb):
    n_merges = vocab_size - 256
    if n_merges <= 0:
        raise SystemExit("--vocab must be > 256")
    os.makedirs(out_dir, exist_ok=True)

    with open(text_path, "rb") as f:
        raw = f.read(mb * (1 << 20))
    text = raw.decode("utf-8", errors="replace")
    print(f"training on {len(raw) / (1 << 20):.1f} MB of text")

    words = Counter(tuple(w.encode("utf-8")) for w in PAT.findall(text))
    print(f"{len(words)} unique pre-tokens, {sum(words.values())} tokens")

    # merge loop: pair counts over the unique pre-tokens (counted by frequency)
    merges = []
    for i in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        (a, b), cnt = pairs.most_common(1)[0]
        if cnt < 2:
            break
        new_id = 256 + i
        merges.append((a, b))
        nw = {}
        for w, f in words.items():
            out = []
            j = 0
            while j < len(w):
                if j + 1 < len(w) and w[j] == a and w[j + 1] == b:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(w[j])
                    j += 1
            nw[tuple(out)] = nw.get(tuple(out), 0) + f
        words = nw
        if (i + 1) % 200 == 0:
            print(f"  merge {i + 1}/{n_merges}: ({a},{b}) x{cnt}")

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


def encode(text_path, bpe_dir, out_path, mb):
    with open(os.path.join(bpe_dir, "merges.bin"), "rb") as f:
        buf = f.read()
    if buf[:5] != b"BPEM1":
        raise SystemExit("bad merges.bin")
    (n,) = struct.unpack("<I", buf[5:9])
    ranks = {}
    for i in range(n):
        a, b = struct.unpack("<II", buf[9 + i * 8 : 17 + i * 8])
        ranks[(a, b)] = 256 + i

    cache = {}

    def encode_word(w: bytes):
        r = cache.get(w)
        if r is not None:
            return r
        parts = list(w)
        while len(parts) > 1:
            best = None
            best_rank = None
            for a, b in zip(parts, parts[1:]):
                rk = ranks.get((a, b))
                if rk is not None and (best_rank is None or rk < best_rank):
                    best_rank = rk
                    best = (a, b)
            if best is None:
                break
            a, b = best
            out = []
            j = 0
            while j < len(parts):
                if j + 1 < len(parts) and parts[j] == a and parts[j + 1] == b:
                    out.append(best_rank)
                    j += 2
                else:
                    out.append(parts[j])
                    j += 1
            parts = out
        r = parts
        cache[w] = r
        return r

    limit = mb * (1 << 20) if mb else None
    done = 0
    written = 0
    with open(text_path, "rb") as fin, open(out_path, "wb") as fout:
        bar = tqdm(total=limit, unit="B")
        carry = b""
        while True:
            chunk = fin.read(1 << 20)
            if not chunk:
                break
            chunk = carry + chunk
            # keep the last partial word for the next chunk (whitespace is a boundary)
            cut = len(chunk)
            while cut > 0 and chunk[cut - 1] not in b" \n\t":
                cut -= 1
            if cut == 0:
                cut = len(chunk)
            carry = chunk[cut:]
            piece = chunk[:cut].decode("utf-8", errors="replace")
            ids = []
            for w in PAT.findall(piece):
                ids.extend(encode_word(w.encode("utf-8")))
            fout.write(struct.pack(f"<{len(ids)}I", *ids) if ids else b"")
            written += len(ids)
            done += len(chunk[:cut])
            bar.update(len(chunk[:cut]))
            if limit is not None and done >= limit:
                break
        if carry:
            ids = []
            for w in PAT.findall(carry.decode("utf-8", errors="replace")):
                ids.extend(encode_word(w.encode("utf-8")))
            if ids:
                fout.write(struct.pack(f"<{len(ids)}I", *ids))
                written += len(ids)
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

    a = ap.parse_args()
    if a.cmd == "train":
        train(a.text, a.out, a.vocab, a.mb)
    else:
        encode(a.text, a.bpe, a.out, a.mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
