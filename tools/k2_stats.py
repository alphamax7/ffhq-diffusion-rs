#!/usr/bin/env python3
"""Cycle 010: the K2 confirmatory statistics (zero dependencies).

Reads the per-example prediction files written by `k2 eval` (schema `k2-pred-v1`),
pairs CLN-0 with each baseline on identical seeds and examples, and runs the
pre-registered decision rule:

  * at least five valid seeds per architecture,
  * CLN-0 at least +5 percentage points mean paired accuracy over EACH baseline,
  * the 95 % interval of each paired difference entirely above zero.

The interval is a hierarchical bootstrap: resample the seeds (clusters) with
replacement, and within each drawn seed resample the examples with replacement
(10,000 replicates, 95 % percentile interval). The seed-only sensitivity analysis
(paired differences over the seeds, without the example bootstrap) is reported too.

Usage:
    python tools/k2_stats.py --pred-dir runs/pred --split test --out k2/stats_report.json

The prediction files are named <family>_seed<N>_<split>.json.
"""

import argparse
import glob
import json
import math
import os
import random
import sys

FAMILIES = ["cln0", "looped", "deep"]
BASELINES = ["looped", "deep"]
MIN_SEEDS = 5
MIN_GAIN = 0.05
REPLICATES = 10000
RNG_SEED = 0x5EED0101


def load_predictions(pred_dir, split):
    """{family: {seed: {"labels": [...], "preds": [...], "file": path}}}"""
    out = {f: {} for f in FAMILIES}
    for fam in FAMILIES:
        for path in sorted(glob.glob(os.path.join(pred_dir, "%s_seed*_%s.json" % (fam, split)))):
            base = os.path.basename(path)
            # <family>_seed<N>_<split>.json
            tail = base[len(fam) + 1:]
            num = tail[len("seed"):].split("_")[0]
            try:
                seed = int(num)
            except ValueError:
                continue
            with open(path, "r") as fh:
                doc = json.load(fh)
            preds = doc.get("predictions", [])
            labels = [int(p["label"]) for p in preds]
            pred = [int(p["pred"]) for p in preds]
            out[fam][seed] = {"labels": labels, "preds": pred, "file": path, "doc": doc}
    return out


def accuracy(labels, preds):
    if not labels:
        return 0.0
    ok = sum(1 for a, b in zip(labels, preds) if a == b)
    return ok / len(labels)


def binom_draw(rng, n, p):
    """One Binomial(n, p) draw. Uses random.binomialvariate when available (Python 3.12+),
    else a continuity-corrected normal approximation (documented in the report)."""
    if n <= 0:
        return 0
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    fn = getattr(rng, "binomialvariate", None)
    if fn is not None:
        return fn(n, p)
    sd = math.sqrt(n * p * (1.0 - p))
    x = rng.gauss(n * p, sd)
    return max(0, min(n, int(round(x))))


def example_bootstrap_diff(rng, paired):
    """One example-level bootstrap of the accuracy difference.

    `paired` is a list of (correct_cln0, correct_base) indicators on the same examples.
    Resampling n examples with replacement: the accuracy difference is
    (n_plus - n_minus) / n where (n_plus, n_minus) counts the drawn (+1) and (-1)
    paired differences, sampled as a multinomial via two binomials.
    """
    n = len(paired)
    if n == 0:
        return 0.0
    n_plus = sum(1 for a, b in paired if a == 1 and b == 0)
    n_minus = sum(1 for a, b in paired if a == 0 and b == 1)
    p_plus = n_plus / n
    p_minus = n_minus / n
    k_plus = binom_draw(rng, n, p_plus)
    rest = n - k_plus
    q = p_minus / (1.0 - p_plus) if p_plus < 1.0 else 0.0
    k_minus = binom_draw(rng, rest, q)
    return (k_plus - k_minus) / n


def hierarchical_bootstrap(rng, per_seed_pairs, reps):
    """per_seed_pairs: list (over seeds) of lists of (c0, cb) indicators."""
    seeds = len(per_seed_pairs)
    if seeds == 0:
        return []
    out = []
    for _ in range(reps):
        total = 0.0
        for _ in range(seeds):
            s = per_seed_pairs[rng.randrange(seeds)]
            total += example_bootstrap_diff(rng, s)
        out.append(total / seeds)
    out.sort()
    return out


def percentile(sorted_vals, q):
    """The q-quantile of an already-sorted list (0.0 when the list is empty)."""
    if not sorted_vals:
        return 0.0
    return sorted_vals[int(q * (len(sorted_vals) - 1))]


def main():
    ap = argparse.ArgumentParser(description="K2 confirmatory statistics (Cycle 010)")
    ap.add_argument("--pred-dir", required=True, help="directory of <family>_seed<N>_<split>.json")
    ap.add_argument("--split", default="test", help="split name (default: test)")
    ap.add_argument("--out", default="", help="write the JSON report here")
    ap.add_argument("--replicates", type=int, default=REPLICATES)
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    args = ap.parse_args()

    data = load_predictions(args.pred_dir, args.split)
    report = {
        "schema": "k2-stats-v1",
        "split": args.split,
        "replicates": args.replicates,
        "rng_seed": args.seed,
        "method": "hierarchical bootstrap: seeds resampled with replacement, then examples "
                  "within the drawn seed; 95% percentile interval",
        "families": FAMILIES,
        "baselines": BASELINES,
        "criterion": {"min_seeds": MIN_SEEDS, "min_gain": MIN_GAIN},
        "per_seed": [],
        "mean_accuracy": {},
        "paired": [],
        "decision": {},
        "notes": [],
    }

    seeds_by_family = {f: sorted(data[f].keys()) for f in FAMILIES}
    for f in FAMILIES:
        report["notes"].append("%s seeds: %s" % (f, seeds_by_family[f]))

    # per-seed metrics
    for f in FAMILIES:
        for s in seeds_by_family[f]:
            d = data[f][s]
            labels, preds = d["labels"], d["preds"]
            pos = [i for i, y in enumerate(labels) if y == 1]
            neg = [i for i, y in enumerate(labels) if y == 0]
            report["per_seed"].append({
                "family": f,
                "seed": s,
                "n": len(labels),
                "accuracy": accuracy(labels, preds),
                "reachable_accuracy": accuracy([labels[i] for i in pos], [preds[i] for i in pos]),
                "unreachable_accuracy": accuracy([labels[i] for i in neg], [preds[i] for i in neg]),
                "file": os.path.basename(d["file"]),
            })

    # mean accuracy per family (over the seeds it has)
    for f in FAMILIES:
        accs = [accuracy(data[f][s]["labels"], data[f][s]["preds"]) for s in seeds_by_family[f]]
        report["mean_accuracy"][f] = (sum(accs) / len(accs)) if accs else None

    rng = random.Random(args.seed)
    common_seeds = sorted(set(seeds_by_family["cln0"]) & set(seeds_by_family["looped"]) & set(seeds_by_family["deep"]))
    report["common_seeds"] = common_seeds

    for base in BASELINES:
        pair_seeds = sorted(set(seeds_by_family["cln0"]) & set(seeds_by_family[base]))
        seed_diffs = []
        per_seed_pairs = []
        usable = []
        for s in pair_seeds:
            a = data["cln0"][s]
            b = data[base][s]
            if len(a["labels"]) != len(b["labels"]) or a["labels"] != b["labels"]:
                report["notes"].append("seed %d: %s example sets differ, skipped" % (s, base))
                continue
            usable.append(s)
            ca = [1 if a["labels"][i] == a["preds"][i] else 0 for i in range(len(a["labels"]))]
            cb = [1 if b["labels"][i] == b["preds"][i] else 0 for i in range(len(b["labels"]))]
            seed_diffs.append((sum(ca) - sum(cb)) / max(1, len(ca)))
            per_seed_pairs.append(list(zip(ca, cb)))
        entry = {
            "baseline": base,
            "seeds": usable,
            "n_seeds": len(usable),
            "per_seed_differences": seed_diffs,
            "mean_difference": (sum(seed_diffs) / len(seed_diffs)) if seed_diffs else None,
            "seed_only_sd": None,
            "ci95": None,
            "criterion_met": False,
        }
        if seed_diffs:
            m = sum(seed_diffs) / len(seed_diffs)
            if len(seed_diffs) > 1:
                var = sum((x - m) ** 2 for x in seed_diffs) / (len(seed_diffs) - 1)
                entry["seed_only_sd"] = math.sqrt(var)
            boot = hierarchical_bootstrap(rng, per_seed_pairs, args.replicates)
            entry["ci95"] = [percentile(boot, 0.025), percentile(boot, 0.975)]
            entry["criterion_met"] = bool(
                len(usable) >= MIN_SEEDS
                and m >= MIN_GAIN
                and entry["ci95"][0] > 0.0
            )
        report["paired"].append(entry)

    reasons = []
    if len(common_seeds) < MIN_SEEDS:
        reasons.append("only %d seeds shared by all three families (need %d)" % (len(common_seeds), MIN_SEEDS))
    for e in report["paired"]:
        if e["mean_difference"] is None:
            reasons.append("%s: no paired seeds" % e["baseline"])
        else:
            if e["mean_difference"] < MIN_GAIN:
                reasons.append("%s: mean paired gain %.4f < %.2f" % (e["baseline"], e["mean_difference"], MIN_GAIN))
            if e["ci95"] is None or e["ci95"][0] <= 0.0:
                reasons.append("%s: 95%% interval lower bound <= 0" % e["baseline"])
    supported = not reasons and all(e["criterion_met"] for e in report["paired"])
    report["decision"] = {
        "supported": bool(supported),
        "reasons": reasons,
        "rule": "CLN-0 >= +5pp mean paired accuracy over EACH baseline, 95% CI entirely above zero, >= 5 valid seeds",
    }
    if not hasattr(random.Random(), "binomialvariate"):
        report["notes"].append(
            "this Python has no random.binomialvariate: the example-level resampling used a "
            "continuity-corrected normal approximation instead of exact binomial draws"
        )

    print("split: %s   seeds: cln0 %s looped %s deep %s" % (
        args.split, seeds_by_family["cln0"], seeds_by_family["looped"], seeds_by_family["deep"]))
    for f in FAMILIES:
        ma = report["mean_accuracy"][f]
        print("  %-7s mean accuracy %s" % (f, ("%.4f" % ma) if ma is not None else "n/a"))
    for e in report["paired"]:
        if e["mean_difference"] is None:
            print("  cln0 - %-7s no paired seeds" % e["baseline"])
            continue
        print("  cln0 - %-7s mean %+.4f  CI95 [%+.4f, %+.4f]  seeds %d  criterion %s" % (
            e["baseline"], e["mean_difference"], e["ci95"][0], e["ci95"][1],
            e["n_seeds"], "MET" if e["criterion_met"] else "NOT MET"))
    print("decision: %s" % ("SUPPORTED" if report["decision"]["supported"] else "NOT SUPPORTED"))
    for r in reasons:
        print("  - %s" % r)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
