#!/usr/bin/env python3
"""Validate engine-level raw logits and compare them to reconstructed API vectors.

These dumps are exploratory evidence that a raw full-vocabulary tensor can be
read from the running forward, not part of the confirmatory head selection.
The 24 raw prompts used the last 128 tokens of each fixed position prefix. Only
the four p000 positions have a 128-token full prefix; comparison with the prior
API vectors is therefore restricted to these four positions, where contexts
match exactly. Raw-vs-raw comparisons are matched by the same 128 prompt IDs.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
RUN = HERE.parents[1]
STUDY = RUN.parent / "quality_study"
RAW = RUN / "raw" / "rawlogits"
OUT = RUN / "summary"
OUT.mkdir(exist_ok=True)


def logsoftmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = float(x.max())
    return x - m - math.log(float(np.exp(x - m).sum()))


def sym_kl(a, b):
    p, q = np.exp(a), np.exp(b)
    return float(0.5 * (np.sum(p * (a - b)) + np.sum(q * (b - a))))


def load(directory):
    out = {}
    records = []
    for f in sorted(glob.glob(str(directory / "logits_*.npz"))):
        z = np.load(f)
        logits = z["logits"]
        ids = z["token_ids"].astype(np.int32)
        raw = logits[0].astype(np.float64)
        lp = logsoftmax(raw)
        fp = Path(f)
        rec = {
            "file": fp.name, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
            "logits_shape": list(logits.shape), "logits_dtype": str(logits.dtype),
            "token_ids_len": int(len(ids)), "prompt_ids": ids[:128].tolist(),
            "logit_min": float(raw.min()), "logit_max": float(raw.max()),
            "finite": bool(np.isfinite(raw).all()),
            "sum_exp": float(np.exp(lp).sum()),
            "top1": int(lp.argmax()), "top1_prob": float(np.exp(lp.max())),
        }
        records.append(rec)
        ids_tuple = tuple(rec["prompt_ids"])
        if ids_tuple in out:
            raise SystemExit(f"duplicate prompt IDs in {directory}: {f}")
        out[ids_tuple] = lp
    return out, records


def main():
    spec = json.loads((STUDY / "data" / "kl_positions.json").read_text())
    pos = spec["positions"]
    by128 = {tuple(p["prefix_ids"][-128:]): p for p in pos}
    a_raw, a_recs = load(RAW / "official-base24")
    b_raw, b_recs = load(RAW / "nvfp4-spark-dual-nvfp4-head")
    c_raw, c_recs = load(RAW / "nvfp4-spark-dual-mxfp8-head")
    if set(a_raw) != set(b_raw):
        raise SystemExit("raw prompt ID sets differ")
    if set(b_raw) != set(c_raw):
        raise SystemExit("raw head-variant prompt ID sets differ")
    if set(a_raw) != set(by128):
        raise SystemExit("raw prompt IDs do not match fixed positions")
    ids = [p["position_id"] for p in pos]

    ref = np.load(STUDY / "kl" / "fullvocab_official-base-tp1.npz")["logprobs"]
    api_default = np.load(STUDY / "kl" / "fullvocab_dual-0036.npz")["logprobs"]
    rows, cross = [], []
    by_id = {p["position_id"]: p for p in pos}
    for pid in ids:
        p = by_id[pid]
        key = tuple(p["prefix_ids"][-128:])
        a, b, c = a_raw[key], b_raw[key], c_raw[key]
        rows.append({
            "position_id": pid, "domain": p["domain"],
            "context_len": 128, "original_prefix_len": p["prefix_len"],
            "uses_full_original_prefix": p["prefix_len"] == 128,
            "sym_kl_raw_official_vs_raw_spark": sym_kl(a, b),
            "top1_equal": bool(a.argmax() == b.argmax()),
            "sym_kl_raw_nvfp4_head_vs_mxfp8_head": sym_kl(b, c),
            "top1_equal_heads": bool(b.argmax() == c.argmax()),
        })
        if p["prefix_len"] == 128:
            i = ids.index(pid)
            a_api, b_api = np.asarray(ref[i], dtype=np.float64), np.asarray(api_default[i], dtype=np.float64)
            cross.append({
                "position_id": pid,
                "sym_kl_raw_official_vs_api_official_tp1": sym_kl(a, a_api),
                "sym_kl_raw_spark_tp1_direct_vs_api_dual0036_tp2": sym_kl(b, b_api),
                "top1_equal_official": bool(a.argmax() == a_api.argmax()),
                "top1_equal_spark": bool(b.argmax() == b_api.argmax()),
                "top1_official": [int(a.argmax()), int(a_api.argmax())],
                "top1_spark": [int(b.argmax()), int(b_api.argmax())],
            })

    def avg(xs, fn):
        return float(sum(fn(x) for x in xs) / len(xs))

    summary = {
        "scope": "exploratory raw engine tensor evidence; not used for head-selection decision",
        "provenance": {
            "official": "single-host ignition debug-serve over official checkpoint; decoder prefill graph; scratch.logits read after replay",
            "spark": "same direct diagnostic runner over NVFP4-Spark checkpoint with mxfp8 dense, nvfp4 draft head, dual decode weights; single-host TP1-like diagnostic",
            "raw_field": "PreparedMistral5Decoder.scratch.logits after the prefill graph replay, before vocabulary log-softmax",
            "positions": "24 fixed positions; 4 with a matching original 128-token prefix (p000) and 20 with only the last 128 tokens of their original longer prefix",
        },
        "counts": {"raw_pairs": len(rows), "full_context_api_crosscheck_positions": len(cross)},
        "integrity": {
            "all_finite": all(r["finite"] for r in a_recs + b_recs + c_recs),
            "all_shape_1x262144": all(r["logits_shape"] == [1, 262144] for r in a_recs + b_recs + c_recs),
            "sum_exp_min": min(r["sum_exp"] for r in a_recs + b_recs + c_recs),
            "sum_exp_max": max(r["sum_exp"] for r in a_recs + b_recs + c_recs),
            "max_sum_exp_abs_error": max(abs(r["sum_exp"] - 1.0) for r in a_recs + b_recs + c_recs),
        },
        "raw_pair_official_vs_spark": {
            "mean_sym_kl": avg(rows, lambda r: r["sym_kl_raw_official_vs_raw_spark"]),
            "median_sym_kl": float(np.median([r["sym_kl_raw_official_vs_raw_spark"] for r in rows])),
            "max_sym_kl": max(r["sym_kl_raw_official_vs_raw_spark"] for r in rows),
            "top1_equal": sum(r["top1_equal"] for r in rows),
        },
        "raw_pair_nvfp4_head_vs_mxfp8_head": {
            "mean_sym_kl": avg(rows, lambda r: r["sym_kl_raw_nvfp4_head_vs_mxfp8_head"]),
            "median_sym_kl": float(np.median([r["sym_kl_raw_nvfp4_head_vs_mxfp8_head"] for r in rows])),
            "max_sym_kl": max(r["sym_kl_raw_nvfp4_head_vs_mxfp8_head"] for r in rows),
            "top1_equal": sum(r["top1_equal_heads"] for r in rows),
        },
        "api_crosscheck_matched_128_prefix": {
            "official_mean_sym_kl": avg(cross, lambda r: r["sym_kl_raw_official_vs_api_official_tp1"]),
            "spark_mean_sym_kl": avg(cross, lambda r: r["sym_kl_raw_spark_tp1_direct_vs_api_dual0036_tp2"]),
            "official_top1_equal": sum(r["top1_equal_official"] for r in cross),
            "spark_top1_equal": sum(r["top1_equal_spark"] for r in cross),
            "note": "API official is TP1; API Spark is production dual0036 TP2; raw Spark is a single-host direct diagnostic. Small non-zero KL is expected from execution/parallelism and log-softmax numeric differences.",
        },
        "official_dump_manifest": a_recs,
        "spark_dump_manifest": b_recs,
        "mxfp8_head_dump_manifest": c_recs,
    }
    (OUT / "raw_logits_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, data in (("raw_logits_pairwise.csv", rows), ("raw_logits_api_crosscheck.csv", cross)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(json.dumps({k: summary[k] for k in ("counts", "integrity", "raw_pair_official_vs_spark",
                                             "raw_pair_nvfp4_head_vs_mxfp8_head",
                                            "api_crosscheck_matched_128_prefix")},
                     indent=2)[:3000])


if __name__ == "__main__":
    main()
