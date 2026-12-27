#!/usr/bin/env python3
"""Aggregate PPL, exact full-vocabulary KL, and task-eval results.

Reads only saved raw artifacts; never calls the API. Writes summary CSVs and
summary/quality_summary.json. Bootstrap intervals resample units (tasks or
positions) to respect the repeated structure; they are descriptive for this
fixed slice, not confidence intervals over the whole distribution of language.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "summary"
OUT.mkdir(exist_ok=True)
REFERENCE = "official-base-tp2"
VARIANTS = [
    ("official-base-tp2", "Mistral official base checkpoint; FP8 dense / MXFP4 routed; BF16 target head; TP2 (reference)"),
    ("official-base-tp1", "Mistral official base checkpoint; FP8 dense / MXFP4 routed; BF16 target head; TP1 (parallelism control)"),
    ("single-mxfp8-2258", "NVFP4-Spark checkpoint; single MXFP8 dense; MXFP8 target head; TP2"),
    ("single-nvfp4-2310", "NVFP4-Spark checkpoint; single MXFP8 dense; NVFP4 target head; TP2"),
    ("dual-bf16-1943", "NVFP4-Spark checkpoint; dual NVFP4 dense decode/verify; BF16 target head; TP2"),
    ("dual-0036", "NVFP4-Spark checkpoint; dual NVFP4 dense decode/verify; NVFP4 target head; TP2"),
]
VARIANT_IDS = [v for v, _ in VARIANTS]
DOMAINS = ["wiki", "code", "math", "json_tool"]
FAMILIES = ["code", "math", "tool_call", "json_schema", "long_context"]
B = 5000
RNG = random.Random(20261226)


def boot_mean_ci(vals, B=B):
    vals = [float(x) for x in vals]
    if not vals:
        return [None, None]
    out = []
    for _ in range(B):
        out.append(sum(vals[RNG.randrange(len(vals))] for _ in range(len(vals))) / len(vals))
    out.sort()
    return [out[int(0.025 * (B - 1))], out[int(0.975 * (B - 1))]]


def write_csv(path, rows, fields=None):
    if not rows:
        path.write_text("")
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_json(p):
    if not p.exists():
        return None
    return json.loads(p.read_text())


def analyze_ppl():
    files = {}
    for v in VARIANT_IDS:
        d = load_json(RUN / "ppl" / f"ppl_{v}.json")
        if d:
            files[v] = d
    rows = []
    for v, d in files.items():
        for w in d["windows"]:
            vals = [p["logprob"] for p in w["positions"] if p["logprob"] is not None]
            rows.append({"variant": v, "domain": w["domain"], "n_target": w["scored_tokens"],
                         "n_valid": w.get("scored_valid", len(vals)),
                         "mean_nll_nats": -sum(vals) / len(vals) if vals else None,
                         "ppl": math.exp(-sum(vals) / len(vals)) if vals else None})
        allv = [p["logprob"] for w in d["windows"] for p in w["positions"] if p["logprob"] is not None]
        for dom in DOMAINS + ["all"]:
            vs = ([p["logprob"] for w in d["windows"] if w["domain"] == dom for p in w["positions"] if p["logprob"] is not None]
                  if dom != "all" else allv)
            if not vs:
                continue
            rows.append({"variant": v, "domain": dom, "n_target": len(vs), "n_valid": len(vs),
                         "mean_nll_nats": -sum(vs) / len(vs), "ppl": math.exp(-sum(vs) / len(vs))})
    write_csv(OUT / "ppl.csv", rows)
    return files, rows


def normalize_logp(a, name):
    # arrays are already log-softmax; check and renormalise only for numerical drift
    a = np.asarray(a, dtype=np.float64)
    mx = a.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(a - mx).sum(axis=1))
    return a - lse[:, None], lse



def analyze_ppl_delta():
    """Paired NLL differences on the identical target tokens; block bootstrap CIs."""
    ref = load_json(RUN / "ppl" / f"ppl_{REFERENCE}.json")
    if not ref:
        return []
    out = []
    for v in VARIANT_IDS:
        if v == REFERENCE:
            continue
        d = load_json(RUN / "ppl" / f"ppl_{v}.json")
        if not d:
            continue
        for dom in DOMAINS + ["all"]:
            ds = []
            blocks = []
            for rw, cw in zip(ref["windows"], d["windows"]):
                if dom != "all" and rw["domain"] != dom:
                    continue
                a = rw["positions"]; b = cw["positions"]
                if len(a) != len(b):
                    raise ValueError("PPL position mismatch")
                vals = []
                for i, (x, y) in enumerate(zip(a, b)):
                    if x["target_id"] != y["target_id"] or x["logprob"] is None or y["logprob"] is None:
                        raise ValueError("PPL token mismatch")
                    vals.append(-y["logprob"] + x["logprob"])  # nll_var - nll_ref
                ds.extend(vals)
                for j in range(0, len(vals), 64):
                    if len(vals[j:j+64]) == 64:
                        blocks.append(sum(vals[j:j+64]) / 64)
            if not ds:
                continue
            mean = sum(ds) / len(ds)
            bs = []
            for _ in range(B):
                sm = [blocks[RNG.randrange(len(blocks))] for _ in range(len(blocks))]
                bs.append(sum(sm) / len(sm))
            bs.sort()
            out.append({"variant": v, "domain": dom, "n_tokens": len(ds),
                        "mean_nll_delta_nats": mean,
                        "ppl_ratio": math.exp(mean),
                        "ppl_change_pct": 100 * (math.exp(mean) - 1),
                        "block_boot95_low": bs[int(0.025 * (B - 1))],
                        "block_boot95_high": bs[int(0.975 * (B - 1))]})
    write_csv(OUT / "ppl_vs_official.csv", out)
    return out


def analyze_stage_effects():
    """Paired PPL delta between selected consecutive/contrast stages."""
    pairs = [
        ("tp control", "official-base-tp2", "official-base-tp1"),
        ("repack + dense re-quant", "official-base-tp2", "single-mxfp8-2258"),
        ("target head MXFP8 -> NVFP4 (single)", "single-mxfp8-2258", "single-nvfp4-2310"),
        ("add dual NVFP4 decode (NVFP4 head)", "single-nvfp4-2310", "dual-0036"),
        ("single MXFP8 head -> dual BF16 head (confounded)", "single-mxfp8-2258", "dual-bf16-1943"),
        ("target head NVFP4 -> BF16 (dual)", "dual-0036", "dual-bf16-1943"),
    ]
    cache = {}
    for v in set(sum(([a, b] for _, a, b in pairs), [])):
        d = load_json(RUN / "ppl" / f"ppl_{v}.json")
        if d:
            cache[v] = d
    rows = []
    for name, a, b in pairs:
        if a not in cache or b not in cache:
            continue
        vals = []
        blocks = []
        for wa, wb in zip(cache[a]["windows"], cache[b]["windows"]):
            vv = []
            for i, (x, y) in enumerate(zip(wa["positions"], wb["positions"])):
                if x["target_id"] != y["target_id"] or x["logprob"] is None or y["logprob"] is None:
                    raise ValueError("stage PPL token mismatch")
                vv.append(-y["logprob"] + x["logprob"])
            vals.extend(vv)
            for j in range(0, len(vv), 64):
                if len(vv[j:j+64]) == 64:
                    blocks.append(sum(vv[j:j+64]) / 64)
        mean = sum(vals) / len(vals)
        bs = []
        for _ in range(B):
            bs.append(sum(blocks[RNG.randrange(len(blocks))] for _ in range(len(blocks))) / len(blocks))
        bs.sort()
        rows.append({"contrast": name, "from": a, "to": b, "n_tokens": len(vals),
                     "mean_nll_delta_from_to": mean, "ppl_ratio_to_from": math.exp(mean),
                     "ppl_change_pct": 100 * (math.exp(mean) - 1),
                     "block_boot95_low": bs[int(0.025 * (B - 1))],
                     "block_boot95_high": bs[int(0.975 * (B - 1))]})
    write_csv(OUT / "stage_ppl_effects.csv", rows)
    return rows

def analyze_kl():
    ref = None
    arrays = {}
    metas = {}
    for v in VARIANT_IDS:
        p = RUN / "kl" / f"fullvocab_{v}.npz"
        j = RUN / "kl" / f"fullvocab_{v}.json"
        if not p.exists() or not j.exists():
            continue
        z = np.load(p)
        a = z["logprobs"].astype(np.float64)
        a, lse = normalize_logp(a, v)
        arrays[v] = a
        metas[v] = json.loads(j.read_text())
    rows = []
    if REFERENCE in arrays:
        ref = arrays[REFERENCE]
        positions = metas[REFERENCE].get("positions", [])
        for v, q in arrays.items():
            if q.shape != ref.shape:
                print("shape mismatch", v, q.shape, ref.shape)
                continue
            per = []
            for i in range(ref.shape[0]):
                lp = ref[i]
                lq = q[i]
                p = np.exp(lp)
                qq = np.exp(lq)
                kl_pq = float(np.sum(p * (lp - lq)))
                kl_qp = float(np.sum(qq * (lq - lp)))
                # m = 0.5 * (p + q), so log(m) = logaddexp(lp, lq) - log(2)
                m = np.logaddexp(lp, lq) - math.log(2.0)
                js = float(0.5 * (np.sum(p * (lp - m)) + np.sum(qq * (lq - m))))
                tv = float(0.5 * np.sum(np.abs(p - qq)))
                # old Q3 style top-20 common+OTHER symmetric KL
                top = np.argpartition(lq, -20)[-20:]
                top = np.union1d(top, np.argpartition(lp, -20)[-20:])
                # Top-20 union support plus one lumped OTHER class, symmetric KL.
                # This is the Q3-style proxy, recomputed on the full-vocab vectors.
                pv = np.append(np.exp(lp[top]), max(0.0, 1.0 - float(np.exp(lp[top]).sum())))
                qv = np.append(np.exp(lq[top]), max(0.0, 1.0 - float(np.exp(lq[top]).sum())))
                sym20 = 0.0
                for x, y in zip(pv, qv):
                    if x > 0 and y > 0:
                        sym20 += 0.5 * (x - y) * (math.log(x) - math.log(y))
                per.append({"variant": v, "position_id": positions[i]["position_id"],
                            "domain": positions[i]["domain"], "kl_ref_to_var": kl_pq,
                            "kl_var_to_ref": kl_qp, "sym_kl": 0.5 * (kl_pq + kl_qp),
                            "js": js, "tv": tv, "top1_same": bool(int(lp.argmax()) == int(lq.argmax())),
                            "top20_proxy_sym_kl": sym20})
            for dom in DOMAINS + ["all"]:
                ds = [r for r in per if dom == "all" or r["domain"] == dom]
                if not ds:
                    continue
                syms = [r["sym_kl"] for r in ds]
                ci = boot_mean_ci(syms)
                rows.append({"reference": REFERENCE, "variant": v, "domain": dom, "n_positions": len(ds),
                             "mean_sym_kl_nats": float(np.mean(syms)),
                             "median_sym_kl_nats": float(np.median(syms)),
                             "max_sym_kl_nats": max(syms),
                             "mean_kl_ref_to_var": float(np.mean([r["kl_ref_to_var"] for r in ds])),
                             "mean_kl_var_to_ref": float(np.mean([r["kl_var_to_ref"] for r in ds])),
                             "mean_js_nats": float(np.mean([r["js"] for r in ds])),
                             "mean_tv": float(np.mean([r["tv"] for r in ds])),
                             "top1_agreement": float(np.mean([r["top1_same"] for r in ds])),
                             "mean_top20_proxy_sym_kl": float(np.mean([r["top20_proxy_sym_kl"] for r in ds])),
                             "boot95_low": ci[0], "boot95_high": ci[1]})
            write_csv(OUT / f"kl_positions_{v}.csv", per)
        write_csv(OUT / "kl_pairwise.csv", rows)
        # Full pairwise matrix for staged attribution: symmetric KL (mean over positions), median, top-1 agreement.
        matrix = []
        ids = [v for v in VARIANT_IDS if v in arrays]
        for a in ids:
            for b in ids:
                if a == b:
                    continue
                la, lb = arrays[a], arrays[b]
                if la.shape != lb.shape:
                    continue
                pa, pb = np.exp(la), np.exp(lb)
                sym = 0.5 * (np.sum(pa * (la - lb), axis=1) + np.sum(pb * (lb - la), axis=1))
                matrix.append({"variant_a": a, "variant_b": b, "n_positions": la.shape[0],
                               "mean_sym_kl_nats": float(np.mean(sym)),
                               "median_sym_kl_nats": float(np.median(sym)),
                               "max_sym_kl_nats": float(np.max(sym)),
                               "top1_agreement": float(np.mean(la.argmax(1) == lb.argmax(1)))})
        write_csv(OUT / "kl_pairwise_all.csv", matrix)
    return rows


def analyze_tasks():
    data = {}
    for v in VARIANT_IDS:
        d = load_json(RUN / "tasks" / f"tasks_{v}.json")
        if d:
            data[v] = d
    rows = []
    for v, d in data.items():
        by = defaultdict(list)
        for r in d["results"]:
            by[r["family"]].append(r)
        for fam in FAMILIES:
            rs = by.get(fam, [])
            if not rs:
                continue
            task_scores = defaultdict(list)
            for r in rs:
                task_scores[r["id"]].append(bool(r.get("passed")))
            means = [sum(x) / len(x) for x in task_scores.values()]
            ci = boot_mean_ci(means)
            rows.append({"variant": v, "family": fam, "n_tasks": len(task_scores), "n_samples": len(rs),
                         "passed": sum(bool(r.get("passed")) for r in rs),
                         "pass_rate": sum(bool(r.get("passed")) for r in rs) / len(rs),
                         "task_mean": sum(means) / len(means),
                         "boot95_low": ci[0], "boot95_high": ci[1]})
    write_csv(OUT / "tasks.csv", rows)

    # Paired difference vs official, resampling tasks within family.
    diffs = []
    if REFERENCE in data:
        refby = defaultdict(dict)
        for r in data[REFERENCE]["results"]:
            refby[r["family"]].setdefault(r["id"], []).append(bool(r.get("passed")))
        for v, d in data.items():
            if v == REFERENCE:
                continue
            cby = defaultdict(dict)
            for r in d["results"]:
                cby[r["family"]].setdefault(r["id"], []).append(bool(r.get("passed")))
            for fam in FAMILIES:
                ids = sorted(set(refby.get(fam, {})) & set(cby.get(fam, {})))
                if not ids:
                    continue
                diff_by_task = [sum(cby[fam][i]) / len(cby[fam][i]) - sum(refby[fam][i]) / len(refby[fam][i]) for i in ids]
                Bt = []
                for _ in range(B):
                    Bt.append(sum(diff_by_task[RNG.randrange(len(ids))] for _ in range(len(ids))) / len(ids))
                Bt.sort()
                diffs.append({"variant": v, "family": fam, "n_tasks": len(ids),
                              "delta_pass_rate_vs_official": sum(diff_by_task) / len(diff_by_task),
                              "boot95_low": Bt[int(0.025 * (B - 1))], "boot95_high": Bt[int(0.975 * (B - 1))]})
    write_csv(OUT / "tasks_vs_official.csv", diffs)
    return rows, diffs


def main():
    ppl_files, ppl_rows = analyze_ppl()
    ppl_delta_rows = analyze_ppl_delta()
    stage_rows = analyze_stage_effects()
    kl_rows = analyze_kl()
    task_rows, diffs = analyze_tasks()
    summary = {
        "schema_version": 1,
        "note": "Quality study, 2026-12-26. Reference is the official Mistral base checkpoint in the same Hyperflare build on one GB10 (TP1); other variants are TP2. T=1 sampling is not deterministic; task results are multiple seeded samples. See REPORT.md for limits.",
        "variants": [{"id": v, "description": d} for v, d in VARIANTS],
        "ppl": ppl_rows,
        "ppl_vs_official": ppl_delta_rows,
        "stage_ppl_effects": stage_rows,
        "kl": kl_rows,
        "tasks": task_rows,
        "task_diffs_vs_official": diffs,
    }
    (OUT / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
