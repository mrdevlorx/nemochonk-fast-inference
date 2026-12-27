#!/usr/bin/env python3
"""External official-reference PPL runner with one worker per fixed window.

The primary head-selection arms use the frozen sequential reset-per-window
runner. The official TP1 reference is expensive at four tokens/s sequentially;
this runner keeps the identical per-target teacher-forced requests and token
lists but lets all 16 independent windows progress concurrently. It resets the
prefix cache once before the run; windows have distinct token prefixes and
logprobs are mathematically independent of cache/scheduling.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time

from quality_lib import (RUN, get_model_id, post_json, reset_cache, save_json,
                         iso_now, logprob_map)


def score_window(w, model_id):
    ids = w["token_ids"]
    ctx, n = w["context_tokens"], w["scored_tokens"]
    rec = {"domain": w["domain"], "context_tokens": ctx, "scored_tokens": n,
           "positions": [], "target_logprobs": []}
    t0 = time.perf_counter()
    for j in range(n):
        k = ctx + j
        target = ids[k]
        payload = {
            "model": model_id, "prompt": ids[:k], "max_tokens": 1,
            "temperature": 1.0, "seed": 1234, "ignore_eos": True,
            "logprobs": 0, "return_tokens_as_token_ids": True,
            "logprob_token_ids": [target],
        }
        status, body, wall = post_json("/v1/completions", payload, timeout=1800, retries=3)
        lp, err, cache_n, top1, top1_lp = None, None, None, None, None
        lm = {}
        if status == 200 and isinstance(body, dict):
            try:
                ch = body["choices"][0]
                lm = logprob_map((ch.get("logprobs") or {}).get("top_logprobs", [{}])[0])
                lp = lm.get(target)
                if lp is not None and lp < -9000:
                    lp = None
                vals = {i: v for i, v in lm.items() if v > -9000}
                if vals and target in vals:
                    top1 = max(vals, key=lambda i: vals[i])
                    top1_lp = vals[top1]
                cache_n = (body.get("timings") or {}).get("cache_n")
            except Exception as e:
                err = f"parse error: {e!r}"
        else:
            err = f"HTTP {status}: {str(body)[:300]}"
        rec["positions"].append({"k": k, "target_id": target, "logprob": lp,
                                 "cache_n": cache_n, "wall_s": wall, "error": err,
                                 "returned_ids": len(lm) if lp is not None else None,
                                 "top1_returned": top1, "top1_returned_lp": top1_lp})
        rec["target_logprobs"].append(lp)
        if err:
            print("ERR", w["id"], j, err, flush=True)
        if (j + 1) % 128 == 0:
            print(w["id"], j + 1, "/", n, "elapsed", round(time.perf_counter() - t0, 1), flush=True)
    vals = [x for x in rec["target_logprobs"] if x is not None]
    rec["scored_valid"] = len(vals)
    rec["missing"] = n - len(vals)
    rec["mean_nll"] = statistics.mean(-v for v in vals) if vals else None
    rec["ppl"] = math.exp(rec["mean_nll"]) if rec["mean_nll"] is not None else None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    data = json.load(open(RUN / "data" / "confirmatory_ppl_windows.json"))
    model_id = args.model or get_model_id()
    out = {"schema_version": 1, "variant": args.variant, "model_id": model_id,
           "started_utc": iso_now(), "reference_only": True,
           "protocol": {"source": "data/confirmatory_ppl_windows.json",
                        "method": "same teacher-forced target-token logprob calls as primary runner; one worker per independent window; prefix cache reset once before run",
                        "note": "external official TP1 reference only; primary head-selection arms use frozen sequential reset-per-window runner"},
           "windows": []}
    print("reference PPL", args.variant, "model", model_id, "windows", len(data["windows"]),
          "concurrency", args.concurrency, flush=True)
    print("reset_cache_http", reset_cache()[0], flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(score_window, w, model_id): i for i, w in enumerate(data["windows"])}
        recs = [None] * len(data["windows"])
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            recs[i] = fut.result()
            print("window done", i, data["windows"][i]["id"], recs[i]["ppl"], flush=True)
            out["windows"] = [r for r in recs if r is not None]
            save_json(RUN / "ppl" / f"ppl_{args.variant}.json", out)
    out["windows"] = recs
    allv = [v for r in recs for v in r["target_logprobs"] if v is not None]
    out["total_targets"] = sum(r["scored_tokens"] for r in recs)
    out["total_valid"] = len(allv)
    out["mean_nll_all"] = statistics.mean(-v for v in allv) if allv else None
    out["ppl_all"] = math.exp(out["mean_nll_all"]) if out["mean_nll_all"] is not None else None
    out["finished_utc"] = iso_now()
    save_json(RUN / "ppl" / f"ppl_{args.variant}.json", out)
    print("ALL", args.variant, "N", len(allv), "PPL", out["ppl_all"],
          "elapsed", round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
