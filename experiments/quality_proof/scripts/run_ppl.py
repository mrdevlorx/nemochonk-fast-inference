#!/usr/bin/env python3
"""Teacher-forced corpus PPL using the public logprob_token_ids API.

For every target token we send its exact prefix (shared token IDs) to
/v1/completions with max_tokens=1, logprobs=0 and logprob_token_ids=[target].
The returned value is the raw full-vocabulary target logprob for that token.
The prefix cache makes incremental scoring cheap. No sampling distribution is
used for the metric.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

from quality_lib import RUN, get_model_id, post_json, reset_cache, save_json, iso_now, logprob_map


def score(args):
    data = json.load(open(RUN / "data/confirmatory_ppl_windows.json"))
    model_id = args.model or get_model_id()
    out = {
        "schema_version": 1,
        "variant": args.variant,
        "model_id": model_id,
        "started_utc": iso_now(),
        "protocol": {
            "source": "data/confirmatory_ppl_windows.json",
            "method": "teacher-forced target-token logprob via /v1/completions prompt token IDs; max_tokens=1; logprobs=0; logprob_token_ids=[target]; temperature=1.0 irrelevant to logprob",
            "sampling_note": "raw target logprobs are before temperature/filter; seed does not affect the target distribution",
            "prefix_cache_reset_per_window": True,
        },
        "windows": [],
    }
    path = RUN / "ppl" / f"ppl_{args.variant}.json"
    for wi, w in enumerate(data["windows"]):
        ids = w["token_ids"]
        ctx, n = w["context_tokens"], w["scored_tokens"]
        rec = {"domain": w["domain"], "context_tokens": ctx, "scored_tokens": n,
               "positions": [], "target_logprobs": []}
        out["windows"].append(rec)
        rc = reset_cache()
        rec["cache_reset_http"] = rc[0]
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
            lp = None
            cache_n = None
            top1 = None
            top1_lp = None
            err = None
            lm = {}
            if status == 200 and isinstance(body, dict):
                try:
                    ch = body["choices"][0]
                    lm = logprob_map((ch.get("logprobs") or {}).get("top_logprobs", [{}])[0])
                    lp = lm.get(target)
                    if lp is not None and lp < -9000:  # API non-finite sentinel
                        lp = None
                    vals = {i: v for i, v in lm.items() if v > -9000}
                    if vals and target in vals:
                        # chosen/random token may be present; top1 among returned candidates is not necessarily global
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
                print("ERR", args.variant, w["domain"], j, err, flush=True)
            if (j + 1) % 64 == 0:
                vals = [x for x in rec["target_logprobs"] if x is not None]
                save_json(path, out)
                print(args.variant, w["domain"], j + 1, "/", n, "mean_nll", round(-statistics.mean(vals), 4) if vals else None,
                      "cache", cache_n, "elapsed", round(time.perf_counter() - t0, 1), flush=True)
            time.sleep(0.005)
        vals = [x for x in rec["target_logprobs"] if x is not None]
        rec["scored_valid"] = len(vals)
        rec["missing"] = n - len(vals)
        rec["mean_nll"] = statistics.mean(-v for v in vals) if vals else None
        rec["ppl"] = math.exp(rec["mean_nll"]) if rec["mean_nll"] is not None else None
        out["finished_utc"] = iso_now()
        save_json(path, out)
        print("DONE", args.variant, w["domain"], "n", len(vals), "PPL", rec["ppl"], flush=True)

    all_valid = [x for w in out["windows"] for x in w["target_logprobs"] if x is not None]
    out["total_targets"] = sum(w["scored_tokens"] for w in out["windows"])
    out["total_valid"] = len(all_valid)
    out["mean_nll_all"] = statistics.mean(-v for v in all_valid) if all_valid else None
    out["ppl_all"] = math.exp(out["mean_nll_all"]) if all_valid else None
    out["finished_utc"] = iso_now()
    save_json(path, out)
    print("ALL", args.variant, "N", len(all_valid), "PPL", out["ppl_all"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    score(args)
