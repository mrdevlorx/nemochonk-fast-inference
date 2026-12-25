#!/usr/bin/env python3
"""Q2: same-prompt C1 measurements for a head-format variant.

Uses the Q1A protocol exactly. Run once on full dual NVFP4 head and once on the
hybrid dual core with BF16 target lm_head.
"""
from __future__ import annotations
import argparse, statistics
from pathlib import Path
from validate_lib import RAW_DIR, SEED, iso_now, run_record, save_json
from run_q1 import Q1A_PROMPT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args()
    outpath = Path(args.out)
    out = {"question": "Q2", "variant": args.variant, "prompt": Q1A_PROMPT,
           "max_tokens": 512, "temperature_requested": 0.0, "seed": SEED,
           "ignore_eos": True, "started_utc": iso_now(),
           "sampling_note": "core declares fixed sampling defaults (temperature 1.0); seed request-controlled",
           "runs": []}
    for i in range(args.runs):
        rec = run_record(f"q2-{args.variant}-{i:02d}", Q1A_PROMPT, max_tokens=512,
                         logprobs=False, save_metrics=True, seed=SEED)
        out["runs"].append(rec)
        save_json(outpath, out)
        a = rec.get("acceptance") or {}
        print("q2", args.variant, i, rec["http"], f"{rec.get('wall_tokens_per_s',0):.1f}",
              f"acc={a.get('acceptance_rate')}", f"rej/round={a.get('accepted_per_round_from_tokens')}",
              flush=True)
    out["finished_utc"] = iso_now()
    tps=[r["wall_tokens_per_s"] for r in out["runs"] if r.get("wall_tokens_per_s")]
    acc=[(r.get("acceptance") or {}).get("acceptance_rate") for r in out["runs"]]
    acc=[x for x in acc if x is not None]
    out["summary"]={"n":len(tps),"tok_s_mean":statistics.fmean(tps),"tok_s_stdev":statistics.stdev(tps) if len(tps)>1 else None,
                    "tok_s_min":min(tps),"tok_s_max":max(tps),"accept_rate_mean":statistics.fmean(acc) if acc else None,
                    "accept_rate_stdev":statistics.stdev(acc) if len(acc)>1 else None}
    save_json(outpath, out)

if __name__ == "__main__":
    main()
