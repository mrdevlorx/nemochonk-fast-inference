#!/usr/bin/env python3
"""Q4: concurrency sweep for one serving core variant (dual or pure-MXFP8).

Protocol matches scripts/nemochonk_bench.py decode_wave: unique lane/round
prompts, barrier-synchronised simultaneous requests, max_tokens=512,
temperature=0 (as sent; this core clamps distribution parameters to defaults),
seed=1234, ignore_eos=true; prefix cache is reset before every wave.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import statistics
import threading
import time
from pathlib import Path

from validate_lib import (
    RAW_DIR, SEED, cache_reset, chat, get_json, histogram_delta_summary,
    iso_now, metric_delta, metrics_snapshot, save_json,
)


def prompt_for(c: int, lane: int, rno: int) -> str:
    return (
        f"Decode benchmark fixed prompt. Concurrency {c}, lane {lane}, round {rno}. "
        "Explain in plain English how an operating system scheduler shares CPU time "
        "between several runnable threads. Be concise and end with one complete sentence."
    )


def extract(rec):
    r = rec["response"]
    timings = r.get("timings") or {}
    usage = r.get("usage") or {}
    offered = timings.get("draft_n", 0) or 0
    accepted = timings.get("draft_n_accepted", 0) or 0
    gen = usage.get("completion_tokens", 0) or 0
    rounds = gen - accepted
    return {
        "http": rec["http"],
        "wall_s": rec["wall_s"],
        "usage": usage,
        "timings": timings,
        "offered": offered,
        "accepted": accepted,
        "acceptance_rate": (accepted / offered) if offered else None,
        "accepted_per_round": (accepted / rounds) if rounds > 0 else None,
        "rounds_from_tokens": rounds,
        "tpot_mean_ms": (timings.get("predicted_ms", 0) / (gen - 1)) if gen > 1 else None,
        "predicted_per_second": timings.get("predicted_per_second"),
    }


def wave(c: int, rno: int, variant: str):
    reset = cache_reset()
    time.sleep(0.15)
    tag = f"q4-{variant}-c{c}-r{rno}"
    mb = metrics_snapshot(f"{tag}-before.txt.gz")
    barrier = threading.Barrier(c + 1)
    results = []

    def one(lane):
        barrier.wait()
        p = prompt_for(c, lane, rno)
        rec = chat(p, max_tokens=512, seed=SEED)
        rec["lane"] = lane
        rec["prompt"] = p
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        futures = [pool.submit(one, i) for i in range(c)]
        barrier.wait()
        t0 = time.monotonic()
        start_ns = time.time_ns()
        for f in futures:
            results.append(f.result())
        wall = time.monotonic() - t0
        end_ns = time.time_ns()
    time.sleep(0.2)
    ma = metrics_snapshot(f"{tag}-after.txt.gz")
    delta = metric_delta(mb.get("values", {}), ma.get("values", {}))
    rows = []
    for rec in results:
        e = extract(rec)
        e["lane"] = rec.get("lane")
        rows.append(e)
    rows.sort(key=lambda x: x["lane"])
    gen = sum(r["usage"].get("completion_tokens", 0) for r in rows)
    off = sum(r["offered"] for r in rows)
    acc = sum(r["accepted"] for r in rows)
    rounds = sum(r["rounds_from_tokens"] for r in rows)
    per_req_tpot = [r["tpot_mean_ms"] for r in rows if r["tpot_mean_ms"] is not None]
    out = {
        "variant": variant,
        "concurrency": c,
        "round": rno,
        "started_utc": iso_now(),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "wall_s": wall,
        "http": [r["http"] for r in rows],
        "completion_tokens_total": gen,
        "aggregate_wall_tokens_per_s": gen / wall if wall else None,
        "per_request_wall_tokens_per_s": [r["usage"].get("completion_tokens", 0) / r["wall_s"] for r in rows],
        "per_request_predicted_tokens_per_s": [r["predicted_per_second"] for r in rows],
        "per_request_tpot_mean_ms": per_req_tpot,
        "per_request_tpot_mean_ms_p50": statistics.median(per_req_tpot) if per_req_tpot else None,
        "offered": off,
        "accepted": acc,
        "acceptance_rate": acc / off if off else None,
        "accepted_per_round": acc / rounds if rounds > 0 else None,
        "rounds_from_tokens": rounds,
        "cache_reset": reset,
        "batches_reported": {k: v for k, v in (mb.get("values", {}) or {}).items() if k == "flare_max_concurrency"},
        "metrics_window": {"before_saved": mb.get("saved_as"), "after_saved": ma.get("saved_as")},
        "inter_token_latency": histogram_delta_summary(delta, "flare_inter_token_latency_seconds"),
        "time_per_output_token": histogram_delta_summary(delta, "flare_time_per_output_token_seconds"),
        "metrics_delta_summary": {
            "speculative_rounds_delta": sum(v for k, v in delta.items() if k.startswith("flare_speculative_rounds_total{")),
            "speculative_gpu_ns_delta": sum(v for k, v in delta.items() if k.startswith("flare_speculative_gpu_nanoseconds_total{")),
            "scheduler_execution_ns_delta": sum(v for k, v in delta.items() if k.startswith("flare_scheduler_execution_nanoseconds_total")),
            "replay_gpu_ns_delta": delta.get("flare_replay_gpu_nanoseconds_total"),
            "generated_tokens_delta": delta.get("flare_generated_tokens_total"),
        },
        "requests": rows,
    }
    return out, delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrencies", default="1,2,4,8,16")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    outpath = Path(args.out)
    doc = {
        "variant": args.variant,
        "question": "Q4",
        "protocol": {
            "max_tokens": 512,
            "seed": SEED,
            "temperature_requested": 0.0,
            "sampling_note": "current core declares no sampling ranges; temperature/top_p/top_k/min_p are fixed at core defaults (temperature 1.0, min_p 0.005). Seed is request-controlled.",
            "concurrencies": [int(x) for x in args.concurrencies.split(",")],
            "rounds": args.rounds,
            "cache_reset": "before every wave",
            "prompts": "unique per concurrency/lane/round, matching scripts/nemochonk_bench.py",
        },
        "started_utc": iso_now(),
        "waves": [],
    }
    health = get_json("/health")
    doc["health"] = health
    doc["models"] = get_json("/v1/models")
    warm = chat("Reply with exactly: VALIDATION_WARMUP_OK", max_tokens=32, seed=SEED)
    doc["warmup"] = {"http": warm["http"], "wall_s": warm["wall_s"],
                     "usage": warm["response"].get("usage") if isinstance(warm["response"], dict) else None}
    cache_reset()
    time.sleep(0.5)
    save_json(outpath, doc)
    for c in [int(x) for x in args.concurrencies.split(",")]:
        for r in range(args.rounds):
            w, delta = wave(c, r, args.variant)
            doc["waves"].append(w)
            save_json(outpath, doc)
            print(args.variant, f"C{c}", f"r{r}",
                  f"agg={w['aggregate_wall_tokens_per_s']:.1f}",
                  f"acc={w['acceptance_rate']:.3f}",
                  f"acc/round={w['accepted_per_round']:.3f}",
                  f"ok={all(x == 200 for x in w['http'])}",
                  flush=True)
            time.sleep(0.5)
    doc["finished_utc"] = iso_now()
    save_json(outpath, doc)


if __name__ == "__main__":
    main()
