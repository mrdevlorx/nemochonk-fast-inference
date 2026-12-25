#!/usr/bin/env python3
"""Q1C: per-step token timestamps for ten identical-prompt C=1 generations.

return_token_timestamps + return_token_ids (API) expose the scheduler completion
timestamp of every generated token. Tokens emitted by one speculative step form
a microsecond-spaced cluster; gaps between steps are milliseconds. We group by
a 1 ms threshold and compute exact per-step intervals and tokens/step.
AllReduce latency itself is not exposed by this release; see REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from validate_lib import (
    RAW_DIR, SEED, cache_reset, chat, chat_payload, iso_now, metric_delta,
    metrics_snapshot, post_json, save_json, histogram_delta_summary,
)

PROMPT = (
    "Decode benchmark fixed prompt. Concurrency 1, lane 0, round 0. "
    "Explain in plain English how an operating system scheduler shares CPU time "
    "between several runnable threads. Be concise and end with one complete sentence."
)


def decode_json(raw):
    try:
        return json.loads(raw)
    except Exception:
        return {"_raw": raw.decode("utf-8", "replace")[:2000]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--gap-ns", type=int, default=1_000_000)
    args = ap.parse_args()
    out = {"question": "Q1C", "prompt": PROMPT, "seed": SEED, "runs": [],
           "gap_threshold_ns": args.gap_ns, "started_utc": iso_now()}
    path = RAW_DIR / "q1c_timestamps.json"
    w = chat("Reply with exactly: VALIDATION_WARMUP_OK", max_tokens=32, seed=SEED)
    out["warmup"] = {"http": w["http"], "wall_s": w["wall_s"]}
    cache_reset()
    time.sleep(0.4)
    for i in range(args.runs):
        cache_reset()
        time.sleep(0.15)
        mb = metrics_snapshot(f"q1c-run{i:02d}-before.txt.gz")
        payload = chat_payload(PROMPT, max_tokens=512, seed=SEED)
        payload["return_token_ids"] = True
        payload["return_token_timestamps"] = True
        started = iso_now()
        status, raw, wall = post_json("/v1/chat/completions", payload, timeout=1800)
        body = decode_json(raw)
        ended = iso_now()
        time.sleep(0.2)
        ma = metrics_snapshot(f"q1c-run{i:02d}-after.txt.gz")
        delta = metric_delta(mb.get("values", {}), ma.get("values", {}))
        ch = ((body.get("choices") or [{}])[0] if isinstance(body, dict) else {})
        tids = ch.get("token_ids") or []
        ts = ch.get("token_timestamps_ns") or []
        groups = []
        if ts:
            cur = [0]
            for j in range(1, len(ts)):
                if ts[j] - ts[j - 1] > args.gap_ns:
                    groups.append(cur)
                    cur = [j]
                else:
                    cur.append(j)
            groups.append(cur)
        group_starts = [ts[g[0]] for g in groups] if groups else []
        gaps_ms = [(group_starts[j] - group_starts[j - 1]) / 1e6 for j in range(1, len(group_starts))]
        tokens_per_step = [len(g) for g in groups]
        timings = body.get("timings") if isinstance(body, dict) else None
        acc = None
        if isinstance(timings, dict):
            offered = timings.get("draft_n") or 0
            accepted = timings.get("draft_n_accepted") or 0
            gen = (body.get("usage") or {}).get("completion_tokens") or 0
            acc = {"offered": offered, "accepted": accepted,
                   "acceptance_rate": accepted / offered if offered else None,
                   "rounds_from_tokens": gen - accepted}
        rec = {
            "run": i, "started_utc": started, "ended_utc": ended,
            "http": status, "wall_s": wall, "usage": body.get("usage"),
            "timings": timings, "acceptance": acc,
            "n_tokens": len(tids), "n_groups": len(groups),
            "tokens_per_step": tokens_per_step,
            "step_gaps_ms": gaps_ms,
            "step_gap_summary": {
                "n": len(gaps_ms),
                "mean": statistics.fmean(gaps_ms) if gaps_ms else None,
                "p50_pop": (statistics.median(gaps_ms) if gaps_ms else None),
                "min": min(gaps_ms) if gaps_ms else None,
                "max": max(gaps_ms) if gaps_ms else None,
                "stdev": statistics.stdev(gaps_ms) if len(gaps_ms) > 1 else None,
            },
            "inter_token_latency": histogram_delta_summary(delta, "flare_inter_token_latency_seconds"),
            "metrics_window": {"before_saved": mb.get("saved_as"), "after_saved": ma.get("saved_as")},
            "timestamps_ns": ts,
            "token_ids": tids,
            "performance": body.get("performance") if isinstance(body, dict) else None,
        }
        out["runs"].append(rec)
        save_json(path, out)
        print("q1c", i, status, "gen", rec["n_tokens"], "groups", rec["n_groups"],
              "gapmean", rec["step_gap_summary"]["mean"],
              "maxgap", rec["step_gap_summary"]["max"],
              f"tok/s={rec['n_tokens']/wall:.1f}", flush=True)
        time.sleep(0.4)
    out["finished_utc"] = iso_now()
    save_json(path, out)


if __name__ == "__main__":
    main()
