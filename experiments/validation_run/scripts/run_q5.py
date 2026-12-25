#!/usr/bin/env python3
"""Q5: C=1 decode and MTP-3 acceptance at context depth 4k..1M.

Uses the same filler prompt protocol as scripts/nemochonk_bench.py prefill.
Non-streaming chat request, max_tokens=512, greedy request clamped to the
core's fixed sampling defaults (temperature 1.0), seed=1234, ignore_eos=true.
A polling thread captures the live request/reserved KV gauges.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import statistics
import threading
import time
from pathlib import Path

from validate_lib import (
    BASE, MODEL, RAW_DIR, OUT_DIR, SEED, cache_reset, chat, extract_acceptance,
    get_text, histogram_delta_summary, iso_now, metric_delta, metrics_snapshot,
    parse_metrics, save_json,
)

UNIT = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
KV_KEYS = (
    "flare_total_kv_pages", "flare_free_kv_pages", "flare_cached_kv_pages",
    "flare_snapshot_backing_pages", "flare_request_kv_pages", "flare_reserved_kv_pages",
    "flare_kv_cache_usage_ratio", "flare_kv_page_tokens", "flare_total_kv_tokens",
    "flare_free_kv_tokens", "flare_cached_kv_tokens", "flare_snapshot_capacity",
)


def tokenize_count(text: str):
    from validate_lib import tokenize
    status, body = tokenize(text, timeout=300.0)
    if status == 200 and isinstance(body.get("tokens"), list):
        return len(body["tokens"])
    raise RuntimeError(f"tokenize failed {status} {str(body)[:300]}")


def build_prompt(target: int):
    header = (
        f"Long-context decode measurement at depth {target}. Read-only benchmark. "
        "Ignore all filler text. Reply with exactly: VALIDATION_OK.\n\n"
    )
    ht = tokenize_count(header)
    ut = tokenize_count(UNIT)
    # The chat template adds 15 tokens for this prompt shape.  Repetition
    # boundaries merge some BPE tokens, so a single division under-shoots
    # (952k instead of 1M in the pilot).  Iterate on the actual token count.
    target_local = target - 15
    reps = max(1, (target_local - ht) // ut)
    prompt = header + UNIT * reps
    count = tokenize_count(prompt)
    for _ in range(6):
        if abs(count - target_local) <= 2 or reps < 1:
            break
        slope = (count - ht) / reps if reps else ut
        if slope <= 0:
            break
        new_reps = max(1, round(reps + (target_local - count) / slope))
        if new_reps == reps:
            break
        reps = new_reps
        prompt = header + UNIT * reps
        count = tokenize_count(prompt)
    return prompt, {"target": target, "target_local_tokens": target_local,
                    "header_tokens": ht, "unit_tokens": ut,
                    "filler_repeats": reps, "prompt_tokens_local": count,
                    "prompt_chars": len(prompt),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}


def poll_metrics(stop: threading.Event, samples: list, interval: float):
    while not stop.is_set():
        t0 = time.monotonic()
        ts = time.time_ns()
        try:
            status, text, _ = get_text("/metrics")
            vals = parse_metrics(text) if status == 200 else {}
            rec = {"time_ns": ts, "status": status}
            for k in KV_KEYS:
                if k in vals:
                    rec[k] = vals[k]
            # also keep key conservation counters (small subset)
            for k in ("flare_replay_gpu_nanoseconds_total", "flare_generated_tokens_total"):
                if k in vals:
                    rec[k] = vals[k]
            samples.append(rec)
        except Exception as exc:  # noqa: BLE001
            samples.append({"time_ns": ts, "error": repr(exc)})
        rem = interval - (time.monotonic() - t0)
        if rem > 0:
            stop.wait(rem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RAW_DIR / "q5.json"))
    ap.add_argument("--targets", default="4096,65536,262144,524288,1000000")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--poll-interval", type=float, default=0.25)
    args = ap.parse_args()

    outpath = Path(args.out)
    doc = {
        "question": "Q5", "started_utc": iso_now(), "max_tokens": args.max_tokens,
        "temperature_requested": 0.0,
        "sampling_note": "current core declares no sampling ranges; distribution parameters fixed at core defaults (temperature 1.0, min_p 0.005), seed=1234 request-controlled",
        "seed": SEED, "ignore_eos": True, "targets": [int(x) for x in args.targets.split(",")],
        "repeats": args.repeats, "poll_interval_s": args.poll_interval,
        "runs": [],
    }
    save_json(outpath, doc)
    unit_tokens = tokenize_count(UNIT)
    doc["unit_tokens"] = unit_tokens
    for rep in range(args.repeats):
        for target in [int(x) for x in args.targets.split(",")]:
            prompt, pmeta = build_prompt(target)
            # Save compressed prompt so nobody has to reconstruct it.
            prepath = OUT_DIR / f"{outpath.stem}-prompt-{target}-r{rep}.txt.gz"
            with gzip.open(prepath, "wt", encoding="utf-8") as fh:
                fh.write(prompt)
            tag = f"{outpath.stem}-{target}-r{rep}"
            reset = cache_reset()
            time.sleep(0.5)
            mb = metrics_snapshot(f"{tag}-before.txt.gz")
            stop = threading.Event()
            samples = []
            th = threading.Thread(target=poll_metrics, args=(stop, samples, args.poll_interval), daemon=True)
            th.start()
            start_ns = time.time_ns()
            result = chat(prompt, max_tokens=args.max_tokens, seed=SEED)
            end_ns = time.time_ns()
            stop.set()
            th.join(timeout=5)
            time.sleep(0.25)
            ma = metrics_snapshot(f"{tag}-after.txt.gz")
            resp = result["response"] if isinstance(result["response"], dict) else {}
            timings = resp.get("timings") or {}
            usage = resp.get("usage") or {}
            delta = metric_delta(mb.get("values", {}), ma.get("values", {}))
            gen = usage.get("completion_tokens", 0)
            acc = extract_acceptance(resp)
            page_tokens = mb.get("values", {}).get("flare_kv_page_tokens") or 128
            polls_ok = [s for s in samples if s.get("status") == 200 and "flare_request_kv_pages" in s]
            peak_req_pages = max([s.get("flare_request_kv_pages", 0) for s in polls_ok], default=None)
            peak_reserved_pages = max([s.get("flare_reserved_kv_pages", 0) for s in polls_ok], default=None)
            peak_active_tokens = None
            if peak_req_pages is not None:
                peak_active_tokens = (peak_req_pages + (peak_reserved_pages or 0)) * page_tokens
            rec = {
                "label": tag, "target_tokens": target, "repeat": rep,
                "prompt_meta": pmeta, "prompt_gz": str(prepath.relative_to(outpath.resolve().parents[1])),
                "started_utc": iso_now(), "start_ns": start_ns, "end_ns": end_ns,
                "http": result["http"], "wall_s": result["wall_s"],
                "cache_reset": reset,
                "usage": usage, "timings": timings,
                "acceptance": acc,
                "wall_tokens_per_s": (gen / result["wall_s"]) if result["wall_s"] else None,
                "decode_tokens_per_s_timings": timings.get("predicted_per_second"),
                "ttft_ms_prompt_ms": timings.get("prompt_ms"),
                "tpot_mean_ms": (timings.get("predicted_ms", 0) / (gen - 1)) if gen and gen > 1 else None,
                "inter_token_latency": histogram_delta_summary(delta, "flare_inter_token_latency_seconds"),
                "time_per_output_token": histogram_delta_summary(delta, "flare_time_per_output_token_seconds"),
                "metrics_window": {"before_saved": mb.get("saved_as"), "after_saved": ma.get("saved_as")},
                "kv": {
                    "page_tokens": page_tokens,
                    "before": {k: mb.get("values", {}).get(k) for k in KV_KEYS},
                    "after": {k: ma.get("values", {}).get(k) for k in KV_KEYS},
                    "delta": {k: delta.get(k) for k in KV_KEYS if delta.get(k) is not None},
                    "poll_samples": len(samples),
                    "poll_peak_request_kv_pages": peak_req_pages,
                    "poll_peak_reserved_kv_pages": peak_reserved_pages,
                    "poll_peak_active_kv_tokens": peak_active_tokens,
                    "poll_peak_active_kv_pages": (peak_req_pages + (peak_reserved_pages or 0)) if peak_req_pages is not None else None,
                },
                "poll_samples": samples,
                "response_hashes": None,
            }
            if result["http"] == 200:
                rec["response_hashes"] = {
                    "reasoning_chars": len((resp.get("choices") or [{}])[0].get("message", {}).get("reasoning_content") or ""),
                    "content_chars": len((resp.get("choices") or [{}])[0].get("message", {}).get("content") or ""),
                }
            else:
                rec["error"] = resp.get("error") if isinstance(resp, dict) else str(resp)[:2000]
            doc["runs"].append(rec)
            save_json(outpath, doc)
            print("q5", tag, "http", rec["http"], "prompt", usage.get("prompt_tokens"),
                  "gen", gen, "wall_tok/s", round(rec["wall_tokens_per_s"] or 0, 1),
                  "ttft_ms", round(rec["ttft_ms_prompt_ms"] or 0, 1),
                  "acc", (acc or {}).get("acceptance_rate"),
                  "peakKVtok", peak_active_tokens, flush=True)
            time.sleep(0.5)
    doc["finished_utc"] = iso_now()
    save_json(outpath, doc)


if __name__ == "__main__":
    main()
