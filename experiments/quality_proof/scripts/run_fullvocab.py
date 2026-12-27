#!/usr/bin/env python3
"""Capture full 262,144-token next-token distributions via logprob_token_ids.

The API caps explicit token-ID logprobs at 128 per request. We issue all 2048
128-ID chunks for the same prefix. After the first request the prefix is cached;
the remaining requests restore the identical KV state and return raw target
logprobs. The result is reconstructed into a dense logprob vector and
normalised before KL calculation (raw sum-exp is recorded).

Saves compressed float32 arrays (positions x vocabulary) and per-position
audit metadata. No sampling probabilities are used: logprobs are pre-filter.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path

import numpy as np

from quality_lib import RUN, get_model_id, post_json, reset_cache, save_json, iso_now, logprob_map

VOCAB = 262144
CHUNK = 128


def fetch_chunk(model_id, prefix, ids):
    payload = {
        "model": model_id, "prompt": prefix, "max_tokens": 1,
        "temperature": 1.0, "seed": 1234, "ignore_eos": True,
        "logprobs": 0, "return_tokens_as_token_ids": True,
        "logprob_token_ids": ids,
    }
    status, body, wall = post_json("/v1/completions", payload, timeout=1800, retries=4)
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"chunk failed HTTP {status}: {str(body)[:300]}")
    ch = body["choices"][0]
    lm = logprob_map((ch.get("logprobs") or {}).get("top_logprobs", [{}])[0])
    missing = [i for i in ids if i not in lm]
    if missing:
        raise RuntimeError(f"chunk missing IDs {missing[:5]} (n={len(missing)}); got {len(lm)}")
    vals = np.array([lm[i] for i in ids], dtype=np.float32)
    timings = body.get("timings") or {}
    return ids[0], vals, timings.get("cache_n"), wall


def capture_position(pos, model_id, concurrency):
    prefix = pos["prefix_ids"]
    t0 = time.perf_counter()
    chunks = [list(range(start, min(start + CHUNK, VOCAB))) for start in range(0, VOCAB, CHUNK)]
    # Warm the prefix cache with the first chunk before fan-out.
    first_start, first_vals, first_cache, first_wall = fetch_chunk(model_id, prefix, chunks[0])
    out = np.empty(VOCAB, dtype=np.float32)
    out[first_start:first_start + len(chunks[0])] = first_vals
    caches = [first_cache]
    walls = [first_wall]
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(fetch_chunk, model_id, prefix, ch): ch for ch in chunks[1:]}
        for fut in concurrent.futures.as_completed(futs):
            try:
                start, vals, cache_n, wall = fut.result()
            except Exception as exc:
                errors += 1
                raise
            ch = futs[fut]
            out[start:start + len(ch)] = vals
            caches.append(cache_n)
            walls.append(wall)
    if not np.isfinite(out).all():
        raise RuntimeError(f"non-finite logprobs in {pos['position_id']}")
    mx = float(out.max())
    logsumexp_raw = mx + math.log(float(np.exp(out.astype(np.float64) - mx).sum()))
    # normalised logprobs (float32) for downstream KL; no clipping except sentinel handling
    norm = out.astype(np.float64) - logsumexp_raw
    elapsed = time.perf_counter() - t0
    meta = {
        "position_id": pos["position_id"], "domain": pos["domain"],
        "target_offset": pos["target_offset"], "prefix_len": pos["prefix_len"],
        "target_token_id": pos["target_token_id"],
        "raw_logsumexp": logsumexp_raw,
        "raw_sum_exp_ln": logsumexp_raw,  # math.log(sum(exp(logp))) -- should be ~0
        "chunks": len(chunks), "errors": errors,
        "cache_n_min": min(caches) if caches else None,
        "cache_n_max": max(caches) if caches else None,
        "cache_hit_all_after_first": all((c is None or c == len(prefix)) for c in caches[1:]),
        "wall_s": elapsed,
        "max_chunk_wall_s": max(walls),
    }
    return norm.astype(np.float32), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--positions", type=int, default=0, help="0 = all configured positions")
    args = ap.parse_args()
    positions = json.load(open(RUN / "data/kl_positions.json"))["positions"]
    if args.positions:
        positions = positions[:args.positions]
    model_id = args.model or get_model_id()
    out_npz = RUN / "kl" / f"fullvocab_{args.variant}.npz"
    out_json = RUN / "kl" / f"fullvocab_{args.variant}.json"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    logp = np.empty((len(positions), VOCAB), dtype=np.float32)
    metas = []
    meta = {
        "schema_version": 1, "variant": args.variant, "model_id": model_id,
        "started_utc": iso_now(), "vocab": VOCAB, "positions": positions,
        "protocol": {
            "endpoint": "/v1/completions", "method": "all 2048 explicit 128-token-ID logprob chunks per prefix, prefix cache warm, max_tokens=1, raw pre-sampling target logprobs",
            "normalisation": "per-position per-model log-softmax from dense raw logprobs; raw logsumexp and cache hits stored",
            "chunk_query_examples": "positions in data/kl_positions.json; prefix IDs stored there",
        },
        "position_meta": metas,
    }
    save_json(out_json, meta)
    for i, pos in enumerate(positions):
        t0 = time.perf_counter()
        vec, m = capture_position(pos, model_id, args.concurrency)
        logp[i] = vec
        metas.append(m)
        np.savez_compressed(out_npz, logprobs=logp[:i + 1])
        meta["finished_utc"] = iso_now()
        save_json(out_json, meta)
        print(i + 1, "/", len(positions), pos["position_id"], "wall", round(time.perf_counter() - t0, 1),
              "raw_logsumexp", round(m["raw_logsumexp"], 6), "cachehit", m["cache_hit_all_after_first"], flush=True)
        # Leave a little idle time for other clients / metrics scrape.
        time.sleep(0.2)
    np.savez_compressed(out_npz, logprobs=logp)
    meta["finished_utc"] = iso_now()
    save_json(out_json, meta)
    print("saved", out_npz, out_npz.stat().st_size)


if __name__ == "__main__":
    main()
