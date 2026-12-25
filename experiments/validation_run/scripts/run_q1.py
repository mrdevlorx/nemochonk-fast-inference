#!/usr/bin/env python3
"""Q1: C1 variance mechanism, acceptance/entropy sweep, step-time tails.

Run from the repository on the Mac while Core 0036 (dual NVFP4) is serving.
Writes raw JSON under experiments/validation_run/raw/ and metrics snapshots
under experiments/validation_run/metrics/.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from validate_lib import (
    RAW_DIR, get_json, save_json, run_record, hash_output, chat,
    cache_reset, metrics_snapshot, parse_metrics, metric_delta,
    histogram_delta_summary, iso_now, MODEL, SEED,
)

Q1A_PROMPT = (
    "Decode benchmark fixed prompt. Concurrency 1, lane 0, round 0. "
    "Explain in plain English how an operating system scheduler shares CPU time "
    "between several runnable threads. Be concise and end with one complete sentence."
)

PROMPTS = {
    "code_boilerplate": [
        ("p01", "Write a Python function named is_prime(n) that returns True if n is prime and False otherwise. Use trial division. Output only the function."),
        ("p02", "List the integers from 1 to 60 separated by commas. Do not add any other text."),
        ("p03", "Write a complete HTML page skeleton with a title, a header and a paragraph. Use the standard HTML5 tags."),
        ("p04", "Print the seven times table from 1 to 10, one equation per line. Use the format '7 x 1 = 7'."),
    ],
    "standard_prose": [
        ("p05", "Explain in plain English how an operating system scheduler shares CPU time between several runnable threads. Be concise and end with one complete sentence."),
        ("p06", "Describe how rain forms in three short paragraphs."),
        ("p07", "Write a short scene about a lighthouse keeper who finds a letter in a bottle."),
        ("p08", "Explain the difference between TCP and UDP in two paragraphs."),
    ],
    "high_entropy_math_json": [
        ("p09", "Compute 17^19 mod 1009 step by step."),
        ("p10", "Generate a JSON array of 12 fictional users. Each object needs a unique random-looking name, an age between 21 and 64, and a score with two decimal places. No commentary."),
        ("p11", "A bag contains 7 red, 5 blue and 3 green marbles. Draw 4 without replacement. Compute the exact probability that exactly two are red, showing each step."),
        ("p12", "Invent a 32-character passphrase using random words, punctuation and digits. Then explain one way an attacker might guess it."),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("q1a", "q1b", "all"), default="all")
    ap.add_argument("--q1a-runs", type=int, default=10)
    ap.add_argument("--q1b-rounds", type=int, default=2)
    args = ap.parse_args()

    status, models = get_json("/v1/models")
    status_h, health = get_json("/health")
    state = {
        "started_utc": iso_now(),
        "model": MODEL,
        "seed": SEED,
        "health": {"status": status_h, "body": health},
        "models": {"status": status, "body": models},
    }
    save_json(RAW_DIR / "q1_server_state.json", state)

    # One short warmup request; then clear prefix cache.
    warm = chat("Reply with exactly: VALIDATION_WARMUP_OK", max_tokens=32)
    save_json(RAW_DIR / "q1_warmup.json", warm)
    print("warmup", warm["http"], round(warm["wall_s"], 2), flush=True)
    cache_reset()
    time.sleep(0.5)

    if args.phase in ("q1a", "all"):
        out = {
            "question": "Q1A",
            "description": "10 consecutive greedy generations, exact same prompt, seed=1234, max_tokens=512, ignore_eos=true, cache reset before each run.",
            "prompt": Q1A_PROMPT,
            "max_tokens": 512,
            "temperature": 0.0,
            "seed": SEED,
            "runs": [],
        }
        path = RAW_DIR / "q1a.json"
        for i in range(args.q1a_runs):
            rec = run_record(f"q1a-{i:02d}", Q1A_PROMPT, max_tokens=512,
                             logprobs=False, save_metrics=True, seed=SEED)
            out["runs"].append(rec)
            save_json(path, out)
            print("q1a", i, rec["http"], f"{rec.get('wall_tokens_per_s', 0):.2f}",
                  rec.get("acceptance"), flush=True)
            time.sleep(0.5)
        out["finished_utc"] = iso_now()
        save_json(path, out)
        tps = [r["wall_tokens_per_s"] for r in out["runs"] if r.get("wall_tokens_per_s")]
        print("Q1A summary", statistics.fmean(tps), min(tps), max(tps), flush=True)

    if args.phase in ("q1b", "all"):
        prompt_rows = []
        for bucket, entries in PROMPTS.items():
            for pid, text in entries:
                prompt_rows.append({"id": pid, "bucket": bucket, "prompt": text})
        out = {
            "question": "Q1B",
            "description": "3 prompt buckets x 4 prompts x repeated, greedy seed=1234, max_tokens=512, ignore_eos=true, top_logprobs=10 for entropy proxy.",
            "max_tokens": 512,
            "temperature": 0.0,
            "seed": SEED,
            "prompts": prompt_rows,
            "runs": [],
        }
        path = RAW_DIR / "q1b.json"
        # deterministic interleaving so each bucket is spread over time
        order = list(range(len(prompt_rows)))
        rng = random.Random(20261225)
        for r in range(args.q1b_rounds):
            rng.shuffle(order)
            for idx in order:
                p = prompt_rows[idx]
                label = f"q1b-{p['id']}-r{r}"
                rec = run_record(label, p["prompt"], max_tokens=512,
                                 logprobs=True, top_logprobs=10,
                                 save_metrics=False, seed=SEED)
                rec["prompt_id"] = p["id"]
                rec["bucket"] = p["bucket"]
                rec["round"] = r
                out["runs"].append(rec)
                save_json(path, out)
                acc = rec.get("acceptance") or {}
                print("q1b", label, rec["http"],
                      f"{rec.get('wall_tokens_per_s', 0):.2f}",
                      f"acc={acc.get('acceptance_rate', 0):.3f}",
                      f"ent={((rec.get('logprob_summary') or {}).get('mean_topk_entropy_nats'))}",
                      flush=True)
                time.sleep(0.4)
        out["finished_utc"] = iso_now()
        save_json(path, out)

    print("done", iso_now())


if __name__ == "__main__":
    main()
