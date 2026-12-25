#!/usr/bin/env python3
"""Deterministic NemoChonk Hyperflare benchmark for TP2 anna/luna.

Measures decode waves at C1/C2/C4/C8 and prefill at selected prompt lengths.
Prompts are deterministic and avoid time-based tokens; unique lane/round labels
prevent intra-run prefix-cache reuse. Prompts for different prefill sizes start
with different headers so shorter measurements are not prefixes of longer ones.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.error
import urllib.request


def post(base: str, path: str, payload: dict, timeout: float = 3600.0):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
            return resp.status, body, time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", "replace")[:4000]}, time.perf_counter() - started


def get(base: str, path: str, timeout: float = 60.0):
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(base + path, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:4000], time.perf_counter() - started
    except Exception as exc:
        return 0, repr(exc), time.perf_counter() - started


class Client:
    def __init__(self, base: str, model: str):
        self.base, self.model = base, model

    def reset_cache(self):
        try:
            return post(self.base, "/v1/cache/reset", {})
        except Exception as exc:
            return 0, {"error": repr(exc)}, 0.0

    def chat(self, prompt: str, max_tokens: int, *, timeout: float = 3600.0):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": False,
        }
        status, body, wall = post(self.base, "/v1/chat/completions", payload, timeout)
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {
            "http": status,
            "wall_s": wall,
            "finish_reason": choice.get("finish_reason"),
            "content": msg.get("content"),
            "reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
            "usage": body.get("usage"),
            "timings": body.get("timings"),
            "error": body.get("error"),
        }

    def prompt_tokens(self, text: str) -> int:
        status, body, _ = post(self.base, "/tokenize", {"prompt": text, "add_special_tokens": False}, 120)
        if status == 200 and isinstance(body, dict) and isinstance(body.get("tokens"), list):
            return len(body["tokens"])
        # Fallback estimate (only for calibration if /tokenize is unavailable).
        return max(1, len(text) // 4)


def decode_wave(client: Client, c: int, rno: int, max_tokens: int):
    barrier = threading.Barrier(c)

    def one(i):
        prompt = (
            f"Decode benchmark fixed prompt. Concurrency {c}, lane {i}, round {rno}. "
            "Explain in plain English how an operating system scheduler shares CPU time "
            "between several runnable threads. Be concise and end with one complete sentence."
        )
        barrier.wait()
        return client.chat(prompt, max_tokens)

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        recs = list(pool.map(one, range(c)))
    wall = time.monotonic() - started
    comp = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in recs)
    prompts = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in recs)
    dn = sum((r.get("timings") or {}).get("draft_n", 0) or 0 for r in recs)
    da = sum((r.get("timings") or {}).get("draft_n_accepted", 0) or 0 for r in recs)
    pps = [
        (r.get("timings") or {}).get("predicted_per_second", 0)
        for r in recs
        if r.get("timings")
    ]
    return {
        "concurrency": c,
        "round": rno,
        "requested_max_tokens": max_tokens,
        "wall_s": wall,
        "wall_completion_tokens_per_s": comp / wall if wall else None,
        "completion_tokens_total": comp,
        "prompt_tokens_total": prompts,
        "draft_n": dn,
        "draft_n_accepted": da,
        "draft_accept_rate": da / dn if dn else None,
        "predicted_tokens_per_s": pps,
        "mean_predicted_tokens_per_s": statistics.mean(pps) if pps else None,
        "finish_reasons": [r.get("finish_reason") for r in recs],
        "http": [r.get("http") for r in recs],
        "errors": [r.get("error") for r in recs if r.get("error")],
        "timings": [r.get("timings") for r in recs],
        "usage": [r.get("usage") for r in recs],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://100.64.0.7:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("all", "decode", "prefill"), default="all")
    parser.add_argument("--concurrencies", default="1,2,4,8")
    parser.add_argument("--decode-rounds", type=int, default=2)
    parser.add_argument("--decode-tokens", type=int, default=512)
    parser.add_argument("--prefill-targets", default="1024,8192,32768,131072,262144,524288,1000000")
    parser.add_argument("--prefill-tokens", type=int, default=64)
    args = parser.parse_args()

    client = Client(args.base.rstrip("/"), args.model)
    health_status, health_body, _ = get(client.base, "/health")
    models_status, models_body, _ = get(client.base, "/v1/models")
    metrics_before_status, metrics_before, _ = get(client.base, "/metrics")
    result = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base": client.base,
        "model": client.model,
        "health": {"status": health_status, "body": health_body[:500]},
        "models": {"status": models_status, "body": models_body},
        "metrics_before_status": metrics_before_status,
        "metrics_before_excerpt": metrics_before[:20000],
    }
    print("health", health_status, health_body[:200], flush=True)
    print("models", models_status, models_body[:1000], flush=True)
    reset_status, reset_body, _ = client.reset_cache()
    result["cache_reset"] = {"status": reset_status, "body": reset_body}

    warm = client.chat("Reply with exactly: BENCH_WARMUP_OK", 32)
    result["warmup"] = warm
    print("warmup", json.dumps({k: warm.get(k) for k in ("http", "wall_s", "usage", "timings", "error")})[:2500], flush=True)
    reset_status, reset_body, _ = client.reset_cache()
    result["cache_reset_after_warmup"] = {"status": reset_status, "body": reset_body}

    if args.mode in ("all", "decode"):
        decode = {}
        for c in [int(x) for x in args.concurrencies.split(",")]:
            rows = []
            for rno in range(args.decode_rounds):
                row = decode_wave(client, c, rno, args.decode_tokens)
                rows.append(row)
                print("decode", json.dumps({
                    k: row[k] for k in (
                        "concurrency", "round", "wall_s", "wall_completion_tokens_per_s",
                        "completion_tokens_total", "mean_predicted_tokens_per_s",
                        "draft_n", "draft_n_accepted", "draft_accept_rate", "http", "errors",
                    )
                }), flush=True)
                time.sleep(0.2)
            decode[str(c)] = rows
        result["decode"] = decode

    if args.mode in ("all", "prefill"):
        unit = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
        unit_tokens = client.prompt_tokens(unit)
        result["prefill"] = []
        result["prefill_unit_tokens"] = unit_tokens
        print("tokenize_unit_tokens", unit_tokens, flush=True)
        for target in [int(x) for x in args.prefill_targets.split(",")]:
            # Unique first token at the start avoids prefix-cache reuse from any prior length.
            header = (
                f"Prefill measurement {target}. Read-only benchmark. Ignore all filler text. "
                "Reply with exactly: PREFILL_BENCH_OK.\n\n"
            )
            header_tokens = client.prompt_tokens(header)
            remaining = max(1, target - header_tokens - 12)
            reps = max(1, remaining // unit_tokens)
            prompt = header + unit * reps
            prompt_tokens = client.prompt_tokens(prompt)
            reset_status, reset_body, _ = client.reset_cache()
            row = client.chat(prompt, args.prefill_tokens)
            timings = row.get("timings") or {}
            usage = row.get("usage") or {}
            record = {
                "target_tokens": target,
                "actual_prompt_tokens": usage.get("prompt_tokens", prompt_tokens),
                "prompt_tokens_local": prompt_tokens,
                "filler_repeats": reps,
                "prompt_ms": timings.get("prompt_ms"),
                "prompt_tokens_per_s": timings.get("prompt_per_second"),
                "wall_s": row.get("wall_s"),
                "http": row.get("http"),
                "cache_n": timings.get("cache_n"),
                "usage": usage,
                "timings": timings,
                "finish_reason": row.get("finish_reason"),
                "error": row.get("error"),
                "cache_reset_status": reset_status,
            }
            result["prefill"].append(record)
            print("prefill", json.dumps({
                k: record[k] for k in (
                    "target_tokens", "actual_prompt_tokens", "prompt_ms",
                    "prompt_tokens_per_s", "wall_s", "cache_n", "http", "error",
                )
            }), flush=True)
            time.sleep(0.2)
        client.reset_cache()

    metrics_after_status, metrics_after, _ = get(client.base, "/metrics")
    result["metrics_after_status"] = metrics_after_status
    result["metrics_after_excerpt"] = metrics_after[:40000]
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    summary = {
        "out": args.out,
        "decode_wall_tok_s": {
            c: [round(r["wall_completion_tokens_per_s"], 3) if r["wall_completion_tokens_per_s"] else None for r in rows]
            for c, rows in (result.get("decode") or {}).items()
        },
        "decode_mean_pred_tok_s": {
            c: [round(r["mean_predicted_tokens_per_s"], 3) if r["mean_predicted_tokens_per_s"] else None for r in rows]
            for c, rows in (result.get("decode") or {}).items()
        },
        "prefill_prompt_tok_s": [
            (r["target_tokens"], round(r["prompt_tokens_per_s"], 1) if r.get("prompt_tokens_per_s") else None)
            for r in result.get("prefill", [])
        ],
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    print("RESULT_FILE " + args.out, flush=True)


if __name__ == "__main__":
    main()
