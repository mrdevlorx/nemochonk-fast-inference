#!/usr/bin/env python3
"""Shared helpers for the NemoChonk validation-run experiments.

Stdlib only. The harness talks to the live TP=2 endpoint from the Mac.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
RUN_DIR = HERE.parents[1]
RAW_DIR = RUN_DIR / "raw"
METRICS_DIR = RUN_DIR / "metrics"
OUT_DIR = RUN_DIR / "outputs"
TELEMETRY_DIR = RUN_DIR / "telemetry"
for _d in (RAW_DIR, METRICS_DIR, OUT_DIR, TELEMETRY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BASE = "http://100.64.0.7:8000"
MODEL = "elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark"
SEED = 1234


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _request(method: str, url: str, payload=None, timeout: float = 3600.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, body, time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), time.perf_counter() - started


def get_json(path: str, timeout: float = 60.0):
    status, body, _ = _request("GET", BASE + path, None, timeout)
    try:
        parsed = json.loads(body)
    except Exception:
        parsed = {"_raw": body.decode("utf-8", "replace")[:4000]}
    return status, parsed


def get_text(path: str, timeout: float = 60.0):
    status, body, wall = _request("GET", BASE + path, None, timeout)
    return status, body.decode("utf-8", "replace"), wall


def post_json(path: str, payload: dict, timeout: float = 3600.0):
    return _request("POST", BASE + path, payload, timeout)


def cache_reset():
    status, body, wall = post_json("/v1/cache/reset", {}, timeout=120)
    try:
        parsed = json.loads(body)
    except Exception:
        parsed = body.decode("utf-8", "replace")[:2000]
    return {"status": status, "body": parsed, "wall_s": wall}


def chat_payload(prompt: str, *, max_tokens: int, logprobs: bool = False,
                 top_logprobs: int | None = None, seed: int = SEED) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "stream": False,
    }
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs
    return payload


def chat(prompt: str, *, max_tokens: int, logprobs: bool = False,
         top_logprobs: int | None = None, seed: int = SEED, timeout: float = 3600.0):
    payload = chat_payload(prompt, max_tokens=max_tokens, logprobs=logprobs,
                           top_logprobs=top_logprobs, seed=seed)
    status, body, wall = post_json("/v1/chat/completions", payload, timeout=timeout)
    try:
        parsed = json.loads(body)
    except Exception:
        parsed = {"error": body.decode("utf-8", "replace")[:4000]}
    return {
        "http": status,
        "wall_s": wall,
        "response": parsed,
        "request_echo": {k: v for k, v in payload.items() if k != "messages"},
    }


def tokenize(text: str, timeout: float = 120.0):
    status, body, _ = post_json("/tokenize", {"prompt": text, "add_special_tokens": False}, timeout)
    try:
        parsed = json.loads(body)
    except Exception:
        parsed = {}
    return status, parsed


def token_count(text: str) -> int:
    status, body = tokenize(text)
    if status == 200 and isinstance(body.get("tokens"), list):
        return len(body["tokens"])
    raise RuntimeError(f"tokenize failed: {status} {str(body)[:300]}")


def metrics_snapshot(save_as: str | None = None) -> dict:
    status, text, wall = get_text("/metrics")
    rec = {"status": status, "wall_s": wall, "text_len": len(text)}
    if status == 200:
        rec["values"] = parse_metrics(text)
        rec["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        if save_as:
            path = METRICS_DIR / save_as
            with gzip.open(path, "wt", encoding="utf-8") as fh:
                fh.write(text)
            rec["saved_as"] = save_as
    return rec


def parse_metrics(text: str) -> dict[str, float]:
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if " " not in line:
            continue
        key, val = line.rsplit(" ", 1)
        try:
            values[key] = float(val)
        except ValueError:
            continue
    return values


def metric_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """All changed numeric series. Gauge changes may be negative."""
    out = {}
    for key in sorted(set(before) | set(after)):
        a, b = before.get(key), after.get(key)
        if a is None and b is not None:
            out[key] = b
        elif a is not None and b is None:
            out[key] = -a
        elif a is not None and b is not None and a != b:
            out[key] = b - a
    return out


def _series(delta: dict[str, float], name: str) -> dict[str, float]:
    return {k: v for k, v in delta.items() if k == name or k.startswith(name + "{")}


def sum_series(delta: dict[str, float], name: str) -> float:
    return sum(_series(delta, name).values())


def histogram_delta_summary(delta: dict[str, float], name: str) -> dict | None:
    """Summarise a Prometheus histogram from its before/after delta.

    Bucket upper bounds are returned; within-bucket interpolation is only an
    estimate. Values are seconds for *_seconds histograms.
    """
    bucket_prefix = name + "_bucket{"
    buckets = {}
    for key, val in delta.items():
        if key.startswith(bucket_prefix):
            label = key.split("le=\"", 1)[1].split("\"", 1)[0]
            try:
                buckets[label] = val
            except Exception:
                pass
    if not buckets:
        return None
    count = delta.get(name + "_count")
    total_sum = delta.get(name + "_sum")
    if count is None:
        # cumulative bucket value at +Inf
        count = buckets.get("+Inf")
    if not count or count <= 0:
        return {"count": count or 0, "sum": total_sum, "buckets": buckets}
    finite = []
    for label, cum in buckets.items():
        if label == "+Inf":
            continue
        try:
            finite.append((float(label), cum))
        except ValueError:
            continue
    finite.sort()

    def q_upper(q):
        for ub, cum in finite:
            if cum >= q * count:
                return {"upper": ub, "cumulative": cum}
        return {"upper": None, "cumulative": buckets.get("+Inf")}

    # Approximate max as upper bound of last non-empty finite bucket, and
    # mention +Inf residual.
    max_ub = None
    prev = 0.0
    max_bucket_count = 0.0
    for ub, cum in finite:
        inc = cum - prev
        prev = cum
        if inc > 0:
            max_ub = ub
            max_bucket_count = inc
    return {
        "count": count,
        "sum": total_sum,
        "mean": (total_sum / count) if total_sum is not None else None,
        "p50_upper": q_upper(0.50),
        "p95_upper": q_upper(0.95),
        "p99_upper": q_upper(0.99),
        "max_finite_bucket_upper": max_ub,
        "plus_inf_residual": buckets.get("+Inf", 0) - (finite[-1][1] if finite else 0),
        "buckets": buckets,
    }


def extract_acceptance(response: dict) -> dict | None:
    timings = response.get("timings")
    if not isinstance(timings, dict) or "draft_n" not in timings:
        return None
    offered = timings.get("draft_n") or 0
    accepted = timings.get("draft_n_accepted") or 0
    generated = (response.get("usage") or {}).get("completion_tokens") or 0
    rounds = generated - accepted
    return {
        "offered_drafts": offered,
        "accepted_drafts": accepted,
        "acceptance_rate": (accepted / offered) if offered else None,
        "rounds_from_tokens": rounds,
        "accepted_per_round_from_tokens": (accepted / rounds) if rounds > 0 else None,
        "emitted_tokens_per_round_from_tokens": (generated / rounds) if rounds > 0 else None,
    }


def logprob_summary(response: dict) -> dict | None:
    """Entropy proxy and chosen-token surprisal from chat top-logprobs."""
    choice = ((response.get("choices") or [None])[0] or {})
    content = (choice.get("logprobs") or {}).get("content")
    if not content:
        return None
    n = len(content)
    entropies = []
    chosen_logs = []
    covers = []
    forced = 0
    tokens = []
    for entry in content:
        tok = entry.get("token")
        tokens.append(tok)
        lp = entry.get("logprob")
        if lp is None:
            continue
        if lp == 0.0:
            forced += 1
            # likely a forced control token (e.g. [THINK]); skip from entropy
            continue
        top = entry.get("top_logprobs") or []
        if not top:
            continue
        # de-duplicate decoded strings, keep largest logprob
        best = {}
        for alt in top:
            t = alt.get("token")
            v = alt.get("logprob")
            if t is None or v is None:
                continue
            if t not in best or v > best[t]:
                best[t] = v
        probs = [math.exp(v) for v in best.values() if v <= 0.001]
        mass = sum(probs)
        if mass <= 0:
            continue
        covers.append(mass)
        p = [x / mass for x in probs]
        entropies.append(-sum(x * math.log(x) for x in p if x > 0))
        chosen_logs.append(lp)
    return {
        "n_generated_tokens": n,
        "n_forced_zero_logprob": forced,
        "n_scored_tokens": len(chosen_logs),
        "mean_chosen_logprob": statistics.fmean(chosen_logs) if chosen_logs else None,
        "mean_chosen_surprisal_nats": -statistics.fmean(chosen_logs) if chosen_logs else None,
        "mean_topk_entropy_nats": statistics.fmean(entropies) if entropies else None,
        "mean_topk_mass": statistics.fmean(covers) if covers else None,
        "topk_entropy_note": "entropy of the normalised returned top-k distribution; a relative proxy, not full-vocab entropy",
        "token_sha256": hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode()).hexdigest(),
        "token_count": len(tokens),
    }


def hash_output(response: dict) -> dict:
    ch = ((response.get("choices") or [None])[0] or {})
    msg = ch.get("message") or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    h = hashlib.sha256()
    h.update((content or "").encode("utf-8"))
    h.update(b"\x00")
    h.update((reasoning or "").encode("utf-8"))
    return {
        "content_sha256": hashlib.sha256((content or "").encode()).hexdigest(),
        "reasoning_sha256": hashlib.sha256((reasoning or "").encode()).hexdigest(),
        "content_chars": len(content or ""),
        "reasoning_chars": len(reasoning or ""),
        "content_reasoning_sha256": h.hexdigest(),
        "finish_reason": ch.get("finish_reason"),
    }


def run_record(label: str, prompt: str, *, max_tokens: int = 512,
               logprobs: bool = False, top_logprobs: int | None = None,
               save_metrics: bool = True, seed: int = SEED) -> dict:
    """One clean, sequential C=1 request with metrics/telemetry window."""
    reset = cache_reset()
    time.sleep(0.15)
    mb = metrics_snapshot(f"q1-{label}-before.txt.gz" if save_metrics else None)
    t_start_ns = time.time_ns()
    started_iso = iso_now()
    result = chat(prompt, max_tokens=max_tokens, logprobs=logprobs,
                  top_logprobs=top_logprobs, seed=seed)
    ended_ns = time.time_ns()
    finished_iso = iso_now()
    time.sleep(0.2)
    ma = metrics_snapshot(f"q1-{label}-after.txt.gz" if save_metrics else None)
    resp = result["response"]
    if not isinstance(resp, dict):
        resp = {}
    delta = metric_delta(mb.get("values", {}), ma.get("values", {}))
    rec = {
        "label": label,
        "started_utc": started_iso,
        "finished_utc": finished_iso,
        "start_ns": t_start_ns,
        "end_ns": ended_ns,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "request_flags": result["request_echo"],
        "http": result["http"],
        "wall_s": result["wall_s"],
        "cache_reset": reset,
        "usage": resp.get("usage"),
        "timings": resp.get("timings"),
        "finish_reason": hash_output(resp)["finish_reason"],
        "output_hashes": hash_output(resp),
        "acceptance": extract_acceptance(resp),
        "logprob_summary": logprob_summary(resp) if logprobs else None,
    }
    if rec["usage"]:
        rec["wall_tokens_per_s"] = rec["usage"].get("completion_tokens", 0) / result["wall_s"]
    if mb.get("status") == 200 and ma.get("status") == 200:
        rec["metrics_delta"] = delta
        rec["inter_token_latency"] = histogram_delta_summary(delta, "flare_inter_token_latency_seconds")
        rec["time_per_output_token"] = histogram_delta_summary(delta, "flare_time_per_output_token_seconds")
        rec["metrics_window"] = {
            "before_saved": mb.get("saved_as"), "after_saved": ma.get("saved_as"),
            "before_wall_s": mb.get("wall_s"), "after_wall_s": ma.get("wall_s"),
        }
        # useful aggregate changes
        for name in (
            "flare_speculative_rounds_total", "flare_speculative_emitted_tokens_total",
            "flare_speculative_offered_drafts_total", "flare_speculative_accepted_drafts_total",
            "flare_speculative_gpu_nanoseconds_total", "flare_scheduler_execution_nanoseconds_total",
            "flare_replay_gpu_nanoseconds_total", "flare_generated_tokens_total",
            "flare_prefill_tokens_total", "flare_accepted_draft_tokens_total",
            "flare_draft_request_rounds_total", "flare_verification_request_rounds_total",
            "flare_verification_draft_tokens_total",
        ):
            vals = _series(delta, name)
            rec.setdefault("metric_sums", {})[name] = sum(vals.values())
        # time by width (for adaptive verification)
        rec["spec_rounds_by_width"] = {
            k.split('width="', 1)[1].split('"')[0]: v
            for k, v in delta.items() if k.startswith("flare_speculative_rounds_total{")
        }
    # save output text separately for audit; omit giant logprobs blob
    if result["http"] == 200 and isinstance(resp.get("choices"), list):
        ch = resp["choices"][0]
        msg = ch.get("message") or {}
        out = {
            "label": label,
            "content": msg.get("content"),
            "reasoning_content": msg.get("reasoning_content"),
        }
        save_json(OUT_DIR / f"q1-{label}.json", out)
        # Keep full response only when logprobs were requested (Q1B entropy).
        if logprobs:
            save_json(RAW_DIR / f"q1b-full-{label}.json", resp)
        else:
            rec["reasoning_chars"] = len(msg.get("reasoning_content") or "")
            rec["content_chars"] = len(msg.get("content") or "")
    else:
        rec["error"] = resp.get("error") if isinstance(resp, dict) else str(resp)[:2000]
    return rec


def load_runs(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_accept(runs: list[dict]) -> dict:
    vals = [r["acceptance"] for r in runs if r.get("acceptance")]
    tps = [r.get("wall_tokens_per_s") for r in runs if r.get("wall_tokens_per_s")]
    if not vals:
        return {}
    return {
        "n": len(vals),
        "acceptance_rate_mean": statistics.fmean(v["acceptance_rate"] for v in vals if v.get("acceptance_rate") is not None),
        "accepted_per_round_mean": statistics.fmean(v["accepted_per_round_from_tokens"] for v in vals if v.get("accepted_per_round_from_tokens") is not None),
        "tok_s_mean": statistics.fmean(tps),
        "tok_s_min": min(tps),
        "tok_s_max": max(tps),
    }
