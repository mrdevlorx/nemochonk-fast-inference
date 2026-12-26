#!/usr/bin/env python3
"""Shared HTTP and tokenisation helpers for the quality study (stdlib only)."""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
RUN = HERE.parents[1]
BASE = "http://100.64.0.7:8000"
SEED = 1234


def iso_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _raw_request(method, url, payload=None, timeout=3600.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), time.perf_counter() - started
    except Exception as exc:  # transport error; caller may retry
        return 0, str(exc).encode(), time.perf_counter() - started


def request_json(path, payload=None, timeout=3600.0, retries=3):
    last = None
    for attempt in range(retries + 1):
        status, body, wall = _raw_request("POST" if payload is not None else "GET",
                                           BASE + path, payload, timeout)
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"_raw": body.decode("utf-8", "replace")[:2000]}
        if status == 200:
            return status, parsed, wall
        last = (status, parsed, wall)
        if status not in (0, 408, 429, 500, 502, 503, 504):
            break
        if attempt < retries:
            time.sleep(min(2 ** attempt, 8))
    return last


def post_json(path, payload, timeout=3600.0, retries=3):
    return request_json(path, payload, timeout, retries)


def get_model_id():
    status, body, wall = request_json("/v1/models")
    if status != 200:
        raise RuntimeError(f"/v1/models failed: {status} {str(body)[:300]}")
    data = body.get("data") if isinstance(body, dict) else None
    if not data:
        raise RuntimeError(f"/v1/models returned no model: {str(body)[:500]}")
    return data[0]["id"]


def tokenize(text, timeout=900.0):
    status, body, wall = post_json("/tokenize", {"prompt": text, "add_special_tokens": False}, timeout)
    if status != 200 or not isinstance(body, dict) or not isinstance(body.get("tokens"), list):
        raise RuntimeError(f"/tokenize failed: {status} {str(body)[:500]}")
    return body["tokens"]


def chat(model, messages, max_tokens, seed=SEED, temperature=1.0, timeout=3600.0,
         thinking_token_budget=None, return_token_ids=False, extra=None, ignore_eos=False):
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "seed": seed, "ignore_eos": ignore_eos,
    }
    if thinking_token_budget is not None:
        payload["thinking_token_budget"] = thinking_token_budget
    if return_token_ids:
        payload["return_token_ids"] = True
    if extra:
        payload.update(extra)
    return post_json("/v1/chat/completions", payload, timeout)


def logprob_map(d):
    out = {}
    for key, val in (d or {}).items():
        try:
            out[int(str(key).split(":")[-1])] = float(val)
        except Exception:
            pass
    return out


def reset_cache():
    return post_json("/v1/cache/reset", {}, timeout=300)


def percentile(xs, q):
    """Nearest-rank percentile; small descriptive sets only."""
    xs = sorted(float(x) for x in xs)
    if not xs:
        return None
    k = max(0, min(len(xs) - 1, math.ceil(q / 100.0 * len(xs)) - 1))
    return xs[k]
