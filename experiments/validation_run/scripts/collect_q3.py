#!/usr/bin/env python3
"""Q3: numerical drift between pure MXFP8 (2310) and dual-weight (0036).

Phase `reference` must run on Core 2310. It builds the prompt slice, generates
one 64-token reference continuation per prompt (fixed across models) and stores
the exact prompt/continuation token IDs (return_token_ids API flag).

Phase `score` runs on either core and teacher-forces that exact reference by
scoring every prefix with /v1/completions. For each position it stores the
natural top-20 next-token distribution (raw full-vocabulary logprobs) and the
exact logprob of the reference token (via logprob_token_ids when it is outside
the natural top-20). Output: raw/q3_scores_<variant>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from validate_lib import (
    MODEL, RAW_DIR, SEED, cache_reset, chat, extract_acceptance, iso_now,
    post_json, save_json, token_count,
)

UNIT = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "


def post_obj(path: str, payload: dict, timeout: float = 3600.0):
    status, raw, wall = post_json(path, payload, timeout=timeout)
    try:
        body = json.loads(raw)
    except Exception:
        body = {"_raw": raw.decode("utf-8", "replace")[:2000]}
    return status, body, wall

SHORT_PROMPTS = [
    ("code_fib", "code_structured",
     "Write a Python function that returns the nth Fibonacci number using iteration. Output only the code."),
    ("json_user", "code_structured",
     "Generate a JSON object for a fictional user with fields name, age, city, and hobbies (an array of three strings). Output only the JSON."),
    ("reason_train", "multi_step_reasoning",
     "A train travels 240 km at 80 km/h and then 150 km at 50 km/h. How long does the round trip take in total? Show your reasoning and give the final answer in hours."),
    ("reason_logic", "multi_step_reasoning",
     "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain in two sentences."),
]

LONG_SPECS = [("long_64k", 65536), ("long_256k", 262144)]


def tokenize_messages(messages: list[dict], timeout: float = 300.0):
    status, body, _ = post_obj("/tokenize", {"model": MODEL, "messages": messages}, timeout)
    if status != 200 or not isinstance(body, dict) or not isinstance(body.get("tokens"), list):
        raise RuntimeError(f"/tokenize messages failed: {status} {str(body)[:500]}")
    return body["tokens"]


def build_needle(target: int):
    header = "Read the following document carefully and answer the question at the end.\n\n"
    trailer = "\n\nQuestion: What is the verification code stated in the note above? Reply with only the code."
    needle = "\n\nNOTE: The verification code is COBALT-FALCON-2748.\n\n"
    unit_tokens = token_count(UNIT)
    reps = max(1, (target - 200) // unit_tokens)
    filler = UNIT * reps
    cut = len(filler) // 2
    document = header + filler[:cut] + needle + filler[cut:] + trailer
    return document, {"needle_target": target, "filler_repeats": reps,
                      "unit_tokens": unit_tokens, "prompt_chars": len(document),
                      "needle": "COBALT-FALCON-2748"}


def all_prompts():
    out = []
    for pid, cls, question in SHORT_PROMPTS:
        out.append({"id": pid, "class": cls, "kind": "short",
                    "messages": [{"role": "user", "content": question}]})
    for pid, target in LONG_SPECS:
        doc, meta = build_needle(target)
        out.append({"id": pid, "class": "long_context_retrieval", "kind": "needle",
                    "messages": [{"role": "user", "content": doc}], "needle_meta": meta})
    return out


def phase_reference(args):
    prompts = all_prompts()
    out = {"phase": "reference", "variant": "mxfp8-2310", "started_utc": iso_now(),
           "max_tokens": 128, "thinking_token_budget": 32, "seed": SEED, "prompts": []}
    path = RAW_DIR / "q3_reference_2310.json"
    for p in prompts:
        prompt_ids = tokenize_messages(p["messages"])
        payload = {
            "model": MODEL, "messages": p["messages"], "max_tokens": 128,
            "temperature": 0.0, "seed": SEED, "ignore_eos": True,
            "thinking_token_budget": 32, "return_token_ids": True,
        }
        status, body, wall = post_obj("/v1/chat/completions", payload, timeout=3600)
        ch = ((body.get("choices") or [{}])[0] if isinstance(body, dict) else {})
        msg = ch.get("message") or {}
        rec = {k: p.get(k) for k in ("id", "class", "kind", "needle_meta")}
        rec.update({
            "prompt_ids": prompt_ids,
            "prompt_token_ids_response": body.get("prompt_token_ids") if isinstance(body, dict) else None,
            "prompt_sha256": hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
            "reference_token_ids": ch.get("token_ids"),
            "reference_text": msg.get("content"),
            "reference_reasoning": msg.get("reasoning_content"),
            "usage": body.get("usage") if isinstance(body, dict) else None,
            "timings": body.get("timings") if isinstance(body, dict) else None,
            "http": status, "wall_s": wall,
            "finished_utc": iso_now(),
        })
        if rec.get("prompt_token_ids_response") is not None and rec["prompt_token_ids_response"] != prompt_ids:
            rec["prompt_ids_mismatch"] = True
        out["prompts"].append(rec)
        save_json(path, out)
        print("reference", p["id"], status, "prompt", len(prompt_ids),
              "ref", len(rec.get("reference_token_ids") or []), flush=True)
        time.sleep(0.3)
    out["finished_utc"] = iso_now()
    save_json(path, out)


def _parse_token_logprob_map(d: dict) -> dict[int, float]:
    out = {}
    for key, val in (d or {}).items():
        try:
            tid = int(str(key).split(":")[-1])
            out[tid] = float(val)
        except Exception:
            continue
    return out


def score_one_prefix(prefix_ids: list[int], ref_id: int):
    payload = {
        "model": MODEL, "prompt": prefix_ids, "max_tokens": 1,
        "temperature": 0.0, "seed": SEED, "ignore_eos": True,
        "logprobs": 20, "return_tokens_as_token_ids": True,
    }
    status, body, wall = post_obj("/v1/completions", payload, timeout=3600)
    if status != 200 or not isinstance(body, dict):
        return {"http": status, "error": str(body)[:1000], "wall_s": wall}
    ch = ((body.get("choices") or [{}])[0])
    lp = ch.get("logprobs") or {}
    top = ((lp.get("top_logprobs") or [{}])[0] or {})
    allmap = _parse_token_logprob_map(top)
    top20 = sorted(allmap.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    sampled_tok = None
    try:
        sampled_tok = int(str((lp.get("tokens") or [None])[0]).split(":")[-1])
    except Exception:
        pass
    chosen_lp = None
    try:
        chosen_lp = float((lp.get("token_logprobs") or [None])[0])
    except Exception:
        pass
    ref_lp = allmap.get(ref_id)
    explicit = False
    if ref_lp is None:
        # Ask for one explicit candidate token; the API returns its raw logprob.
        p2 = dict(payload)
        p2["logprob_token_ids"] = [ref_id]
        s2, b2, w2 = post_obj("/v1/completions", p2, timeout=3600)
        if s2 == 200 and isinstance(b2, dict):
            c2 = ((b2.get("choices") or [{}])[0])
            l2 = c2.get("logprobs") or {}
            t2 = ((l2.get("top_logprobs") or [{}])[0] or {})
            m2 = _parse_token_logprob_map(t2)
            ref_lp = m2.get(ref_id)
            explicit = True
        else:
            ref_lp = None
    return {
        "http": status, "wall_s": wall,
        "timings": body.get("timings"),
        "natural_top20": [list(x) for x in top20],
        "natural_count": len(allmap),
        "sampled_token_id": sampled_tok,
        "sampled_logprob": chosen_lp,
        "ref_id": ref_id,
        "ref_logprob": ref_lp,
        "ref_logprob_explicit": explicit,
        "top20_mass": sum(math.exp(v) for _, v in top20 if v > -1e9),
        "top20_logsumexp": max([v for _, v in top20], default=None),
    }


def phase_score(args):
    ref = json.loads((RAW_DIR / "q3_reference_2310.json").read_text())
    out = {"phase": "score", "variant": args.variant, "source_reference": "q3_reference_2310.json",
           "started_utc": iso_now(), "seed": SEED, "sampling_note":
           "logprobs are raw full-vocab FP32 from the target distribution before sampling filters; "
           "teacher forcing via prompt token IDs; T=1 core fixed but irrelevant to logprobs",
           "prompts": []}
    path = RAW_DIR / f"q3_scores_{args.variant}.json"
    for p in ref["prompts"]:
        prompt_ids = p["prompt_ids"]
        ref_ids = p["reference_token_ids"]
        n = min(len(ref_ids), args.positions)
        rec = {k: p.get(k) for k in ("id", "class", "kind", "needle_meta")}
        rec.update({"prompt_tokens": len(prompt_ids), "reference_tokens_total": len(ref_ids),
                    "positions_scored": n, "positions": []})
        reset = cache_reset()
        rec["cache_reset_http"] = reset.get("status")
        time.sleep(0.2)
        for k in range(n):
            prefix = prompt_ids + ref_ids[:k]
            sc = score_one_prefix(prefix, ref_ids[k])
            sc["k"] = k
            rec["positions"].append(sc)
            if k in (0, n - 1) or k % 8 == 7:
                save_json(path_parent_of(path), {**out, "prompts": out["prompts"] + [rec]})
                print("score", args.variant, p["id"], k, sc.get("http"),
                      "ref_lp", sc.get("ref_logprob"), "cache", (sc.get("timings") or {}).get("cache_n"),
                      flush=True)
            time.sleep(0.01)
        out["prompts"].append(rec)
        save_json(path, out)
        print("done prompt", p["id"], flush=True)
    out["finished_utc"] = iso_now()
    save_json(path, out)


def path_parent_of(p: Path) -> Path:
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("reference", "score"))
    ap.add_argument("--variant", default="2310")
    ap.add_argument("--positions", type=int, default=64)
    args = ap.parse_args()
    if args.phase == "reference":
        phase_reference(args)
    else:
        phase_score(args)


if __name__ == "__main__":
    main()
