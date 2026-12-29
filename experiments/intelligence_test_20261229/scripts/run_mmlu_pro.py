#!/usr/bin/env python3
"""Run the frozen MMLU-Pro sample on one model arm."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path

from quality_lib import get_model_id, chat, save_json, iso_now

RUN = Path(__file__).resolve().parents[1]
SAMPLE = RUN / "data" / "mmlu_pro_sample.json"
OUT = RUN / "results"
SEEDS = [8101, 8102, 8103]
MAX_TOKENS = 256
THINKING_BUDGET = 128
ALLOWED = "ABCDEFGHIJ"


def parse_choice(text):
    """Frozen scoring parser: content field only; no answer leakage."""
    s = (text or "").strip().strip("*`").strip()
    if not s:
        return None
    m = re.fullmatch(r"[\(\[]?([A-J])[\)\].:!]?", s, flags=re.I)
    if m:
        return m.group(1).upper()
    m = re.search(
        r"(?i)(?:final\s+answer|answer|option|choice|correct(?:\s+answer)?)\s*"
        r"(?:is|:|=)?\s*[`*\(\[]?([A-J])(?![A-Za-z])", s)
    if m:
        return m.group(1).upper()
    toks = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", s)
    distinct = sorted(set(toks))
    if len(distinct) == 1:
        return distinct[0]
    return None


def messages_for(task):
    opts = "\n".join(f"{letter}. {text}" for letter, text in
                     zip(task["letters"], task["options"]))
    return [
        {"role": "system", "content":
            "You are answering a multiple-choice exam question. Think if needed. "
            "Return only one option letter from the choices shown, with no explanation. "
            "Use exactly one uppercase letter (for example B)."},
        {"role": "user", "content": task["question"] + "\n\nOptions:\n" + opts},
    ]


def run_one(task, sample_idx, seed, model_id):
    t0 = time.perf_counter()
    status, body, wall = chat(
        model_id, messages_for(task), max_tokens=MAX_TOKENS, seed=seed,
        temperature=1.0, timeout=3600.0, thinking_token_budget=THINKING_BUDGET)
    rec = {"id": task["id"], "question_id": task["question_id"],
           "category": task["category"], "sample": sample_idx, "seed": seed,
           "http": status, "wall_s": time.perf_counter() - t0,
           "answer_letter": task["answer_letter"]}
    if status != 200 or not isinstance(body, dict):
        rec["error"] = f"{status}: {str(body)[:600]}"
        rec["parsed_letter"] = None
        rec["passed"] = False
        rec["invalid"] = True
        return rec
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    parsed = parse_choice(content)
    rec.update({
        "content": content, "reasoning": reasoning,
        "finish_reason": ch.get("finish_reason"),
        "usage": body.get("usage"), "timings": body.get("timings"),
        "model": body.get("model"), "parsed_letter": parsed,
        "passed": bool(parsed is not None and parsed == task["answer_letter"]),
        "invalid": parsed is None,
    })
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    data = json.loads(SAMPLE.read_text())
    tasks = data["tasks"]
    OUT.mkdir(parents=True, exist_ok=True)
    model_id = args.model or get_model_id()
    out = {
        "schema_version": 1, "variant": args.variant, "model_id": model_id,
        "started_utc": iso_now(), "seeds": SEEDS, "samples_per_task": len(SEEDS),
        "max_tokens": MAX_TOKENS, "thinking_token_budget": THINKING_BUDGET,
        "temperature": 1.0, "source": "MMLU-Pro test sample; no answers in prompts",
        "protocol": "PROTOCOL.md",
        "sample_sha256": __import__("hashlib").sha256(SAMPLE.read_bytes()).hexdigest(),
        "results": [],
    }
    jobs = [(t, s, seed) for t in tasks for s, seed in enumerate(SEEDS)]
    print("variant", args.variant, "model", model_id, "jobs", len(jobs), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(run_one, t, s, seed, model_id): (t["id"], s)
                for t, s, seed in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            out["results"].append(rec)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                out["updated_utc"] = iso_now()
                save_json(OUT / f"mmlu_pro_{args.variant}.json", out)
                print(done, "/", len(jobs), rec["id"], rec["category"],
                      "parsed", rec["parsed_letter"], "passed", rec["passed"],
                      "wall", round(rec["wall_s"], 2), flush=True)
    out["finished_utc"] = iso_now()
    out["results"].sort(key=lambda r: (r["category"], r["id"], r["sample"]))
    save_json(OUT / f"mmlu_pro_{args.variant}.json", out)
    print("saved", OUT / f"mmlu_pro_{args.variant}.json")


if __name__ == "__main__":
    main()
