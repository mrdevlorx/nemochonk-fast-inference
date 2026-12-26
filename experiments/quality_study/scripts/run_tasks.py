#!/usr/bin/env python3
"""Fixed task evaluation for all quality-study variants.

T=1 sampled completions are used (the core clamps temperature=0 to 1.0 as shown
in validation_run). Every prompt is repeated N times with different request
seeds. Code is executed against HumanEval tests; math uses exact numeric final
answers; JSON/tool calls use strict parsed-object equality; long-context uses
the unique verification code. Results are raw per-sample and scored.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation

from quality_lib import RUN, get_model_id, chat, save_json, iso_now


def strip_code_fence(text):
    text = (text or "").strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text


def extract_json_obj(text):
    text = (text or "").strip()
    if text.startswith("```"):
        text = strip_code_fence(text)
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, end = dec.raw_decode(text[i:])
            return obj
        except Exception:
            continue
    return None


def json_equal(a, b):
    if isinstance(b, bool) or isinstance(a, bool):
        return type(a) is type(b) and a == b
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    if type(a) is not type(b):
        return False
    if isinstance(b, dict):
        return set(a) == set(b) and all(json_equal(a[k], b[k]) for k in b)
    if isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return a == b


def eval_code(task, content):
    code = strip_code_fence(content)
    if not code:
        return {"passed": False, "reason": "empty", "program": ""}
    ep = task["entry_point"]
    prompt = task["prompt"]
    head = prompt.split("def ", 1)[0]
    program = code
    if f"def {ep}" not in program:
        program = prompt + "\n" + program
    elif head.strip() and head.strip() not in program:
        program = head + "\n" + program
    test = task["test"]
    if "check(" not in test:
        test += f"\ncheck({ep})\n"
    program = program + "\n\n" + test
    try:
        with tempfile.TemporaryDirectory(prefix="he_eval_") as d:
            f = os.path.join(d, "candidate.py")
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(program)
            p = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True,
                               text=True, timeout=8)
        passed = p.returncode == 0
        return {"passed": passed, "reason": "ok" if passed else "test_failed",
                "returncode": p.returncode, "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:],
                "program_chars": len(program)}
    except subprocess.TimeoutExpired:
        return {"passed": False, "reason": "timeout", "program_chars": len(program)}
    except Exception as exc:
        return {"passed": False, "reason": f"eval_error:{type(exc).__name__}", "program_chars": len(program)}


def normalize_num(s):
    try:
        return Decimal(str(s).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None


def eval_math(task, content, reasoning):
    text = content or ""
    candidates = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    ans = None
    if candidates:
        ans = candidates[-1]
    else:
        boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
        if boxed:
            ans = boxed[-1]
    if ans is None:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if nums:
            ans = nums[-1]
    parsed = normalize_num(ans) if ans is not None else None
    expected = normalize_num(task["answer"])
    passed = parsed is not None and expected is not None and parsed == expected
    return {"passed": passed, "parsed_answer": str(ans) if ans is not None else None,
            "expected": task["answer"]}


def eval_json_tool(task, content):
    obj = extract_json_obj(content)
    if task["family"] == "tool_call":
        exp = {"name": task["expected_name"], "arguments": task["expected_arguments"]}
        passed = json_equal(obj, exp)
        return {"passed": passed, "parsed": obj, "expected": exp}
    exp = task["expected"]
    return {"passed": json_equal(obj, exp), "parsed": obj, "expected": exp}


def eval_long_context(task, content):
    text = (content or "").strip()
    m = re.findall(r"[A-Z]{3,}-\d{3,}", text.upper())
    ans = m[0] if m else None
    passed = ans == task["answer"].upper() if ans else task["answer"].lower() in text.lower()
    return {"passed": bool(passed), "parsed_answer": ans, "expected": task["answer"]}


def run_one(task, sample, model_id, generation):
    seed = 4001 + sample
    t0 = time.perf_counter()
    status, body, wall = chat(
        model_id, task["messages"], max_tokens=generation["max_tokens"],
        seed=seed, temperature=1.0, timeout=3600.0,
        thinking_token_budget=generation.get("thinking_budget"),
    )
    out = {"id": task["id"], "family": task["family"], "sample": sample, "seed": seed,
           "http": status, "wall_s": time.perf_counter() - t0}
    if status != 200 or not isinstance(body, dict):
        out["error"] = f"{status}: {str(body)[:600]}"
        out["passed"] = False
        return out
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    out.update({"content": content, "reasoning": reasoning, "finish_reason": ch.get("finish_reason"),
                "usage": body.get("usage"), "timings": body.get("timings"),
                "model": body.get("model")})
    fam = task["family"]
    try:
        if fam == "code":
            out["eval"] = eval_code(task, content)
        elif fam == "math":
            out["eval"] = eval_math(task, content, reasoning)
        elif fam in ("tool_call", "json_schema"):
            out["eval"] = eval_json_tool(task, content)
        elif fam == "long_context":
            out["eval"] = eval_long_context(task, content)
        else:
            out["eval"] = {"passed": False, "reason": "unknown family"}
    except Exception as exc:
        out["eval"] = {"passed": False, "reason": f"eval_exception:{type(exc).__name__}:{exc}"}
    out["passed"] = bool((out.get("eval") or {}).get("passed"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--families", default="code,math,tool_call,json_schema,long_context")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit-per-family", type=int, default=0)
    args = ap.parse_args()
    fams = set(args.families.split(","))
    data = json.load(open(RUN / "data/task_suite.json"))
    tasks = [t for t in data["tasks"] if t["family"] in fams]
    if args.limit_per_family:
        seen = {}
        limited = []
        for t in tasks:
            seen[t["family"]] = seen.get(t["family"], 0) + 1
            if seen[t["family"]] <= args.limit_per_family:
                limited.append(t)
        tasks = limited
    generation = {
        "code": {"max_tokens": 384, "thinking_budget": 64},
        "math": {"max_tokens": 448, "thinking_budget": 128},
        "tool_call": {"max_tokens": 160, "thinking_budget": 32},
        "json_schema": {"max_tokens": 160, "thinking_budget": 32},
        "long_context": {"max_tokens": 64, "thinking_budget": 32},
    }
    model_id = args.model or get_model_id()
    path = RUN / "tasks" / f"tasks_{args.variant}.json"
    out = {"schema_version": 1, "variant": args.variant, "model_id": model_id,
           "started_utc": iso_now(), "samples": args.samples, "families": sorted(fams),
           "generation": generation,
           "protocol": "T=1 sampled completions (requested temperature=0 is clamped to 1.0 by this core); different request seeds per sample; raw full text saved; scoring implemented locally",
           "tasks": tasks if len(tasks) < len(data["tasks"]) else "all",
           "results": []}
    jobs = [(t, s) for t in tasks for s in range(args.samples)]
    print("variant", args.variant, "model", model_id, "jobs", len(jobs), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(run_one, t, s, model_id, generation[t["family"]]): (t["id"], s) for t, s in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            out["results"].append(res)
            done += 1
            if done % 8 == 0:
                out["updated_utc"] = iso_now()
                save_json(path, out)
                passed = sum(1 for r in out["results"] if r.get("passed"))
                print("progress", done, "/", len(jobs), "passed", passed, flush=True)
    out["finished_utc"] = iso_now()
    save_json(path, out)
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0])
    for r in out["results"]:
        agg[r["family"]][0] += int(bool(r.get("passed")))
        agg[r["family"]][1] += 1
    print("FINAL", args.variant, {k: f"{v[0]}/{v[1]}" for k, v in agg.items()})
    print("saved", path)


if __name__ == "__main__":
    main()
