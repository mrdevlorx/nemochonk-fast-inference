#!/usr/bin/env python3
"""Run the frozen confirmatory task bank on one endpoint variant."""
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

DATA = RUN / "data"
OUT = RUN / "tasks"
GENERATION = {
    "bfcl_tool_call": {"max_tokens": 256, "thinking_budget": 64},
    "code": {"max_tokens": 448, "thinking_budget": 64},
    "math": {"max_tokens": 448, "thinking_budget": 128},
}


def strip_code_fence(text):
    text = (text or "").strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text


def extract_json_obj(text):
    text = (text or "").strip()
    if text.startswith("```"):
        text = strip_code_fence(text)
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
            return obj
        except Exception:
            continue
    return None


def _same_value(pred, allowed):
    if isinstance(allowed, bool):
        return isinstance(pred, bool) and pred == allowed
    if isinstance(allowed, (int, float)) and not isinstance(allowed, bool):
        if isinstance(pred, bool) or not isinstance(pred, (int, float)):
            return False
        return abs(float(pred) - float(allowed)) <= 1e-6 * max(1.0, abs(float(allowed)))
    if allowed is None:
        return pred is None
    if isinstance(allowed, str):
        return isinstance(pred, str) and pred.strip() == allowed.strip()
    if isinstance(allowed, list):
        return isinstance(pred, list) and len(pred) == len(allowed) and all(
            _same_value(a, b) for a, b in zip(pred, allowed))
    if isinstance(allowed, dict):
        return isinstance(pred, dict) and set(pred) == set(allowed) and all(
            _same_value(pred[k], allowed[k]) for k in allowed)
    return pred == allowed


def eval_bfcl(task, content):
    """Frozen local checker over BFCL v3 simple possible answers.

    Empty-string entries in the published ground truth denote optional/default
    arguments. One expected-call mapping must match. Unknown keys fail.
    """
    obj = extract_json_obj(content)
    if not isinstance(obj, dict) or "name" not in obj or "arguments" not in obj:
        return {"passed": False, "reason": "no_name_arguments_object", "parsed": obj}
    if not isinstance(obj["name"], str) or not isinstance(obj["arguments"], dict):
        return {"passed": False, "reason": "wrong_name_or_arguments_type", "parsed": obj}
    name, args = obj["name"], obj["arguments"]
    details = []
    for gi, mapping in enumerate(task["expected_answers"]):
        if not isinstance(mapping, dict):
            continue
        for expected_name, expected_args in mapping.items():
            if name != expected_name:
                details.append(f"{gi}:name")
                continue
            if not isinstance(expected_args, dict):
                continue
            if set(args) - set(expected_args):
                details.append(f"{gi}:extra_args")
                continue
            ok = True
            for key, allowed in expected_args.items():
                vals = allowed if isinstance(allowed, list) else [allowed]
                optional = any(v == "" for v in vals)
                if key not in args:
                    if not optional:
                        ok = False
                        details.append(f"{gi}:missing:{key}")
                        break
                    continue
                if not any(_same_value(args[key], a) for a in vals):
                    ok = False
                    details.append(f"{gi}:value:{key}")
                    break
            if ok:
                return {"passed": True, "reason": "ok", "parsed": obj,
                        "matched_ground_truth_index": gi}
    return {"passed": False, "reason": "|".join(details[:8]) or "no_expected_call",
            "parsed": obj, "expected": task["expected_answers"]}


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
                "returncode": p.returncode, "stdout": p.stdout[-2000:],
                "stderr": p.stderr[-2000:], "program_chars": len(program)}
    except subprocess.TimeoutExpired:
        return {"passed": False, "reason": "timeout", "program_chars": len(program)}
    except Exception as exc:
        return {"passed": False, "reason": f"eval_error:{type(exc).__name__}",
                "program_chars": len(program)}


def normalize_num(s):
    try:
        return Decimal(str(s).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None


def eval_math(task, content, reasoning):
    text = content or ""
    candidates = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    ans = candidates[-1] if candidates else None
    if ans is None:
        boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
        if boxed:
            ans = boxed[-1]
    if ans is None:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if nums:
            ans = nums[-1]
    parsed = normalize_num(ans) if ans is not None else None
    expected = normalize_num(task["answer"])
    return {"passed": parsed is not None and expected is not None and parsed == expected,
            "parsed_answer": str(ans) if ans is not None else None, "expected": task["answer"]}


def run_one(task, sample, seed, model_id):
    t0 = time.perf_counter()
    gen = GENERATION[task["family"]]
    status, body, wall = chat(
        model_id, task["messages"], max_tokens=gen["max_tokens"], seed=seed,
        temperature=1.0, timeout=3600.0, thinking_token_budget=gen["thinking_budget"])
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
    out.update({"content": content, "reasoning": reasoning,
                "finish_reason": ch.get("finish_reason"), "usage": body.get("usage"),
                "timings": body.get("timings"), "model": body.get("model")})
    try:
        if task["family"] == "bfcl_tool_call":
            out["eval"] = eval_bfcl(task, content)
        elif task["family"] == "code":
            out["eval"] = eval_code(task, content)
        elif task["family"] == "math":
            out["eval"] = eval_math(task, content, reasoning)
        else:
            out["eval"] = {"passed": False, "reason": "unknown_family"}
    except Exception as exc:
        out["eval"] = {"passed": False, "reason": f"eval_exception:{type(exc).__name__}:{exc}"}
    out["passed"] = bool((out.get("eval") or {}).get("passed"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--families", default="bfcl_tool_call,code,math")
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    data = json.load(open(DATA / "confirmatory_task_suite.json"))
    fams = set(args.families.split(","))
    tasks = [t for t in data["tasks"] if t["family"] in fams]
    seeds = data["seeds"]
    model_id = args.model or get_model_id()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"confirmatory_tasks_{args.variant}.json"
    out = {
        "schema_version": 1, "variant": args.variant, "model_id": model_id,
        "started_utc": iso_now(), "samples_per_task": len(seeds), "seeds": seeds,
        "families": sorted(fams), "generation": GENERATION,
        "protocol": "T=1 sampled completions; three fixed request seeds per task; raw text and evaluations saved; independent held-out task bank",
        "tasks": "all", "results": [],
    }
    jobs = [(t, s, seed) for t in tasks for s, seed in enumerate(seeds)]
    print("variant", args.variant, "model", model_id, "jobs", len(jobs), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(run_one, t, s, seed, model_id): (t["id"], s) for t, s, seed in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            out["results"].append(rec)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                out["updated_utc"] = iso_now()
                save_json(path, out)
                print(done, "/", len(jobs), rec["id"], rec["family"], rec["passed"],
                      "wall", round(rec["wall_s"], 2), flush=True)
    out["finished_utc"] = iso_now()
    out["results"].sort(key=lambda r: (r["family"], r["id"], r["sample"]))
    save_json(path, out)
    print("saved", path)


if __name__ == "__main__":
    main()
