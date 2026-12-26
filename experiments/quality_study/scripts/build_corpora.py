#!/usr/bin/env python3
"""Build the fixed PPL corpus windows, full-vocabulary KL positions and task suite.

Public sources are pinned and hashed. Tokenisation is performed once through the
serving tokenizer and stored as token IDs so every core sees exactly the same
tokens. Run against a healthy endpoint (the NVFP4-Spark production core at
build time). Re-running is deterministic apart from the timestamp and tokenizer
identity check.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

from quality_lib import RUN, get_model_id, tokenize, iso_now

DATA = RUN / "data"
SRC = DATA / "sources"
PPL_CONTEXT = 128
PPL_TARGET = 512
N_KL_PER_DOMAIN = 6


def sha256_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl_gz(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def doc_fingerprint(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def ppl_json_tool_text():
    """Fixed hand-authored tool-schema/tool-call corpus for PPL (not the eval set)."""
    examples = [
        ("list_files", {"path": "docs", "pattern": "*.md", "recursive": True},
         "List markdown files under docs recursively."),
        ("read_file", {"path": "config/settings.json"}, "Read config/settings.json."),
        ("run_sql", {"query": "SELECT status, count(*) FROM jobs GROUP BY status", "limit": 50},
         "Count jobs by status, at most 50 rows."),
        ("create_issue", {"project": "infra", "title": "Retry budget exceeded", "labels": ["alert", "p1"]},
         "Open a p1 alert issue in infra titled Retry budget exceeded."),
        ("list_commits", {"repository": "edge-router", "branch": "main", "limit": 10},
         "Show the ten most recent commits on main in edge-router."),
        ("get_service_status", {"service": "gateway", "environment": "staging"},
         "Check gateway status in staging."),
        ("export_metrics", {"metric": "request_latency_ms", "window": "1h", "format": "csv"},
         "Export request_latency_ms for the last hour as CSV."),
        ("set_feature_flag", {"name": "fast-path", "enabled": True, "rollout_percent": 25},
         "Enable fast-path for 25 percent of traffic."),
        ("create_bucket", {"name": "audit-2026", "region": "eu-central", "versioning": True},
         "Create audit-2026 in eu-central with versioning."),
        ("parse_log_line", {"line": "2026-12-25T12:00:00Z WARN queue depth=91", "fields": ["ts", "level", "message"]},
         "Parse the sample log line into ts, level and message."),
        ("get_weather", {"city": "Vienna", "unit": "celsius"}, "Current weather for Vienna in Celsius."),
        ("search_products", {"query": "ssd 4tb", "max_results": 5, "sort": "price_asc"},
         "Find five 4 TB SSDs ordered by price ascending."),
    ]
    blocks = []
    for name, args, desc in examples:
        blocks.append(json.dumps({"request": desc, "response": {"name": name, "arguments": args}},
                                 ensure_ascii=False, indent=2))
    return "\n\n".join(blocks)


def pick_window(ids, start_token, *, context=PPL_CONTEXT, target=PPL_TARGET):
    n = context + target
    if len(ids) < start_token + n:
        raise ValueError(f"corpus too short: need {start_token + n}, have {len(ids)}")
    return ids[start_token:start_token + n]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    model_id = get_model_id()
    sources = {
        "wikitext2": {"path": "data/sources/wikitext2-test.txt", "url": "https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/test.txt", "pin": "acc295dc7b90714f1bf47f06004fc19a7fe235c4", "license_note": "WikiText-2 via pytorch/examples; see upstream source for attribution"},
        "humaneval": {"path": "data/sources/HumanEval.jsonl.gz", "url": "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz", "pin": "b9453e8f1865df0a0057a1383767caa400acfbcf", "license_note": "OpenAI HumanEval; MIT license in upstream repo"},
        "gsm8k": {"path": "data/sources/gsm8k-test.jsonl", "url": "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl", "pin": "3101c7d5072418e28b9008a6636bde82a006892c", "license_note": "OpenAI GSM8K; MIT license in upstream repo"},
    }
    for s in sources.values():
        p = RUN / s["path"]
        s["sha256"] = sha256_file(p)
        s["bytes"] = p.stat().st_size

    he = load_jsonl_gz(SRC / "HumanEval.jsonl.gz")
    he.sort(key=lambda x: int(x["task_id"].split("/")[1]))
    gs = load_jsonl(SRC / "gsm8k-test.jsonl")
    wiki = (SRC / "wikitext2-test.txt").read_text(encoding="utf-8")

    # ---- PPL windows: 128 context tokens then 512 scored target tokens ----
    # Use non-overlapping / disjoint source slices from the task-eval selection.
    wiki_text = wiki[:12000]
    code_text = "\n\n".join(x["prompt"] + x["canonical_solution"] + "\n" for x in he[100:108])
    math_text = "\n\n".join(x["question"] + "\n" + x["answer"] for x in gs[800:810])
    json_text = ppl_json_tool_text()
    domain_texts = {"wiki": wiki_text, "code": code_text, "math": math_text, "json_tool": json_text}
    windows = []
    for domain, text in domain_texts.items():
        ids = tokenize(text)
        if len(ids) < PPL_CONTEXT + PPL_TARGET:
            raise SystemExit(f"{domain} only {len(ids)} tokens, need {PPL_CONTEXT + PPL_TARGET}")
        win = pick_window(ids, 0)
        windows.append({
            "domain": domain, "source_text_chars": len(text), "token_count": len(win),
            "token_ids": win, "context_tokens": PPL_CONTEXT, "scored_tokens": PPL_TARGET,
            "source_sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            "description": {"wiki": "WikiText-2 test text (pytorch/examples mirror), first clean window",
                             "code": "HumanEval tasks 100-107: prompt + canonical solution, concatenated",
                             "math": "GSM8K test items 800-809: question + worked answer, concatenated",
                             "json_tool": "hand-authored tool schemas and calls (PPL set, distinct from task suite)"}[domain],
        })
        print(domain, len(ids), "tokens; window selected", flush=True)

    # KL positions: six per domain inside the scored half of each window.
    # Fixed, spread across early/middle/late target tokens.
    kl_positions = []
    for w in windows:
        offsets = [0, 64, 128, 256, 384, 511]
        assert len(offsets) == N_KL_PER_DOMAIN
        for j, off in enumerate(offsets):
            pos = w["context_tokens"] + off
            kl_positions.append({
                "position_id": f"{w['domain']}_p{off:03d}",
                "domain": w["domain"], "window": w["domain"], "target_offset": off,
                "prefix_len": pos,
                "prefix_ids": w["token_ids"][:pos],
                "target_token_id": w["token_ids"][pos],
                "description": "Full-vocabulary next-token distribution after this 128+target-token prefix.",
            })
    # deterministic lengths and ids to make broken edits loud
    ppl_obj = {
        "schema_version": 1, "built_utc": iso_now(), "builder_model": model_id,
        "tokenizer_identity": {"model": model_id, "n_tokens_smoke": len(tokenize("The quick brown fox jumps over the lazy dog."))},
        "context_tokens": PPL_CONTEXT, "scored_tokens_per_domain": PPL_TARGET,
        "sources": sources, "windows": windows,
        "notes": "Only the 512 target tokens in each window are scored, conditioned on the preceding 128-token context. Token IDs are shared by all cores; no chat template is applied.",
    }
    ppl_obj["content_sha256"] = doc_fingerprint({"windows": [w["token_ids"] for w in windows]})
    save_json = __import__("quality_lib").save_json
    save_json(DATA / "ppl_windows.json", ppl_obj)
    save_json(DATA / "kl_positions.json", {
        "schema_version": 1, "built_utc": iso_now(), "builder_model": model_id,
        "positions": kl_positions, "vocab_size": 262144,
        "notes": "Each distribution is the raw target next-token distribution over the full 262144-token vocabulary at prefix_ids. Queried in 128-ID chunks via logprob_token_ids.",
    })

    # ---- Task suite ----
    tasks = []
    # Code: first 24 HumanEval tasks (ID order). PPL code uses tasks 100-107.
    for x in he[:24]:
        tid = x["task_id"]
        tasks.append({
            "id": "he_" + tid.split("/")[1], "family": "code", "source": tid,
            "messages": [{"role": "user", "content": x["prompt"] + "\nComplete the function body. Return only a Python code block containing the complete function, with no explanation."}],
            "entry_point": x["entry_point"], "test": x["test"], "prompt": x["prompt"],
        })
    # Math: first 24 GSM8K test items. PPL math uses items 800-809.
    for i, x in enumerate(gs[:24]):
        ans = x["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        tasks.append({
            "id": f"gsm_{i:03d}", "family": "math", "source": f"gsm8k-test index {i}",
            "messages": [{"role": "user", "content": x["question"] + "\nSolve it. Show concise reasoning and end with the final numeric answer on its own line exactly as: #### <number>"}],
            "answer": ans, "question": x["question"],
        })
    # Hand-authored strict JSON + tool call cases.
    jt = json.load(open("/tmp/json_tool_tasks.json"))
    funcs = []
    for t in jt:
        if t["family"] == "tool_call":
            sig = ", ".join(f"{k}: {type(v).__name__}" for k, v in t["arguments"].items())
            if t["name"] not in [f.split("(")[0] for f in funcs]:
                funcs.append(f"{t['name']}({sig})")
    available = "; ".join(funcs)
    for t in jt:
        if t["family"] == "tool_call":
            messages = [
                {"role": "system", "content": "You are an API router. Available functions: " + available + ". Call exactly one function. Reply with only a valid JSON object of the form {\"name\":\"<function>\",\"arguments\":{...}}, using the exact argument names and types from the signature. Enumerated values: unit is exactly celsius or fahrenheit; sort is exactly price_asc or rating_desc; priority is exactly high, normal or low; mode is exactly transit, driving or walking; target_language is exactly de, en or fr. Do not add keys not listed and do not wrap the JSON in text."},
                {"role": "user", "content": t["user"]},
            ]
            tasks.append({"id": t["id"], "family": "tool_call", "messages": messages,
                          "expected_name": t["name"], "expected_arguments": t["arguments"]})
        else:
            messages = [
                {"role": "system", "content": "Extract the requested data. Reply with only valid JSON. Use exactly the requested keys and no others."},
                {"role": "user", "content": t["user"]},
            ]
            tasks.append({"id": t["id"], "family": "json_schema", "messages": messages,
                          "expected": t["expected"]})

    # Long-context retrieval: generated at build time, six depths/placements.
    unit = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. The harbor was quiet before sunrise, and the ferry left exactly on time. "
    unit_n = len(tokenize(unit))
    long_cases = []
    code_words = ["MARBLE-7391", "ORCHID-5028", "COPPER-1846", "WILLOW-9374", "GRANITE-6205", "CEDAR-4810"]
    for depth in (4096, 16384):
        for j, frac in enumerate((0.2, 0.5, 0.8)):
            # Naive repeat; actual prompt token count measured below.
            reps = (depth - 160) // unit_n
            filler = unit * max(1, reps)
            needle = f"\nThe verification code for this archive is {code_words[j]}.\n"
            cut = int(len(filler) * frac)
            doc = "Read the archive below and answer the question.\n" + filler[:cut] + needle + filler[cut:] + "\nQuestion: What is the verification code? Reply with only the code."
            ids_m = tokenize(doc)  # raw text length is a guide; chat adds template
            long_cases.append({
                "id": f"long_{depth}_{j}", "family": "long_context", "depth_nominal": depth,
                "needle_fraction": frac, "answer": code_words[j], "actual_text_tokens": len(ids_m),
                "messages": [{"role": "user", "content": doc}],
            })
    tasks.extend(long_cases)
    suite = {
        "schema_version": 1, "built_utc": iso_now(), "builder_model": model_id,
        "families": {"code": "HumanEval first 24 tasks, execution tests", "math": "GSM8K test first 24 items, numeric final answer",
                     "tool_call": "20 hand-authored tool routing/argument cases, exact JSON name+arguments",
                     "json_schema": "8 hand-authored strict JSON extraction cases", "long_context": "6 synthetic retrieval prompts at ~4k/~16k text tokens, 3 needle placements"},
        "tasks": tasks,
    }
    save_json(DATA / "task_suite.json", suite)
    print("tasks", len(tasks), "by family", {f: sum(t["family"] == f for t in tasks) for f in ["code", "math", "tool_call", "json_schema", "long_context"]})
    print("kl positions", len(kl_positions), "ppl targets", sum(w["scored_tokens"] for w in windows))


if __name__ == "__main__":
    main()
