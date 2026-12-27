#!/usr/bin/env python3
"""Freeze the independent confirmatory corpus and task bank.

No model answers are requested here: only the tokenizer is used. All source
files are stored under data/sources with hashes, and the exact slices are
documented so that a rerun is auditable.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from quality_lib import RUN, get_model_id, tokenize

DATA = RUN / "data"
SRC = DATA / "sources"
CTX = 128
TARGET = 512
WINDOWS_PER_DOMAIN = 4
TOKENS_PER_DOMAIN = TARGET * WINDOWS_PER_DOMAIN

SOURCE_INFO = {
    "wikitext2-test.txt": {
        "url": "https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/test.txt",
        "pin": "acc295dc7b90714f1bf47f06004fc19a7fe235c4",
        "note": "WikiText-2 test split via pytorch/examples; prior study used chars [0,12000), this uses a disjoint later slice",
    },
    "HumanEval.jsonl.gz": {
        "url": "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
        "pin": "b9453e8f1865df0a0057a1383767caa400acfbcf",
        "note": "OpenAI HumanEval; MIT",
    },
    "gsm8k-test.jsonl": {
        "url": "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        "pin": "3101c7d5072418e28b9008a6636bde82a006892c",
        "note": "OpenAI GSM8K test; MIT",
    },
    "BFCL_v3_simple.json": {
        "url": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/BFCL_v3_simple.json",
        "pin": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "note": "BFCL v3 simple questions; used for the confirmatory task bank only",
    },
    "BFCL_v3_simple_answers.jsonl": {
        "url": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/possible_answer/BFCL_v3_simple.json",
        "pin": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "note": "BFCL v3 simple possible answers",
    },
    "BFCL_v3_multiple.json": {
        "url": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/BFCL_v3_multiple.json",
        "pin": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "note": "BFCL v3 multiple questions; used only as external held-out tool text for PPL, distinct from the task bank",
    },
    "BFCL_v3_multiple_answers.jsonl": {
        "url": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/possible_answer/BFCL_v3_multiple.json",
        "pin": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "note": "BFCL v3 multiple possible answers",
    },
}


def sha256_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_type(x):
    if isinstance(x, dict):
        return {k: canonical_type(v) for k, v in x.items()}
    if isinstance(x, list):
        return [canonical_type(v) for v in x]
    if x == "dict":
        return "object"
    if x in ("list", "tuple", "set"):
        return "array"
    if x == "float":
        return "number"
    if x == "str":
        return "string"
    if x == "int":
        return "integer"
    if x == "bool":
        return "boolean"
    return x


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    model_id = get_model_id()
    sources = {}
    for name, info in SOURCE_INFO.items():
        p = SRC / name
        sources[name] = dict(info, path="data/sources/" + name, bytes=p.stat().st_size,
                             sha256=sha256_file(p))

    he = [json.loads(l) for l in gzip.open(SRC / "HumanEval.jsonl.gz", "rt", encoding="utf-8")]
    he.sort(key=lambda x: int(x["task_id"].split("/")[1]))
    gs = jsonl(SRC / "gsm8k-test.jsonl")
    wiki = (SRC / "wikitext2-test.txt").read_text(encoding="utf-8")
    bfcl_q = jsonl(SRC / "BFCL_v3_simple.json")
    bfcl_a = {x["id"]: x for x in jsonl(SRC / "BFCL_v3_simple_answers.jsonl")}
    bfcl_mq = jsonl(SRC / "BFCL_v3_multiple.json")
    bfcl_ma = {x["id"]: x for x in jsonl(SRC / "BFCL_v3_multiple_answers.jsonl")}
    assert len(bfcl_q) == 400 and len(bfcl_a) == 400 and len(bfcl_mq) == 200 and len(bfcl_ma) == 200

    # Disjoint from the first study: new char/item ranges and a new tool dataset.
    wiki_slice = wiki[12000:50000]
    code_slice = [he[i] for i in range(24, 80)]
    math_slice = gs[24:224]
    multiple_slice = bfcl_mq[:80]
    texts = {
        "wiki": wiki_slice,
        "code": "\n\n".join(x["prompt"] + x["canonical_solution"] + "\n" for x in code_slice),
        "math": "\n\n".join(x["question"] + "\n" + x["answer"] for x in math_slice),
        "bfcl_multiple": "\n\n".join(
            json.dumps({"question": x["question"], "reference": bfcl_ma[x["id"]]["ground_truth"]},
                       ensure_ascii=False, sort_keys=True)
            for x in multiple_slice),
    }
    descriptions = {
        "wiki": "WikiText-2 test chars [12000,50000) (disjoint from prior study's [0,12000))",
        "code": "HumanEval tasks 024-079 (80 tasks): prompt + canonical solution",
        "math": "GSM8K test items 024-223 (200 items): question + worked answer",
        "bfcl_multiple": "BFCL v3 multiple items multiple_0..multiple_79: question + possible-answer reference",
    }
    windows = []
    for domain, text in texts.items():
        ids = tokenize(text)
        need = WINDOWS_PER_DOMAIN * (CTX + TARGET)
        if len(ids) < need:
            raise SystemExit(f"{domain}: only {len(ids)} tokens, need {need}")
        selected = ids[:need]
        for wi in range(WINDOWS_PER_DOMAIN):
            win = selected[wi * (CTX + TARGET):(wi + 1) * (CTX + TARGET)]
            windows.append({
                "id": f"{domain}_{wi}", "domain": domain, "window_index": wi,
                "context_tokens": CTX, "scored_tokens": TARGET,
                "token_ids": win, "source_text_chars": len(text),
                "source_slice": descriptions[domain],
                "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })
        print(domain, "tokenized", len(ids), "used first", need)
    ppl = {
        "schema_version": 1, "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder_model": model_id, "sources": sources,
        "context_tokens": CTX, "scored_tokens_per_window": TARGET,
        "windows_per_domain": WINDOWS_PER_DOMAIN,
        "domains": descriptions,
        "window_scheme": "four disjoint consecutive windows per domain; first 128 tokens of each window are context and the following 512 are scored",
        "windows": windows,
    }
    ppl["content_sha256"] = hashlib.sha256(
        json.dumps([w["token_ids"] for w in windows], separators=(",", ":")).encode()).hexdigest()
    (DATA / "confirmatory_ppl_windows.json").write_text(json.dumps(ppl, ensure_ascii=False, indent=2) + "\n")

    # BFCL single-call task bank. This is a local, fixed JSON-output protocol over
    # the public BFCL v3 simple questions, not the official BFCL leaderboard harness.
    bfcl_tasks = []
    for q in bfcl_q:
        qid = q["id"]
        answer = bfcl_a[qid]["ground_truth"]
        functions = []
        for fn in q["function"]:
            f = dict(fn)
            f["parameters"] = canonical_type(f.get("parameters", {}))
            functions.append(f)
        question = q["question"]
        user_texts = [m.get("content", "") for turn in question for m in turn if m.get("role") == "user"]
        if not user_texts:
            raise SystemExit(f"no user message in {qid}")
        messages = [
            {"role": "system", "content":
                "You are a tool router. You receive JSON function specifications and a user request. "
                "Choose exactly one function and produce its arguments. Reply with only one JSON object "
                "of the form {\"name\":\"<function name>\",\"arguments\":{...}}. No Markdown fences, "
                "no commentary, no extra keys. Use the exact argument names and JSON types. Omit optional "
                "arguments unless required by the request."},
            {"role": "user", "content":
                "Available functions (JSON):\n" + json.dumps(functions, ensure_ascii=False,
                                                               separators=(",", ":")) +
                "\n\nRequest: " + "\n".join(user_texts)},
        ]
        bfcl_tasks.append({
            "id": "bfcl_" + qid, "family": "bfcl_tool_call", "source": qid,
            "messages": messages, "expected_answers": answer,
            "functions": functions,
        })

    tasks = list(bfcl_tasks)
    for x in he[24:64]:
        num = int(x["task_id"].split("/")[1])
        tasks.append({
            "id": f"he_{num:03d}", "family": "code", "source": x["task_id"],
            "messages": [{"role": "user", "content":
                x["prompt"] + "\nComplete the function body. Return only a Python code block "
                "containing the complete function, with no explanation."}],
            "entry_point": x["entry_point"], "test": x["test"], "prompt": x["prompt"],
        })
    for i in range(24, 124):
        x = gs[i]
        ans = x["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        tasks.append({
            "id": f"gsm_{i:03d}", "family": "math", "source": f"gsm8k-test index {i}",
            "messages": [{"role": "user", "content":
                x["question"] + "\nSolve it. Show concise reasoning and end with the final numeric "
                "answer on its own line exactly as: #### <number>"}],
            "answer": ans, "question": x["question"],
        })
    suite = {
        "schema_version": 1, "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder_model": model_id, "sources": sources,
        "description": "Independent confirmatory task bank: BFCL v3 simple (400, local JSON-call protocol), HumanEval 24-63 (40, executable), GSM8K 24-123 (100, numeric)",
        "seeds": [7301, 7302, 7303],
        "families": {
            "bfcl_tool_call": "400 BFCL v3 simple questions, scored by frozen possible-answer checker in run_confirmatory_tasks.py",
            "code": "40 held-out HumanEval tasks, executed with their tests",
            "math": "100 held-out GSM8K items, exact final numeric answer",
        },
        "tasks": tasks,
    }
    (DATA / "confirmatory_task_suite.json").write_text(json.dumps(suite, ensure_ascii=False, indent=2) + "\n")
    print("wrote", len(windows), "PPL windows,", len(tasks), "tasks")
    print("task families", {f: sum(t["family"] == f for t in tasks) for f in sorted({t["family"] for t in tasks})})


if __name__ == "__main__":
    main()
