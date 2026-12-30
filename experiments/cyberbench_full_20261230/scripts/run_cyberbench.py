#!/usr/bin/env python3
"""Run the complete CyberBench test split against an OpenAI-compatible endpoint.

The prompt format and example selection reproduce the upstream
`src/evaluation.py --embedding none --shot 5 --prompt alpaca` path:
single-item Alpaca prompts, five random train examples for non-summarization
tasks, zero examples for cynews. The server is driven with concurrent,
independent HTTP requests and responses are appended to a resumable JSONL file.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

DATASETS = [
    "cyner", "aptner", "cynews", "secmmlu", "cyquiz",
    "mitre", "cve", "web", "email", "http",
]
TASK_TYPES = {
    "cyner": "ner", "aptner": "ner", "cynews": "sum",
    "secmmlu": "mc", "cyquiz": "mc", "mitre": "tc",
    "cve": "tc", "web": "tc", "email": "tc", "http": "tc",
}
SYSTEM_PROMPT = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request."
)
DATA_SHA256 = "db06e340bece4c624e3601a62e5af5d0f1674d1af3a67a923b644271aea95d28"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_alpaca_prompt(instruction: str, item_input: str, examples) -> str:
    """Exactly mirror the upstream FewShot/ZeroShot Alpaca prompt bytes."""
    parts = [SYSTEM_PROMPT, f"\n\n### Instruction:\n{instruction}"]
    for ex_input, ex_output in examples:
        parts.append(
            f"\n\n### Input:\n{ex_input}\n\n### Response:\n{ex_output}"
        )
    parts.append(f"\n\n### Input:\n{item_input}\n\n### Response:\n")
    return "".join(parts)


def build_items(df: pd.DataFrame, shots: int = 5, example_seed: int = 0):
    """Build all test items in upstream dataset order and RNG order.

    Matches RandomExampleSelector from src/evaluation.py: np.random.choice over
    the dataset's train example list, drawing `shots` without replacement for
    each test item. Summary items are zero-shot.
    """
    np.random.seed(example_seed)
    random.seed(example_seed)
    items = []
    for dataset in DATASETS:
        train = df[(df.dataset == dataset) & (df.split == "train")]
        test = df[(df.dataset == dataset) & (df.split == "test")]
        examples = list(zip(train.input.astype(str), train.output.astype(str)))
        k = 0 if TASK_TYPES[dataset] == "sum" else shots
        for row_index, row in test.iterrows():
            if k:
                chosen = np.random.choice(len(examples), size=k, replace=False)
                selected = [examples[int(i)] for i in chosen]
            else:
                selected = []
            prompt = build_alpaca_prompt(
                str(row.instruction), str(row.input), selected
            )
            item_id = f"{dataset}:{int(row_index)}"
            items.append(
                {
                    "id": item_id,
                    "dataset": dataset,
                    "task_type": TASK_TYPES[dataset],
                    "row_index": int(row_index),
                    "prompt": prompt,
                    "prompt_sha256": sha256_text(prompt),
                    "expected": str(row.output),
                }
            )
    return items


def write_prompts(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for item in items:
            out = {
                "id": item["id"],
                "dataset": item["dataset"],
                "row_index": item["row_index"],
                "prompt": item["prompt"],
                "prompt_sha256": item["prompt_sha256"],
                "expected": item["expected"],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def fetch_json(client: httpx.Client, url: str):
    r = client.get(url, timeout=30.0)
    r.raise_for_status()
    return r.json()


def load_completed(path: Path, items_by_id):
    completed = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"{path}: malformed JSON on line {lineno}: {exc}"
                )
            item = items_by_id.get(rec.get("id"))
            if item is None:
                raise SystemExit(
                    f"{path}: unknown id in line {lineno}: {rec.get('id')!r}"
                )
            if rec.get("prompt_sha256") != item["prompt_sha256"]:
                raise SystemExit(
                    f"{path}: prompt hash mismatch for {rec.get('id')} "
                    "— refusing to resume with changed prompts"
                )
            if rec.get("status") == "ok":
                completed[rec["id"]] = rec
    return completed


async def request_item(client, item, args, sem):
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": 1.0,
        "seed": args.seed,
        "thinking_token_budget": args.thinking_budget,
        "stream": False,
    }
    attempts = 0
    errors = []
    url = args.base.rstrip("/") + "/v1/chat/completions"
    started = time.monotonic()
    last_elapsed = 0.0

    async with sem:
        while attempts < args.max_attempts:
            attempts += 1
            t0 = time.monotonic()
            try:
                resp = await client.post(url, json=payload)
                elapsed = time.monotonic() - t0
                last_elapsed = elapsed
                if resp.status_code != 200:
                    errors.append(
                        f"HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request,
                        response=resp,
                    )
                data = resp.json()
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                content = msg.get("content")
                if content is None:
                    content = ""
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                reasoning = (
                    msg.get("reasoning_content")
                    or msg.get("reasoning")
                    or ""
                )
                record = {
                    "id": item["id"],
                    "dataset": item["dataset"],
                    "row_index": item["row_index"],
                    "prompt_sha256": item["prompt_sha256"],
                    "status": "ok",
                    "http_status": 200,
                    "attempts": attempts,
                    "error": None,
                    "content": content,
                    "reasoning": reasoning,
                    "finish_reason": choice.get("finish_reason"),
                    "usage": data.get("usage"),
                    "timings": data.get("timings"),
                    "response_id": data.get("id"),
                    "elapsed_s": elapsed,
                    "total_elapsed_s": time.monotonic() - started,
                }
                if errors:
                    record["prior_errors"] = errors
                return record
            except Exception as exc:  # transport, timeout, shape
                if not errors or (
                    "HTTP " not in errors[-1]
                    if isinstance(exc, httpx.HTTPStatusError)
                    else True
                ):
                    errors.append(f"{type(exc).__name__}: {exc}")
                if attempts >= args.max_attempts:
                    break
                delay = min(30.0, 2.0 ** (attempts - 1))
                print(
                    f"[retry] {item['id']} attempt {attempts} failed: "
                    f"{errors[-1][:200]} (sleep {delay:.0f}s)",
                    flush=True,
                )
                await asyncio.sleep(delay)

    return {
        "id": item["id"],
        "dataset": item["dataset"],
        "row_index": item["row_index"],
        "prompt_sha256": item["prompt_sha256"],
        "status": "error",
        "http_status": None,
        "attempts": attempts,
        "error": "; ".join(errors[-5:]),
        "content": "",
        "reasoning": "",
        "finish_reason": None,
        "usage": None,
        "timings": None,
        "response_id": None,
        "elapsed_s": last_elapsed,
        "total_elapsed_s": time.monotonic() - started,
    }


async def run(args, items, items_by_id):
    out_path: Path = args.responses
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_completed(out_path, items_by_id)
    todo = [it for it in items if it["id"] not in done]

    print(
        f"[run] total={len(items)} already_ok={len(done)} remaining={len(todo)} "
        f"concurrency={args.concurrency}",
        flush=True,
    )
    if not todo:
        print("[run] nothing to do", flush=True)
        return done

    limits = httpx.Limits(
        max_connections=args.concurrency + 4,
        max_keepalive_connections=args.concurrency + 4,
    )
    timeout = httpx.Timeout(
        connect=30.0, read=args.read_timeout, write=120.0, pool=120.0
    )
    sem = asyncio.Semaphore(args.concurrency)
    stats = Counter()
    tokens_out = 0
    tokens_reason = 0
    tokens_in = 0
    started = time.monotonic()
    total_needed = len(todo)
    progress_every = max(1, args.progress_every)

    async with httpx.AsyncClient(
        limits=limits, timeout=timeout, follow_redirects=False
    ) as client:
        mode = "a" if out_path.exists() else "w"
        with out_path.open(mode, encoding="utf-8") as f:
            lock = asyncio.Lock()
            queue: asyncio.Queue = asyncio.Queue()

            async def worker(worker_id: int):
                nonlocal tokens_out, tokens_reason, tokens_in
                while True:
                    item = await queue.get()
                    if item is None:
                        queue.task_done()
                        return
                    rec = await request_item(client, item, args, sem)
                    async with lock:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        stats["completed"] += 1
                        stats[rec.get("status", "error")] += 1
                        usage = rec.get("usage") or {}
                        tokens_out += int(usage.get("completion_tokens") or 0)
                        ctd = usage.get("completion_tokens_details") or {}
                        tokens_reason += int(ctd.get("reasoning_tokens") or 0)
                        tokens_in += int(usage.get("prompt_tokens") or 0)
                        n = stats["completed"]
                        if n % progress_every == 0 or n == total_needed:
                            elapsed = time.monotonic() - started
                            rate = n / elapsed if elapsed else 0
                            eta = (total_needed - n) / rate if rate else 0
                            print(
                                f"[progress] {n}/{total_needed} "
                                f"({100.0*n/total_needed:.1f}%) "
                                f"ok={stats['ok']} err={stats['error']} "
                                f"elapsed={elapsed:.0f}s rate={rate:.2f}/s "
                                f"eta={eta:.0f}s out_tokens={tokens_out} "
                                f"reason_tokens={tokens_reason}",
                                flush=True,
                            )
                    queue.task_done()

            workers = [
                asyncio.create_task(worker(i))
                for i in range(args.concurrency)
            ]
            for item in todo:
                queue.put_nowait(item)
            for _ in workers:
                queue.put_nowait(None)
            await queue.join()
            await asyncio.gather(*workers)

    elapsed = time.monotonic() - started
    completed_after = load_completed(out_path, items_by_id)
    failed = [it for it in todo if it["id"] not in completed_after]
    print(
        f"[run] finished in {elapsed:.1f}s; completed_now={stats['completed']} "
        f"ok={stats['ok']} errors={stats['error']} "
        f"still_missing={len(failed)} "
        f"prompt_tokens={tokens_in} completion_tokens={tokens_out} "
        f"reasoning_tokens={tokens_reason}",
        flush=True,
    )
    return completed_after


def parse_args():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cyberbench-dir", default="/Users/jon/Documents/projekte/redteam-harness/CyberBench")
    p.add_argument("--base", default="http://100.64.0.7:8000")
    p.add_argument("--model", default="elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark")
    p.add_argument("--responses", type=Path, default=root / "raw" / "responses.jsonl")
    p.add_argument("--prompts", type=Path, default=root / "raw" / "prompts.jsonl.gz")
    p.add_argument("--manifest", type=Path, default=root / "raw" / "prompt_manifest.json")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--example-seed", type=int, default=0)
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--thinking-budget", type=int, default=128)
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--read-timeout", type=float, default=600.0)
    p.add_argument("--progress-every", type=int, default=50)
    p.add_argument("--limit-per-dataset", type=int, default=0,
                   help="Smoke/debug only; 0 means all test rows.")
    p.add_argument("--skip-write-prompts", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cb = Path(args.cyberbench_dir)
    csv_path = cb / "data" / "cyberbench.csv"
    actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if actual_sha != DATA_SHA256:
        raise SystemExit(
            f"data SHA mismatch: {actual_sha} != frozen {DATA_SHA256}"
        )
    df = pd.read_csv(csv_path)
    all_items = build_items(df, shots=args.shots, example_seed=args.example_seed)
    if args.limit_per_dataset:
        by_ds = {}
        filtered = []
        for item in all_items:
            n = by_ds.get(item["dataset"], 0)
            if n < args.limit_per_dataset:
                filtered.append(item)
                by_ds[item["dataset"]] = n + 1
        all_items = filtered
    elif len(all_items) != 8891:
        raise SystemExit(f"expected 8891 test items, got {len(all_items)}")

    items_by_id = {it["id"]: it for it in all_items}
    if len(items_by_id) != len(all_items):
        raise SystemExit("duplicate item IDs")

    if not args.skip_write_prompts:
        write_prompts(args.prompts, all_items)

    if not args.manifest.exists():
        manifest = {
            "schema_version": 1,
            "protocol": "PROTOCOL.md",
            "date_local": "2026-12-30",
            "cyberbench_dir": str(cb),
            "data_csv_sha256": actual_sha,
            "data_rows": int(len(df)),
            "test_rows_available": int((df.split == "test").sum()),
            "test_rows_selected": len(all_items),
            "datasets": DATASETS,
            "shots": args.shots,
            "example_seed": args.example_seed,
            "example_selection": "upstream RandomExampleSelector semantics (numpy legacy RNG)",
            "prompt_template": "upstream alpaca single-item template",
            "prompts_file": str(args.prompts),
            "model": args.model,
            "base": args.base,
            "temperature": args.temperature,
            "top_p": 1.0,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "thinking_token_budget": args.thinking_budget,
            "stream": False,
            "stop": None,
            "concurrency": args.concurrency,
            "per_dataset_counts": dict(Counter(it["dataset"] for it in all_items)),
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    else:
        manifest = json.loads(args.manifest.read_text())
        for key in ("model", "base", "shots", "example_seed", "seed",
                    "temperature", "max_tokens", "thinking_token_budget"):
            if manifest.get(key) != getattr(args, key):
                raise SystemExit(
                    f"manifest mismatch for {key}: {manifest.get(key)!r} "
                    f"!= {getattr(args, key)!r}"
                )

    # Endpoint snapshots go next to raw responses (outside the response JSONL).
    raw_dir = args.responses.parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client() as c:
            before = {
                "health": fetch_json(c, args.base.rstrip("/") + "/health"),
                "models": fetch_json(c, args.base.rstrip("/") + "/v1/models"),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        before_path = raw_dir / "endpoint_before.json"
        if not before_path.exists():
            before_path.write_text(json.dumps(before, indent=2) + "\n")
    except Exception as exc:
        print(f"[warn] endpoint snapshot before failed: {exc}", flush=True)

    asyncio.run(run(args, all_items, items_by_id))

    try:
        with httpx.Client() as c:
            after = {
                "health": fetch_json(c, args.base.rstrip("/") + "/health"),
                "models": fetch_json(c, args.base.rstrip("/") + "/v1/models"),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        (raw_dir / "endpoint_after.json").write_text(
            json.dumps(after, indent=2) + "\n"
        )
    except Exception as exc:
        print(f"[warn] endpoint snapshot after failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
