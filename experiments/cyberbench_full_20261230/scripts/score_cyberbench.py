#!/usr/bin/env python3
"""Score a completed CyberBench run with the upstream evaluator.

Reads the resumable raw JSONL produced by run_cyberbench.py, validates exact
coverage and prompt hashes, then calls upstream evaluate_responses() for every
dataset. Writes per-dataset metric files and a consolidated summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import statistics
from collections import Counter
from pathlib import Path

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
PRIMARY = {
    "cyner": ("f1_score", "F1 (micro)"),
    "aptner": ("f1_score", "F1 (micro)"),
    "cynews": ("rouge1", "ROUGE-1"),
    "secmmlu": ("accuracy", "Accuracy"),
    "cyquiz": ("accuracy", "Accuracy"),
    "mitre": ("accuracy", "Accuracy"),
    "cve": ("accuracy", "Accuracy"),
    "web": ("f1_score", "F1 (binary)"),
    "email": ("f1_score", "F1 (binary)"),
    "http": ("f1_score", "F1 (binary)"),
}


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cyberbench-dir", default="/Users/jon/Documents/projekte/redteam-harness/CyberBench")
    ap.add_argument("--responses", type=Path, default=root / "raw" / "responses.jsonl")
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--summary-dir", type=Path, default=root / "summary")
    ap.add_argument("--manifest", type=Path, default=root / "raw" / "prompt_manifest.json")
    args = ap.parse_args()

    cb = Path(args.cyberbench_dir)
    sys.path.insert(0, str(cb / "src"))
    os.environ.setdefault("HF_HOME", str(cb / ".hf-cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from evaluation import evaluate_responses  # noqa: E402
    from run_cyberbench import build_items, DATA_SHA256  # noqa: E402

    csv_path = cb / "data" / "cyberbench.csv"
    actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if actual_sha != DATA_SHA256:
        raise SystemExit(f"data SHA mismatch: {actual_sha}")
    df = pd.read_csv(csv_path)
    manifest = json.loads(args.manifest.read_text())
    items = build_items(
        df, shots=int(manifest["shots"]),
        example_seed=int(manifest["example_seed"]),
    )
    items_by_id = {it["id"]: it for it in items}

    records = {}
    duplicate_ids = []
    with args.responses.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["id"] in records:
                duplicate_ids.append(rec["id"])
            records[rec["id"]] = rec
    missing = sorted(set(items_by_id) - set(records))
    extra = sorted(set(records) - set(items_by_id))
    bad_hash = sorted(
        rec["id"] for rec in records.values()
        if rec.get("prompt_sha256") != items_by_id.get(rec.get("id"), {}).get("prompt_sha256")
    )
    not_ok = sorted(
        rid for rid, rec in records.items() if rec.get("status") != "ok"
    )
    if duplicate_ids or missing or extra or bad_hash or not_ok:
        raise SystemExit(
            "incomplete/invalid response set: "
            f"duplicate={len(duplicate_ids)} missing={len(missing)} "
            f"extra={len(extra)} bad_hash={len(bad_hash)} not_ok={len(not_ok)}; "
            f"examples={missing[:3] + extra[:3] + not_ok[:3]}"
        )
    if len(records) != 8891:
        raise SystemExit(f"expected 8891 records, got {len(records)}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    # Build one scored dataframe per dataset in the original test order.
    per_ds = []
    all_metrics = {}
    all_counts = {}
    for dataset in DATASETS:
        test_rows = items_by_id
        ds_items = sorted(
            [it for it in items if it["dataset"] == dataset],
            key=lambda x: x["row_index"],
        )
        gold = []
        pred = []
        for it in ds_items:
            rec = records[it["id"]]
            target = df.loc[it["row_index"], "output"]
            gold.append("" if pd.isna(target) else str(target))
            content = rec.get("content")
            pred.append("" if content is None else str(content))

        scored = pd.DataFrame({"output": gold, "response": pred})
        metric_path = args.results_dir / f"{dataset}.json"
        metrics = evaluate_responses(scored, dataset)
        metrics = {k: float(v) for k, v in metrics.items()}
        all_metrics[dataset] = metrics
        metric_path.write_text(json.dumps(metrics, indent=2) + "\n")

        recs = [records[it["id"]] for it in ds_items]
        finishes = Counter(r.get("finish_reason") for r in recs)
        empties = sum(1 for r in recs if not (r.get("content") or "").strip())
        usage = [r.get("usage") or {} for r in recs]
        completion_tokens = sum(int(u.get("completion_tokens") or 0) for u in usage)
        reasoning_tokens = sum(
            int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            for u in usage
        )
        prompt_tokens = sum(int(u.get("prompt_tokens") or 0) for u in usage)
        elapsed = sum(float(r.get("elapsed_s") or 0) for r in recs)
        all_counts[dataset] = {
            "n": len(recs),
            "nonempty": len(recs) - empties,
            "empty": empties,
            "finish_reasons": dict(finishes),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "mean_prompt_tokens": prompt_tokens / len(recs),
            "mean_completion_tokens": completion_tokens / len(recs),
            "mean_reasoning_tokens": reasoning_tokens / len(recs),
            "mean_elapsed_s": elapsed / len(recs),
        }
        key = PRIMARY[dataset][0]
        per_ds.append(
            {
                "dataset": dataset,
                "task_type": TASK_TYPES[dataset],
                "n": len(recs),
                "primary_metric": key,
                "primary_label": PRIMARY[dataset][1],
                "primary_value": metrics[key],
                "metrics": metrics,
                "nonempty": len(recs) - empties,
                "empty": empties,
                "finish_stop": finishes.get("stop", 0),
                "finish_length": finishes.get("length", 0),
            }
        )
        print(
            f"[score] {dataset:8} n={len(recs):4} "
            f"{PRIMARY[dataset][1]}={metrics[key]:.6f} "
            f"empty={empties} finishes={dict(finishes)}",
            flush=True,
        )

    macro_primary = sum(x["primary_value"] for x in per_ds) / len(per_ds)
    all_records = list(records.values())
    latencies = [float(r.get("elapsed_s") or 0) for r in all_records]
    totals = {
        "n_items": len(records),
        "http_200": sum(1 for r in records.values() if r.get("http_status") == 200),
        "attempts_gt_1": sum(
            1 for r in records.values() if int(r.get("attempts") or 0) > 1
        ),
        "empty_content": sum(
            1 for r in records.values()
            if not (r.get("content") or "").strip()
        ),
        "finish_stop": sum(
            1 for r in records.values() if r.get("finish_reason") == "stop"
        ),
        "finish_length": sum(
            1 for r in records.values() if r.get("finish_reason") == "length"
        ),
        "prompt_tokens": sum(v["prompt_tokens"] for v in all_counts.values()),
        "completion_tokens": sum(v["completion_tokens"] for v in all_counts.values()),
        "reasoning_tokens": sum(v["reasoning_tokens"] for v in all_counts.values()),
        "content_tokens": (
            sum(v["completion_tokens"] for v in all_counts.values())
            - sum(v["reasoning_tokens"] for v in all_counts.values())
        ),
        "mean_latency_s": statistics.fmean(latencies),
        "median_latency_s": statistics.median(latencies),
        "p95_latency_s": sorted(latencies)[int(0.95 * len(latencies)) - 1],
    }
    run_log = root / "logs" / "run.log"
    if run_log.exists():
        matches = re.findall(
            r"\[progress\] 8891/8891 .*?elapsed=(\d+)s", run_log.read_text()
        )
        if matches:
            totals["wall_elapsed_s"] = int(matches[-1])
            totals["requests_per_s"] = len(records) / int(matches[-1])
    all_metrics_out = {
        "schema_version": 1,
        "benchmark": "JPMorgan Chase CyberBench — full official test split",
        "model": manifest["model"],
        "endpoint": manifest["base"],
        "data_csv_sha256": actual_sha,
        "n_items": len(records),
        "metrics": all_metrics,
        "primary_metrics": {
            row["dataset"]: {
                "metric": row["primary_metric"],
                "label": row["primary_label"],
                "value": row["primary_value"],
            }
            for row in per_ds
        },
        "macro_primary_unweighted": macro_primary,
        "coverage": all_counts,
        "totals": totals,
        "protocol": manifest,
        "notes": [
            "All 8891 test items were run once; no subsetting or item filtering.",
            "T=1 sampling because the serving core clamps T=0 to 1.0.",
            "Scores are the upstream evaluate_responses() metrics.",
        ],
    }
    (args.summary_dir / "all_metrics.json").write_text(
        json.dumps(all_metrics_out, indent=2) + "\n"
    )

    rows = []
    for row in per_ds:
        m = row["metrics"]
        rows.append(
            {
                "dataset": row["dataset"],
                "task_type": row["task_type"],
                "n": row["n"],
                "primary_metric": row["primary_metric"],
                "primary_label": row["primary_label"],
                "primary_value": row["primary_value"],
                "all_metrics_json": json.dumps(m, sort_keys=True),
                "nonempty": row["nonempty"],
                "empty": row["empty"],
                "finish_stop": row["finish_stop"],
                "finish_length": row["finish_length"],
            }
        )
    pd.DataFrame(rows).to_csv(args.summary_dir / "summary.csv", index=False)

    # Markdown table useful for the report and wiki.
    with (args.summary_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("| Dataset | Task | n | Primary metric | Score | Empty | Length-truncated |\n")
        f.write("| --- | --- | ---: | --- | ---: | ---: | ---: |\n")
        for row in per_ds:
            f.write(
                f"| {row['dataset']} | {row['task_type']} | {row['n']} | "
                f"{row['primary_label']} | {row['primary_value']:.4f} | "
                f"{row['empty']} | {row['finish_length']} |\n"
            )
        f.write(f"\nMacro primary metric (unweighted over 10 datasets): "
                f"{macro_primary:.4f}\n")

    print(f"[score] macro primary = {macro_primary:.6f}", flush=True)


if __name__ == "__main__":
    main()
