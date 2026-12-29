#!/usr/bin/env python3
"""Draw the fixed, category-stratified MMLU-Pro test sample.

Run with a Python that has pyarrow installed. The selected sample itself is
committed, so runners need no parquet dependency.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

RUN = Path(__file__).resolve().parents[1]
SRC = RUN / "data" / "sources" / "MMLU-Pro_test.parquet"
SEED = 20261229
PER_CATEGORY = 30


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = pq.read_table(SRC).to_pylist()
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    rng = random.Random(SEED)
    selected = []
    for category in sorted(by_category):
        pool = sorted(by_category[category], key=lambda r: r["question_id"])
        chosen = rng.sample(pool, PER_CATEGORY)
        for row in chosen:
            idx = int(row["answer_index"])
            options = list(row["options"])
            if idx < 0 or idx >= len(options):
                raise SystemExit(f"answer_index {idx} outside options for {row['question_id']}")
            letters = [chr(ord("A") + i) for i in range(len(options))]
            selected.append({
                "id": f"mmlu_pro_{row['question_id']}",
                "question_id": row["question_id"],
                "category": category,
                "question": row["question"],
                "options": options,
                "letters": letters,
                "answer_index": idx,
                "answer_letter": letters[idx],
                "answer_text": options[idx],
            })
    rng.shuffle(selected)
    sample = {
        "schema_version": 1,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": "TIGER-Lab/MMLU-Pro",
            "url": "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro",
            "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
            "file": "data/test-00000-of-00001.parquet",
            "sha256": sha256_file(SRC),
            "license": "MIT",
            "test_rows": len(rows),
        },
        "selection": {
            "seed": SEED,
            "per_category": PER_CATEGORY,
            "categories": sorted(by_category),
            "method": "for each category, sort test rows by question_id, random.Random(20261229).sample(pool, 30), then shuffle combined list with same RNG",
        },
        "answer_grading": "exact match of the parsed option letter to answer_letter; invalid/unparseable fails",
        "tasks": selected,
    }
    out = RUN / "data" / "mmlu_pro_sample.json"
    out.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n")
    print("wrote", out, "tasks", len(selected))
    print("counts", {c: sum(t["category"] == c for t in selected) for c in sorted(by_category)})
    print("sha256", sha256_file(out))


if __name__ == "__main__":
    main()
