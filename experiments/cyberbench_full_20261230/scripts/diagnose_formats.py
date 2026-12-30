#!/usr/bin/env python3
"""Record answer-format diagnostics for the full CyberBench run.

The official scores stay authoritative; this file only quantifies empty
answers, JSON validity, label values, and truncated generations.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = Path("/Users/jon/Documents/projekte/redteam-harness/CyberBench/data/cyberbench.csv")


def main():
    df = pd.read_csv(CSV)
    recs_by_ds = {}
    for line in (ROOT / "raw" / "responses.jsonl").open():
        rec = json.loads(line)
        recs_by_ds.setdefault(rec["dataset"], {})[rec["row_index"]] = rec

    out = {"datasets": {}, "finish_length_ids": []}
    for dataset, recs in recs_by_ds.items():
        test = df[(df.dataset == dataset) & (df.split == "test")]
        diag = {
            "n": len(test),
            "empty_content": sum(not r["content"].strip() for r in recs.values()),
            "finish_reasons": dict(Counter(r["finish_reason"] for r in recs.values())),
        }
        if dataset in {"secmmlu", "cyquiz"}:
            diag["answer_values"] = dict(
                Counter(recs[i]["content"].strip() for i in test.index)
            )
            diag["non_letter"] = [
                {
                    "row_index": int(i),
                    "answer": recs[i]["content"].strip(),
                    "gold": str(test.loc[i, "output"]),
                }
                for i in test.index
                if recs[i]["content"].strip() not in {"A", "B", "C", "D"}
            ]
        elif dataset in {"web", "email", "http"}:
            diag["answer_values"] = dict(
                Counter(recs[i]["content"].strip() for i in test.index)
            )
            allowed = {"web": {"phishing", "legitimate"},
                       "email": {"phishing", "safe"},
                       "http": {"anomalous", "normal"}}[dataset]
            diag["other_values"] = dict(
                Counter(
                    recs[i]["content"].strip()
                    for i in test.index
                    if recs[i]["content"].strip() not in allowed
                )
            )
        elif dataset in {"cyner", "aptner"}:
            invalid = 0
            types = Counter()
            for r in recs.values():
                try:
                    obj = json.loads(r["content"])
                    assert isinstance(obj, dict) and all(
                        isinstance(v, list) and all(isinstance(x, str) for x in v)
                        for v in obj.values()
                    )
                    types.update(obj.keys())
                except Exception:
                    invalid += 1
            diag["invalid_json"] = invalid
            diag["entity_type_usage"] = dict(types.most_common())
        for i in test.index:
            if recs[i]["finish_reason"] != "stop":
                out["finish_length_ids"].append(
                    {
                        "id": f"{dataset}:{int(i)}",
                        "finish_reason": recs[i]["finish_reason"],
                        "content_prefix": recs[i]["content"][:200],
                    }
                )
        out["datasets"][dataset] = diag

    (ROOT / "summary" / "format_diagnostics.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
