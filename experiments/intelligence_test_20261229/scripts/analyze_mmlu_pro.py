#!/usr/bin/env python3
"""Analyze the frozen MMLU-Pro sample with paired task-cluster bootstrap."""
from __future__ import annotations

import csv
import json
import numpy as np

from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "summary"
OUT.mkdir(exist_ok=True)
ARMS = ["current-nvfp4-0036", "official-base-tp1"]
B = 20000
SEED = 20261229


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ci(vals):
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def main():
    sample = json.loads((RUN / "data" / "mmlu_pro_sample.json").read_text())
    tasks = sample["tasks"]
    by_id = {t["id"]: t for t in tasks}
    seeds = [8101, 8102, 8103]
    maps = {}
    raw_summary = {}
    for arm in ARMS:
        d = json.loads((RUN / "results" / f"mmlu_pro_{arm}.json").read_text())
        if len(d["results"]) != len(tasks) * len(seeds):
            raise SystemExit(f"{arm}: expected {len(tasks) * len(seeds)} results, got {len(d['results'])}")
        m = {}
        for r in d["results"]:
            key = (r["id"], r["seed"])
            if key in m:
                raise SystemExit(f"{arm}: duplicate {key}")
            m[key] = r
        expected = {(t["id"], s) for t in tasks for s in seeds}
        if set(m) != expected:
            raise SystemExit(f"{arm}: key set mismatch")
        http_bad = sum(r.get("http") != 200 for r in m.values())
        if http_bad / len(m) > 0.02:
            raise SystemExit(f"{arm}: HTTP failure rate above frozen 2% abort margin ({http_bad}/{len(m)})")
        maps[arm] = m
        raw_summary[arm] = {
            "results": len(m), "http_non200": http_bad,
            "invalid_parse": sum(bool(r.get("invalid")) for r in m.values()),
            "passed": sum(bool(r.get("passed")) for r in m.values()),
            "accuracy": float(np.mean([bool(r.get("passed")) for r in m.values()])),
            "seeds": seeds,
        }
    per_task = []
    for t in tasks:
        row = {"id": t["id"], "question_id": t["question_id"], "category": t["category"],
               "answer_letter": t["answer_letter"]}
        for arm in ARMS:
            p = [int(bool(maps[arm][(t["id"], s)].get("passed"))) for s in seeds]
            row[f"{arm}_mean"] = float(np.mean(p))
            row[f"{arm}_passes"] = sum(p)
        row["delta_current_minus_official"] = row[f"{ARMS[0]}_mean"] - row[f"{ARMS[1]}_mean"]
        per_task.append(row)
    write_csv(OUT / "mmlu_pro_per_task.csv", per_task)
    rng = np.random.default_rng(SEED)

    def boot_ci(diffs, n_boot=B):
        diffs = np.asarray(diffs)
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        return ci(diffs[idx].mean(axis=1))

    d = np.array([r["delta_current_minus_official"] for r in per_task])
    point = float(d.mean())
    diff_ci = boot_ci(d)
    category_rows = []
    for cat in sorted({t["category"] for t in tasks}):
        sub = [r for r in per_task if r["category"] == cat]
        cd = np.array([r["delta_current_minus_official"] for r in sub])
        category_rows.append({
            "category": cat, "tasks": len(sub), "seeds": len(seeds),
            "current_accuracy": float(np.mean([r[f"{ARMS[0]}_mean"] for r in sub])),
            "official_accuracy": float(np.mean([r[f"{ARMS[1]}_mean"] for r in sub])),
            "delta_current_minus_official_pp": 100.0 * float(cd.mean()),
            "delta_ci95_pp": [100.0 * x for x in boot_ci(cd)],
        })
    write_csv(OUT / "mmlu_pro_categories.csv", category_rows)
    # Seed-level descriptive means (three fixed draws, not independent tasks).
    seed_rows = []
    for seed in seeds:
        seed_rows.append({
            "seed": seed,
            **{f"accuracy_{arm}": float(np.mean([bool(maps[arm][(t["id"], seed)].get("passed")) for t in tasks]))
               for arm in ARMS},
        })
    write_csv(OUT / "mmlu_pro_seeds.csv", seed_rows)
    summary = {
        "schema_version": 1, "protocol": "PROTOCOL.md",
        "sample_sha256": __import__("hashlib").sha256((RUN / "data" / "mmlu_pro_sample.json").read_bytes()).hexdigest(),
        "arms": raw_summary,
        "paired": {"current_minus_official": point, "ci95": diff_ci,
                   "bootstrap": B, "cluster": "420 tasks with replacement, three seed results per sampled task"},
        "per_seed": seed_rows, "categories": category_rows,
        "interpretation": "Exploratory capability check, not a formal IQ score or confirmatory production gate.",
    }
    (OUT / "mmlu_pro_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2)[:6000])


if __name__ == "__main__":
    main()
