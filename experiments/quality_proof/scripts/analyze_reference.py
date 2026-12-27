#!/usr/bin/env python3
"""External official-reference summaries on the confirmatory corpus/tasks.

The official TP1 run is a reference, not one of the two preregistered head
arms. Its PPL was collected with parallel independent windows on a fresh cache
(same per-target requests); its task runs use the same frozen task bank.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
RUN = HERE.parents[1]
OUT = RUN / "summary"
ARMS = ["official-base-tp1", "dual-nvfp4-0036", "dual-mxfp8-head"]
B = 20000
SEED = 2026122701


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    data = json.load(open(RUN / "data" / "confirmatory_ppl_windows.json"))
    windows = data["windows"]
    rng = np.random.default_rng(SEED)
    ppl = {}
    arrays = {}
    for arm in ARMS:
        d = json.load(open(RUN / "ppl" / f"ppl_{arm}.json"))
        vals = np.array([v for w in d["windows"] for v in w["target_logprobs"]], dtype=np.float64)
        if len(vals) != 8192 or not np.isfinite(vals).all():
            raise SystemExit(f"{arm}: incomplete PPL")
        arrays[arm] = vals
        ppl[arm] = {"targets": len(vals), "mean_nll": float(-vals.mean()),
                    "ppl": float(math.exp(float(-vals.mean())))}
    official = arrays["official-base-tp1"]
    ref = {"ppl": ppl, "arms": {}, "domains": []}
    for arm in ARMS[1:]:
        dll = arrays[arm] - official  # logp_arm - logp_official
        blocks = dll.reshape(-1, 64).mean(axis=1)
        bidx = rng.integers(0, len(blocks), size=(B, len(blocks)))
        boot = blocks[bidx].mean(axis=1)
        lo, hi = ci(boot)
        ref["arms"][arm] = {
            "ratio_ppl_arm_over_official": float(math.exp(-float(dll.mean()))),
            "ratio_ci95": [float(math.exp(-hi)), float(math.exp(-lo))],
            "mean_nll_delta_arm_minus_official": -float(dll.mean()),
        }
    for domain in sorted({w["domain"] for w in windows}):
        row = {"domain": domain, "tokens": 2048}
        for arm in ARMS:
            idx = [gi for gi, w in enumerate(windows) if w["domain"] == domain]
            v = np.concatenate([arrays[arm][gi * 512:(gi + 1) * 512] for gi in idx])
            row[f"ppl_{arm}"] = float(math.exp(float(-v.mean())))
        ref["domains"].append(row)
    write_csv(OUT / "confirmatory_ppl_with_reference.csv", ref["domains"])

    task_path = RUN / "tasks" / "confirmatory_tasks_official-base-tp1.json"
    task_complete = False
    if task_path.exists():
        try:
            task_complete = len(json.load(open(task_path))["results"]) == 1620
        except Exception:
            task_complete = False
    if task_complete:
        suite = json.load(open(RUN / "data" / "confirmatory_task_suite.json"))
        defs = {t["id"]: t for t in suite["tasks"]}
        maps = {}
        for arm in ARMS:
            d = json.load(open(RUN / "tasks" / f"confirmatory_tasks_{arm}.json"))
            if len(d["results"]) != len(defs) * len(suite["seeds"]):
                raise SystemExit(f"{arm}: task result count mismatch")
            maps[arm] = {(r["id"], r["sample"]): int(bool(r.get("passed"))) for r in d["results"]}
            if not all(maps[arm]):  # all keys exist; this only checks dict nonempty
                pass
        ref["tasks"] = {}
        for fam in sorted({t["family"] for t in defs.values()}):
            ids = [tid for tid, t in defs.items() if t["family"] == fam]
            rates = {arm: float(np.mean([maps[arm][(tid, s)] for tid in ids for s in range(len(suite["seeds"]))]))
                     for arm in ARMS}
            entry = {"tasks": len(ids), "n": len(ids) * len(suite["seeds"]), "pass_rate": rates}
            for arm in ARMS[1:]:
                diffs = np.array([
                    np.mean([maps[arm][(tid, s)] for s in range(len(suite["seeds"]))])
                    - np.mean([maps["official-base-tp1"][(tid, s)] for s in range(len(suite["seeds"]))])
                    for tid in ids
                ])
                boot = rng.choice(diffs, size=(B, len(diffs)), replace=True).mean(axis=1)
                entry[f"delta_{arm}_minus_official"] = float(diffs.mean())
                entry[f"delta_{arm}_minus_official_ci95"] = ci(boot)
            ref["tasks"][fam] = entry
        overall = {}
        for arm in ARMS:
            overall[arm] = float(np.mean([maps[arm][(tid, s)] for tid in defs for s in range(len(suite["seeds"]))]))
        ref["tasks"]["all"] = {"n": len(defs) * len(suite["seeds"]), "pass_rate": overall}
        for arm in ARMS[1:]:
            # unweighted mean over task-level paired differences across all families
            diffs = np.array([
                np.mean([maps[arm][(tid, s)] for s in range(len(suite["seeds"]))])
                - np.mean([maps["official-base-tp1"][(tid, s)] for s in range(len(suite["seeds"]))])
                for tid in defs
            ])
            boot = rng.choice(diffs, size=(B, len(diffs)), replace=True).mean(axis=1)
            ref["tasks"]["all"][f"task_mean_delta_{arm}_minus_official"] = float(diffs.mean())
            ref["tasks"]["all"][f"task_mean_delta_{arm}_minus_official_ci95"] = ci(boot)
        rows = []
        for fam, e in ref["tasks"].items():
            row = {"family": fam, "tasks": e.get("tasks"), "n": e["n"]}
            for arm in ARMS:
                row[f"pass_rate_{arm}"] = e["pass_rate"][arm]
            for arm in ARMS[1:]:
                if f"delta_{arm}_minus_official" in e:
                    row[f"delta_{arm}_minus_official"] = e[f"delta_{arm}_minus_official"]
                    row[f"delta_{arm}_minus_official_ci95"] = e[f"delta_{arm}_minus_official_ci95"]
            rows.append(row)
        write_csv(OUT / "confirmatory_tasks_with_reference.csv", rows)
    (OUT / "reference_summary.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps(ref, indent=2)[:6000])


if __name__ == "__main__":
    main()
