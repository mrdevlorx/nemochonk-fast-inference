#!/usr/bin/env python3
"""Apply the frozen confirmatory decision rule and write paired summaries."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
RUN = HERE.parents[1]
OUT = RUN / "summary"
B = 20000
RNG_SEED = 2026122701
ARMS = ("dual-nvfp4-0036", "dual-mxfp8-head")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def percentile_ci(samples):
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]


def ppl_analysis(rng):
    windows = json.load(open(RUN / "data" / "confirmatory_ppl_windows.json"))["windows"]
    out = {}
    arrays = {}
    for arm in ARMS:
        d = json.load(open(RUN / "ppl" / f"ppl_{arm}.json"))
        if len(d["windows"]) != len(windows):
            raise SystemExit(f"{arm}: window count mismatch")
        flat = []
        rows = []
        for i, (rec, win) in enumerate(zip(d["windows"], windows)):
            if rec["scored_tokens"] != win["scored_tokens"]:
                raise SystemExit(f"{arm}: scored_tokens mismatch in window {i}")
            lps = rec["target_logprobs"]
            if len(lps) != win["scored_tokens"]:
                raise SystemExit(f"{arm}: logprob count mismatch")
            vals = np.array([np.nan if v is None else float(v) for v in lps], dtype=np.float64)
            if np.isfinite(vals).sum() != len(vals):
                raise SystemExit(f"{arm}: missing/nonfinite PPL targets in window {i}")
            flat.extend(vals.tolist())
            rows.append({"variant": arm, "window": win["id"], "domain": win["domain"],
                         "tokens": len(vals), "mean_nll": float(-vals.mean()),
                         "ppl": float(math.exp(float(-vals.mean())))})
        arrays[arm] = np.array(flat, dtype=np.float64)
        out[arm] = {"tokens": len(flat), "mean_nll": float(-arrays[arm].mean()),
                    "ppl": float(math.exp(float(-arrays[arm].mean()))),
                    "windows": rows}
    if arrays[ARMS[0]].shape != arrays[ARMS[1]].shape:
        raise SystemExit("PPL arm lengths differ")
    n = len(arrays[ARMS[0]])
    # 16 windows x 512 targets = 128 consecutive 64-token blocks. All windows
    # have length 512, so blocks never straddle a window boundary.
    if n % 64:
        raise SystemExit("expected targets multiple of 64")
    dll = arrays["dual-mxfp8-head"] - arrays["dual-nvfp4-0036"]  # log p_mx - log p_nvfp4
    blocks = dll.reshape(-1, 64).mean(axis=1)
    idx = rng.integers(0, len(blocks), size=(B, len(blocks)))
    boot = blocks[idx].mean(axis=1)
    lo, hi = percentile_ci(boot)
    point_dll = float(dll.mean())
    out["paired"] = {
        "tokens": n, "blocks": int(len(blocks)), "block_size": 64,
        "delta_mean_nll_mxfp8_minus_nvfp4": -point_dll,
        "ratio_mxfp8_over_nvfp4": float(math.exp(-point_dll)),
        # point_dll is log p(mxfp8) - log p(nvfp4); a PPL ratio is exp(delta NLL).
        "ratio_ci95": [float(math.exp(-hi)), float(math.exp(-lo))],
        "delta_nll_ci95_mxfp8_minus_nvfp4": [-hi, -lo],
    }
    # descriptive domain table
    dom_rows = []
    for domain in sorted({w["domain"] for w in windows}):
        selected = [(gi, w) for gi, w in enumerate(windows) if w["domain"] == domain]
        parts = [dll[gi * 512:(gi + 1) * 512] for gi, _ in selected]
        v = np.concatenate(parts)
        domain_nll = {}
        for arm in ARMS:
            av = arrays[arm]
            allv = np.concatenate([av[gi * 512:(gi + 1) * 512] for gi, _ in selected])
            domain_nll[arm] = float(-allv.mean())
        dom_rows.append({
            "domain": domain, "tokens": len(v),
            "nll_nvfp4": domain_nll["dual-nvfp4-0036"],
            "ppl_nvfp4": math.exp(domain_nll["dual-nvfp4-0036"]),
            "nll_mxfp8": domain_nll["dual-mxfp8-head"],
            "ppl_mxfp8": math.exp(domain_nll["dual-mxfp8-head"]),
            "mean_nll_delta_mxfp8_minus_nvfp4": float(-v.mean()),
            "ppl_ratio_mxfp8_over_nvfp4": float(math.exp(-float(v.mean()))),
        })
    out["domains"] = dom_rows
    out["annex_windows"] = [r for arm in ARMS for r in out[arm]["windows"]]
    return out


def tasks_analysis(rng):
    suite = json.load(open(RUN / "data" / "confirmatory_task_suite.json"))
    task_defs = {t["id"]: t for t in suite["tasks"]}
    seeds = suite["seeds"]
    arm_results = {}
    for arm in ARMS:
        d = json.load(open(RUN / "tasks" / f"confirmatory_tasks_{arm}.json"))
        if len(d["results"]) != len(task_defs) * len(seeds):
            raise SystemExit(f"{arm}: result count mismatch")
        if set((r["id"], r["sample"], r["seed"]) for r in d["results"]) != {
                (tid, si, seed) for tid in task_defs for si, seed in enumerate(seeds)}:
            raise SystemExit(f"{arm}: result keys mismatch")
        arm_results[arm] = {(r["id"], r["sample"]): r for r in d["results"]}
    tasks = []
    for tid, tdef in task_defs.items():
        rec = {"id": tid, "family": tdef["family"]}
        for arm in ARMS:
            rs = [arm_results[arm][(tid, s)] for s in range(len(seeds))]
            rec[f"{arm}_passes"] = [int(bool(r.get("passed"))) for r in rs]
            rec[f"{arm}_rate"] = float(np.mean(rec[f"{arm}_passes"]))
            rec[f"{ARM_PATH[arm]}_errors"] = sum(r.get("http") != 200 for r in rs)
        rec["delta_rate_mxfp8_minus_nvfp4"] = rec["dual-mxfp8-head_rate"] - rec["dual-nvfp4-0036_rate"]
        tasks.append(rec)
    write_csv(OUT / "confirm_tasks_per_task.csv", tasks)
    # Integrity/failure counts
    for arm in ARMS:
        rr = list(arm_results[arm].values())
        errs = sum(r.get("http") != 200 for r in rr)
        if errs / len(rr) > 0.02:
            raise SystemExit(f"{arm}: HTTP-failure rate {errs}/{len(rr)} exceeds frozen 2% abort margin")
    families = sorted({t["family"] for t in tasks})
    rows = []
    for fam in families:
        sub = [t for t in tasks if t["family"] == fam]
        n = len(sub)
        row = {"family": fam, "tasks": n, "samples_per_task": len(seeds),
               "n_observations_per_arm": n * len(seeds)}
        for arm in ARMS:
            # overall sample pass rate
            passes = sum(sum(t[f"{arm}_passes"]) for t in sub)
            row[f"passes_{ARM_PATH[arm]}"] = passes
            row[f"pass_rate_{ARM_PATH[arm]}"] = passes / (n * len(seeds))
            row[f"task_mean_{ARM_PATH[arm]}"] = float(np.mean([t[f"{arm}_rate"] for t in sub]))
        row["task_mean_delta_mxfp8_minus_nvfp4"] = row["task_mean_mxfp8"] - row["task_mean_nvfp4"]
        # bootstrap clustered by task
        diffs = np.array([t["delta_rate_mxfp8_minus_nvfp4"] for t in sub])
        boot = rng.choice(diffs, size=(B, n), replace=True).mean(axis=1)
        row["task_mean_delta_ci95"] = percentile_ci(boot)
        # win/tie/loss at task level (mean over seeds)
        row["mxfp8_task_wins"] = sum(t["delta_rate_mxfp8_minus_nvfp4"] > 0 for t in sub)
        row["mxfp8_task_losses"] = sum(t["delta_rate_mxfp8_minus_nvfp4"] < 0 for t in sub)
        row["mxfp8_task_ties"] = sum(t["delta_rate_mxfp8_minus_nvfp4"] == 0 for t in sub)
        rows.append(row)
    # Frozen primary and guard endpoints
    tool = [t for t in tasks if t["family"] == "bfcl_tool_call"]
    diff_tool = np.array([t["delta_rate_mxfp8_minus_nvfp4"] for t in tool])
    idx = rng.integers(0, len(diff_tool), size=(B, len(diff_tool)))
    tool_boot = diff_tool[idx].mean(axis=1)
    tool_delta = float(diff_tool.mean())
    tool_lo, tool_hi = percentile_ci(tool_boot)
    # Use the same bootstrap draw as the BFCL family row so the summary and
    # table show one interval for the primary endpoint.
    bfcl_row = next(r for r in rows if r["family"] == "bfcl_tool_call")
    tool_lo, tool_hi = bfcl_row["task_mean_delta_ci95"]
    other = [t for t in tasks if t["family"] in ("code", "math")]
    diff_other = np.array([t["delta_rate_mxfp8_minus_nvfp4"] for t in other])
    idx2 = rng.integers(0, len(diff_other), size=(B, len(diff_other)))
    other_boot = diff_other[idx2].mean(axis=1)
    other_delta = float(diff_other.mean())
    other_lo, other_hi = percentile_ci(other_boot)
    result = {
        "tool_primary": {"tasks": len(tool), "seeds_per_task": len(seeds),
                         "delta_mxfp8_minus_nvfp4": tool_delta,
                         "delta_ci95": [tool_lo, tool_hi]},
        "general_guard": {"tasks": len(other), "delta_mxfp8_minus_nvfp4": other_delta,
                          "delta_ci95": [other_lo, other_hi]},
        "families": rows,
    }
    return result, tasks


ARM_PATH = {"dual-nvfp4-0036": "nvfp4", "dual-mxfp8-head": "mxfp8"}


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    ppl = ppl_analysis(rng)
    tasks, per_task = tasks_analysis(rng)
    tool = tasks["tool_primary"]
    guard = tasks["general_guard"]
    r = ppl["paired"]
    rhat, rlo, rhi = r["ratio_mxfp8_over_nvfp4"], r["ratio_ci95"][0], r["ratio_ci95"][1]
    d = tool["delta_mxfp8_minus_nvfp4"]
    dlo = tool["delta_ci95"][0]
    g = guard["delta_mxfp8_minus_nvfp4"]
    glo = guard["delta_ci95"][0]
    superiority = (d >= 0.020 and dlo > 0 and rhat <= 1.005 and rhi <= 1.010
                   and g >= -0.020 and glo > -0.050)
    noninferior = (rhi <= 1.010 and dlo > -0.020)
    harm = (rhat > 1.010 or rlo > 1.0 or d < -0.020)
    if superiority:
        decision = "switch_eligible"
        text = "MXFP8 passed all preregistered superiority and guard gates; quality alone makes it switch-eligible, subject to deployment checks."
    elif harm:
        decision = "reject_mxfp8_on_quality"
        text = "Predefined harm gate hit: retain NVFP4."
    elif noninferior:
        decision = "retain_nvfp4_non_inferior"
        text = "No superiority gate; MXFP8 not worse within predefined margins; retain lower-memory NVFP4 as default."
    else:
        decision = "inconclusive_retain_nvfp4"
        text = "Neither superiority nor non-inferiority gates passed; retain NVFP4 default and report uncertainty."
    summary = {
        "schema_version": 1,
        "prereg": "prereg/confirmatory.md",
        "bootstrap_replicates": B, "rng_seed": RNG_SEED,
        "arms": {"dual-nvfp4-0036": "current default, NVFP4 target head", "dual-mxfp8-head": "candidate, MXFP8 target head; dual NVFP4 dense decode weights"},
        "ppl": ppl,
        "tasks": tasks,
        "decision": {
            "decision": decision, "text": text,
            "gates": {"superiority": bool(superiority), "noninferiority": bool(noninferior),
                      "harm": bool(harm),
                      "inputs": {"tool_delta": d, "tool_ci95": tool["delta_ci95"],
                                 "ppl_ratio": rhat, "ppl_ratio_ci95": r["ratio_ci95"],
                                 "guard_delta": g, "guard_ci95": guard["delta_ci95"]}},
        },
    }
    (OUT / "confirmatory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(OUT / "confirmatory_ppl.csv", ppl["annex_windows"])
    write_csv(OUT / "confirmatory_ppl_domains.csv", ppl["domains"])
    write_csv(OUT / "confirmatory_tasks_families.csv", tasks["families"])
    print("PPL", json.dumps(r, indent=2))
    print("TOOL", json.dumps(tool, indent=2))
    print("GUARD", json.dumps(guard, indent=2))
    print("families:")
    for row in tasks["families"]:
        print(row["family"], "nvfp4", round(100 * row["task_mean_nvfp4"], 3),
              "mxfp8", round(100 * row["task_mean_mxfp8"], 3), "delta pp",
              round(100 * row["task_mean_delta_mxfp8_minus_nvfp4"], 3),
              "ci", [round(100 * x, 3) for x in row["task_mean_delta_ci95"]])
    print("DECISION", decision, text)


if __name__ == "__main__":
    main()
