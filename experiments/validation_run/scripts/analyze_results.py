#!/usr/bin/env python3
"""Analyse the Q1--Q5 validation run and emit CSV summaries + summary.json.

Stdlib only. Raw inputs are never modified. Telemetry windows are derived by
matching epoch-ns timestamps to the union of host sampler files.
"""
from __future__ import annotations

import bisect
import random
import csv
import gzip
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN / "raw"
OUT = RUN / "summary"
OUT.mkdir(exist_ok=True)


def load(name):
    return json.loads((RAW / name).read_text())


def mean(xs):
    return statistics.fmean(xs) if xs else None


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else None


def corr(xs, ys):
    mx, my = mean(xs), mean(ys)
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sx * sy) if sx and sy else None


def pct(xs, q):
    """Nearest-rank percentile (no interpolation)."""
    s = sorted(xs)
    if not s:
        return None
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def boot_ci_diff(a, b, n=50000, seed=7):
    """Percentile bootstrap 95% CI for mean(a)-mean(b)."""
    rng = random.Random(seed)
    da = []

    def draw(xs):
        n = len(xs)
        return sum(xs[rng.randrange(n)] for _ in range(n)) / n

    for _ in range(n):
        da.append(draw(a) - draw(b))
    da.sort()
    return da[int(0.025 * n)], da[int(0.975 * n)]


def write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


# ---------------------------------------------------------------- telemetry
def _load_tele(host):
    out = []
    path = RUN / "telemetry" / f"telemetry-{host}.jsonl"
    if not path.exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    for line in opener(path, "rt", encoding="utf-8"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if "time_ns" in d and "nvidia_smi" in d and d.get("nvidia_smi", {}).get("gpus"):
            out.append(d)
    return out


TELE = {h: _load_tele(h) for h in ("luna", "anna")}
TIMES = {h: [d["time_ns"] for d in TELE[h]] for h in TELE}


def telemetry_window(rec, pad_ns=300_000_000):
    st = rec.get("start_ns")
    en = rec.get("end_ns")
    if st is None and rec.get("started_utc"):
        st = int(datetime.fromisoformat(rec["started_utc"]).timestamp() * 1e9)
    if en is None and rec.get("finished_utc"):
        en = int(datetime.fromisoformat(rec["finished_utc"]).timestamp() * 1e9)
    if en is None and rec.get("ended_utc"):
        en = int(datetime.fromisoformat(rec["ended_utc"]).timestamp() * 1e9)
    if st is None or en is None:
        return {}
    out = {}
    for h in TELE:
        lo = bisect.bisect_left(TIMES[h], st - pad_ns)
        hi = bisect.bisect_right(TIMES[h], en + pad_ns)
        rows = TELE[h][lo:hi]
        if not rows:
            continue
        vals = {"clocks": [], "power": [], "temp": [], "util": [], "avail": [], "rss": []}
        flags = set()
        counters = {}
        for r in rows:
            g = r["nvidia_smi"]["gpus"][0]
            for key, dest in (("clocks.current.sm", "clocks"), ("power.draw", "power"),
                              ("temperature.gpu", "temp"), ("utilization.gpu", "util")):
                v = g.get(key)
                if isinstance(v, (int, float)):
                    vals[dest].append(v)
            flags.add(g.get("clocks_event_reasons.active"))
            m = r.get("meminfo_kb", {})
            if "MemAvailable" in m:
                vals["avail"].append(m["MemAvailable"])
            v = r.get("flare_proc", {}).get("VmRSS")
            if v:
                try:
                    vals["rss"].append(float(str(v).split()[0]))
                except Exception:
                    pass
            for key in ("clocks_event_reasons_counters.sw_power_cap",
                        "clocks_event_reasons_counters.hw_thermal_slowdown",
                        "clocks_event_reasons_counters.sw_thermal_slowdown",
                        "clocks_event_reasons_counters.hw_power_brake_slowdown"):
                if isinstance(g.get(key), (int, float)):
                    counters.setdefault(key, []).append(g[key])
        first, last = rows[0], rows[-1]
        errs = waits = rcv = xmit = 0
        for dev, info in (last.get("roce") or {}).items():
            if not isinstance(info, dict) or "counters" not in info:
                continue
            c = info.get("counters", {})
            f = ((first.get("roce") or {}).get(dev) or {}).get("counters", {})
            for k in ("port_rcv_errors", "port_xmit_discards", "link_downed",
                      "link_error_recovery", "local_link_integrity_errors", "symbol_error",
                      "port_rcv_remote_physical_errors", "VL15_dropped",
                      "excessive_buffer_overrun_errors", "port_rcv_constraint_errors",
                      "port_xmit_constraint_errors", "port_rcv_switch_relay_errors"):
                errs += c.get(k, 0) - f.get(k, 0)
            waits += c.get("port_xmit_wait", 0) - f.get("port_xmit_wait", 0)
            rcv += c.get("port_rcv_data", 0) - f.get("port_rcv_data", 0)
            xmit += c.get("port_xmit_data", 0) - f.get("port_xmit_data", 0)
        out[h] = {
            "samples": len(rows),
            "span_s": (rows[-1]["time_ns"] - rows[0]["time_ns"]) / 1e9,
            "clock_mean": mean(vals["clocks"]), "clock_min": min(vals["clocks"]) if vals["clocks"] else None,
            "clock_max": max(vals["clocks"]) if vals["clocks"] else None,
            "power_mean": mean(vals["power"]), "power_max": max(vals["power"]) if vals["power"] else None,
            "temp_max": max(vals["temp"]) if vals["temp"] else None,
            "util_mean": mean(vals["util"]),
            "throttle_flags": sorted(x for x in flags if x),
            "counter_delta": {k: v[-1] - v[0] for k, v in counters.items()},
            "mem_available_min_kb": min(vals["avail"]) if vals["avail"] else None,
            "rss_max_kb": max(vals["rss"]) if vals["rss"] else None,
            "roce_err_delta": errs, "roce_xmit_wait_delta": waits,
            "roce_rcv_data_delta": rcv, "roce_xmit_data_delta": xmit,
        }
    return out


def telemetry_row(run_id, rec, variant, question):
    tw = telemetry_window(rec)
    for h in ("luna", "anna"):
        w = tw.get(h)
        if w:
            yield {
                "run_id": run_id, "question": question, "variant": variant, "host": h,
                "samples": w["samples"], "clock_mean_mhz": round(w["clock_mean"], 2) if w["clock_mean"] else None,
                "clock_min_mhz": w["clock_min"], "clock_max_mhz": w["clock_max"],
                "power_mean_w": round(w["power_mean"], 2) if w["power_mean"] else None,
                "power_max_w": w["power_max"], "temp_max_c": w["temp_max"],
                "throttle_flags": "|".join(w["throttle_flags"]),
                "sw_power_cap_counter_delta": w["counter_delta"].get("clocks_event_reasons_counters.sw_power_cap"),
                "hw_thermal_counter_delta": w["counter_delta"].get("clocks_event_reasons_counters.hw_thermal_slowdown"),
                "mem_available_min_kb": w["mem_available_min_kb"],
                "rss_max_kb": w["rss_max_kb"],
                "roce_err_delta": w["roce_err_delta"], "roce_xmit_wait_delta": w["roce_xmit_wait_delta"],
                "roce_rcv_data_delta": w["roce_rcv_data_delta"],
                "roce_xmit_data_delta": w["roce_xmit_data_delta"],
            }


# ---------------------------------------------------------------- Q1
q1a = load("q1a.json")["runs"]
q1b = load("q1b.json")["runs"]
q1c = load("q1c_timestamps.json")["runs"]
q1a_rows = []
for r in q1a:
    acc = r["acceptance"]
    h = r.get("inter_token_latency") or {}
    q1a_rows.append({
        "label": r["label"], "http": r["http"], "wall_tok_s": round(r["wall_tokens_per_s"], 3),
        "predicted_tok_s": round(r["timings"]["predicted_per_second"], 3),
        "acceptance_rate": round(acc["acceptance_rate"], 4),
        "accepted_per_round": round(acc["accepted_per_round_from_tokens"], 4),
        "rounds": acc["rounds_from_tokens"], "tokens_per_step": round(512 / acc["rounds_from_tokens"], 3),
        "step_mean_ms": round(h.get("mean", 0) * 1000, 3),
        "step_p50_upper_ms": h.get("p50_upper", {}).get("upper"),
        "step_p95_upper_ms": h.get("p95_upper", {}).get("upper"),
        "output_sha256": r["output_hashes"]["content_reasoning_sha256"],
        "temperature_clamped": r["metrics_delta"].get('flare_sampling_parameter_clamped_total{parameter="temperature"}'),
    })
write_csv(OUT / "q1a.csv", q1a_rows)

q1b_rows = []
for r in q1b:
    a = r["acceptance"]; lg = r["logprob_summary"]
    q1b_rows.append({
        "label": r["label"], "prompt_id": r["prompt_id"], "bucket": r["bucket"], "round": r["round"],
        "wall_tok_s": round(r["wall_tokens_per_s"], 3),
        "acceptance_rate": round(a["acceptance_rate"], 4),
        "accepted_per_round": round(a["accepted_per_round_from_tokens"], 4),
        "mean_chosen_surprisal": round(lg["mean_chosen_surprisal_nats"], 4),
        "mean_top10_entropy": round(lg["mean_topk_entropy_nats"], 4),
        "mean_top10_mass": round(lg["mean_topk_mass"], 4),
    })
write_csv(OUT / "q1b.csv", q1b_rows)

q1c_rows = []
for r in q1c:
    g = r["step_gaps_ms"]; a = r["acceptance"]
    q1c_rows.append({
        "run": r["run"], "http": r["http"], "wall_tok_s": round(r["n_tokens"] / r["wall_s"], 3),
        "acceptance_rate": round(a["acceptance_rate"], 4), "accepted_drafts": a["accepted"],
        "offered_drafts": a["offered"], "rounds_from_tokens": a["rounds_from_tokens"],
        "n_groups": r["n_groups"], "mean_tokens_per_step": round(r["n_tokens"] / r["n_groups"], 3),
        "mean_step_ms": round(mean(g), 3), "p50_step_ms": round(pct(g, 0.5), 3),
        "p95_step_ms": round(pct(g, 0.95), 3), "p99_step_ms": round(pct(g, 0.99), 3),
        "max_step_ms": round(max(g), 3),
    })
write_csv(OUT / "q1c.csv", q1c_rows)

# ---------------------------------------------------------------- Q2
q2_full = load("q2_full_0036.json")["runs"]
q2_hyb = load("q2_hybrid_1943.json")["runs"]
q2_rows = []
for r in q2_full + q2_hyb:
    a = r["acceptance"]; h = r.get("inter_token_latency") or {}
    q2_rows.append({
        "variant": r["label"].split("q2-", 1)[1].rsplit("-", 1)[0], "label": r["label"],
        "http": r["http"], "wall_tok_s": round(r["wall_tokens_per_s"], 3),
        "predicted_tok_s": round(r["timings"]["predicted_per_second"], 3),
        "acceptance_rate": round(a["acceptance_rate"], 4),
        "accepted_per_round": round(a["accepted_per_round_from_tokens"], 4),
        "step_mean_ms": round(h.get("mean", 0) * 1000, 3),
        "step_p95_upper_ms": h.get("p95_upper", {}).get("upper"),
    })
write_csv(OUT / "q2.csv", q2_rows)

# ---------------------------------------------------------------- Q3
q3_base = {p["id"]: p for p in load("q3_scores_2310.json")["prompts"]}
q3_ref = {p["id"]: p for p in load("q3_reference_2310.json")["prompts"]}
q3_dual = {p["id"]: p for p in load("q3_scores_dual-0036.json")["prompts"]}
q3_rows = []


def _top(m):
    return {int(t): float(lp) for t, lp in (m.get("natural_top20") or [])}


def _q3_metric(a, b):
    A, B = _top(a), _top(b)
    top1 = int(max(A, key=A.get) == max(B, key=B.get))
    t5a = set(sorted(A, key=lambda t: (-A[t], t))[:5])
    t5b = set(sorted(B, key=lambda t: (-B[t], t))[:5])
    common = set(A) & set(B)
    pa = {t: math.exp(A[t]) for t in common}
    pb = {t: math.exp(B[t]) for t in common}
    po = max(1e-15, 1 - sum(pa.values()))
    qo = max(1e-15, 1 - sum(pb.values()))
    kl_pq = sum(pa[t] * math.log(pa[t] / pb[t]) for t in common) + po * math.log(po / qo)
    kl_qp = sum(pb[t] * math.log(pb[t] / pa[t]) for t in common) + qo * math.log(qo / po)
    return {"top1": top1, "top5_overlap": len(t5a & t5b) / 5, "top5_exact": int(t5a == t5b),
            "kl_base_dual": kl_pq, "kl_dual_base": kl_qp, "sym_kl": 0.5 * (kl_pq + kl_qp)}


for pid in q3_base:
    rows = [_q3_metric(a, b) for a, b in zip(q3_base[pid]["positions"], q3_dual[pid]["positions"])]
    # PPL / NLL on the same positions where both ref logprobs are nonzero (forced tokens excluded)
    keep = [(a["ref_logprob"], b["ref_logprob"])
            for a, b in zip(q3_base[pid]["positions"], q3_dual[pid]["positions"])
            if a["ref_logprob"] not in (None, 0.0) and b["ref_logprob"] not in (None, 0.0)]
    ppl_b = math.exp(statistics.fmean(-x for x, _ in keep)) if keep else None
    ppl_d = math.exp(statistics.fmean(-y for _, y in keep)) if keep else None
    q3_rows.append({
        "prompt_id": pid, "class": q3_base[pid]["class"],
        "prompt_tokens": len(q3_ref[pid]["prompt_ids"]), "positions": len(rows),
        "top1_agree": sum(x["top1"] for x in rows), "top1_agree_rate": sum(x["top1"] for x in rows) / len(rows),
        "top5_overlap_mean": statistics.fmean(x["top5_overlap"] for x in rows),
        "top5_exact_rate": statistics.fmean(x["top5_exact"] for x in rows),
        "kl_base_dual_mean": statistics.fmean(x["kl_base_dual"] for x in rows),
        "kl_dual_base_mean": statistics.fmean(x["kl_dual_base"] for x in rows),
        "sym_kl_mean": statistics.fmean(x["sym_kl"] for x in rows),
        "sym_kl_median": statistics.median(x["sym_kl"] for x in rows),
        "sym_kl_p95": sorted(x["sym_kl"] for x in rows)[int(0.95 * len(rows))],
        "sym_kl_max": max(x["sym_kl"] for x in rows),
        "ppl_base_nonzero": ppl_b, "ppl_dual_nonzero": ppl_d,
        "ppl_delta_percent": (ppl_d / ppl_b - 1) * 100 if ppl_b else None,
        "n_nonzero": len(keep),
    })
write_csv(OUT / "q3.csv", q3_rows)

# ---------------------------------------------------------------- Q4
q4_all = {}
for fn, variant in (("q4_dual_0036.json", "dual-0036"), ("q4_mxfp8_2310.json", "mxfp8-2310")):
    d = load(fn)
    q4_all[variant] = d["waves"]
q4_rows = []
for variant, waves in q4_all.items():
    for c in sorted(set(w["concurrency"] for w in waves)):
        ws = [w for w in waves if w["concurrency"] == c]
        req_tpot = [x for w in ws for x in w["per_request_tpot_mean_ms"]]
        q4_rows.append({
            "variant": variant, "concurrency": c, "rounds": len(ws),
            "aggregate_tok_s_mean": statistics.fmean(w["aggregate_wall_tokens_per_s"] for w in ws),
            "aggregate_tok_s_sd": statistics.stdev(w["aggregate_wall_tokens_per_s"] for w in ws),
            "per_request_tok_s_mean": statistics.fmean(x for w in ws for x in w["per_request_wall_tokens_per_s"]),
            "tpot_ms_p50": pct(req_tpot, 0.5), "tpot_ms_p95": pct(req_tpot, 0.95),
            "acceptance_rate": statistics.fmean(w["acceptance_rate"] for w in ws),
            "accepted_per_round": statistics.fmean(w["accepted_per_round"] for w in ws),
            "step_mean_ms": statistics.fmean(w["inter_token_latency"]["mean"] for w in ws) * 1000,
        })
# add gains
by = {(r["variant"], r["concurrency"]): r for r in q4_rows}
for r in q4_rows:
    if r["variant"] == "dual-0036":
        b = by[("mxfp8-2310", r["concurrency"])]
        r["dual_gain_percent"] = (r["aggregate_tok_s_mean"] / b["aggregate_tok_s_mean"] - 1) * 100
write_csv(OUT / "q4.csv", q4_rows)

# ---------------------------------------------------------------- Q5
q5_files = ["q5_exact.json", "q5_exact_rep2.json"]
q5_rows = []
for fi, fn in enumerate(q5_files, 1):
    for r in load(fn)["runs"]:
        q5_rows.append({
            "replicate": fi, "label": r["label"], "prompt_tokens": r["usage"]["prompt_tokens"],
            "target": r["target_tokens"], "http": r["http"],
            "ttft_s": r["ttft_ms_prompt_ms"] / 1000,
            "steady_decode_tok_s": r["decode_tokens_per_s_timings"],
            "wall_tok_s_including_prefill": r["wall_tokens_per_s"],
            "tpot_ms": r["tpot_mean_ms"], "acceptance_rate": r["acceptance"]["acceptance_rate"],
            "accepted_per_round": r["acceptance"]["accepted_per_round_from_tokens"],
            "kv_request_peak_pages": r["kv"]["poll_peak_request_kv_pages"],
            "kv_request_peak_tokens": (r["kv"]["poll_peak_request_kv_pages"] or 0) * 128,
            "kv_request_reserved_peak_pages": r["kv"]["poll_peak_active_kv_pages"],
            "kv_cached_pages_after": r["kv"]["after"]["flare_cached_kv_pages"],
        })
write_csv(OUT / "q5.csv", q5_rows)

# telemetry window rows
tele_rows = []
for r in q1a:
    tele_rows.extend(telemetry_row(r["label"], r, "dual-0036", "Q1A"))
for r in q1b:
    tele_rows.extend(telemetry_row(r["label"], r, "dual-0036", "Q1B"))
for r in q1c:
    tele_rows.extend(telemetry_row(f"q1c-{r['run']:02d}", r, "dual-0036", "Q1C"))
for r in q2_full:
    tele_rows.extend(telemetry_row(r["label"], r, "dual-0036", "Q2"))
for r in q2_hyb:
    tele_rows.extend(telemetry_row(r["label"], r, "hybrid-bf16-1943", "Q2"))
for variant, waves in q4_all.items():
    for w in waves:
        tele_rows.extend(telemetry_row(f"{variant}-c{w['concurrency']}-r{w['round']}", w, variant, "Q4"))
for fn in q5_files:
    for r in load(fn)["runs"]:
        tele_rows.extend(telemetry_row(r["label"], r, "dual-0036", "Q5"))
write_csv(OUT / "telemetry_windows.csv", tele_rows)

summary = {
    "q1a": {
        "n": len(q1a),
        "tok_s_mean": mean([r["wall_tokens_per_s"] for r in q1a]),
        "tok_s_sd": sd([r["wall_tokens_per_s"] for r in q1a]),
        "tok_s_min": min(r["wall_tokens_per_s"] for r in q1a),
        "tok_s_max": max(r["wall_tokens_per_s"] for r in q1a),
        "accept_mean": mean([r["acceptance"]["acceptance_rate"] for r in q1a]),
        "accept_sd": sd([r["acceptance"]["acceptance_rate"] for r in q1a]),
        "accept_min": min(r["acceptance"]["acceptance_rate"] for r in q1a),
        "accept_max": max(r["acceptance"]["acceptance_rate"] for r in q1a),
        "accepted_per_round_mean": mean([r["acceptance"]["accepted_per_round_from_tokens"] for r in q1a]),
        "corr_tok_s_acceptance": corr([r["wall_tokens_per_s"] for r in q1a], [r["acceptance"]["acceptance_rate"] for r in q1a]),
        "corr_tok_s_accepted_per_round": corr([r["wall_tokens_per_s"] for r in q1a], [r["acceptance"]["accepted_per_round_from_tokens"] for r in q1a]),
        "unique_outputs": len(set(r["output_hashes"]["content_reasoning_sha256"] for r in q1a)),
        "temperature_clamped_runs": sum(1 for r in q1a if r["metrics_delta"].get('flare_sampling_parameter_clamped_total{parameter="temperature"}')),
        "step_ms_mean_mean": mean([r.get("inter_token_latency", {}).get("mean", 0) * 1000 for r in q1a]),
        "telemetry_throttle_flags": sorted(set(
            f for r in q1a for h in ("luna", "anna") for f in telemetry_window(r).get(h, {}).get("throttle_flags", []))),
    },
    "q1c": {
        "n": len(q1c), "groups_equal_rounds": all(r["n_groups"] == r["acceptance"]["rounds_from_tokens"] for r in q1c),
        "pooled_p50_ms": pct([x for r in q1c for x in r["step_gaps_ms"]], 0.5),
        "pooled_p95_ms": pct([x for r in q1c for x in r["step_gaps_ms"]], 0.95),
        "pooled_p99_ms": pct([x for r in q1c for x in r["step_gaps_ms"]], 0.99),
        "pooled_max_ms": max(x for r in q1c for x in r["step_gaps_ms"]),
        "step_ms_mean_range": [min(r["step_gap_summary"]["mean"] for r in q1c), max(r["step_gap_summary"]["mean"] for r in q1c)],
        "roce_error_delta_total": sum(telemetry_window(r)[h].get("roce_err_delta", 0) for r in q1a for h in ("luna", "anna")),
        "roce_xmit_wait_delta_total": sum(telemetry_window(r)[h].get("roce_xmit_wait_delta", 0) for r in q1a for h in ("luna", "anna")),
    },
    "q2": {
        "full": {"tok_s_mean": mean([r["wall_tokens_per_s"] for r in q2_full]),
                 "tok_s_sd": sd([r["wall_tokens_per_s"] for r in q2_full]),
                 "accept_mean": mean([r["acceptance"]["acceptance_rate"] for r in q2_full]),
                 "accept_sd": sd([r["acceptance"]["acceptance_rate"] for r in q2_full]),
                 "accepted_per_round_mean": mean([r["acceptance"]["accepted_per_round_from_tokens"] for r in q2_full]),
                 "step_ms_mean": mean([r.get("inter_token_latency", {}).get("mean", 0) * 1000 for r in q2_full])},
        "hybrid": {"tok_s_mean": mean([r["wall_tokens_per_s"] for r in q2_hyb]),
                   "tok_s_sd": sd([r["wall_tokens_per_s"] for r in q2_hyb]),
                   "accept_mean": mean([r["acceptance"]["acceptance_rate"] for r in q2_hyb]),
                   "accept_sd": sd([r["acceptance"]["acceptance_rate"] for r in q2_hyb]),
                   "accepted_per_round_mean": mean([r["acceptance"]["accepted_per_round_from_tokens"] for r in q2_hyb]),
                   "step_ms_mean": mean([r.get("inter_token_latency", {}).get("mean", 0) * 1000 for r in q2_hyb])},
    },
    "q3": q3_rows,
    "q4": q4_rows,
    "q5": q5_rows,
    "telemetry_all": {
        "throttle_flags_seen": sorted(set(r["throttle_flags"] for r in tele_rows)),
        "sw_power_cap_counter_nonzero_windows": sum(1 for r in tele_rows if r.get("sw_power_cap_counter_delta") not in (0, None)),
        "hw_thermal_counter_nonzero_windows": sum(1 for r in tele_rows if r.get("hw_thermal_counter_delta") not in (0, None)),
    },
}
# Add key deltas / bootstrap CI for Q2
full_tps = [r["wall_tokens_per_s"] for r in q2_full]
hyb_tps = [r["wall_tokens_per_s"] for r in q2_hyb]
full_acc = [r["acceptance"]["acceptance_rate"] for r in q2_full]
hyb_acc = [r["acceptance"]["acceptance_rate"] for r in q2_hyb]
summary["q2"]["tok_s_gain_percent"] = (mean(full_tps) / mean(hyb_tps) - 1) * 100
summary["q2"]["tok_s_diff_ci95"] = boot_ci_diff(full_tps, hyb_tps)
summary["q2"]["accept_diff_pp"] = (mean(full_acc) - mean(hyb_acc)) * 100
summary["q2"]["accept_diff_ci95_pp"] = [x * 100 for x in boot_ci_diff(full_acc, hyb_acc)]
summary["q2"]["full_vs_hybrid"] = {
    "full_loaded_giB_range": [36.39, 36.52], "hybrid_loaded_giB": 36.07,
    "full_kv_pages_range": [185984, 186176], "hybrid_kv_pages": 186926,
}
# Q1B aggregates
q1b_summary = {}
for b in ("code_boilerplate", "standard_prose", "high_entropy_math_json"):
    rr = [r for r in q1b if r["bucket"] == b]
    q1b_summary[b] = {
        "n": len(rr),
        "tok_s_mean": mean([r["wall_tokens_per_s"] for r in rr]),
        "tok_s_sd": sd([r["wall_tokens_per_s"] for r in rr]),
        "tok_s_min": min(r["wall_tokens_per_s"] for r in rr),
        "tok_s_max": max(r["wall_tokens_per_s"] for r in rr),
        "acceptance_mean": mean([r["acceptance"]["acceptance_rate"] for r in rr]),
        "acceptance_sd": sd([r["acceptance"]["acceptance_rate"] for r in rr]),
        "accepted_per_round_mean": mean([r["acceptance"]["accepted_per_round_from_tokens"] for r in rr]),
        "entropy_mean": mean([r["logprob_summary"]["mean_topk_entropy_nats"] for r in rr]),
        "surprisal_mean": mean([r["logprob_summary"]["mean_chosen_surprisal_nats"] for r in rr]),
    }
summary["q1b"] = {
    "n": len(q1b), "buckets": q1b_summary,
    "corr_tok_s_acceptance": corr([r["wall_tokens_per_s"] for r in q1b], [r["acceptance"]["acceptance_rate"] for r in q1b]),
    "corr_tok_s_entropy": corr([r["wall_tokens_per_s"] for r in q1b], [r["logprob_summary"]["mean_topk_entropy_nats"] for r in q1b]),
    "corr_acceptance_entropy": corr([r["acceptance"]["acceptance_rate"] for r in q1b], [r["logprob_summary"]["mean_topk_entropy_nats"] for r in q1b]),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("wrote", OUT)
for name in ("q1a", "q1b", "q1c", "q2", "q3", "q4", "q5", "telemetry_windows"):
    p = OUT / f"{name}.csv"
    print(p.name, p.stat().st_size)
print(json.dumps(summary["q1a"], indent=2))
print(json.dumps(summary["q2"], indent=2))
print(json.dumps(summary["telemetry_all"], indent=2))
