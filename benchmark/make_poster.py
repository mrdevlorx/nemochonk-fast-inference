#!/usr/bin/env python3
"""Generate the NemoChonk NVFP4-Spark TP2 benchmark poster (1344x1038 CSS px)."""
from __future__ import annotations

import json
import math
from pathlib import Path


def statistics_mean(xs):
    return sum(xs) / len(xs)


HERE = Path(__file__).resolve().parent
BENCH = HERE
OUT_HTML = BENCH / "poster.html"

run = json.loads((BENCH / "final-dual-nvfp4.json").read_text())
base_run = json.loads((BENCH / "baseline-balanced.json").read_text())

# Baseline is the first tuned NemoChonk core with prefill chunk 4096.
base_prefill = [x["prompt_tokens_per_s"] for x in base_run["prefill"]]
base_decode = {}


def fnum(v: float, nd: int = 0) -> str:
    if nd == 0:
        return f"{v:,.0f}"
    return f"{v:,.{nd}f}"


def pct(new: float, old: float, nd: int = 1) -> str:
    p = (new / old - 1.0) * 100.0
    sign = "+" if p >= 0 else "−"
    return f"{sign}{abs(p):.{nd}f}%"


prefill = run["prefill"]
assert len(prefill) == 7
rates = [x["prompt_tokens_per_s"] for x in prefill]
times = [x["prompt_ms"] / 1000.0 for x in prefill]
tokens = [x["actual_prompt_tokens"] for x in prefill]
base_deltas = [pct(r, b) for r, b in zip(rates, base_prefill)]

peak_i = max(range(len(rates)), key=lambda i: rates[i])
peak = rates[peak_i]
one_m = rates[-1]
one_m_time = times[-1]
one_m_time_old = base_run["prefill"][-1]["prompt_ms"] / 1000.0
one_m_drop = (one_m / peak - 1.0) * 100.0
one_m_time_delta = (one_m_time / one_m_time_old - 1.0) * 100.0
peak_delta_base = pct(peak, base_prefill[peak_i])

decode = {}
for c in ("1", "2", "4", "8", "16"):
    waves = run["decode"][c]
    base_waves = base_run["decode"][c]
    agg = statistics_mean([w["wall_completion_tokens_per_s"] for w in waves])
    base_agg = statistics_mean([w["wall_completion_tokens_per_s"] for w in base_waves])
    base_decode[c] = base_agg
    per_req_vals = [v for w in waves for v in w["predicted_tokens_per_s"]]
    per_req = statistics_mean(per_req_vals)
    acc = statistics_mean([w["draft_accept_rate"] for w in waves]) * 100.0
    decode[c] = {
        "agg": agg,
        "per_req": per_req,
        "acc": acc,
        "runs": [w["wall_completion_tokens_per_s"] for w in waves],
        "delta_base": pct(agg, base_decode[c]),
    }
max_c = max(decode, key=lambda c: decode[c]["agg"])
max_agg = decode[max_c]["agg"]
c1 = decode["1"]["agg"]
scaling = max_agg / c1
base_scaling = base_decode[max_c] / base_decode["1"]
max_decode_delta = pct(max_agg, base_decode[max_c])
max_c_label = "C" + max_c
RUN_DATE = run["started"][8:10] + "." + run["started"][5:7] + "." + run["started"][0:4]
START_HM = run["started"][11:16]
END_HM = run["finished"][11:16]
C16_ROUNDS = " / ".join(f"{v:.1f}" for v in decode["16"]["runs"])
FINAL_DELTAS = " · ".join(
    f"{name} {pct(decode[c]['agg'], base_decode[c])}"
    for name, c in (("C1", "1"), ("C2", "2"), ("C4", "4"), ("C8", "8"), ("C16", "16"))
)


# --- extension: quality recheck (25.12. 10:44-10:49) and C1 ladder ---
quality = json.loads((BENCH / "quality-recheck-20261225-1045.json").read_text())
vision = json.loads((BENCH / "vision-recheck-20261225-1045.json").read_text())
needle = json.loads((BENCH / "quality-needle-1m-recheck-20261225.json").read_text())
c1_series = json.loads((BENCH / "c1-series-dual.json").read_text())
run_1550 = json.loads((BENCH / "final-chunk8192.json").read_text())
run_2310 = json.loads((BENCH / "final-lmhead-nvfp4-decode.json").read_text())
run_dense = json.loads((BENCH / "tune-nvfp4-dense-c1x4.json").read_text())
prefill_2310 = json.loads((BENCH / "prefill-lmhead-nvfp4-final.json").read_text())["prefill"]
prefill_dense = json.loads((BENCH / "prefill-nvfp4-dense.json").read_text())["prefill"]
repeat_1k = [
    json.loads((BENCH / "repeats" / f"prefill-dual-1k-rep{i}.json").read_text())["prefill"][0]["prompt_tokens_per_s"]
    for i in range(1, 5)
]


def c1_mean(r: dict) -> float:
    return statistics_mean([w["wall_completion_tokens_per_s"] for w in r["decode"]["1"]])


def median(xs):
    ordered = sorted(xs)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


quality_passed = sum(1 for t in quality["tests"] if t.get("pass"))
quality_total = len(quality["tests"])
vision_passed = sum(1 for t in vision["tests"] if t.get("pass"))
vision_total = len(vision["tests"])
needle_tests = [t for t in needle["tests"] if "needle" in t["name"] and t.get("usage")]
needle_test = needle_tests[-1]
needle_tokens = needle_test["usage"]["prompt_tokens"]
needle_wall = needle_test["wall_s"]
needle_out = needle_test["usage"]["completion_tokens"]
needle_pass = "PASS" if needle_test.get("pass") else "FAIL"
RECHECK_START = quality["started"][11:16]
RECHECK_END = needle["finished"][11:16]

# Worst prefill loss uses the 1k median (first runs are cold) plus the six direct points.
worst_prefill_delta = min(
    [median(repeat_1k) / prefill_2310[0]["prompt_tokens_per_s"] - 1.0]
    + [a["prompt_tokens_per_s"] / b["prompt_tokens_per_s"] - 1.0 for a, b in zip(prefill[1:], prefill_2310[1:])]
)
rejected_prefill_delta = prefill_dense[1]["prompt_tokens_per_s"] / prefill_2310[1]["prompt_tokens_per_s"] - 1.0
ladder = [
    ("chunk4096 · baseline", c1_mean(base_run), "base"),
    ("chunk8192", c1_mean(run_1550), "base"),
    ("target head NVFP4 + clock", c1_mean(run_2310), "mid"),
    ("all dense NVFP4 · rejected", c1_mean(run_dense), "bad"),
    ("dual NVFP4 · 10-run mean", c1_series["summary"]["mean"], "good"),
    ("dual NVFP4 · fresh run", c1, "final"),
]
LADDER_MAX = 130.0


def svg_prefill() -> str:
    y_base, y_top = 272.0, 44.0
    y_max = 8000.0
    px = (y_base - y_top) / y_max
    x_left, x_right = 58.0, 550.0
    slot = (x_right - x_left) / len(rates)
    bar_w = 43.0
    labels = ["1k", "8k", "32k", "131k", "262k", "524k", "~1M"]
    colors = [
        ("url(#blue)", "url(#blueGlow)"),
        ("url(#blue)", "url(#blueGlow)"),
        ("url(#blue)", "url(#blueGlow)"),
        ("url(#cyan)", "url(#cyanGlow)"),
        ("url(#cyan)", "url(#cyanGlow)"),
        ("url(#green)", "url(#greenGlow)"),
        ("url(#mint)", "url(#mintGlow)"),
    ]
    parts = [
        '<svg class="chart left" viewBox="0 0 560 326" width="560" height="326" aria-label="Prefill throughput chart">',
        "<defs>",
        '<linearGradient id="blue" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1e98ff"/><stop offset="1" stop-color="#0b56e3"/></linearGradient>',
        '<linearGradient id="cyan" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#12efff"/><stop offset="1" stop-color="#00a2c9"/></linearGradient>',
        '<linearGradient id="green" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1dd998"/><stop offset="1" stop-color="#069269"/></linearGradient>',
        '<linearGradient id="mint" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2ce8b1"/><stop offset="1" stop-color="#06956e"/></linearGradient>',
        '<filter id="blueGlow" x="-40%" y="-20%" width="180%" height="150%"><feGaussianBlur stdDeviation="4" result="b"/><feColorMatrix in="b" values="0 0 0 0 0.06  0 0 0 0 0.44  0 0 0 0 1  0 0 0 .4 0"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '<filter id="cyanGlow" x="-40%" y="-20%" width="180%" height="150%"><feGaussianBlur stdDeviation="5" result="b"/><feColorMatrix in="b" values="0 0 0 0 0  0 0 0 0 0.87  0 0 0 0 1  0 0 0 .5 0"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '<filter id="greenGlow" x="-40%" y="-20%" width="180%" height="150%"><feGaussianBlur stdDeviation="4" result="b"/><feColorMatrix in="b" values="0 0 0 0 0.02  0 0 0 0 0.8  0 0 0 0 0.55  0 0 0 .35 0"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '<filter id="mintGlow" x="-40%" y="-20%" width="180%" height="150%"><feGaussianBlur stdDeviation="4" result="b"/><feColorMatrix in="b" values="0 0 0 0 0.03  0 0 0 0 0.84  0 0 0 0 0.62  0 0 0 .35 0"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        "</defs>",
    ]
    # grid and y labels
    for tick in range(0, int(y_max) + 1, 1000):
        y = y_base - tick * px
        parts.append(f'<line x1="{x_left-8}" y1="{y:.2f}" x2="556" y2="{y:.2f}" stroke="rgba(98,173,196,{0.22 if tick == 0 else 0.13})" stroke-width="1"/>')
        parts.append(f'<text x="{x_left-16}" y="{y+3.7:.2f}" text-anchor="end" class="tick">{tick:,}</text>')
    # y axis title
    parts.append('<text transform="translate(13 166) rotate(-90)" text-anchor="middle" class="axis-title blue-axis">Prefill Throughput (tok/s)</text>')
    for i, (rate, t, label, delta) in enumerate(zip(rates, times, labels, base_deltas)):
        center = x_left + slot * (i + 0.5)
        x = center - bar_w / 2
        h = rate * px
        y = y_base - h
        fill, _ = colors[i]
        filt = (
            'filter="url(#cyanGlow)"' if i == peak_i or i == 3
            else ('filter="url(#mintGlow)"' if i == len(rates) - 1 else "")
        )
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w}" height="{h:.2f}" rx="4.5" fill="{fill}" {filt}/>')
        # bright top edge
        parts.append(f'<path d="M{x+4:.2f} {y+1.2:.2f} H{x+bar_w-4:.2f}" stroke="rgba(235,252,255,.9)" stroke-width="1.6" stroke-linecap="round" opacity="{0.9 if i>=3 else 0.38}"/>')
        # value + delta above
        value_txt = fnum(rate, 0)
        parts.append(f'<text x="{center:.2f}" y="{y-23:.2f}" text-anchor="middle" class="bar-value">{value_txt}</text>')
        delta_fill = '#7ed7bd' if delta.startswith('+') else '#e0ae72'
        parts.append(f'<text x="{center:.2f}" y="{y-8:.2f}" text-anchor="middle" class="bar-delta" style="fill:{delta_fill}">{delta}</text>')
        # duration pill inside bar
        dur_txt = f"{t:.2f}s"
        pill_w = 32 if len(dur_txt) <= 4 else 42 if len(dur_txt) <= 5 else 52 if len(dur_txt) <= 6 else 61
        parts.append(f'<rect x="{center-pill_w/2:.2f}" y="{y_base-28:.2f}" width="{pill_w}" height="17" rx="3.2" fill="rgba(240,250,255,.88)"/>')
        parts.append(f'<text x="{center:.2f}" y="{y_base-15.7:.2f}" text-anchor="middle" class="dur">{dur_txt}</text>')
        # x label
        parts.append(f'<text x="{center:.2f}" y="{y_base+19:.2f}" text-anchor="middle" class="xlabel">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_decode() -> str:
    y_base, y_top = 272.0, 38.0
    px1 = (y_base - y_top) / 600.0
    px2 = (y_base - y_top) / 200.0
    x_left, x_right = 50.0, 556.0
    slot = (x_right - x_left) / len(decode)
    bar_w = 58.0
    parts = [
        '<svg class="chart right" viewBox="0 0 600 326" width="600" height="326" aria-label="Decode scaling chart">',
        "<defs>",
        '<linearGradient id="purple" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9566ff"/><stop offset="1" stop-color="#4b24c4"/></linearGradient>',
        '<filter id="purpleGlow" x="-35%" y="-15%" width="170%" height="140%"><feGaussianBlur stdDeviation="4" result="b"/><feColorMatrix in="b" values="0 0 0 0 0.52  0 0 0 0 0.28  0 0 0 0 0.95  0 0 0 .38 0"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        "</defs>",
    ]
    # left purple grid + ticks
    for tick in range(0, 601, 100):
        y = y_base - tick * px1
        parts.append(f'<line x1="{x_left-8}" y1="{y:.2f}" x2="562" y2="{y:.2f}" stroke="rgba(137,112,255,{0.22 if tick == 0 else 0.12})" stroke-width="1"/>')
        parts.append(f'<text x="{x_left-16}" y="{y+3.7:.2f}" text-anchor="end" class="tick purple-tick">{tick}</text>')
    # right orange ticks
    for tick in range(0, 201, 20):
        y = y_base - tick * px2
        parts.append(f'<line x1="558" y1="{y:.2f}" x2="562" y2="{y:.2f}" stroke="rgba(255,164,55,.55)" stroke-width="1"/>')
        parts.append(f'<text x="566" y="{y+3.7:.2f}" text-anchor="start" class="tick orange-tick">{tick}</text>')
    parts.append('<text transform="translate(13 160) rotate(-90)" text-anchor="middle" class="axis-title purple-axis">Aggregate Completion (tok/s)</text>')
    parts.append('<text transform="translate(594 160) rotate(90)" text-anchor="middle" class="axis-title orange-axis">Pro Request tok/s</text>')
    # bars
    centers = []
    for i, c in enumerate(("1", "2", "4", "8", "16")):
        d = decode[c]
        center = x_left + slot * (i + 0.5)
        centers.append(center)
        h = d["agg"] * px1
        y = y_base - h
        x = center - bar_w / 2
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w}" height="{h:.2f}" rx="4.5" fill="url(#purple)" filter="url(#purpleGlow)"/>')
        parts.append(f'<path d="M{x+4:.2f} {y+1.2:.2f} H{x+bar_w-4:.2f}" stroke="rgba(242,232,255,.8)" stroke-width="1.4" stroke-linecap="round" opacity=".55"/>')
        parts.append(f'<text x="{center:.2f}" y="{y-22:.2f}" text-anchor="middle" class="bar-value">{fnum(d["agg"], 1)}</text>')
        delta_fill = '#7ed7bd' if d["delta_base"].startswith('+') else '#e0ae72'
        parts.append(f'<text x="{center:.2f}" y="{y-7:.2f}" text-anchor="middle" class="bar-delta" style="fill:{delta_fill}">{d["delta_base"]} vs {base_decode[c]:.1f}</text>')
        parts.append(f'<text x="{center:.2f}" y="{y_base+20:.2f}" text-anchor="middle" class="xlabel">{ "C" + c }</text>')
        parts.append(f'<text x="{center:.2f}" y="{y_base+36:.2f}" text-anchor="middle" class="accept">MTP: {d["acc"]:.1f}%</text>')
    # orange line
    pts = []
    for c, center in zip(("1", "2", "4", "8", "16"), centers):
        d = decode[c]
        y = y_base - d["per_req"] * px2
        pts.append((center, y, d["per_req"]))
    path = " ".join(("M" if i == 0 else "L") + f"{x:.2f} {y:.2f}" for i, (x, y, _) in enumerate(pts))
    parts.append(f'<path d="{path}" fill="none" stroke="#ff9f32" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>')
    for center, y, val in pts:
        bar_top = y_base - decode[next(c for c, cc in zip(("1", "2", "4", "8", "16"), centers) if cc == center)]["agg"] * px1
        label_y = y - 11.0
        if abs(label_y - (bar_top - 22.0)) < 16.0 or abs(label_y - (bar_top - 7.0)) < 16.0:
            label_y = y + 17.0
        parts.append(f'<circle cx="{center:.2f}" cy="{y:.2f}" r="5.1" fill="#ffb44c" stroke="#071722" stroke-width="1.6"/>')
        parts.append(f'<text x="{center:.2f}" y="{label_y:.2f}" text-anchor="middle" class="orange-label">{val:.1f}</text>')
    # legend (top left inside chart)
    parts.append('<rect x="58" y="13" width="12" height="12" rx="2" fill="#8553f5"/>')
    parts.append('<text x="76" y="23.5" class="legend">Aggregate tok/s</text>')
    parts.append('<line x1="188" y1="19" x2="213" y2="19" stroke="#ff9f32" stroke-width="2.8"/>')
    parts.append('<circle cx="200.5" cy="19" r="4.2" fill="#ffb44c" stroke="#ffb44c" stroke-width="1"/>')
    parts.append('<text x="220" y="23.5" class="legend">Pro Request tok/s</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build() -> str:
    kpi = [
        ("cyan", "PEAK PREFILL", fnum(peak), "tok/s", f"@ {tokens[peak_i]/1000:.1f}k Prompt Tokens · {peak_delta_base} vs {base_prefill[peak_i]:,.0f}"),
        ("green", "1M CONTEXT RUN", fnum(one_m), "tok/s", f"{tokens[-1]:,} tok in {one_m_time:.2f}s · {pct(one_m_time, one_m_time_old)} vs {one_m_time_old:.2f}s"),
        ("violet", "MAX DECODE AGG.", fnum(max_agg, 1), "tok/s", f"{max_c_label} · {max_decode_delta} vs {base_decode[max_c]:.1f} baseline"),
        ("amber", f"SCALING {max_c_label} / C1", f"{scaling:.2f}×", "", f"{fnum(max_agg,1)} / {fnum(c1,1)} tok/s · base {base_scaling:.2f}×"),
    ]
    kpi_html = []
    for cls, label, value, unit, sub in kpi:
        kpi_html.append(
            f'<div class="kpi {cls}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-main"><span class="kpi-value">{value}</span><span class="kpi-unit">{unit}</span></div>'
            f'<div class="kpi-sub">{sub}</div></div>'
        )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LLM Inference Benchmark — NemoChonk Nano 95B-A7B NVFP4-Spark</title>
<style>
:root {{
  --bg0:#06101a; --bg1:#0a1927; --text:#eef7ff; --muted:#8095a8; --dim:#5f788c;
  --cyan:#06d8ee; --green:#12d494; --violet:#9366ff; --amber:#ffa630;
}}
* {{ box-sizing:border-box; }}
html,body {{ margin:0; padding:0; width:1344px; height:1038px; overflow:hidden; background:var(--bg0); }}
body {{
  position:relative; color:var(--text); font-family:"Avenir Next","Helvetica Neue",Helvetica,Arial,sans-serif;
  background:
    radial-gradient(700px 420px at 15% 40%, rgba(17,95,165,.27), transparent 70%),
    radial-gradient(690px 440px at 68% 48%, rgba(80,54,171,.21), transparent 70%),
    linear-gradient(180deg,#07131f 0%,#081522 47%,#060d16 100%);
  -webkit-font-smoothing:antialiased; text-rendering:geometricPrecision;
}}
body::before {{
  content:""; position:absolute; inset:0; pointer-events:none;
  background-image:
    linear-gradient(rgba(69,164,193,.055) 1px, transparent 1px),
    linear-gradient(90deg, rgba(69,164,193,.055) 1px, transparent 17px);
  background-size:54px 54px,54px 54px;
  mask-image:linear-gradient(to bottom, rgba(0,0,0,.7), rgba(0,0,0,.22) 48%, transparent 94%);
}}
body::after {{
  content:""; position:absolute; inset:0; pointer-events:none;
  background:linear-gradient(90deg,rgba(19,202,220,.06),transparent 16%,transparent 82%,rgba(146,102,255,.045));
  border:1px solid rgba(92,154,178,.12);
}}
header {{ position:absolute; left:66px; top:26px; width:900px; z-index:2; }}
h1 {{ margin:0; font-size:42px; line-height:1.02; font-weight:800; letter-spacing:.15px; }}
.subtitle {{ margin-top:11px; color:#25c9dd; font-size:20px; line-height:1.3; letter-spacing:.05px; }}
.spec {{ margin-top:9px; color:#b2c6d5; font-size:12.8px; line-height:1.3; letter-spacing:.03px; }}
.spec b {{ color:#f1d8ff; font-weight:700; letter-spacing:.25px; }}
.method {{ margin-top:4px; color:#7890a3; font-size:11.8px; line-height:1.3; }}
.badge {{
  position:absolute; top:31px; right:32px; width:305px; height:66px; z-index:2;
  border-radius:10px; background:linear-gradient(180deg,rgba(8,41,40,.83),rgba(6,26,30,.82));
  border:1.4px solid rgba(25,218,154,.65); box-shadow:0 0 23px rgba(10,204,156,.12), inset 0 0 18px rgba(0,168,133,.08);
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:5px;
}}
.badge-title {{ color:#17d9ae; font-size:12.5px; font-weight:800; letter-spacing:1.45px; }}
.badge-sub {{ color:#bde8e0; font-size:12px; font-weight:600; letter-spacing:.05px; }}
.kpis {{ position:absolute; left:66px; right:52px; top:177px; height:102px; display:grid; grid-template-columns:1.02fr 1.19fr 1.13fr .88fr; gap:15px; z-index:2; }}
.kpi {{
  position:relative; border-radius:9px; padding:12px 16px 10px 20px; overflow:hidden;
  background:linear-gradient(180deg,rgba(14,34,51,.92),rgba(9,24,38,.92));
  border:1px solid rgba(78,142,166,.26); box-shadow:0 10px 25px rgba(0,0,0,.22), inset 0 1px rgba(255,255,255,.025);
}}
.kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--accent); box-shadow:0 0 15px var(--accent); }}
.kpi.cyan {{ --accent:#08d4e9; }}
.kpi.green {{ --accent:#14cd8e; }}
.kpi.violet {{ --accent:#9366ff; }}
.kpi.amber {{ --accent:#ffa534; }}
.kpi-label {{ color:#a7c2d1; font-size:11.2px; font-weight:800; letter-spacing:1.7px; }}
.kpi-main {{ margin-top:5px; display:flex; align-items:baseline; gap:7px; white-space:nowrap; }}
.kpi-value {{ color:#f6fbff; font-size:35px; line-height:1; font-weight:800; letter-spacing:-.55px; overflow:visible; }}
.kpi-unit {{ color:var(--accent); font-size:14.5px; font-weight:700; letter-spacing:.1px; }}
.kpi-sub {{ margin-top:6px; color:#a2b8c8; font-size:11.25px; line-height:1.25; white-space:nowrap; letter-spacing:.02px; }}
.chart-title {{ position:absolute; top:294px; z-index:2; color:#edf6ff; font-size:18.2px; line-height:1.3; font-weight:800; letter-spacing:.05px; }}
.chart-title.left {{ left:66px; }}
.chart-title.right {{ left:704px; }}
.chart {{ position:absolute; top:327px; z-index:2; overflow:visible; }}
.chart.left {{ left:66px; }}
.chart.right {{ left:699px; }}
svg text {{ font-family:"Avenir Next","Helvetica Neue",Helvetica,Arial,sans-serif; }}
.tick {{ fill:#6f8799; font-size:10.5px; font-weight:500; }}
.axis-title {{ fill:#8b9aad; font-size:11px; font-weight:700; letter-spacing:.35px; }}
.axis-title.blue-axis {{ fill:#6bb5d4; }}
.axis-title.purple-axis {{ fill:#9181de; }}
.axis-title.orange-axis {{ fill:#ffa43b; }}
.purple-tick {{ fill:#998bd2; }}
.orange-tick {{ fill:#ffa94a; }}
.bar-value {{ fill:#f5fbff; font-size:18px; font-weight:800; letter-spacing:-.25px; }}
.bar-delta {{ fill:#76dfc3; font-size:11.1px; font-weight:700; letter-spacing:.02px; paint-order:stroke fill; stroke:#081522; stroke-width:2px; stroke-linejoin:round; }}
.dur {{ fill:#07131e; font-size:10.7px; font-weight:800; letter-spacing:-.1px; }}
.xlabel {{ fill:#daebf7; font-size:12.2px; font-weight:700; letter-spacing:.08px; }}
.accept {{ fill:#8b9cb5; font-size:10.25px; font-weight:600; }}
.orange-label {{ fill:#ffb34d; font-size:13px; font-weight:800; paint-order:stroke fill; stroke:#081522; stroke-width:2px; stroke-linejoin:round; }}
.legend {{ fill:#a8b9cc; font-size:10.7px; font-weight:600; }}
.foot-l {{ position:absolute; left:66px; top:685px; width:560px; z-index:2; font-size:11px; line-height:1.55; }}
.foot-r {{ position:absolute; left:704px; top:685px; width:578px; z-index:2; font-size:10.4px; line-height:1.62; color:#7d91a5; }}
.good {{ color:#50d7ad; font-weight:700; }}
.finalnote {{ position:absolute; left:66px; right:52px; top:728px; padding-top:6px; border-top:1px solid rgba(111,158,181,.19); color:#71879a; font-size:9.75px; letter-spacing:.06px; z-index:2; white-space:nowrap; }}
.tag {{ display:inline-block; padding:1px 6px 2px; margin-right:6px; border-radius:3px; color:#05202a; background:#4bdad4; font-size:10px; font-weight:800; letter-spacing:.5px; vertical-align:1px; }}

.section-break {{ position:absolute; left:66px; right:52px; top:756px; border-top:1px solid rgba(111,158,181,.24); z-index:2; }}
.ext-title {{ position:absolute; top:770px; z-index:2; color:#edf6ff; font-size:18.2px; line-height:1.3; font-weight:800; letter-spacing:.05px; }}
.ext-title.left {{ left:66px; }}
.ext-title.right {{ left:704px; }}
.grades {{ position:absolute; left:66px; right:52px; top:801px; display:grid; grid-template-columns:618px 1fr; gap:20px; z-index:2; }}
.grade-card {{ height:193px; border-radius:9px; padding:13px 16px 10px; background:linear-gradient(180deg,rgba(14,34,51,.92),rgba(9,24,38,.92)); border:1px solid rgba(78,142,166,.26); box-shadow:0 10px 25px rgba(0,0,0,.22), inset 0 1px rgba(255,255,255,.025); overflow:hidden; }}
.gate-grid {{ display:grid; grid-template-columns:.8fr .92fr 1.28fr; gap:14px; }}
.gate-item {{ border-right:1px solid rgba(109,148,172,.22); padding-right:12px; }}
.gate-item:last-child {{ border-right:0; padding-right:0; }}
.gate-label {{ color:#a7c2d1; font-size:10.2px; font-weight:800; letter-spacing:1.35px; }}
.gate-value {{ margin-top:4px; color:#f6fbff; font-size:30px; font-weight:800; line-height:1.05; letter-spacing:-.45px; white-space:nowrap; }}
.gate-value .of {{ color:#7c96aa; font-size:17px; font-weight:700; letter-spacing:0; }}
.gate-value .unit {{ color:#14cd8e; font-size:12px; font-weight:700; letter-spacing:.2px; }}
.gate-value .pass {{ display:inline-block; margin-left:5px; padding:2px 5px 2px; border-radius:3px; background:rgba(20,205,142,.16); color:#42dfb4; font-size:9.5px; font-weight:800; letter-spacing:.7px; vertical-align:middle; }}
.gate-sub {{ margin-top:4px; color:#93adbf; font-size:9.7px; line-height:1.3; }}
.gate-sub b {{ color:#c4e7db; font-weight:700; }}
.gate-foot {{ margin-top:9px; padding-top:7px; border-top:1px solid rgba(111,158,181,.18); color:#8299ac; font-size:9.8px; line-height:1.42; }}
.gate-foot .pass {{ color:#42dfb4; font-weight:700; }}
.ladder {{ display:flex; flex-direction:column; gap:5.5px; }}
.ladder-row {{ display:grid; grid-template-columns:192px 1fr 43px; gap:9px; align-items:center; color:#a9bfce; font-size:10.2px; }}
.ladder-row .name {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; letter-spacing:.0px; }}
.ladder-row .track {{ height:12px; border-radius:3px; background:rgba(72,108,132,.26); overflow:hidden; }}
.ladder-row .fill {{ height:100%; border-radius:3px; background:linear-gradient(90deg,#0d84bb,#0bdfe9); }}
.ladder-row.bad .name {{ color:#f28772; }}
.ladder-row.bad .fill {{ background:linear-gradient(90deg,#8a302c,#e25e48); }}
.ladder-row.mid .fill {{ background:linear-gradient(90deg,#3d79c9,#32c9ec); }}
.ladder-row.good .fill {{ background:linear-gradient(90deg,#5b43bb,#9366ff); }}
.ladder-row.final .name {{ color:#a7f1d6; font-weight:700; }}
.ladder-row.final .fill {{ background:linear-gradient(90deg,#0aa67c,#2ae2a2); }}
.ladder-row .val {{ text-align:right; color:#edf6ff; font-weight:800; font-size:11.2px; }}
.ladder-foot {{ margin-top:8px; padding-top:7px; border-top:1px solid rgba(111,158,181,.18); color:#8299ac; font-size:9.6px; line-height:1.42; }}
.ladder-foot .good {{ color:#42dfb4; font-weight:700; }}
.ladder-foot .bad {{ color:#f28772; font-weight:700; }}
.ext-note {{ position:absolute; left:66px; right:52px; top:1007px; color:#71879a; font-size:9.75px; letter-spacing:.06px; z-index:2; white-space:nowrap; }}
</style>
</head>
<body>
<header>
  <h1>LLM INFERENCE BENCHMARK</h1>
  <div class="subtitle">Prefill up to 1M Context · Multi-Concurrency Decode Scaling · Quality &amp; Long-Context Gates</div>
  <div class="spec"><b>NVFP4-SPARK · {RUN_DATE}</b> &nbsp; NemoChonk-Nano-95B-A7B · 6.7B active · DGX Spark TP=2 · Hyperflare · chunk8192 + <b>dual NVFP4 decode</b></div>
  <div class="method">Prefill: 1 run, max_tokens=64, ignore_eos, Temp 0, cache_n=0 &nbsp; | &nbsp; Decode: 512 comp. tok/req, 2 runs, short prompt, ignore_eos &nbsp; | &nbsp; fresh-service final run</div>
</header>
<div class="badge">
  <div class="badge-title">1M CONTEXT PASS</div>
  <div class="badge-sub">Healthy Post-Run (/health 200)</div>
</div>
<section class="kpis">
{''.join(kpi_html)}
</section>
<div class="chart-title left">PREFILL THROUGHPUT (1k → 1M Prompt Tokens)</div>
<div class="chart-title right">DECODE SCALING (512 comp. tok/req, 2 runs)</div>
{svg_prefill()}
{svg_decode()}
<div class="foot-l">
  <div><span class="good">1M run drop vs. peak: {pct(rates[-1], rates[peak_i])}</span> <span style="color:#91a7ba">({fnum(rates[-1])} vs. {fnum(rates[peak_i])} tok/s)</span></div>
  <div style="color:#7d91a5">Durations shown in bars: prompt-processing time · Δ vs chunk4096 baseline (2 runs; ±3–5% noise)</div>
</div>
<div class="foot-r">
  <div>Aggregate = completion tokens / wall time incl. short prompt phase · C16 rounds: {C16_ROUNDS} tok/s</div>
  <div>Per-request = predicted tok/s · MTP acceptance below bars · nominal targets, actual 1M prompt = {tokens[-1]:,} tok</div>
</div>
<div class="finalnote"><span class="tag">FINAL RUN</span>{RUN_DATE} {START_HM}–{END_HM} CET · dual-NVFP4 core gb10-tp2-202612250036 · 60 graphs / 1,164 kernels · /v1 200 · 48 SM · vs chunk4096: Peak {pct(rates[peak_i], base_prefill[peak_i])} · 1M {pct(one_m, base_prefill[-1])} · {FINAL_DELTAS}</div>

<div class="section-break"></div>
<div class="ext-title left">QUALITY &amp; LONG-CONTEXT RECHECK</div>
<div class="ext-title right">C1 OPTIMIZATION LADDER (wall tok/s)</div>
<section class="grades">
  <div class="grade-card gate-card">
    <div class="gate-grid">
      <div class="gate-item">
        <div class="gate-label">QUALITY SMOKE</div>
        <div class="gate-value">{quality_passed}<span class="of">/{quality_total}</span></div>
        <div class="gate-sub">math · logic · Python · tool · RGB · needle</div>
      </div>
      <div class="gate-item">
        <div class="gate-label">VISION SUITE</div>
        <div class="gate-value">{vision_passed}<span class="of">/{vision_total}</span></div>
        <div class="gate-sub">shapes · OCR · counting · chart · invoice</div>
      </div>
      <div class="gate-item">
        <div class="gate-label">1M-TARGET NEEDLE</div>
        <div class="gate-value">{needle_tokens:,} <span class="unit">tok</span><span class="pass">{needle_pass}</span></div>
        <div class="gate-sub"><b>mid-context found</b> · {needle_wall:.1f} s · {needle_out} completion tok</div>
      </div>
    </div>
    <div class="gate-foot">30,344-token needle PASS too · recheck {RECHECK_START}–{RECHECK_END} CET · same Core 0036 · ~8.5 h uptime · /health 200 after 1M</div>
  </div>
  <div class="grade-card ladder-card">
    <div class="ladder">
      {''.join(f'<div class="ladder-row {kind}"><div class="name">{name}</div><div class="track"><div class="fill" style="width:{value/LADDER_MAX*100:.1f}%"></div></div><div class="val">{value:.1f}</div></div>' for name, value, kind in ladder)}
    </div>
    <div class="ladder-foot"><span class="good">accepted dual NVFP4</span>: C1 {pct(c1, c1_mean(base_run))} vs chunk4096 · worst prefill {pct(1.0 + worst_prefill_delta, 1.0)} vs 2310 (5 % gate). <span class="bad">rejected all dense NVFP4</span>: prefill {pct(1.0 + rejected_prefill_delta, 1.0)}. Mean from 10 C1 runs.</div>
  </div>
</section>
<div class="ext-note">GATES ARE NOT A FULL AUDIT · no perplexity/logit baseline · one mid-context 1M needle · no long soak · quality 6/6 + vision 7/7 each repeated on the same core after 8.5 h</div>
</body>
</html>
"""
    return html


def main():
    OUT_HTML.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
