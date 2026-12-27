# Quality proof follow-up (2026-12-27)

This folder closes the strict gaps left by the [26.12. quality study](../quality_study/REPORT.md):

- a genuine engine-internal full-vocabulary raw-logit capture (three variants ×
  24 prompts; diagnostic single-host graph replay, not API reconstruction);
- an independent 8,192-token held-out PPL corpus, four domains, with official
  TP1 reference;
- 1,620 sampled task trials per arm across 540 held-out prompts and three seeds;
- a frozen preregistered switch/retain rule with paired bootstrap intervals.

## Outcome

**Keep the NVFP4 target head.** MXFP8-head candidate passed the frozen
non-inferiority margins but not the +2.0 pp BFCL-superiority gate:

| Endpoint (NVFP4 → MXFP8) | Result |
| --- | --- |
| PPL, 8,192 held-out tokens | 3.47387 → 3.46027; ratio 0.99609 [0.99097, 1.00119] |
| BFCL simple, 400 × 3 seeds | 92.333 % → 92.167 %; −0.167 pp [−1.250, +0.833] |
| HumanEval + GSM8K guard | −0.476 pp [−1.429, +0.476] |

The same larger corpus confirms a persistent gap versus the official TP1 base:
NVFP4 head **+5.20 % PPL** [4.01, 6.43 %], MXFP8 head **+4.79 %**
[3.50, 6.12 %]. On this BFCL bank, task accuracy does not show a detectable
deficit; the PPL gap remains the warning. No production core was changed.

Read [REPORT.md](REPORT.md) for the full decision, numbers, raw-logit scope and
limits; [prereg/confirmatory.md](prereg/confirmatory.md) for the frozen protocol.
Summary data is in [summary/confirmatory_summary.json](summary/confirmatory_summary.json).

## Reproduce

```bash
cd experiments/quality_proof
python3 scripts/run_ppl.py --variant dual-mxfp8-head
python3 scripts/run_confirmatory_tasks.py --variant dual-mxfp8-head
python3 scripts/analyze_confirmatory.py
python3 scripts/analyze_raw_logits.py
```

The two primary arms use `dual-nvfp4-0036` and `dual-mxfp8-head`; the official
TP1 reference is `official-base-tp1` (see report for its parallel-window PPL
runner and the documented deviations). The production services were restored to
`0036` / `0037` after the run.
