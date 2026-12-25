# Validation run — Q1–Q5 (2026-12-25)

Full analysis: [REPORT.md](REPORT.md). Machine-readable aggregates: [summary/summary.json](summary/summary.json).

This directory is a validation artifact, not a change to the serving recipe. It was produced on branch `experiments/validation-run-20261225` (commit `2a18576`) and then merged to `main`. The production core was restored at the end: luna ref `gb10-tp2-202612250036`, anna ref `gb10-tp2-202612250037`, `/health` 200. No model code, unit file, patch or README was modified by the run itself.

## What was run

| Question | Files | Runs | Core(s) |
| --- | --- | --- | --- |
| Q1A same-prompt C1 repeat | [raw/q1a.json](raw/q1a.json), [summary/q1a.csv](summary/q1a.csv) | 10 × 512 tokens | dual 0036 |
| Q1B prompt-bucket entropy sweep | [raw/q1b.json](raw/q1b.json), [summary/q1b.csv](summary/q1b.csv), [raw/q1b-full-*.json](raw/) | 12 prompts × 2 rounds | dual 0036 |
| Q1C per-token timestamps/step gaps | [raw/q1c_timestamps.json](raw/q1c_timestamps.json), [summary/q1c.csv](summary/q1c.csv) | 10 × 512 tokens | dual 0036 |
| Q2 NVFP4 vs BF16 target head | [raw/q2_full_0036.json](raw/q2_full_0036.json), [raw/q2_hybrid_1943.json](raw/q2_hybrid_1943.json), [summary/q2.csv](summary/q2.csv) | 10 each | dual 0036 vs hybrid 1943 (BF16 head) |
| Q3 numerical drift | [raw/q3_scores_2310.json](raw/q3_scores_2310.json), [raw/q3_scores_dual-0036.json](raw/q3_scores_dual-0036.json), [raw/q3_reference_2310.json](raw/q3_reference_2310.json), [summary/q3.csv](summary/q3.csv) | 6 prompts × 64 teacher-forced positions, each core | pure MXFP8 2310 vs dual 0036 |
| Q4 concurrency sweep | [raw/q4_dual_0036.json](raw/q4_dual_0036.json), [raw/q4_mxfp8_2310.json](raw/q4_mxfp8_2310.json), [summary/q4.csv](summary/q4.csv) | c=1,2,4,8,16 × 3 rounds, 512 tok/request | dual 0036 vs pure MXFP8 2310 |
| Q5 context sweep | [raw/q5_exact.json](raw/q5_exact.json), [raw/q5_exact_rep2.json](raw/q5_exact_rep2.json), [summary/q5.csv](summary/q5.csv) | 5 depths × 2 runs, c=1, 512 generated tokens | dual 0036 |
| Telemetry | [telemetry/](telemetry/) (gzip JSONL), [summary/telemetry_windows.csv](summary/telemetry_windows.csv) | 0.5 s sampler on both hosts for Q1–Q4 and Q5 run 1 | — |

Q3 references: each prompt got one fixed 128-token continuation from pure-MXFP8 2310 with `thinking_token_budget=32`; both cores then scored the same token IDs. Full details and caveats are in the report.

## Three things to know before reading results

1. **The requested greedy baseline is not possible with this core.** `/v1/models` exposes no sampling ranges and defaults `temperature=1.0`. Explicit `temperature=0` is accepted but clamped to 1.0 (`flare_sampling_parameter_clamped_total{parameter="temperature"}` +1 each run); ten identical (prompt, seed) runs gave ten different outputs. All generation runs are therefore T=1 sampled with a request-controlled seed, not greedy. Q3 raw logprobs are before sampling filters and unaffected.
2. **Q3 is a top-20 / reference-token proxy**, not full-vocabulary KL or corpus PPL. Prompt-logprobs graphs were not exported and the API caps alternatives at 20.
3. **Q5 has n=2 per depth**, and replicate 2 ran after host telemetry sampling stopped. Q1C has token-timestamp step gaps but no per-step AllReduce metric; Q4 has no MoE expert-activation counter.

## Re-running

Scripts (stdlib Python 3.14 on the Mac) live in [scripts/](scripts/). They talk to the API at `http://100.64.0.7:8000` and use SSH aliases `luna` and `anna` (same as the rest of the repository). Typical sequence:

```bash
cd experiments/validation_run/scripts
# with dual core 0036 serving:
python3 run_q1.py --phase all
python3 run_q1c.py
python3 run_q4.py --variant dual-0036 --out ../raw/q4_dual_0036.json
python3 run_q5.py --out ../raw/q5_exact.json
# stop services, switch to pure MXFP8 2310, run the baseline Q4 and reference/scores
python3 switch_core.py --luna gb10-tp2-202612242310 --anna gb10-tp2-202612242310
python3 run_q4.py --variant mxfp8-2310 --out ../raw/q4_mxfp8_2310.json
python3 collect_q3.py reference
python3 collect_q3.py score --variant 2310
# switch back to dual, then score Q3 on dual:
python3 switch_core.py --luna gb10-tp2-202612250036 --anna gb10-tp2-202612250037
python3 collect_q3.py score --variant dual-0036
```

The Q2 hybrid core is built by patching `weights.py` with [patches/q2_hybrid_bf16_head.patch](patches/q2_hybrid_bf16_head.patch), exporting with `NEMOCHONK_HYBRID_BF16_LMHEAD=1`, then restoring the source. See [scripts/export_hybrid.py](scripts/export_hybrid.py) and [raw/q2_export_*](raw/). The exported core was `gb10-tp2-202612251943`.

Core refs, switch logs, full export log tails, host facts and inspect metadata are under [manifest/](manifest/) and [raw/](raw/). Generated summaries: [summary/](summary/). Recreate them with `python3 scripts/analyze_results.py`.
