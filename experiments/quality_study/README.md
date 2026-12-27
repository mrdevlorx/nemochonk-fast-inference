# Quality study — 2026-12-26

Full report: [REPORT.md](REPORT.md). Machine-readable results: [summary/quality_summary.json](summary/quality_summary.json).

This follow-up to `experiments/validation_run/` implements the quality comparison that Q3 could not do: full-vocabulary KL, corpus perplexity, multi-sample task evals, and staged attribution against the official Mistral base checkpoint.

## Read this first

- Reference = [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, served TP2. **Mistral publishes no BF16 master**; the official checkpoint is FP8 dense + MXFP4 routed. This is the public official reference, not an "unquantized" model.
- Headline: vs official TP2, corpus PPL is **+3.00 % to +4.09 %** for the four NVFP4-Spark-derived cores, and 24-position full-vocab symmetric KL is **0.143–0.173 nats** (median 0.027–0.040; top-1 agreement 87.5 %). The TP1-vs-TP2 control is 0.0187 nats / +0.59 % PPL.
- The gap is already present in the single-weight Spark core 2258 (MXFP8 dense + MXFP8 target head; an earlier version mislabeled it BF16); later target-head/dual optimizations add little and pairwise Spark KL is 0.005–0.015 nats. See the report for attribution limits.
- Tasks: aggregate 94.2–95.7 % pass; code and long-context at ceiling. Borderline tool-call deficits (2258 −5 pp; dual-0036 −3.8 pp, task bootstrap CIs touching zero) need a larger/harder benchmark before a regression call.
- Sampling is T=1.0. This core clamps temperature=0 to 1.0 (shown in validation_run); seeds are not determinism guarantees. PPL/KL use raw logprobs and are unaffected by sampling.
- 2,048 PPL tokens and 24 full-vocab positions are fixed diagnostic slices, not a large general benchmark.

**Strict acceptance gaps:** the full-vocab vectors are an exact request-path reconstruction from `logprob_token_ids`, not a raw-logit dump from a new engine hook; no pre-registered abort margins existed; and no dual-weight + MXFP8-head core was measured. The report's "Strict acceptance checklist" records these as open. Do not treat the runtime NVFP4-head default as quality-approved for tool-heavy workloads.

## Contents

| Path | What |
| --- | --- |
| [scripts/build_corpora.py](scripts/build_corpora.py) | Builds tokenized corpus windows, KL positions and task suite from pinned sources |
| [scripts/run_ppl.py](scripts/run_ppl.py) | Teacher-forced corpus PPL through `logprob_token_ids` |
| [scripts/run_fullvocab.py](scripts/run_fullvocab.py) | Reconstructs all 262,144 next-token logprobs via 2,048 chunks of 128 IDs per position |
| [scripts/run_tasks.py](scripts/run_tasks.py) | 82 tasks × 4 samples per variant, with local scoring (code execution, exact math/JSON/tool, retrieval) |
| [scripts/analyze_quality.py](scripts/analyze_quality.py) | Creates summary CSV/JSON, bootstrap CIs, pairwise KL and staged PPL contrasts |
| [data/](data/) | Sources, tokenized windows, KL positions, task suite |
| [ppl/](ppl/) | Raw per-token PPL observations per variant |
| [kl/](kl/) | Dense full-vocab float32 logprobs `.npz` (24 × 262,144 per variant) + metadata |
| [tasks/](tasks/) | Full 328 responses per variant and local scores |
| [logs/](logs/) | API runs, exports, official-base serving logs, analysis log |
| [manifest/](manifest/) | Inspect metadata, final cluster state |

## Variants

| Label | Description |
| --- | --- |
| `official-base-tp2` | Official Mistral base checkpoint, TP2 — reference |
| `official-base-tp1` | Same checkpoint, TP1 — parallelism control |
| `single-mxfp8-2258` | NVFP4-Spark, single MXFP8 dense set, MXFP8 target head (erratum: previously mislabeled BF16) |
| `single-nvfp4-2310` | NVFP4-Spark, single MXFP8 dense set, NVFP4 target head |
| `dual-bf16-1943` | NVFP4-Spark, dual NVFP4 decode/verify dense weights, BF16 target head |
| `dual-0036` | NVFP4-Spark, dual NVFP4 decode/verify dense weights, NVFP4 target head (production) |

## Reproduce / extend

Requires the pinned Hyperflare build and API reachable at `http://100.64.0.7:8000`. The scripts are stdlib-only (plus numpy for the `.npz` vectors).

```bash
cd experiments/quality_study/scripts
python3 build_corpora.py                       # only needed to rebuild data/
python3 run_ppl.py --variant <label>            # active core must match label
python3 run_fullvocab.py --variant <label>
python3 run_tasks.py --variant <label> --samples 4
python3 analyze_quality.py
```

Set the active core pair with `experiments/validation_run/scripts/switch_core.py --luna <luna-core> --anna <anna-core>` for the TP2 NVFP4-Spark variants. Official-base TP1 was served alone on luna; official-base TP2 was served as a dedicated two-host Flare run (export/serve logs are in `logs/`).

Disk-cleanup note: anna's old NVFP4-Spark experimental cores and its official checkpoint were removed to make room for the 59 GB base checkpoint; luna retains the complete official TP1/TP2 cores, the official checkpoint and the other TP2 Spark cores. Production pair 0036/0037 was restored and `/health` returned 200. See `manifest/final_state.json`.
