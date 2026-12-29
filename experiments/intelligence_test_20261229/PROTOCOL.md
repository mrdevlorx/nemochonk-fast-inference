# MMLU-Pro follow-up: does the PPL gap show up on harder reasoning/knowledge tasks?

Frozen 2026-12-29 before any model answer from this sample was requested.

This is an exploratory capability check, not an IQ score and not a new
production switch gate. It follows the 27.12. proof, where the current
NVFP4-head core had 5.20 % higher PPL than the official TP1 base but no
detectable gap on easy code/math/BFCL-simple tasks.

## Arms

- `current-nvfp4-0036`: production dual NVFP4-Spark NVFP4-head core
  `gb10-tp2-202612250036` / anna `gb10-tp2-202612250037`.
- `official-base-tp1`: official Mistral base `gb10-tp1-202612261340` on luna
  (external reference; the same TP1 reference used in the 27.12. proof).

No other arm, prompt, seed, or subset replacement is permitted after seeing
answers. Production is restored to the NVFP4 core after the reference run.

## Frozen benchmark

Source: `TIGER-Lab/MMLU-Pro`, MIT, public test split, Hugging Face revision
`b189ec765aa7ed75c8acfea42df31fdae71f97be`.
Source parquet sha256
`0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`
(12,032 rows; 4,144,185 bytes).

Sample: `data/mmlu_pro_sample.json` sha256
`ea599838411f82b54238e5c0ce713914dfd8753fb4a8f0b636102a64a5ee6eff`.
Selection is fixed in `scripts/build_sample.py`: per category sort test rows by
`question_id`, draw 30 with `random.Random(20261229)`, combine and shuffle with
the same RNG. Result: 14 categories × 30 = **420 questions**, all ten-option
style where offered. Options are only the ones present in the dataset (3–10);
the prompt labels them A, B, C, ... in order. The correct letter is stored but
never included in the prompt.

## Measurement

- Endpoint: `http://100.64.0.7:8000/v1/chat/completions`.
- Arm model ID comes from `/v1/models`; both expect the served model name
  `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` for current and
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` for official.
- Prompt: system says answer the multiple-choice question, think if needed, and
  return only one option letter; user contains question, then options labeled
  `A. ...`, `B. ...`, etc. The full wording is frozen in
  `scripts/run_mmlu_pro.py`.
- Three fresh seeds **8101, 8102, 8103**, temperature 1.0 (the core clamps 0 to
  1 anyway), `max_tokens=256`, `thinking_token_budget=128`. 1,260 requests per
  arm. No early stop; no optional stopping.
- Score: parse the option letter from the `content` field only (never the
  hidden reasoning field). Accept an exact letter, a parenthesized/markdown
  letter, a labeled `Answer:/Final answer:` form, or a response containing
  exactly one distinct standalone A–J letter. Anything else is an invalid
  response and counts as incorrect. Missing/failed requests count incorrect
  and are reported. HTTP failure rate above 2% invalidates that arm.
- All raw responses (`content`, `reasoning`, usage, timings, HTTP) and scores
  are stored. No rescoring after seeing results.

## Summary statistics

Primary: task-clustered mean accuracy across 420 tasks × 3 seeds, **current minus official**. For each task, average pass over three seeds; the
arm mean is the average over tasks. Two-sided 95% percentile CI from 20,000
bootstrap replicates resampling 420 tasks with replacement (all three seeds of
a sampled task).

Also report per-category task means, per-seed means, invalid/HTTP counts, and
paired task win/tie/loss. Category comparisons are descriptive and unadjusted.
An interval containing zero is reported as "no detectable difference in this
sample", not as proof of equivalence. A negative point estimate with CI wholly
below zero is evidence that the current core scores lower on this benchmark;
a positive estimate is the opposite. No pass/fail threshold is invented after
the data.

The benchmark is a public reasoning/knowledge test, possibly subject to
contamination, and accuracy measures one sampling distribution at T=1. It is
not a universal intelligence measurement and cannot by itself quantify the
real-world impact of the 5.20 % PPL gap.
