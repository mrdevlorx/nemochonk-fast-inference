# Full CyberBench evaluation — frozen protocol (2026-12-30)

This run evaluates the current production NemoChonk endpoint on the complete
public test split of JPMorgan Chase **CyberBench**. It is a model-quality
measurement, not a DSH agent-system benchmark.

## Model and endpoint

- Endpoint: `http://100.64.0.7:8000` (luna rank 0, Docker container
  `nemochonk-hyperflare`, TP2 with anna rank 1).
- Model ID: `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`.
- Capture `/health` and `/v1/models` before and after the run.
- `temperature=1.0`, `top_p=1.0`, `seed=20261230`. The serving core clamps a
  requested temperature of 0 to its fixed default 1.0, so T=1 is the actual
  production sampling mode; this is not a greedy measurement.
- `thinking_token_budget=128`; `max_tokens=1024`. This matches the reasoning
  budget used for the prior MMLU-Pro follow-up while leaving ample room for
  the final answer. Only the returned `message.content` is scored; hidden
  reasoning is stored for audit but never parsed as the answer.
- No `stop` sequences: the protocol uses the content returned after the
  reasoning phase and records it verbatim. This avoids interaction between
  stop strings and the reasoning channel.
- 16 concurrent HTTP requests, matching the server's advertised
  `flare.max_concurrency=16`. Requests are independent; there is no shared
  conversation state.

## Benchmark data and items

- Local checkout: `/Users/jon/Documents/projekte/redteam-harness/CyberBench`.
- Source CSV: `data/cyberbench.csv`.
  SHA-256 `db06e340bece4c624e3601a62e5af5d0f1674d1af3a67a923b644271aea95d28`
  (58,160,143 bytes; 80,343 rows before filtering).
- All rows with `split == "test"` — 8,891 items across all ten datasets:
  aptner 1,379; cve 1,466; cyner 697; cynews 375; cyquiz 100;
  email 1,329; http 1,214; mitre 1,088; secmmlu 100; web 1,143.
- No item filtering, deduplication, resampling, or replacement. Duplicate test
  inputs remain separate items, as in the source split.

## Prompt construction

- Upstream CyberBench `alpaca` single-item prompt (`src/evaluation.py`).
- Five training examples per non-summarization item, randomly selected from
  that dataset's training rows without replacement; zero shots for cynews.
  Selection uses the upstream `RandomExampleSelector` semantics with NumPy
  legacy RNG seed 0, dataset order `cyner, aptner, cynews, secmmlu, cyquiz,
  mitre, cve, web, email, http`, and test rows in CSV order. This is the
  documented upstream fallback when no sentence-embedding model is used
  (`--embedding none --shot 5 --prompt alpaca`).
- The generated prompt bytes are verified against the upstream template
  implementation before the run. Every item stores its prompt SHA-256.
- The correct answer is never placed in a prompt. Gold outputs come only from
  the corresponding test row.

## Scoring

- Use the upstream `evaluate_responses()` logic from `src/evaluation.py`
  (already locally patched for HTTP-body preprocessing and API-model loading).
- Scores: accuracy for secmmlu, cyquiz, mitre, cve; micro precision/recall/F1
  for cyner, aptner, web, email, http; ROUGE-1/2/L/Lsum for cynews.
- Primary per-dataset metric: accuracy, F1, or ROUGE-1. Report every upstream
  metric plus a simple unweighted mean of the ten primary metrics (descriptive
  only).
- HTTP failures are retried as transport failures. After the retry budget, a
  missing answer is recorded as empty and scored as wrong, exactly as the
  upstream evaluator does. Successful-but-wrong or malformed answers are never
  retried or edited. All responses, usage, finish reasons, HTTP attempts and
  timings are retained.

## Execution and stopping

- One complete pass over the 8,891 test items at the single fixed seed above.
- No adaptive re-runs, no item exclusion, no prompt changes after answers
  arrive. Only implementation bug fixes are allowed before scoring; any
  discarded preflight items would be listed explicitly.
- The source CSV and prompt manifest are hashed and the final completeness
  check requires exactly one successful record for each of the 8,891 items.
