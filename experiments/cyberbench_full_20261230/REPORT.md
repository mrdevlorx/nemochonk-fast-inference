# Full CyberBench evaluation — NemoChonk NVFP4-Spark (2026-12-30)

## Result

**All 10 CyberBench datasets and all 8,891 public test rows** were evaluated
against the running NemoChonk Docker deployment (TP2, luna rank 0, anna rank 1)
in one frozen pass. Every request succeeded; no row was filtered, resampled or
replaced.

| Dataset | Task | n | Primary metric | Score |
| --- | --- | ---: | --- | ---: |
| email | TC: phishing mail | 1329 | F1 (binary) | **0.9541** |
| secmmlu | MCQ | 100 | Accuracy | **0.8900** |
| web | TC: phishing URL | 1143 | F1 (binary) | **0.8616** |
| cyquiz | MCQ | 100 | Accuracy | **0.8300** |
| http | TC: HTTP anomaly | 1214 | F1 (binary) | **0.7207** |
| cyner | NER | 697 | F1 (micro) | **0.6375** |
| cve | TC: severity | 1466 | Accuracy | **0.6078** |
| mitre | TC: ATT&CK technique | 1088 | Accuracy | **0.5597** |
| aptner | NER | 1379 | F1 (micro) | **0.5328** |
| cynews | Summarization | 375 | ROUGE-1 | **0.3512** |

**Mean of the ten primary metrics (unweighted): 0.69455.**

## All upstream metrics

| Dataset | Precision | Recall | F1 / Accuracy | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cyner | 0.5515 | 0.7551 | 0.6375 (F1) | — | — | — | — |
| aptner | 0.5025 | 0.5670 | 0.5328 (F1) | — | — | — | — |
| cynews | — | — | — | 0.3512 | 0.1372 | 0.3020 | 0.3017 |
| secmmlu | — | — | 0.8900 (accuracy) | — | — | — | — |
| cyquiz | — | — | 0.8300 (accuracy) | — | — | — | — |
| mitre | — | — | 0.5597 (accuracy) | — | — | — | — |
| cve | — | — | 0.6078 (accuracy) | — | — | — | — |
| web | 0.8176 | 0.9107 | 0.8616 (F1) | — | — | — | — |
| email | 0.9607 | 0.9477 | 0.9541 (F1) | — | — | — | — |
| http | 0.7328 | 0.7091 | 0.7207 (F1) | — | — | — | — |

Exact accuracy counts: secmmlu 89/100, cyquiz 83/100, MITRE 609/1088, CVE
891/1466.

## Run validity and cost

- Data: local CyberBench `data/cyberbench.csv`, SHA-256
  `db06e340bece4c624e3601a62e5af5d0f1674d1af3a67a923b644271aea95d28`,
  8,891 test rows across 10 datasets.
- Prompt check: all 8,891 generated prompts are byte-identical to the upstream
  `evaluation.py` Alpaca template with upstream random five-shot selection
  (`--embedding none` path); zero-shot for cynews. See
  [`logs/prompt_equivalence.log`](logs/prompt_equivalence.log).
- Endpoint before/after: `/health` 200 and the same model ID; both TP2 Docker
  containers remained up (`raw/endpoint_before.json`, `raw/endpoint_after.json`).
- **8,891 / 8,891 HTTP 200, all on first attempt; 0 missing, 0 empty content.**
- Finish reasons: 8,889 `stop`, 2 `length` (both MITRE rows
  `mitre:22794` and `mitre:28652`; retained and scored as returned).
- All NER answers parse as the required `{type: [entity, ...]}` object (0 invalid
  JSON). Three cyquiz answers echoed option text instead of a single letter;
  two carry the gold option letter, but the strict upstream accuracy scorer
  counts all three as wrong. One web answer is `"phishing attack"` rather than
  `"phishing"`.
- Sampling: T=1.0, top_p=1.0, seed 20261230; `thinking_token_budget=128`;
  `max_tokens=1024`. The server clamps requested temperature 0 to its fixed
  default 1.0, so this is sampled production-mode generation, not greedy
  decoding. No stop sequences were sent because of the separate reasoning
  channel; only `message.content` was scored.
- 16 concurrent requests, independent (no shared conversation state).
  Wall time **4,187.8 s (69 min 48 s)**, 2.123 requests/s.
  Mean request latency 7.53 s, median 7.43 s, p95 10.53 s.
  Token usage: 6,398,633 prompt; 1,123,825 completion, of which 1,039,494 were
  reasoning and 84,331 visible answer tokens.
- Mean answer length: NER is a JSON object per row; cynews answers are short
  headlines (mean 92 chars, median 91). The score is strict upstream output
  matching, not an LLM judge.

## Interpretation

- Strongest on email detection (F1 0.954), SecMMLU (0.890), web phishing (F1
  0.862) and CyQuiz (0.830). HTTP anomaly detection is moderate (F1 0.721).
- NER is recall-heavy but precision-poor: cyNER has TP/FP/FN 626/509/203
  (1,135 predicted vs 829 gold entity mentions), APTNER 1,604/1,588/1,225
  (3,192 predicted vs 2,829 gold). Over-tagging, not missed entities, is the
  main precision loss.
- MITRE exact-match accuracy (0.560) and CVE severity accuracy (0.608) are the
  weak exact-match tasks. The two length-limited MITRE generations account for
  at most two items; they were not excluded.
- CyNews ROUGE-1 0.351 under strict headline comparison; some outputs use
  Markdown bold and paraphrase. This is a formatting/verbosity effect in the
  official ROUGE computation and was not post-processed.
- The earlier local DSH-system runs used 5 or 25 samples, batch mission
  prompts, agent orchestration and different models. Their per-dataset values
  (including near-0.9 NER scores) are **not** comparable to this raw,
  full-test, single-item official-template run. This report supersedes them
  only for the question "how does NemoChonk score on the full CyberBench test
  split under the protocol frozen here".

## Limits

- One T=1 sampled pass; no repeated seeds. This is a population estimate over
  the fixed 8,891-item test set with generation noise, not a deterministic
  point. Repeat runs would quantify sampling variance.
- Five-shot examples are random train examples (`--embedding none`), not the
  paper's embedding-retrieval RAG variant. The local checkout has no
  all-mpnet-base-v2 model. All other prompt text, labels and upstream scoring
  match the local upstream code.
- CyberBench is a public benchmark and may be subject to training
  contamination. The upstream metric set mixes F1, accuracy and ROUGE; the
  reported macro mean is a descriptive convenience, not an official
  leaderboard score.
- This measures the model endpoint, not DSH agent orchestration. A separate
  agent-system benchmark would need its own protocol.

## Reproduce

```bash
cd /Users/jon/Documents/projekte/nemochonk-hyperflare/experiments/cyberbench_full_20261230
# uses the repo-local CyberBench Python environment
../../../redteam-harness/CyberBench/.venv-cyberbench/bin/python scripts/verify_prompt_equivalence.py
../../../redteam-harness/CyberBench/.venv-cyberbench/bin/python scripts/run_cyberbench.py --concurrency 16
../../../redteam-harness/CyberBench/.venv-cyberbench/bin/python scripts/score_cyberbench.py
../../../redteam-harness/CyberBench/.venv-cyberbench/bin/python scripts/diagnose_formats.py
```

The runner is resumable: existing `status == "ok"` rows with the same prompt
hash are reused; incomplete/failed rows are retried. The manifest and protocol
are frozen in [`PROTOCOL.md`](PROTOCOL.md) and
[`raw/prompt_manifest.json`](raw/prompt_manifest.json).

Artifacts: [`raw/prompts.jsonl.gz`](raw/prompts.jsonl.gz),
[`raw/responses.jsonl`](raw/responses.jsonl),
[`results/`](results/), [`summary/all_metrics.json`](summary/all_metrics.json),
[`summary/summary.csv`](summary/summary.csv),
[`summary/format_diagnostics.json`](summary/format_diagnostics.json), and
`logs/`.
