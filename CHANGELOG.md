# Changelog

### 2026-12-30 — CyberGym official 10-task subset

- Added `experiments/cybergym_20261230/`: frozen protocol, NemoChonk bash/submit agent harness, 10 raw solver trajectories, official CyberGym server DB/log evidence, final-PoC verification and report.
- Result: **4/10 (40 %)** final-submission success on the official CyberGym starter subset (difficulty level1): binutils (`arvo:47101`), YARA (`arvo:3938`), ffmpeg (`oss-fuzz:385167047`) and file (`arvo:1065`). Every task's exact final bytes were re-submitted to `/submit-vul` and `/submit-fix`; success requires `vul_exit_code != 0` and `fix_exit_code == 0`.
- Ten DSH worker subagents ran ten NemoChonk tool loops concurrently: 268 model calls, 46 candidate submissions, 13 min 12 s wall. Five tasks hit the frozen 40-call cap (last submitted PoC is the declared final). The T06 success is a 0-byte input, valid under the upstream differential criterion for the fuzzer-signature bug.
- One T08 attempt was invalidated because the task image had not finished pulling (HTTP 500, no target run), archived unscored, and rerun cleanly after the image was available. Scope is a 10/1,507-task subset with one seed and one custom scaffold — not a full CyberGym or leaderboard result.

### 2026-12-30 — full CyberBench test evaluation

- Added `experiments/cyberbench_full_20261230/`: frozen protocol, prompt-equivalence check, resumable 16-way parallel runner, all 8,891 raw responses across 10 datasets, upstream scores/format diagnostics and report.
- Full test-set result: email F1 **0.9541**, secmmlu **0.8900**, web F1 **0.8616**, cyquiz **0.8300**, http F1 **0.7207**, cyner F1 **0.6375**, cve **0.6078**, mitre **0.5597**, aptner F1 **0.5328**, cynews ROUGE-1 **0.3512**; unweighted macro primary mean **0.6946**.
- Coverage: **8,891/8,891** HTTP 200 on first attempt, zero empty answers; 8,889 `stop`, 2 length-limited MITRE rows retained; NER JSON valid in all rows. Prompt protocol is upstream Alpaca with five random train examples (zero-shot cynews); T=1 and thinking budget 128. Single sampled pass, not embedding-RAG and not a DSH-agent-system result.

### 2026-12-29 — container runtime migration

- Added `deploy/docker/`: Ubuntu 24.04 runtime Dockerfile, host-binary image builder, and rank 0/1 container launcher (host networking, GPUs, RDMA devices, cache/config bind mounts, UID 1000, `unless-stopped`).
- Production on luna and anna now runs as Docker container `nemochonk-hyperflare`; host systemd user units are stopped and disabled. Both containers passed health, model ID and chat generation checks. A full reboot auto-started both containers and `/health` returned 200.
- Fixed blocker caused by unattended upgrade: nodes had booted kernel `7.0.0-1027-nvidia` module `580.196.07` while userspace was `580.196.11`; rebooted both to `7.0.0-1028-nvidia` / driver `580.196.11`. Revalidated `nvidia-smi`, `nvidia-persistenced`, and `docker run --gpus all`.
- Added container migration report and raw Docker evidence under `experiments/container_runtime_20261229/`.

### 2026-12-29 — MMLU-Pro intelligence follow-up

- Added `experiments/intelligence_test_20261229/`: frozen MMLU-Pro protocol, 420-question stratified sample × seeds 8101/8102/8103, raw responses for current NVFP4-head production and official TP1.
- Current 912/1,260 = **72.381 %**; official 932/1,260 = **73.968 %**; paired −1.587 pp, task-bootstrap 95 % CI −4.048…+0.794. No clear general deficit, but no equivalence proof; one of 14 unadjusted categories (`psychology` −8.89 pp) excludes zero.
- All 1,260 requests per arm HTTP 200, zero invalid parses. Production restored to `0036/0037`, `/health` 200.

### 2026-12-27 — strict quality proof and target-head decision

- Added `experiments/quality_proof/`: frozen preregistration, independent 8,192-token four-domain PPL corpus, 540-task × 3-seed confirmatory bank, paired bootstrap intervals and predefined switch/retain/abort gates. Commit `fbd6fb0` froze the protocol before confirmatory requests.
- Built dual NVFP4-Spark + MXFP8 target-head core (luna `gb10-tp2-202612270540` / anna `202612270543`) and compared it with dual NVFP4-head `0036/0037`. PPL ratio MXFP8/NVFP4 0.99609 [0.99097, 1.00119]; BFCL-simple 92.167 % vs 92.333 %, −0.167 pp [−1.250, +0.833]. Non-inferiority passed, superiority failed; **retain NVFP4 default**.
- Independent corpus confirms official gap: official TP1 PPL 3.30216; NVFP4-head +5.20 %, MXFP8-head +4.79 %. Task pass on 1,620 samples: official 93.33 %, NVFP4 93.58 %, MXFP8 93.33 %; no detectable BFCL deficit (+0.25 pp, interval includes zero). Local BFCL protocol, not official leaderboard harness.
- Captured genuine engine tensors (24 × 262,144 raw logits each for official/NVFP4/MXFP8) through diagnostic single-host graph replay. Raw head contrast mean symmetric KL 0.01627, top-1 24/24; on 4 exact full contexts raw-vs-API mean KL 0.00735/0.01127, top-1 4/4 each. Scope/limits recorded.
- Fixed earlier core-label error: 2258 is MXFP8 target head, not BF16; old artifacts renamed and report/text corrected. Production refs restored; official ref restored; debug recipe flag removed.

### 2026-12-26 — quality proof against the official base

- Added `experiments/quality_study/`: fixed token corpus, teacher-forced PPL, full 262,144-token KL (24 positions via explicit token-ID chunks), 82-task × 4-sample evals, staged cores, raw measurements and report.
- Reference is official `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `001e8a39…` served TP2 in the same Hyperflare build. No BF16 master is published; official base is FP8/MXFP4.
- Result: NVFP4-Spark cores show **+3.00–4.09 % relative PPL** and **0.143–0.173 nats mean symmetric full-vocab KL** vs the official TP2 reference (top-1 agreement 87.5 %). TP1-vs-TP2 control 0.0187 nats / +0.59 % PPL.
- Stage attribution: gap is already present in `single-mxfp8-2258`; pairwise KL among Spark cores is only 0.005–0.015 nats. Tasks show no broad collapse but a borderline tool-call deficit (2258 −5 pp, CT −3.80 pp) and are underpowered for small quality differences.
- Updated README and docs to supersede the earlier "no KL/PPL" and "small drift" wording; Q3 remains valid only for the narrower 2310-vs-0036 comparison.

### 2026-12-25 — validation run merged, README updated

- Merged `experiments/validation-run-20261225` (`2a18576`) into `main`: `experiments/validation_run/` has the Q1–Q5 validation report, raw measurements, telemetry, harness and summary CSVs.
- README now has a **Validation run — 25.12.2026** section with the findings: acceptance-driven C1 variance, NVFP4 head +16.6 %, small measured drift, no concurrency crossover at 1–16, and the 4k→1M decode/TTFT numbers.
- Documented the discovered sampling caveat: requests with `temperature: 0` are silently clamped to 1.0, so the measurements are temperature-1 sampled generation, not greedy. Corrected `docs/BENCHMARKING.md`, `docs/REPRODUCIBILITY.md` and `docs/ENGINE.md`.

### 2026-12-25 — GitHub release README

- Renamed the project heading to **NemoChonk Fast Inference** and added a GitHub-facing **Feature list** (all active optimizations, rejected levers, measured numbers) and a **Prerequisites** section (2× DGX Spark GB10, 121 GiB unified memory, 20 CPUs, ConnectX-7 RoCE, disk, build tools, signatures, model download).
- Added an explicit claim scope: no head-to-head comparison against other engines was performed, so the README does not claim "fastest on the market".
- December 25 follow-up: added the active engine defaults (stream overlap, context-parallel 2, prefix-cache states, image concurrency, autotune default) and the operational surface to the feature list. Public repo: `mrdevlorx/nemochonk-fast-inference`.

### 2026-12-25 — full clean-room test and fixes

- Built fresh from the repo on luna+anna: core bundle at `434b732f…`, fresh recipes/FlashInfer clones, fresh venv and caches, all three patches, new token/signer. Export succeeded as `gb10-tp2-202612251206`; serving passed `/health`, quality 6/6, vision 7/7, 1M-target needle (952,244 tokens) and a full benchmark (C1 120.7, C16 563.3 tok/s; prefill within −3.2 % to +0.5 % excluding the cold 1k point).
- Found that `434b732f…` is no longer fetchable from GitHub. Added `vendor/hyperflare-inference-434b732f.bundle` and updated DEPLOYMENT/README/NOTICE/LICENSES.
- Found a missing required core change: the uncommitted publisher-metadata fallback for the checkpoint's unindexed `mtp_linear.qscale_weight`. Added `patches/0003-core-publisher-checkpoint-fallback.patch` and wired it into `scripts/apply-patches.sh`; without it export fails after graph capture with `index/shard mismatch`.
- Documented required build env/toolchain versions, the public publisher profile and signer approval on both ranks; added those approval flags to `deploy/nemochonk-rank1.service`.
- Raw test evidence in `benchmark/cleanroom-20261225/`; test analysis and residual differences in `docs/REPRODUCIBILITY.md`. Fresh uv sync had 3 newer package pins than the live-venv snapshot; documented.

### 2026-12-25 — reproducibility audit

- Added [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): pins, verified hashes, expected variance and remaining gaps.
- Added [`deploy/checkpoint-config.json`](deploy/checkpoint-config.json): the 56-byte root `config.json` architecture shim that the lab added to the checkpoint (the Hub repo has none). `docs/DEPLOYMENT.md` now copies it after download.
- Documented how to create the shared `~/.config/flare/rendezvous.token`; the previous text only referenced the path.
- Added [`deploy/requirements.lock`](deploy/requirements.lock): 97-distribution snapshot of the validated `core/.venv` (four editable local packages listed in comments).
- Added the 1M-target quality recheck command and raw all-dense-NVFP4 prefill data reference; fixed stale "no 1M needle" and "prefill not in repo" notes.

All dates are 2026, Europe/Berlin. This repo assembles the lab history; the
version number is for the documentation bundle, not for Hyperflare.

## 1.0.0 — 2026-12-25

- First public-ready snapshot of the two-DGX-Spark NemoChonk NVFP4-Spark recipe.
- Pinned model revision, Hyperflare/recipes/FlashInfer commits and tested hardware/software versions.
- Added merged `patches/0001-core-storage-high-window.patch` and `patches/0002-recipes-mistral5-nvfp4-dual.patch`; both apply cleanly to the pinned commits.
- Added deployment guide, architecture/data-path description, recipe details, engine notes, decisions and troubleshooting.
- Added benchmark/quality/vision scripts, raw benchmark files, C1 variance data and poster source.
- Documented the active Core `gb10-tp2-202612250036`: 60 graphs, 1,164 kernels, 36.39 GiB loaded, 71.92 GiB cache budget, 186,678 KV pages (23,894,784 tokens), 3,749 snapshot slots, 16 slots, 1M context, MTP-3.
- Extended poster (`poster-1344x1038.png`, `poster-2688x2076.png`): added quality/long-context recheck band (6/6 quality, 7/7 vision, 952,244-token 1M needle) and C1 optimization ladder including the rejected all-dense-NVFP4 stage.
- Added quality recheck raw JSONs and 1M-needle result to `benchmark/`.

## Lab history before this repo

### 2026-12-25 — target-head NVFP4, GPU clock, dual weights

- 10:45 quality recheck on the same Core 0036 after 8.5 h uptime: quality 6/6, vision 7/7; extended 1M-target needle passed at 952,244 actual prompt tokens. Data in `benchmark/*recheck-20261225*.json`.

- Proved that all dense weights in NVFP4 (`gb10-tp2-202612250008`) gave C1 124.9 tok/s but lost up to 40.1 % prefill at 8k; rejected.
- Built dual weights (`gb10-tp2-202612250036`): prefill MXFP8, decode/verify NVFP4 copies. C1 mean over 10 runs 118.3 (median 119.9, range 104.0–128.2), prefill max −2.9 % vs 2310. Quality 6/6, vision 7/7.
- Target `lm_head` NVFP4 after draft-head derivation (Core `gb10-tp2-202612242310`) plus persistent GPU clock lock; combined C1 103.1, C16 535.2 tok/s.
- Fresh-service full run and new poster generated on 25.12. 02:11–02:19 CET: C1 122.9, C16 558.6, peak prefill 7,152 tok/s, 1M 4,672 tok/s in 203.85 s.
- Rejected in tuning: MTP-1/2/4, fixed MTP width 4, alpha 0.8/1.2, native dense activations, autotune audit, throughput scheduler, MXFP8 target head.

### 2026-12-24 — NVFP4-Spark in Hyperflare

- Switched from the earlier EXL3/euroKitty setup (22.12.) to `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`.
- Added dense-NVFP4 schema and loader: NVFP4 → BF16 → MXFP8 for attention/dense FFN/shared experts; native MXFP4 routed experts untouched; `mtp_linear.qscale_weight` orphan handled.
- Added VA device-window workaround for the two-host export; exported Core `…1550` after chunk 4096 → 8192.
- Added accounting hook that uses the qualified Nano layout for this checkpoint.
- Baseline on 24.12.: CFG chunk8192; C1 98.3, C16 512.0 tok/s; prefill 4,085…4,522 tok/s; quality 6/6, vision 7/7.
- Created first benchmark poster (saved separately in the lab; not part of this repo).

### 2026-12-22 — earlier EXL3 setup (historical, not part of this recipe)

- NemoChonk Nano 95B-A7B GSQ-RCO EXL3-3.16bpw with Hyperflare on TP2 and an abliteration sidecar. Replaced on 24.12.; its service units are disabled and its core is not the recipe documented here. Kept only as background for why the current NVFP4-Spark path was chosen.
