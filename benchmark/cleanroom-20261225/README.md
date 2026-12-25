# Clean-room reproduction test — 2026-12-25

Fresh source build and export on luna + anna in `/home/dev/nemochonk-repro-20261225`, with new
source checkouts, a new `.venv`, new empty core and kernel caches, a new rendezvous token and a
new development signer. The original validated NemoChonk service was stopped for the test and
restored afterwards. Model files were reused by hardlink from the verified local Hub download;
OS, driver, GPU and GPU-clock unit were the same as the original run.

- Fresh core: `gb10-tp2-202612251206` (60 graphs, 1,162 kernels in 980 modules, 36.03 GiB loaded,
  187,328 KV pages, 23,977,984 KV tokens, 3,762 snapshot slots)
- Validated original Core 0036: 60 graphs, 1,164 kernels in 974 modules, 36.39 GiB loaded,
  186,678 KV pages, 23,894,784 KV tokens, 3,749 snapshot slots
- Export plan `weights_bytes` identical: `29278677219`
- Quality smoke 6/6, vision 7/7, 1M-target needle PASS at 952,244 actual prompt tokens
- Prefill 1k/8k/32k/131k/262k/524k/1M tok/s: 5,525 / 6,752 / 7,190 / 6,922 / 6,452 / 5,670 / 4,626
- Decode mean C1/C2/C4/C8/C16 tok/s: 120.7 / 197.8 / 280.7 / 394.7 / 563.3
- Compared with the original fresh run: decode −2.0 % to +1.6 %, prefill (excluding the cold
  1k point) −3.2 % to +0.5 %; within the variance documented in `docs/BENCHMARKING.md`.
- Source-level mismatch: this export has 2 fewer kernels and 6 more modules than Core 0036;
  loaded/cache figures also differ slightly. Full analysis: `docs/REPRODUCIBILITY.md`.

## Files

| File | Content |
| --- | --- |
| `final.json` | full benchmark, same command/flags as `final-dual-nvfp4.json`, 2026-12-25 13:22–13:30 CET |
| `quality-32k.json` | quality smoke including 30,344-token needle (6/6) |
| `vision.json` | vision suite (7/7) |
| `quality-1m.json` | quality smoke plus 1M-target needle at 952,244 prompt tokens (6/6, needle PASS) |
| `logs/export-r0.log`, `logs/export-r1.log` | successful export attempt 3 (all three patches applied) |
| `logs/serve-r0.log`, `logs/serve-r1.log` | clean-room service startup |

Commands used the same flags as `docs/BENCHMARKING.md`; the only path substitutions were the
isolated config/token/core-cache paths used by the test. The export log also records the attempts
that found missing repository content: the pinned core commit is no longer available on GitHub
(vendored as `vendor/hyperflare-inference-434b732f.bundle`) and patch
`0003-core-publisher-checkpoint-fallback.patch` was needed for the checkpoint's unindexed
`mtp_linear.qscale_weight`. See `docs/REPRODUCIBILITY.md` for the complete account.

The clean-room test used `core/.venv` from the source's `uv.lock`: 90 of 93 non-editable pins
matched `deploy/requirements.lock`; `Pygments 2.21.1`, `cuda-pathfinder 1.10.2` and
`regex 2026.12.23` were newer than the live-venv snapshot (`2.21.0`, `1.10.1`, `2026.12.19`).
