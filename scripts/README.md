# Scripts

| Script | Purpose |
| --- | --- |
| `apply-patches.sh` | Apply all three tested patch bundles to `$HYPERFLARE_ROOT/{core,recipes}`; idempotent, checks pinned commits and Python syntax |
| `nemochonk_bench.py` | Deterministic decode-wave and prefill benchmark against the live OpenAI-compatible endpoint |
| `quality_smoke.py` | Six smoke tests: arithmetic, logic, Python, tool call, vision shapes and a ~30k-token needle |
| `vision_suite.py` | Seven synthetic image tests (ordering, OCR, counting, sequence, bar chart, invoice, multi-image) |

`../benchmark/make_poster.py` is the poster generator; it is documented in `../benchmark/README.md`.

## Usage notes

```bash
python3 scripts/nemochonk_bench.py --help
python3 scripts/quality_smoke.py --help
python3 scripts/vision_suite.py --help
```

The scripts default to `--base http://100.64.0.7:8000`; pass your endpoint explicitly. All benchmark calls are recorded in JSON (`--out` required). The benchmark adds the non-standard `ignore_eos: true` field used by the lab server; it does not use streaming.

`apply-patches.sh` expects the checkouts at `$HYPERFLARE_ROOT/core` and `$HYPERFLARE_ROOT/recipes`, default `$HOME/.local/share/eurokitty/engines/hyperflare`. It prints a warning if the git HEAD does not equal the pinned commit used for patch generation.

`nemochonk_bench.py` uses only the Python standard library. `quality_smoke.py` and `vision_suite.py` additionally require Pillow (`PIL`). Run them with the Python that can reach the API endpoint. They hold no tokens.
