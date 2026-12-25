# Patches

Three patches, all generated against exact upstream commits. Apply with `../scripts/apply-patches.sh`; the script uses `git apply` and is idempotent.

| File | Base commit | SHA-256 |
| --- | --- | --- |
| `0001-core-storage-high-window.patch` | hyperflare-inference `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` | `6fcda231bfd24e84e1f5b1b8069ba8f6020e92b9ef7fde013e900ed1e26e4b11` |
| `0002-recipes-mistral5-nvfp4-dual.patch` | hyperflare-recipes `9c9d48606eda60b89e3028c3be4ac2c8b91a5818` | `fe9c6409a56ac8d9e8de4fb57503bd9cf281e4cfabb26fc1033360935d905f68` |
| `0003-core-publisher-checkpoint-fallback.patch` | hyperflare-inference `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` | `1dce70f73cc75ac1d80e6e638ec4ba91a4c7646df078d90cccb76528363cea6e` |

## `0001-core-storage-high-window.patch`

One hunk in `ignition/preparation/core_storage.py`: when `FLARE_DEVICE_WINDOW_HIGH=1`, set the device window to `(1 << 44, 1 << 40)`. Needed for the two-host export (rank 1 failed with an external allocation above 16 TiB / 44-bit VA limit). It affects export; remove the env var to restore old behaviour.

## `0003-core-publisher-checkpoint-fallback.patch`

One hunk in `ignition/cli/serve.py`: during **Export native cores**, the publisher-license lookup calls `inspect_indexed_checkpoint(assets)` and accepts only `FileNotFoundError`. The NVFP4-Spark checkpoint left an unindexed `mtp_linear.qscale_weight` in shard 1, so the generic inspector raises a `CheckpointError` (`ValueError`). Catch that `ValueError` in the publisher metadata path and fall back to the assets directory; the recipe loader still enforces its own exact one-name exemption. The lab checkout already carried this uncommitted change; the clean-room test showed it is required for this checkpoint, not just for EXL3. It does not relax other validation.

## `0002-recipes-mistral5-nvfp4-dual.patch`

A merged diff against the pinned recipes checkout touching the six Mistral-5 files:

- `hyperflare_recipes/recipes/mistral5/bootstrap.py`
- `hyperflare_recipes/recipes/mistral5/config.py`
- `hyperflare_recipes/recipes/mistral5/decoder.py`
- `hyperflare_recipes/recipes/mistral5/gdp.py`
- `hyperflare_recipes/recipes/mistral5/recipe.py`
- `hyperflare_recipes/recipes/mistral5/weights.py`

It combines, in order, the effects of the lab's earlier separate patches:

1. **Dense NVFP4 loader** (`nemochonk_recipes_nvfp4.patch` history): schema flag, tensor specs, NVFP4 decode to BF16 in 1024-row chunks, BF16→MXFP8 repack, MTP orphan handling, accounting branch.
2. **Target head NVFP4** (Core 2310): `nvfp4_draft_head()` after draft-head derivation.
3. **Dual decode/verify weights** (Core 0036): `_nvfp4_decode_weights()`, strict `MXFP8LinearWeight` checks in decoder/gdp, passing the alternate weights to decode and the speculative verify path.
4. **Host allocator fix**: `host_mapped_weights` forwarded from `prepare_rank()` to `_prepare_rank_body()`; needed for the recipe to run on the lab version.

The combined patch applies with `git apply` and `patch -p1` to clean extracted copies of the pinned commits; all six touched Python files compile after applying it. It was also validated by comparing the patched extracted files with the running lab files (the live checkout is the patched state).

## Not included

The earlier standalone patch files from the lab (`nemochonk_recipes_nvfp4.patch`, `nemochonk_lm_head_nvfp4.patch`, `nemochonk_decode_dual_nvfp4.patch`) are not duplicated here because their contents are in the merged patch. They are referenced in `../CHANGELOG.md` for provenance. If upstream code changes, do not port blindly: the steps and rationale are in `../docs/RECIPE.md`.


## Lab checkout state versus this bundle

The six Mistral-5 files produced by `0002` match the SHA-256 of the running lab checkout. The live checkout also contained modifications for other models/work from the same lab run: `core/ignition/cli/serve.py` (EXL3 overlay metadata fallback), `core/ignition/preparation/host_memory.py` (`FLARE_HOST_HEADROOM_GIB` from DeepSeek work), generic recipes files `components/paged_schedule.py` / `components/projection_overlap.py` plus `recipes/deepseek41/staged.py` and a test (PR516 work for DeepSeek V4.1). The Mistral-5 recipe does not import the added generic recipe modules, and the extra core code paths target EXL3 and a tight DeepSeek export; the default headroom remains 8 GiB when `FLARE_HOST_HEADROOM_GIB` is unset. They are excluded from the bundled patch. See `../docs/REPRODUCIBILITY.md`. A clean-room export without these unrelated diffs has not been repeated.
