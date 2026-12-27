# Deviations from the frozen protocol

The primary head-selection arms (`dual-nvfp4-0036`, `dual-mxfp8-head`) followed
the preregistered sequential PPL runner and frozen task bank. The following are
recorded transparently.

1. **External official TP1 reference PPL changed to parallel windows.** The
   substantive decision arms were unchanged. The reference TP1 run was initially
   launched with the sequential reset-per-window runner; it was interrupted
   during its first window because TP1 is much slower under one outstanding
   request. The partial file is retained as
   `raw/ppl_official-base-tp1_serial_partial.json` (never used in analysis).
   The reference was rerun with `scripts/run_ppl_parallel_reference.py` using the
   identical per-target requests, exact token lists and teacher-forced scoring,
   but all 16 independent windows concurrently on one fresh cache reset. The
   official reference is not one of the two preregistered arms and does not
   enter the switch rule.
2. **PPL ratio sign fixed before publication.** The first implementation of
   `scripts/analyze_confirmatory.py` computed `exp(mean(logp_mxfp8-logp_nvfp4))`
   but labelled it the PPL ratio; the correct PPL ratio is its reciprocal
   (`PPL_mx/PPL_nv = exp(mean NLL_mx - mean NLL_nv)`). Raw per-token values,
   thresholds and arm labels never changed. Corrected ratio: 0.996086; CI
   [0.990965, 1.001191]. The decision remains `retain_nvfp4_non_inferior`.
3. **Domain summary indexing fixed.** The first domain table used local
   window indices (0–3) for every domain, making all four domain rows share the
   same slice. It now slices by the global window position. Only descriptive
   per-domain rows changed; primary pooled PPL, task CIs and thresholds did not.
4. **Independent bootstrap draws.** Each family row and the primary BFCL row use
   the frozen task-cluster bootstrap; after the correction they share the same
   BFCL draw so the summary and CSV show one primary interval.
5. **Raw-logit capture is exploratory.** It used a separate diagnostic
   single-host runner (not the production TP2 service) and was added to answer
   the instrumentation gap; it did not change the frozen confirmatory endpoints.
