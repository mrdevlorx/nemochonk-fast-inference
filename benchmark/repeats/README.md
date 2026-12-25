# Prefill repeat runs

These are the repeat measurements discussed in `../../docs/BENCHMARKING.md`.

| Files | Values |
| --- | --- |
| `prefill-dual-1k-rep1..4.json` | 5,520 / 5,443 / 5,500 / 5,495 tok/s, median 5,497 |
| `prefill-dual-8k-rep1..3.json` | 6,745 / 6,979 / 6,862 tok/s |
| `../prefill-dual-nvfp4-full.json` | earlier full run with the first 1k value 4,335 tok/s |
| `../final-dual-nvfp4.json` | fresh-service run with first 1k value 4,323 tok/s |

Each file contains one `prefill` request (or the full array for the full runs), including `cache_n` and `prompt_ms`. The `1k` repeats were taken after the full run; the first 1k point after a service start is lower. Use medians for typical throughput and the full run for the like-for-like table.
