# Pinned quality-study sources

Downloaded 2026-12-26. These files are used only to build the fixed diagnostic corpus and task suite. Original dataset licenses/terms apply; see each upstream repository.

| File | Upstream URL at pinned revision | SHA-256 |
| --- | --- | --- |
| `wikitext2-test.txt` | `pytorch/examples` @ `acc295dc7b90714f1bf47f06004fc19a7fe235c4`, `word_language_model/data/wikitext-2/test.txt` — <https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/test.txt> | `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0` |
| `HumanEval.jsonl.gz` | `openai/human-eval` @ `b9453e8f1865df0a0057a1383767caa400acfbcf`, `data/HumanEval.jsonl.gz` — <https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz> | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` |
| `gsm8k-test.jsonl` | `openai/grade-school-math` @ `3101c7d5072418e28b9008a6636bde82a006892c`, `grade_school_math/data/test.jsonl` — <https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl> | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |

`build_corpora.py` records these hashes, URLs and a per-domain source note in `data/ppl_windows.json`. The JSON/tool PPL text is authored in `build_corpora.py`; task prompts for tool calls and strict JSON are in `data/task_suite.json`.
