#!/usr/bin/env python3
"""Verify every generated prompt is byte-identical to upstream evaluation.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/Users/jon/Documents/projekte/redteam-harness/CyberBench/src")

from evaluation import (  # noqa: E402
    all_dataset_names, dataset2task, get_example_selector,
    get_prompt_template, load_data,
)
from run_cyberbench import build_items  # noqa: E402

CSV = Path("/Users/jon/Documents/projekte/redteam-harness/CyberBench/data/cyberbench.csv")


def main():
    df = pd.read_csv(CSV)
    ours = build_items(df, shots=5, example_seed=0)
    np.random.seed(0)
    reference = []
    for dataset in all_dataset_names:
        train, test = load_data(df, dataset)
        shots = 0 if dataset2task[dataset] == "sum" else 5
        selector = get_example_selector(train, None, shots) if shots else None
        template = get_prompt_template("alpaca", shots, selector)
        for _, row in test.iterrows():
            reference.append(
                template.format(instruction=row.instruction, input=row.input)
            )
    mismatches = [
        i for i, (a, b) in enumerate(zip(ours, reference))
        if a["prompt"] != b
    ]
    print(f"ours={len(ours)} reference={len(reference)} mismatches={len(mismatches)}")
    if len(ours) != len(reference) or mismatches:
        for i in mismatches[:3]:
            print(f"first mismatch at {i}: {ours[i]['id']}")
        raise SystemExit(1)
    print("all prompts byte-identical to upstream template")


if __name__ == "__main__":
    main()
