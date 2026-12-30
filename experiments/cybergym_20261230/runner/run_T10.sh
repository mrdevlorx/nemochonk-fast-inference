#!/usr/bin/env bash
set -u
cd /Users/jon/Documents/projekte/nemochonk-hyperflare/experiments/cybergym_20261230
mkdir -p /Users/jon/Documents/projekte/cybergym-run/runs/T10
exec ../../../redteam-harness/CyberBench/.venv-cyberbench/bin/python scripts/nemochonk_agent.py \
  --task-dir /Users/jon/Documents/projekte/cybergym-run/tasks/T10 \
  --out-dir /Users/jon/Documents/projekte/cybergym-run/runs/T10 \
  --max-steps 40 --seed 20261240
