#!/usr/bin/env bash
# Full benchmark. Resumable: re-run after any failure.
set -e
python -m pytest tests -q
python scripts/run_synthetic.py --config configs/synthetic.yaml
python scripts/run_real.py --config configs/real.yaml
python scripts/make_figures_tables.py
echo "Done. See results/manuscript/"
