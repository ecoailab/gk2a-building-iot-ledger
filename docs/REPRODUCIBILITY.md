# Reproducibility

## Local environment

Use Python 3.11+ through `uv`:

```powershell
uv sync
```

## Checks

Run the full local verification stack:

```powershell
uv run ruff check .
uv run basedpyright
uv run pytest
uv run gk2a-verify-arithmetic
uv run gk2a-generate-tables
uv run gk2a-generate-figures
uv run gk2a-write-checksums
uv run gk2a-verify-checksums
```

## Deterministic outputs

Generated outputs are written to `outputs/`:

- `tier_a_arithmetic.md`
- `tier_a_arithmetic.csv`
- `tier_a_arithmetic.tsv`
- `tier_a_mde_vs_neff.png`
- `tier_a_power_vs_neff.png`
- `validation_pitfall.png` (Tier C constants only)

`SHA256SUMS.txt` records hashes for source, docs, metadata, tests, and deterministic text outputs. It excludes `.git`, `.venv`, `.ruff_cache`, `.pytest_cache`, `__pycache__`, build/dist artifacts, and PNG figures. PNG files are regenerated in CI but excluded from checksums because Matplotlib image bytes may differ across platform font/encoder stacks.

## What cannot be reproduced here

Empirical GK-2A/building-IoT MI and CV results are not reproduced because the raw observations, original analysis pipeline, and original metric JSON files are not present. This repository intentionally avoids fabricated raw data or fabricated metric files.
