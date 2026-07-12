# gk2a-building-iot-ledger

Reference implementation for manuscript **NCOMMS-26-056841** arithmetic and validation-methodology artifacts.

This repository is an independently authored reference implementation. It does **not** reproduce empirical GK-2A/IoT mutual-information or cross-validation results, because the raw data, original analysis pipeline, and original metric JSON files are unavailable locally. It does not fabricate data or claim that the code produced manuscript empirical MI/CV values.

## Claim Boundary

This package supports three bounded claims only:

1. Tier A arithmetic is exactly recomputed from stated scalar inputs and formulas.
2. Tier B algorithms are reference implementations validated on deterministic synthetic data.
3. Tier C constants are manuscript-reported values used only to redraw the validation-pitfall figure.

It does not contain raw building-meter, ground-IoT, or GK-2A paired observations; it does not reproduce manuscript empirical MI/CV tables; and it is not the original analysis pipeline.

## DOI Status

No DOI is claimed for this code or manuscript here. DOI/Zenodo status is pending future public release. The planned future repository URL is `https://github.com/ECOAIlab/gk2a-building-iot-ledger`; this README does not assert that the URL currently exists.

## Data-source and access notes

GK-2A satellite products are attributed to Korean operational meteorological satellite data providers, including KMA/NMSC where applicable in the manuscript context. Ground building-metering and IoT data are access-restricted and are not redistributed in this repository.

## Why a software package despite the `-ledger` name?

The repository is named as a reproducibility ledger because it records provenance-tiered calculations and regenerated artifacts. It is still a normal Python package so tests, command-line entry points, CI, type checking, and deterministic output generation can be run from a fresh clone.

Implemented locally:

- Tier A exact arithmetic: AR(1) effective sample size, one-added-predictor partial-F power, MDE, and required effective sample size.
- Tier B deterministic algorithms: Gaussian conditional MI on synthetic triplets, IID and circular-shift permutation tests with finite-sample p-values, blocked CV with purge/embargo, temporal-leakage demonstration, moving-block bootstrap percentile CIs, and AR(1)/coupled-series fixtures.
- Tier C provenance-labelled constants used only to replot the validation-pitfall figure from manuscript table values. The validation-pitfall figure is not empirical reproduction.
- Deterministic table/figure regeneration, docs, tests, citation metadata, release notes, checksums, and CI.

## Verification

```powershell
uv sync
uv run ruff check .
uv run basedpyright
uv run pytest
uv run gk2a-verify-arithmetic
uv run gk2a-generate-tables
uv run gk2a-generate-figures
uv run gk2a-write-checksums
uv run gk2a-verify-checksums
```

`SHA256SUMS.txt` excludes cache/build directories and PNG figures. PNGs are generated deterministically by the package, but image encoders/fonts can vary by platform; checksum verification therefore covers source, docs, metadata, tests, and deterministic text outputs.

## AI-assistance provenance

This reference implementation and documentation were prepared with AI-assisted coding and review. The scientific claim boundary, non-reproduction warnings, and provenance-tier labels are human-directed safeguards and should be checked before any public release.
