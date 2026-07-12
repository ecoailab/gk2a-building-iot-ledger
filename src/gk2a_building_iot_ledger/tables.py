"""Deterministic table generation for Tier A arithmetic ledgers."""

from __future__ import annotations

from pathlib import Path

from gk2a_building_iot_ledger.power import (
    DEFAULT_MDE_CONFIG,
    effective_sample_size,
    mde_delta_r2,
    partial_f_power,
    required_effective_sample_size,
)

MDE_GRID = (128.1, 133.0, 250.0, 500.0, 1000.0, 2000.0)
REQUIRED_GRID = (0.01, 0.02, 0.03, 0.05, 0.06)


def arithmetic_markdown() -> str:
    """Return the Tier A arithmetic ledger as deterministic Markdown."""
    lines = [
        "# Tier A arithmetic ledger",
        "",
        f"Shindo n_eff from n=2007, rho=0.88: {effective_sample_size(2007, 0.88):.3f}",
        "",
        "## 80%-power MDE",
        "",
        "| n_eff | MDE delta R2 |",
        "|---:|---:|",
    ]
    lines.extend(f"| {value:.1f} | {mde_delta_r2(value):.4f} |" for value in MDE_GRID)
    lines.extend([
        "",
        "## Required effective sample size",
        "",
        "| delta R2 | required n_eff |",
        "|---:|---:|",
    ])
    lines.extend(
        f"| {value:.2f} | {required_effective_sample_size(value):.1f} |"
        for value in REQUIRED_GRID
    )
    lines.extend([
        "",
        "## Power checks at n_eff=133",
        "",
        "| delta R2 | power |",
        "|---:|---:|",
        f"| 0.01 | {partial_f_power(n_eff=133.0, delta_r2=0.01, config=DEFAULT_MDE_CONFIG):.3f} |",
        f"| 0.06 | {partial_f_power(n_eff=133.0, delta_r2=0.06, config=DEFAULT_MDE_CONFIG):.3f} |",
        "",
    ])
    return "\n".join(lines)


def write_arithmetic_table(output_path: Path) -> Path:
    """Write the deterministic arithmetic Markdown table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(arithmetic_markdown(), encoding="utf-8")
    return output_path


def arithmetic_delimited(separator: str) -> str:
    """Return exact machine-readable Tier A arithmetic rows."""
    lines = [separator.join(("quantity", "input", "value"))]
    neff_value = f"{effective_sample_size(2007, 0.88):.15g}"
    lines.append(separator.join(("effective_sample_size", "n=2007;rho=0.88", neff_value)))
    for n_eff in MDE_GRID:
        lines.append(
            separator.join(("mde_delta_r2", f"n_eff={n_eff:.1f}", f"{mde_delta_r2(n_eff):.15g}")),
        )
    for delta_r2 in REQUIRED_GRID:
        lines.append(
            separator.join(
                (
                    "required_effective_sample_size",
                    f"delta_r2={delta_r2:.2f}",
                    f"{required_effective_sample_size(delta_r2):.15g}",
                ),
            ),
        )
    power_small = f"{partial_f_power(n_eff=133.0, delta_r2=0.01):.15g}"
    power_large = f"{partial_f_power(n_eff=133.0, delta_r2=0.06):.15g}"
    lines.append(separator.join(("partial_f_power", "n_eff=133;delta_r2=0.01", power_small)))
    lines.append(separator.join(("partial_f_power", "n_eff=133;delta_r2=0.06", power_large)))
    return "\n".join(lines) + "\n"


def write_machine_tables(output_directory: Path) -> tuple[Path, Path]:
    """Write exact CSV and TSV Tier A arithmetic outputs."""
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "tier_a_arithmetic.csv"
    tsv_path = output_directory / "tier_a_arithmetic.tsv"
    csv_path.write_text(arithmetic_delimited(","), encoding="utf-8")
    tsv_path.write_text(arithmetic_delimited("\t"), encoding="utf-8")
    return csv_path, tsv_path
