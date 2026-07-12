"""Provenance-tiered constants used by this reference implementation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ValidationPitfallRow:
    """Tier C manuscript table row used only for the validation-pitfall figure."""

    label: str
    conditional_mi: float
    iid_p_value: float
    block_null_p95: float
    block_p_value: float
    provenance: str


VALIDATION_PITFALL_ROWS: tuple[ValidationPitfallRow, ...] = (
    ValidationPitfallRow(
        "Shindo\nsat_lst_k",
        0.0977,
        0.001,
        0.1200,
        0.204,
        "Tier C manuscript table",
    ),
    ValidationPitfallRow(
        "Shindo\nsat_ir087",
        0.0443,
        0.007,
        0.0671,
        0.328,
        "Tier C manuscript table",
    ),
    ValidationPitfallRow(
        "Dongtan\nsat_ir087",
        0.0586,
        0.001,
        0.0669,
        0.117,
        "Tier C manuscript table",
    ),
)
