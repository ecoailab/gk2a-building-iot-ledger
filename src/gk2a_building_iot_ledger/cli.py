"""Command-line entry points for deterministic verification and regeneration."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from gk2a_building_iot_ledger.figures import (
    write_mde_vs_neff_figure,
    write_power_vs_neff_figure,
    write_validation_pitfall_figure,
)
from gk2a_building_iot_ledger.power import (
    effective_sample_size,
    mde_delta_r2,
    partial_f_power,
    required_effective_sample_size,
)
from gk2a_building_iot_ledger.tables import write_arithmetic_table, write_machine_tables

EXPECTED_NEFF = 128.106
MDE_GRID = (128.1, 133.0, 250.0, 500.0, 1000.0, 2000.0)
EXPECTED_MDE = (0.0618, 0.0595, 0.0315, 0.0157, 0.0079, 0.0039)
REQUIRED_GRID = (0.01, 0.02, 0.03, 0.05, 0.06)
EXPECTED_REQUIRED = (786.0, 393.5, 262.7, 158.0, 131.9)
EXPECTED_OBSERVED_POWER = 0.201
EXPECTED_LARGE_POWER = 0.804


def _require_equal(label: str, observed: object, expected: object) -> None:
    if observed != expected:
        sys.stderr.write(f"{label}: observed {observed!r}, expected {expected!r}\n")
        raise SystemExit(1)


def verify_arithmetic_main() -> None:
    """Verify Tier A golden arithmetic and print a compact report."""
    _require_equal("n_eff", round(effective_sample_size(2007, 0.88), 3), EXPECTED_NEFF)
    _require_equal("MDE", tuple(round(mde_delta_r2(value), 4) for value in MDE_GRID), EXPECTED_MDE)
    _require_equal(
        "required n_eff",
        tuple(round(required_effective_sample_size(value), 1) for value in REQUIRED_GRID),
        EXPECTED_REQUIRED,
    )
    _require_equal(
        "observed power",
        round(partial_f_power(n_eff=133.0, delta_r2=0.01), 3),
        EXPECTED_OBSERVED_POWER,
    )
    _require_equal(
        "large-effect power",
        round(partial_f_power(n_eff=133.0, delta_r2=0.06), 3),
        EXPECTED_LARGE_POWER,
    )
    sys.stdout.write("Tier A arithmetic verified\n")


def generate_tables_main() -> None:
    """Generate deterministic tables under outputs/."""
    path = write_arithmetic_table(Path("outputs") / "tier_a_arithmetic.md")
    csv_path, tsv_path = write_machine_tables(Path("outputs"))
    sys.stdout.write(f"wrote {path}\n")
    sys.stdout.write(f"wrote {csv_path}\n")
    sys.stdout.write(f"wrote {tsv_path}\n")


def generate_figures_main() -> None:
    """Generate deterministic figures under outputs/."""
    path = write_validation_pitfall_figure(Path("outputs") / "validation_pitfall.png")
    mde_path = write_mde_vs_neff_figure(Path("outputs") / "tier_a_mde_vs_neff.png")
    power_path = write_power_vs_neff_figure(Path("outputs") / "tier_a_power_vs_neff.png")
    sys.stdout.write(f"wrote {path}\n")
    sys.stdout.write(f"wrote {mde_path}\n")
    sys.stdout.write(f"wrote {power_path}\n")


def _checksum_paths(root: Path) -> tuple[Path, ...]:
    skipped = {".git", ".ruff_cache", ".pytest_cache", ".venv", "__pycache__", "build", "dist"}
    skipped_suffixes = {".png"}
    return tuple(
        sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.name != "SHA256SUMS.txt"
            and path.suffix.lower() not in skipped_suffixes
            and not skipped.intersection(path.parts)
        ),
    )


def _checksum_line(root: Path, path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{digest}  {path.relative_to(root).as_posix()}\n"


def write_checksums_main() -> None:
    """Write SHA256SUMS.txt for repository files and deterministic outputs."""
    root = Path()
    lines = [_checksum_line(root, path) for path in _checksum_paths(root)]
    Path("SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")
    sys.stdout.write("wrote SHA256SUMS.txt\n")


def verify_checksums_main() -> None:
    """Verify SHA256SUMS.txt against current repository files."""
    root = Path()
    expected = Path("SHA256SUMS.txt").read_text(encoding="utf-8")
    observed = "".join(_checksum_line(root, path) for path in _checksum_paths(root))
    _require_equal("SHA256SUMS.txt", observed, expected)
    sys.stdout.write("SHA256SUMS.txt verified\n")
