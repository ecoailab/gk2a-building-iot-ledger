"""Deterministic figure generation for provenance-labelled constants."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt

from gk2a_building_iot_ledger.constants import VALIDATION_PITFALL_ROWS
from gk2a_building_iot_ledger.power import mde_delta_r2, partial_f_power

mpl.use("Agg")

if TYPE_CHECKING:
    from matplotlib.figure import Figure

TIER_C_NOTE = (
    "Tier C: replot of manuscript-reported constants only; "
    "not raw-data reproduction or original-pipeline output."
)
TIER_A_NOTE = "Tier A: scalar-input arithmetic using manuscript partial-F convention."


def _add_bottom_note(figure: Figure, note: str) -> None:
    figure.text(
        0.5,
        0.02,
        note,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB"},
    )


def write_validation_pitfall_figure(output_path: Path) -> Path:
    """Replot the validation-pitfall figure from Tier C manuscript constants only."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    labels = [row.label for row in VALIDATION_PITFALL_ROWS]
    mi = np.array([row.conditional_mi for row in VALIDATION_PITFALL_ROWS], dtype=np.float64)
    iid_p = np.array([row.iid_p_value for row in VALIDATION_PITFALL_ROWS], dtype=np.float64)
    p95 = np.array([row.block_null_p95 for row in VALIDATION_PITFALL_ROWS], dtype=np.float64)
    block_p = np.array([row.block_p_value for row in VALIDATION_PITFALL_ROWS], dtype=np.float64)
    x = np.arange(len(VALIDATION_PITFALL_ROWS), dtype=np.float64)
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11, 5.2),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    width = 0.55
    left.bar(x, mi, width, color="#0072B2", label="Conditional MI", zorder=3)
    for xi, threshold in zip(x, p95, strict=True):
        left.plot(
            [xi - width / 2.0, xi + width / 2.0],
            [threshold, threshold],
            color="#D55E00",
            lw=2.4,
        )
    left.plot([], [], color="#D55E00", lw=2.4, label="Block-null p95")
    for xi, point, threshold, naive, block in zip(x, mi, p95, iid_p, block_p, strict=True):
        left.annotate(
            f"iid p={naive:.3f}",
            (xi, point),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
        )
        left.annotate(
            f"block p={block:.3f}",
            (xi, threshold),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
        )
    left.set_xticks(x)
    left.set_xticklabels(labels, fontsize=8.5)
    left.set_ylabel("Conditional mutual information (nats)")
    left.set_title("(a) Same MI point estimate; honest null widens")
    left.grid(visible=True, axis="y", ls=":", lw=0.5, alpha=0.6)
    left.legend(frameon=False, loc="upper right", fontsize=8)
    left.set_ylim(0.0, float(np.max(p95)) * 1.35)
    right.plot(x, iid_p, "o", color="#0072B2", ms=9, label="iid permutation p")
    right.plot(x, block_p, "s", color="#D55E00", ms=9, label="block p")
    for xi, naive, block in zip(x, iid_p, block_p, strict=True):
        right.annotate(
            "",
            xy=(xi, block),
            xytext=(xi, naive),
            arrowprops={"arrowstyle": "->", "color": "#999999", "lw": 1.2},
        )
    right.axhline(0.05, color="black", lw=1.0, ls="--", label="alpha = 0.05")
    right.set_yscale("log")
    right.set_xticks(x)
    right.set_xticklabels(
        [label.replace("\n", " ") for label in labels],
        fontsize=7.5,
        rotation=15,
    )
    right.set_ylabel("Permutation p-value (log scale)")
    right.set_title("(b) iid validation manufactures significance")
    right.grid(visible=True, axis="y", which="both", ls=":", lw=0.5, alpha=0.6)
    right.legend(frameon=False, loc="center right", fontsize=8)
    _add_bottom_note(figure, TIER_C_NOTE)
    figure.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def write_mde_vs_neff_figure(output_path: Path) -> Path:
    """Write Tier A MDE-versus-effective-sample-size curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_eff = np.linspace(80.0, 2_000.0, 120, dtype=np.float64)
    mde = np.array([mde_delta_r2(float(value)) for value in n_eff], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(6.5, 4.6))
    axis.plot(n_eff, mde, color="#0072B2", lw=2.0)
    axis.set_xlabel("Effective sample size")
    axis.set_ylabel("80%-power MDE ΔR²")
    axis.set_title("Tier A partial-F MDE versus effective sample size")
    axis.grid(visible=True, axis="both", ls=":", lw=0.5, alpha=0.7)
    _add_bottom_note(figure, TIER_A_NOTE)
    figure.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def write_power_vs_neff_figure(output_path: Path) -> Path:
    """Write Tier A power-versus-effective-sample-size curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_eff = np.linspace(80.0, 1_000.0, 120, dtype=np.float64)
    figure, axis = plt.subplots(figsize=(6.5, 4.6))
    for delta_r2, color in ((0.01, "#0072B2"), (0.03, "#009E73"), (0.06, "#D55E00")):
        power = np.array(
            [partial_f_power(n_eff=float(value), delta_r2=delta_r2) for value in n_eff],
            dtype=np.float64,
        )
        axis.plot(n_eff, power, color=color, lw=2.0, label=f"ΔR²={delta_r2:.2f}")
    axis.axhline(0.80, color="black", lw=1.0, ls="--", label="80% power")
    axis.set_xlabel("Effective sample size")
    axis.set_ylabel("Power")
    axis.set_ylim(0.0, 1.02)
    axis.set_title("Tier A partial-F power versus effective sample size")
    axis.grid(visible=True, axis="both", ls=":", lw=0.5, alpha=0.7)
    axis.legend(frameon=False, loc="lower right")
    _add_bottom_note(figure, TIER_A_NOTE)
    figure.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
