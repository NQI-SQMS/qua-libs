# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the heralded cavity reset success-rate node."""
from typing import Dict, Optional

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter


def plot_raw_data_with_fit(
    ds: xr.Dataset,
    qubits,
    fit_results: Optional[Dict] = None,
    mode_name: str = "alice",
    fock_level: int = 1,
) -> Figure:
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        q_name = qubit["qubit"]
        _plot_single(ax, ds.loc[qubit], fit_results.get(q_name) if fit_results else None)
    grid.fig.suptitle(
        f"Heralded cavity reset — {mode_name}, Fock |{fock_level}⟩: "
        "what the herald claims vs what the cavity does"
    )
    grid.fig.set_size_inches(11, 6.5)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, dq, fit=None):
    budgets = np.asarray(dq["max_attempts"].values, dtype=float)

    if "herald_rate_all" in dq.data_vars:
        ax.plot(
            budgets,
            np.asarray(dq["herald_rate_all"].values, dtype=float),
            "o-", color="C0", label="herald claims removed",
        )
    if "p_vacuum" in dq.data_vars:
        ax.plot(
            budgets,
            np.asarray(dq["p_vacuum"].values, dtype=float),
            "s--", color="C3", label="measured P(vacuum)",
        )

    if fit is not None:
        target = fit.get("target_success_rate", 0.95)
        ax.axhline(target, color="grey", ls=":", lw=1, label=f"target {target:g}")
        best = fit.get("best_max_attempts")
        if best is not None:
            ax.axvline(best, color="C2", ls="-.", lw=1.2, label=f"budget {best}")

        over = fit.get("overclaim", float("nan"))
        ok = fit.get("success", False)
        bits = ["SUCCESS" if ok else "FAILED"]
        bits.append(f"overclaim {over:+.3f}")
        if np.isfinite(fit.get("mean_attempts", float("nan"))):
            bits.append(f"{fit['mean_attempts']:.2f} attempts/rung")
        ax.set_title("  ".join(bits), fontsize=9, color="green" if ok else "red")

    # Shade the gap: that is the quantity the node exists to expose.
    if "herald_rate_all" in dq.data_vars and "p_vacuum" in dq.data_vars:
        h = np.asarray(dq["herald_rate_all"].values, dtype=float)
        v = np.asarray(dq["p_vacuum"].values, dtype=float)
        ax.fill_between(
            budgets, v, h, where=h > v, color="C3", alpha=0.15, label="overclaim"
        )

    ax.set_xlabel("max_attempts (retry budget)")
    ax.set_ylabel("probability")
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(budgets)
    ax.legend(fontsize=7, loc="lower right")
