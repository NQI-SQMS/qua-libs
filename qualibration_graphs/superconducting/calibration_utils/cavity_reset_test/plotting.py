# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting utilities for the cavity active reset test."""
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
    target_P0: float = 0.995,
    log_x: bool = False,
) -> Figure:
    """Plot P(0) vs reset duration, one curve per calibrated Fock level, per qubit.

    ``log_x`` draws the duration axis logarithmically, which is what makes a
    geometrically spaced sweep readable — on a linear axis its points pile up against
    the origin and the rise, the part the measurement is for, is invisible.
    """
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        q_name = qubit["qubit"]
        q_fit = fit_results.get(q_name) if fit_results else None
        _plot_single(ax, ds.loc[qubit], q_fit, target_P0, log_x)

    grid.fig.suptitle(f"Cavity Active Reset Test — {mode_name}")
    grid.fig.set_size_inches(11, 7)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, ds_q, fit_params=None, target_P0: float = 0.995, log_x: bool = False):
    t_us = ds_q["reset_duration"].values * 1e-3  # ns → µs

    if "P0" in ds_q.data_vars:
        p0 = ds_q["P0"]
    elif "state" in ds_q.data_vars:
        p0 = 1.0 - ds_q["state"]
    else:
        return

    levels = (
        [int(v) for v in np.atleast_1d(ds_q["fock_level"].values)]
        if "fock_level" in ds_q.coords
        else [1]
    )
    level_fits = (fit_params or {}).get("levels", {})

    for idx, level in enumerate(levels):
        colour = f"C{idx % 10}"
        y = p0.sel(fock_level=level).values if "fock_level" in p0.coords else p0.values
        lvl_fit = level_fits.get(str(level), {})
        label = lvl_fit.get("transition", f"level {level}")

        ax.plot(t_us, y, ".", ms=4, color=colour, label=f"{label} (driven)")

        if "P0_passive" in ds_q.data_vars:
            yp = ds_q["P0_passive"]
            yp = yp.sel(fock_level=level).values if "fock_level" in yp.coords else yp.values
            ax.plot(t_us, yp, "x", ms=3, alpha=0.5, color=colour, label=f"{label} (passive)")

        t_target_us = lvl_fit.get("t_target_ns", float("nan")) * 1e-3
        if np.isfinite(t_target_us):
            ax.axvline(t_target_us, color=colour, ls="--", lw=1.2)

    ax.axhline(target_P0, color="grey", ls=":", lw=1, label=f"P(0) = {target_P0:g}")

    if fit_params is not None:
        status = "SUCCESS" if fit_params.get("success", False) else "FAILED"
        worst = fit_params.get("P0_max", float("nan"))
        title = f"min P0_max={worst:.3f}  [{status}]"
        total = fit_params.get("total_ladder_time_ns", float("nan"))
        if np.isfinite(total):
            title += f"\nfull-ladder reset = {total * 1e-6:.2f} ms"

        # Say WHY, and show the grid-independent tau alongside the crossing: a bare
        # "FAILED" next to a curve that plainly rose is the least useful thing the
        # plot can say.
        lvls = (fit_params or {}).get("levels", {})
        first = lvls.get(sorted(lvls, key=lambda s: int(s))[0]) if lvls else None
        if first:
            tau = first.get("tau_ns", float("nan"))
            if np.isfinite(tau):
                title += (
                    f"\nτ = {tau * 1e-3:.0f} µs  (3τ = {3 * tau * 1e-3:.0f} µs)"
                    f"   P0 {first.get('P0_initial', float('nan')):.2f}"
                    f" → {first.get('P0_max', float('nan')):.2f}"
                )
            if not fit_params.get("success", False) and first.get("reason"):
                reason = first["reason"]
                title += "\n" + (reason[:76] + "…" if len(reason) > 76 else reason)
        ax.set_title(title, fontsize=8, color="green" if status == "SUCCESS" else "red")

    if log_x:
        # Guard against a zero/negative first point, which would blank the whole axis.
        positive = t_us[t_us > 0]
        if positive.size:
            ax.set_xscale("log")
            ax.set_xlim(positive.min() * 0.8, t_us.max() * 1.25)

    ax.set_xlabel("Reset duration per rung (µs)")
    ax.set_ylabel("P(0) = 1 − P(|e⟩)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc="lower right")
