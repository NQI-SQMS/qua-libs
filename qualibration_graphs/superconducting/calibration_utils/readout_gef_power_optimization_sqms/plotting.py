# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List

import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter


def plot_distances_with_fit(ds: xr.Dataset, qubits: List, ds_fit: xr.Dataset) -> Figure:
    """Plot GEF discrimination fidelity vs readout amplitude with the optimum marked.

    Both conventions are drawn because they diverge in exactly the regime this sweep
    covers: the chance-corrected curve (which the optimum is taken from) reads 0 for a
    random guesser, the mean assignment curve reads 1/3, and the two only converge
    above ~98 %. Plotting one alone invites reading it as the other.
    """
    grid = QubitGrid(ds_fit, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        q_name = qubit["qubit"]
        fit_q = ds_fit.sel(qubit=q_name)

        amps = fit_q.amp_prefactor.values
        ax.plot(
            amps, 100 * fit_q.fidelity_gef.values,
            color="C0", lw=2,
            label="chance-corrected  $1-\\frac{1}{2}\\sum_{i\\neq j}P(j|i)$\n"
                  "    optimised; 100% = perfect, 0% = random",
        )
        ax.plot(
            amps, 100 * fit_q.assignment_fidelity_gef.values,
            color="C2", lw=1.5, ls="-.",
            label="mean assignment  $\\frac{1}{3}[P(g|g)+P(e|e)+P(f|f)]$\n"
                  "    100% = perfect, 33.3% = random",
        )
        ax.axhline(100 / 3, color="C2", ls=":", lw=1,
                   label="33.3% — random guessing on the GREEN curve only\n"
                         "    (the blue curve reads 0% for the same data)")
        ax.axhline(0.0, color="C0", ls=":", lw=1,
                   label="0% — random guessing on the BLUE curve")

        opt = float(fit_q.optimal_amp_factor.values)
        opt_amp_mv = 1e3 * float(fit_q.optimal_amp.values)
        opt_fid = 100 * float(fit_q.max_fidelity.values)
        opt_assign = 100 * float(fit_q.max_assignment_fidelity.values)
        ax.axvline(
            opt, color="r", ls="--", lw=1.5,
            label=f"chosen: ×{opt:.2f} = {opt_amp_mv:.1f} mV\n"
                  f"    {opt_fid:.1f}% chance-corrected\n"
                  f"    {opt_assign:.1f}% mean assignment",
        )

        # Make it visible when smoothing moved the argmax off the true peak, rather than
        # leaving a red line sitting next to an obviously higher point.
        raw = float(fit_q.raw_peak_amp_factor.values)
        if abs(raw - opt) > 1e-12:
            raw_fid = 100 * float(fit_q.raw_peak_fidelity.values)
            ax.axvline(
                raw, color="k", ls=":", lw=1.5,
                label=f"raw peak: ×{raw:.2f} ({raw_fid:.1f}%) — NOT chosen\n"
                      f"    smoothing_window moved the argmax;\n"
                      f"    set smoothing_window=1 to take this one",
            )

        ax.set_xlabel("Readout amplitude scale factor (×1 = current readout_GEF amplitude)")
        ax.set_ylabel("3-level g/e/f discrimination fidelity [%]")
        ax.set_title(q_name)
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
        ax.legend(fontsize=6.5, loc="best", framealpha=0.9)

    grid.fig.suptitle(
        "GEF readout power optimisation — the two curves are the SAME confusion matrix "
        "in two conventions\n"
        "they differ only in where 'random guessing' sits, and share the same optimum",
        fontsize=10,
    )
    grid.fig.set_size_inches(11, 6.5)
    grid.fig.tight_layout()
    return grid.fig
