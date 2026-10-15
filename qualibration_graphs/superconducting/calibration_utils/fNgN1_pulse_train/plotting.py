# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List

import xarray as xr
from matplotlib.axes import Axes

from qualibration_libs.analysis import decay_exp
from qualibration_libs.plotting import QubitGrid, grid_iter
from quam_builder.architecture.superconducting.qubit import AnyTransmon


def plot_raw_data_with_fit(ds: xr.Dataset, qubits: List[AnyTransmon], fits: xr.Dataset, k: int, mode_name: str):
    """Plot the surviving |f,k⟩ population vs. number of sideband pulses, with the fitted decay."""
    grid = QubitGrid(ds, [q.grid_location for q in qubits])

    for ax, qubit in grid_iter(grid):
        plot_individual_data_with_fit(ax, ds, qubit, fits.sel(qubit=qubit["qubit"]))

    grid.fig.suptitle(f"f{k}g{k+1} pulse-train fidelity — {mode_name}")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_individual_data_with_fit(ax: Axes, ds: xr.Dataset, qubit: dict[str, str], fit: xr.Dataset = None):
    """Plot individual qubit pulse-train data on a given axis with optional fit."""
    if fit is not None:
        fitted = decay_exp(
            ds.n_pulses,
            fit.fit_data.sel(fit_vals="a"),
            fit.fit_data.sel(fit_vals="offset"),
            fit.fit_data.sel(fit_vals="decay"),
        )
    else:
        fitted = None

    ds_q = ds.sel(qubit=qubit["qubit"])
    if hasattr(ds, "state"):
        ds_q.state.plot(ax=ax, marker=".", ls="none")
        if fitted is not None:
            ax.plot(ds.n_pulses, fitted, "r--")
        ax.set_ylabel("|f⟩ population (post-backswap state)")
    elif hasattr(ds, "I"):
        (ds_q.I * 1e3).plot(ax=ax, marker=".", ls="none")
        if fitted is not None:
            ax.plot(ds.n_pulses, fitted * 1e3, "r--")
        ax.set_ylabel("Trans. amp. I [mV]")
    else:
        raise RuntimeError("The dataset must contain either 'I' or 'state' for the plotting function to work.")

    ax.set_xlabel("Number of sideband π-pulses N")
    ax.set_title(qubit["qubit"])
    if fit is not None:
        _add_fit_text(ax, fit)


def _add_fit_text(ax, fit):
    ax.text(
        0.1,
        0.9,
        f"decay = {1e-3 * fit.decay_ns.values:.2f} ± {1e-3 * fit.decay_ns_error.values:.2f} µs\n"
        f"({fit.tau_pulses.values:.1f} pulses)\nSuccess: {fit.success.values}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.5),
    )
