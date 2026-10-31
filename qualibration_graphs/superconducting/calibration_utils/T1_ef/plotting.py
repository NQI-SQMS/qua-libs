# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from qualibration_libs.analysis import decay_exp
from quam_builder.architecture.superconducting.qubit import AnyTransmon
from qualibration_libs.plotting import QubitGrid, grid_iter

from .analysis import cascade_populations


def plot_raw_data_with_fit(ds: xr.Dataset, qubits: List[AnyTransmon], fits: xr.Dataset):
    """
    Plots T1_ef data with fit results for multiple qubits.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing the raw data.
    qubits : list of AnyTransmon
        List of qubits involved in the sequence.
    fits : xr.Dataset
        Dataset containing the fit results.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the plots.
    """
    grid = QubitGrid(ds, [q.grid_location for q in qubits])

    for ax, qubit in grid_iter(grid):
        plot_individual_data_with_fit(ax, ds, qubit, fits.sel(qubit=qubit["qubit"]))

    grid.fig.suptitle(
        "T1_ef / T1_ge vs. idle time (g/e/f readout)"
        if "pop_f" in ds.data_vars
        else "T1_ef vs. idle time"
    )
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_individual_data_with_fit(ax: Axes, ds: xr.Dataset, qubit: dict[str, str], fit: xr.Dataset = None):
    """Plot individual qubit T1_ef data on a given axis with optional fit."""
    # GEF mode has to be handled first: the decay_exp() call below selects fit_vals="a", which
    # does not exist in the cascade fit, so it would raise before any of the two-level branches
    # was reached. Branch on the dataset rather than the fit so this also works when fit is None.
    if "pop_f" in ds.data_vars:
        _plot_gef_populations(ax, ds.sel(qubit=qubit["qubit"]), fit)
        ax.set_xlabel("Idle time [ns]")
        ax.set_title(qubit["qubit"])
        if fit is not None:
            _add_gef_fit_text(ax, fit)
        return

    if fit is not None:
        fitted = decay_exp(
            ds.idle_time,
            fit.fit_data.sel(fit_vals="a"),
            fit.fit_data.sel(fit_vals="offset"),
            fit.fit_data.sel(fit_vals="decay"),
        )
    else:
        fitted = None

    if hasattr(fit, "state"):
        ds.sel(qubit=qubit["qubit"]).state.plot(ax=ax)
        if fitted is not None:
            ax.plot(ds.idle_time, fitted, "r--")
        ax.set_ylabel("State")
    elif hasattr(fit, "I"):
        (ds.sel(qubit=qubit["qubit"]).I * 1e3).plot(ax=ax)
        if fitted is not None:
            ax.plot(ds.idle_time, fitted * 1e3, "r--")
        ax.set_ylabel("Trans. amp. I [mV]")
    else:
        raise RuntimeError("The dataset must contain either 'I' or 'state' for the plotting function to work.")

    ax.set_xlabel("Idle time [ns]")
    ax.set_title(qubit["qubit"])
    if fit is not None:
        _add_fit_text(ax, fit)


def _plot_gef_populations(ax: Axes, ds_q: xr.Dataset, fit: xr.Dataset = None):
    """Three measured populations plus the three cascade curves on one axis."""
    t = ds_q.idle_time.values
    for var, color, label in (("pop_g", "C0", "p_g"), ("pop_e", "C1", "p_e"), ("pop_f", "C2", "p_f")):
        ax.plot(t, ds_q[var].values, ".", ms=4, color=color, alpha=0.6, label=label)

    if fit is not None and bool(fit.success.values):
        t_fine = np.linspace(float(t[0]), float(t[-1]), 600)
        theta = [float(fit.fit_data.sel(fit_vals=k)) for k in ("T_f", "T_e", "p_f0", "p_e0", "eps")]
        # p_g is plotted from the same fitted parameters even though it is not in the residual
        # vector; see fit_cascade_for_qubit.
        for curve, color in zip(cascade_populations(t_fine, *theta), ("C0", "C1", "C2")):
            ax.plot(t_fine, curve, "-", color=color, lw=1.5)

    ax.set_ylabel("Population")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, loc="center right")


def _add_gef_fit_text(ax, fit):
    """Add both fitted lifetimes to the axis."""
    ax.text(
        0.1,
        0.9,
        f"T1_ef = {1e-3 * fit.tau.values:.1f} ± {1e-3 * fit.tau_error.values:.1f} µs\n"
        f"T1_ge = {1e-3 * fit.tau_ge.values:.1f} ± {1e-3 * fit.tau_ge_error.values:.1f} µs\n"
        f"Success: {fit.success.values} / {fit.success_ge.values}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.5),
    )


def _add_fit_text(ax, fit):
    """Add fit results text to the axis."""
    ax.text(
        0.1,
        0.9,
        f"T1_ef = {1e-3 * fit.tau.values:.1f} ± {1e-3 * fit.tau_error.values:.1f} µs\nSuccess: {fit.success.values}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.5),
    )
