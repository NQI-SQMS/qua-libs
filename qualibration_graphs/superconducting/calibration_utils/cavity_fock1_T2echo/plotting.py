# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting utilities for the cavity Fock |1> T2 echo experiment."""

from typing import Dict, Optional

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter
from qualibration_libs.analysis.models import decay_exp


def plot_raw_data_with_fit(
    ds: xr.Dataset,
    qubits,
    fits: xr.Dataset,
    fit_results: Optional[Dict] = None,
    mode_name: str = "alice",
    T2ramsey_ns: Optional[float] = None,
) -> Figure:
    """Plot cavity Fock |1> T2 echo data and the exponential fit for each qubit.

    ``T2ramsey_ns`` is the comparison value from QuAM (node 11).  When present it
    is drawn as a reference line, because the whole point of this node is whether
    the echo beats the Ramsey number.
    """
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        q_name = qubit["qubit"]
        q_fit_params = fit_results.get(q_name) if fit_results else None
        _plot_single(ax, ds.loc[qubit], fits.sel(qubit=q_name), q_fit_params, T2ramsey_ns)

    grid.fig.suptitle(f"Fock |1> T2 echo -- {mode_name}")
    grid.fig.set_size_inches(10, 6)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, ds_q, fit, fit_params=None, T2ramsey_ns=None):
    x_ns = ds_q.idle_time.values  # total echo time, ns

    if "state" in ds_q.data_vars:
        y = ds_q.state.values
        ylabel = "State population"
    elif "I" in ds_q.data_vars:
        y = ds_q.I.values * 1e3
        ylabel = "I (mV)"
    else:
        return

    ax.plot(x_ns * 1e-3, y, ".", ms=4, color="C0", label="data", alpha=0.6, zorder=1)

    # Lock y-limits to the data range so a bad fit cannot obscure the data.
    y_range = float(y.max() - y.min())
    margin = max(0.15 * y_range, 1e-4)
    ax.set_ylim(float(y.min()) - margin, float(y.max()) + margin)

    if fit is not None:
        a = float(fit.fit.sel(fit_vals="a").item())
        off = float(fit.fit.sel(fit_vals="offset").item())
        decay = float(fit.fit.sel(fit_vals="decay").item())

        if np.isfinite(a) and np.isfinite(decay):
            x_fit_ns = np.linspace(x_ns[0], x_ns[-1], 2000)
            y_fit = decay_exp(x_fit_ns, a, off, decay)
            if "I" in ds_q.data_vars:
                y_fit = y_fit * 1e3
            ax.plot(x_fit_ns * 1e-3, y_fit, "-", lw=2.0, color="C1", label="fit", zorder=2)

    if T2ramsey_ns is not None and np.isfinite(T2ramsey_ns):
        ax.axvline(
            T2ramsey_ns * 1e-3,
            ls="--",
            lw=1.2,
            color="C3",
            zorder=0,
            label=f"T2ramsey = {T2ramsey_ns * 1e-3:.0f} us",
        )

    if fit_params is not None:
        T2e_us = fit_params.get("T2echo_ns", float("nan")) * 1e-3
        chi2 = fit_params.get("chi2", float("nan"))
        success = fit_params.get("success", False)
        status = "SUCCESS" if success else "FAILED"
        T2e_str = f"{T2e_us:.1f}" if np.isfinite(T2e_us) else "nan"
        chi2_str = f"chi2={chi2:.2f}" if np.isfinite(chi2) else ""
        ax.set_title(
            f"T2echo = {T2e_str} us  [{status}]  {chi2_str}",
            fontsize=9,
            color="green" if success else "red",
        )
        if success and np.isfinite(T2e_us):
            T2e_err_us = fit_params.get("T2echo_err_ns", float("nan")) * 1e-3
            err_str = f" +/- {T2e_err_us:.1f}" if np.isfinite(T2e_err_us) else ""
            txt = f"T2echo = {T2e_str}{err_str} us"
            if T2ramsey_ns is not None and np.isfinite(T2ramsey_ns) and T2ramsey_ns > 0:
                txt += f"\nratio to T2ramsey = {T2e_us / (T2ramsey_ns * 1e-3):.2f}"
            ax.text(
                0.97,
                0.95,
                txt,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color="green",
            )

    ax.set_xlabel("Total echo time (us)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
