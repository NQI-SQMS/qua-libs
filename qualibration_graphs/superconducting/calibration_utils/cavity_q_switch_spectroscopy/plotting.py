# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the Q-switch pump spectroscopy (node 28)."""
from typing import Dict, Optional

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter

from calibration_utils.cavity_q_switch_spectroscopy.analysis import peak_model


def plot_raw_data_with_fit(
    ds: xr.Dataset,
    qubits,
    fit_results: Optional[Dict] = None,
    mode_name: str = "alice",
) -> Figure:
    """Plot P(0) against pump frequency, with the fitted conversion peak."""
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        fp = fit_results.get(qubit["qubit"]) if fit_results else None
        _plot_single(ax, ds.loc[qubit], fp)

    grid.fig.suptitle(f"Q-switch pump spectroscopy - {mode_name}")
    grid.fig.set_size_inches(10, 6)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, ds_q, fit_params=None):
    det_hz = ds_q.detuning.values.astype(float)

    if "full_freq" in ds_q.coords:
        x_plot = ds_q.full_freq.values * 1e-9
        xlabel = "Pump frequency (GHz)"
        rf_hz = float(ds_q.full_freq.values[0]) - float(det_hz[0])

        def _det_to_plot(d_hz):
            return (rf_hz + d_hz) * 1e-9

    else:
        x_plot = det_hz * 1e-6
        xlabel = "Pump detuning (MHz)"

        def _det_to_plot(d_hz):
            return d_hz * 1e-6

    if "P0" in ds_q.data_vars:
        y = ds_q["P0"].values
        ylabel = "P(0) = drained"
    elif "state" in ds_q.data_vars:
        y = ds_q["state"].values
        ylabel = "State population"
    else:
        y = ds_q["I"].values * 1e3
        ylabel = "I (mV)"

    ax.plot(x_plot, y, ".", ms=4, color="C0", alpha=0.8, label="data")

    if fit_params is not None:
        if fit_params.get("success", False):
            center_det = fit_params["center_detuning_hz"]
            freq_hz = fit_params["frequency_hz"]
            fwhm_hz = fit_params["fwhm_hz"]
            lineshape = fit_params.get("lineshape", "lorentzian")

            amp = fit_params.get("fit_amplitude", float("nan"))
            width = fit_params.get("fit_width_hz", float("nan"))
            offset = fit_params.get("fit_offset", float("nan"))
            if np.isfinite(amp) and np.isfinite(width) and np.isfinite(offset):
                det_fine = np.linspace(det_hz.min(), det_hz.max(), 600)
                y_fit = peak_model(lineshape)(det_fine, amp, center_det, width, offset)
                ax.plot(
                    _det_to_plot(det_fine),
                    y_fit,
                    "-",
                    color="r",
                    lw=1.5,
                    label=f"{lineshape} fit",
                )

            ax.axvline(
                _det_to_plot(center_det),
                color="r",
                ls="--",
                lw=1.2,
                label=f"f_qs = {freq_hz * 1e-9:.6f} GHz",
            )
            ax.set_title(
                f"f_qs = {freq_hz * 1e-9:.6f} GHz   (det {center_det * 1e-6:+.3f} MHz)\n"
                f"FWHM = {fwhm_hz * 1e-6:.3f} MHz   P(0) peak = {fit_params['P0_peak']:.3f}"
                "   [SUCCESS]",
                fontsize=9,
                color="green",
            )
        else:
            ax.set_title(
                "no conversion peak found [FAILED]\n"
                "raise q_switch_duration_ns or the pump amplitude, or widen the span",
                fontsize=9,
                color="red",
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
