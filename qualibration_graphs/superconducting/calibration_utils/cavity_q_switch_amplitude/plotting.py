# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the Q-switch pump amplitude sweep (node 29)."""
from typing import Dict, Optional

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter

from calibration_utils.cavity_q_switch_amplitude.analysis import p0_model


def plot_raw_data_with_fit(
    ds: xr.Dataset,
    qubits,
    fit_results: Optional[Dict] = None,
    mode_name: str = "alice",
    target_P0: float = 0.99,
    q_switch_duration_ns: int = 0,
) -> Figure:
    """Plot P(0) against pump amplitude, with the quadratic-exponential fit."""
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        fp = fit_results.get(qubit["qubit"]) if fit_results else None
        _plot_single(ax, ds.loc[qubit], fp, target_P0, q_switch_duration_ns)

    grid.fig.suptitle(
        f"Q-switch pump amplitude - {mode_name}"
        + (f"  (pump {q_switch_duration_ns * 1e-3:.0f} us)" if q_switch_duration_ns else "")
    )
    grid.fig.set_size_inches(10, 6)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, ds_q, fit_params, target_P0, q_switch_duration_ns):
    amps = ds_q.amplitude_scale.values.astype(float)

    if "P0" in ds_q.data_vars:
        y = ds_q["P0"].values
        ylabel = "P(0) = drained"
    elif "state" in ds_q.data_vars:
        y = ds_q["state"].values
        ylabel = "State population"
    else:
        y = ds_q["I"].values * 1e3
        ylabel = "I (mV)"

    ax.plot(amps, y, ".", ms=5, color="C0", alpha=0.85, label="data")
    ax.axhline(target_P0, color="grey", ls=":", lw=1, label=f"target P(0) = {target_P0:g}")

    if fit_params is not None:
        P0_inf = fit_params.get("P0_inf", float("nan"))
        k_hz = fit_params.get("rate_coefficient_hz", float("nan"))
        if fit_params.get("fit_ok", False) and np.isfinite(P0_inf) and np.isfinite(k_hz):
            a_fine = np.linspace(amps.min(), amps.max(), 400)
            k_t = k_hz * q_switch_duration_ns * 1e-9
            ax.plot(
                a_fine,
                p0_model(a_fine, P0_inf, k_t),
                "-",
                color="r",
                lw=1.5,
                label=r"fit $P_0^\infty(1-e^{-kA^2t})$",
            )

        a_op = fit_params.get("amplitude_scale", float("nan"))
        if np.isfinite(a_op):
            ax.axvline(
                a_op, color="g", ls="--", lw=1.4, label=f"operating A = {a_op:.3f}"
            )

        a_peak = fit_params.get("amplitude_at_peak", float("nan"))
        if fit_params.get("turnover", False) and np.isfinite(a_peak):
            ax.axvline(a_peak, color="orange", ls="-.", lw=1.2, label="peak (turnover)")

        if fit_params.get("success", False):
            title = f"A_op = {a_op:.3f}   P(0) max = {fit_params['P0_max']:.3f}"
            if fit_params.get("fit_ok", False):
                rate_op = fit_params["rate_at_operating_hz"]
                title += (
                    f"\nk = {k_hz * 1e-3:.1f} kHz @ A=1  ->  "
                    f"{rate_op * 1e-3:.1f} kHz @ A_op "
                    f"(1/e = {1e6 / max(rate_op, 1e-12):.1f} us)"
                )
            colour = "orange" if fit_params.get("turnover", False) else "green"
            if fit_params.get("turnover", False):
                title += "\n[TURNOVER: clipping or transmon heating]"
            ax.set_title(title, fontsize=9, color=colour)
        else:
            ax.set_title(
                "insufficient contrast [FAILED]\n"
                "check the pump frequency (node 28), or lower amplitude_scale_min / "
                "q_switch_duration_ns",
                fontsize=9,
                color="red",
            )

    ax.set_xlabel("Pump amplitude_scale")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc="lower right")
