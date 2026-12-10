# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the Q-switch cavity reset test (node 30)."""
from typing import Dict, Optional

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter

from calibration_utils.cavity_q_switch_reset_test.analysis import p0_decay_model


def plot_raw_data_with_fit(
    ds: xr.Dataset,
    qubits,
    fit_results: Optional[Dict] = None,
    mode_name: str = "alice",
    target_P0: float = 0.99,
) -> Figure:
    """Plot P(0) against pump duration, with the fitted exponential drain."""
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        fp = fit_results.get(qubit["qubit"]) if fit_results else None
        _plot_single(ax, ds.loc[qubit], fp, target_P0)

    grid.fig.suptitle(f"Q-switch cavity reset test - {mode_name}")
    grid.fig.set_size_inches(11, 7)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, ds_q, fit_params, target_P0):
    t_ns = ds_q["reset_duration"].values.astype(float)
    t_us = t_ns * 1e-3

    if "P0" in ds_q.data_vars:
        y = ds_q["P0"].values
        ylabel = "P(0) = drained"
    elif "state" in ds_q.data_vars:
        y = ds_q["state"].values
        ylabel = "State population"
    else:
        y = ds_q["I"].values * 1e3
        ylabel = "I (mV)"

    ax.plot(t_us, y, ".", ms=4, color="C0", alpha=0.85, label="driven (pump on)")

    if "P0_passive" in ds_q.data_vars:
        ax.plot(
            t_us,
            ds_q["P0_passive"].values,
            "x",
            ms=3,
            alpha=0.6,
            color="C1",
            label="passive (pump amp = 0)",
        )

    ax.axhline(target_P0, color="grey", ls=":", lw=1, label=f"target P(0) = {target_P0:g}")

    if fit_params is not None:
        if fit_params.get("fit_ok", False):
            rate = fit_params["rate_hz"]
            P0_inf = fit_params["P0_inf"]
            # Re-derive the pre-exponential from the baseline so the drawn curve passes
            # through the data rather than needing another stored parameter.
            amp = P0_inf - float(fit_params.get("P0_baseline", y[0]))
            t_fine = np.linspace(t_ns.min(), t_ns.max(), 500)
            ax.plot(
                t_fine * 1e-3,
                p0_decay_model(t_fine, P0_inf, amp, rate),
                "-",
                color="r",
                lw=1.5,
                label=r"fit $P_0^\infty - Ae^{-\Gamma t}$",
            )

        t_target = fit_params.get("t_target_ns", float("nan"))
        if np.isfinite(t_target):
            ax.axvline(
                t_target * 1e-3,
                color="g",
                ls="--",
                lw=1.4,
                label=f"t_reset = {t_target * 1e-3:.2f} us",
            )

        tau = fit_params.get("tau_ns", float("nan"))
        if np.isfinite(tau) and tau * 1e-3 <= t_us.max():
            ax.axvline(tau * 1e-3, color="r", ls=":", lw=1, label=f"1/e = {tau * 1e-3:.2f} us")

        if fit_params.get("success", False):
            title = (
                f"t_reset = {fit_params['t_target_ns'] * 1e-3:.2f} us   "
                f"P(0) max = {fit_params['P0_max']:.4f}"
            )
            if fit_params.get("fit_ok", False):
                title += (
                    f"\nGamma_qs = {fit_params['rate_hz'] * 1e-3:.2f} kHz "
                    f"(1/e = {fit_params['tau_ns'] * 1e-3:.2f} us)"
                )
            if np.isfinite(fit_params.get("speedup", float("nan"))):
                title += f"   speed-up x{fit_params['speedup']:.0f}"
            ax.set_title(title, fontsize=9, color="green")
        else:
            ax.set_title(
                f"P(0) never reached {target_P0:g} "
                f"(best {fit_params.get('P0_max', float('nan')):.3f}) [FAILED]\n"
                "extend reset_duration_end_in_ns, or relax target_P0",
                fontsize=9,
                color="red",
            )

    ax.set_xlabel("Pump duration (us)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc="lower right")
