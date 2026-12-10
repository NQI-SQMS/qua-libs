# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the cavity RPM (thermal population) experiment."""
from typing import Dict, Optional

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from qualibration_libs.plotting import QubitGrid, grid_iter
from calibration_utils.cavity_rpm.analysis import (
    CHI2_THRESHOLD,
    _cosine,
    format_population,
    format_temperature,
)


def plot_cavity_rpm(
    ds_ref: xr.Dataset,
    ds_sig: xr.Dataset,
    qubits,
    fit_results: Optional[Dict] = None,
    mode_name: str = "alice",
    rpm_method: str = "sideband_duration",
    probe_fock_level: int = 1,
) -> Figure:
    """Plot both RPM arms with their fits.

    The signal arm is drawn twice: on the shared axis, where it is usually a flat
    line against the reference oscillation, and in an inset rescaled to its own
    range, where the oscillation (or its absence) is actually visible.  Reading
    the result off the shared axis alone is how a null gets mistaken for a signal.
    """
    grid = QubitGrid(ds_ref, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        q_name = qubit["qubit"]
        _plot_single(
            ax,
            ds_ref.sel(qubit=q_name),
            ds_sig.sel(qubit=q_name),
            fit_results.get(q_name) if fit_results else None,
        )
    grid.fig.suptitle(
        f"Cavity RPM - {mode_name}  |  P(n={probe_fock_level})  |  {rpm_method}"
    )
    grid.fig.set_size_inches(11, 6)
    grid.fig.tight_layout()
    return grid.fig


def _plot_single(ax, ds_ref_q, ds_sig_q, fit_params: Optional[dict]):
    x = ds_ref_q.sweep.values.astype(float)
    x_attrs = ds_ref_q.sweep.attrs
    x_label = x_attrs.get("long_name", "sweep")
    x_units = x_attrs.get("units", "")
    if x_units:
        x_label = f"{x_label} ({x_units})"

    if "state" in ds_ref_q.data_vars:
        sig, scale, y_label = "state", 1.0, "Excited state population"
    elif "I" in ds_ref_q.data_vars:
        sig, scale, y_label = "I", 1e3, "I (mV)"
    else:
        return

    y_ref = getattr(ds_ref_q, sig).values.astype(float) * scale
    y_sig = getattr(ds_sig_q, sig).values.astype(float) * scale

    ax.plot(x, y_ref, "o", ms=3, color="C0", alpha=0.6, label="reference (prepared)")
    ax.plot(x, y_sig, "s", ms=3, color="C1", alpha=0.6, label="signal (thermal)")

    x_dense = np.linspace(x[0], x[-1], 500)
    if fit_params is not None and np.isfinite(fit_params.get("freq_ref", float("nan"))):
        ax.plot(
            x_dense,
            _cosine(x_dense, fit_params["amp_ref"], fit_params["freq_ref"],
                    fit_params["phi_ref"], fit_params["offset_ref"]) * scale,
            "-", lw=1.5, color="C0",
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(fontsize=7, loc="upper right")

    if fit_params is not None:
        _add_signal_inset(ax, x, x_dense, y_sig, fit_params, scale)
        _add_annotation(ax, fit_params)


def _add_signal_inset(ax, x, x_dense, y_sig, fit_params, scale):
    """Inset showing the signal arm on its own scale, where the amplitude lives."""
    if not np.isfinite(fit_params.get("amp_sig", float("nan"))):
        return
    try:
        inset = ax.inset_axes([0.08, 0.62, 0.38, 0.33])
    except AttributeError:  # very old matplotlib
        return

    inset.plot(x, y_sig, "s", ms=2, color="C1", alpha=0.7)
    if np.isfinite(fit_params.get("freq_sig", float("nan"))):
        inset.plot(
            x_dense,
            _cosine(x_dense, fit_params["amp_sig"], fit_params["freq_sig"],
                    fit_params["phi_sig"], fit_params["offset_sig"]) * scale,
            "-", lw=1.2, color="C3",
        )
    inset.tick_params(labelsize=6, length=2)
    inset.set_title("signal arm, own scale", fontsize=6)
    for spine in inset.spines.values():
        spine.set_alpha(0.4)


def _add_annotation(ax, fp: dict):
    lines = [
        f"P_th  = {format_population(fp)}",
        f"T_eff = {format_temperature(fp)}",
        f"A_sig/A_ref = {fp.get('amp_sig', float('nan')) / fp['amp_ref']:.2e}"
        if fp.get("amp_ref", 0) else "A_sig/A_ref = N/A",
    ]
    c2_ref = fp.get("chi2_ref", float("nan"))
    if np.isfinite(c2_ref):
        flag = "" if c2_ref <= CHI2_THRESHOLD else "  [X]"
        lines.append(f"chi2_ref = {c2_ref:.3f}{flag}")
    if fp.get("is_upper_bound", False):
        lines.append("signal arm: no detection")
    lines.append("PASS" if fp.get("success", False) else "FAIL")

    ax.text(
        0.98, 0.05,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7.5,
        bbox=dict(
            boxstyle="round,pad=0.3",
            fc="lightyellow" if fp.get("success", False) else "#ffe0e0",
            ec="gray", alpha=0.9,
        ),
    )
