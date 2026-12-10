# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

import json
from typing import List

import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from qualibration_libs.plotting import QubitGrid, grid_iter
from quam_builder.architecture.superconducting.qubit import AnyTransmon

# One style per population.  Three identical dot clouds are unreadable once the fringe
# has damped out, which is exactly the region that sets kappa1.
_TRACES = (
    ("state_g", "g", "C0", "o"),
    ("state_e", "e", "C1", "s"),
    ("state_f", "f", "C2", "^"),
)


def plot_raw_data_with_fit(ds: xr.Dataset, qubits: List[AnyTransmon], fits: xr.Dataset, k: int, mode_name: str):
    """Plot the g/e/f populations vs. sideband drive duration, with the P_f fit overlaid."""
    grid = QubitGrid(ds, [q.grid_location for q in qubits])

    for ax, qubit in grid_iter(grid):
        plot_individual_data_with_fit(ax, ds, qubit, fits.sel(qubit=qubit["qubit"]))

    grid.fig.suptitle(f"f{k}g{k+1} sideband coherence — {mode_name}")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def _raw_params(fit: xr.Dataset, qubit_name: str):
    """``(amp, kappa1, kappa_phi, g, phase)`` for this qubit, or None.

    fit_raw_data stashes the unreduced fit under ``attrs['raw_fits']`` as JSON; the
    reduced coords expose 1/kappa but not ``amp`` or ``phase``, which the derived curves
    below need.  Absent on datasets written before that attr existed.
    """
    try:
        raw = json.loads(fit.attrs["raw_fits"])[qubit_name]
        vals = (raw["amp"], raw["kappa1"], raw["kappa_phi"], raw["g"], raw["phase"])
        return vals if all(np.isfinite(v) for v in vals) else None
    except Exception:
        return None


def plot_individual_data_with_fit(ax: Axes, ds: xr.Dataset, qubit: dict[str, str], fit: xr.Dataset = None):
    """Plot one qubit's driven-sideband coherence trace on a given axis."""
    q_name = qubit["qubit"]
    ds_q = ds.sel(qubit=q_name)
    t_us = np.asarray(ds.duration_ns.values, float) * 1e-3

    for name, label, color, marker in _TRACES:
        if name in ds_q:
            ax.plot(
                t_us, ds_q[name].values,
                marker=marker, ms=3.5, ls="-", lw=0.7, alpha=0.75,
                color=color, label=label,
            )

    if fit is not None and "state_f_fitted" in fit:
        fid = float(fit.swap_fidelity.values)
        fid_label = f"P_f fit (fid. = {fid:.4f})" if np.isfinite(fid) else "P_f fit"
        ax.plot(t_us, fit.state_f_fitted.values, "r--", lw=1.6, label=fid_label)

        params = _raw_params(fit, q_name)
        if params is not None:
            amp, k1, kphi, g, phase = params

            # Midline: amp/2 * exp(-kappa1 t).  This is the ONLY feature that constrains
            # kappa1 -- the fringe sits symmetrically about it - so when the kappa1 error
            # bar fails the acceptance gate, this curve shows why: if it is still flat at
            # the end of the sweep, the window is too short to see the decay at all.
            ax.plot(
                t_us, 0.5 * amp * np.exp(-k1 * t_us),
                ls=":", lw=1.3, color="0.35", label="midline (sets 1/κ₁)",
            )

            # The in-manifold partner |g,k+1>, same parameters with cos -> -cos.  It is a
            # guide, not a fit of the g trace: the measured g also contains population
            # that has LEFT the manifold via f->e->g, so the two separate at long times
            # and that gap is itself the kappa1 channel made visible.
            partner = 0.5 * amp * np.exp(-k1 * t_us) * (
                1 - np.exp(-kphi * t_us) * np.cos(2 * g * t_us + phase)
            )
            ax.plot(
                t_us, partner,
                ls="--", lw=1.1, color="C0", alpha=0.65,
                label="|g,k+1> partner (derived)",
            )

    ax.set_xlabel("Drive duration [us]")
    ax.set_ylabel("Population")
    ax.grid(alpha=0.25)

    title = q_name
    if fit is not None and np.isfinite(float(fit.g_hz.values)):
        title += f"  g/2pi = {float(fit.g_hz.values) * 1e-6:.3f} MHz"
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    if fit is not None:
        _add_fit_text(ax, fit)


def _add_fit_text(ax, fit):
    # Flag the term that actually failed, so "Success: False" does not need a code read.
    try:
        t1 = float(fit.driven_T1_ns.values)
        t1e = float(fit.driven_T1_ns_error.values)
        tphi = float(fit.driven_Tphi_ns.values)
        tphie = float(fit.driven_Tphi_ns_error.values)
        rel1 = t1e / t1 if t1 else float("nan")
        relphi = tphie / tphi if tphi else float("nan")
        flags = []
        if np.isfinite(rel1) and rel1 >= 0.25:
            flags.append(f"1/κ₁ err {rel1:.0%} — extend max_duration_ns")
        if np.isfinite(relphi) and relphi >= 0.25:
            flags.append(f"1/κ_φ err {relphi:.0%}")
        if float(fit.r2.values) < 0.80:
            flags.append("R² below min_r2")
        if float(fit.n_periods.values) < 2.0:
            flags.append("< 2 fringe periods")
        flag_txt = ("\n" + "\n".join(flags)) if flags else ""
    except Exception:
        flag_txt = ""

    ax.text(
        0.02,
        0.35,
        f"1/κ₁ = {1e-3 * float(fit.driven_T1_ns.values):.1f} ± {1e-3 * float(fit.driven_T1_ns_error.values):.1f} µs\n"
        f"1/κ_φ = {1e-3 * float(fit.driven_Tphi_ns.values):.1f} ± {1e-3 * float(fit.driven_Tphi_ns_error.values):.1f} µs\n"
        f"swap = {float(fit.swap_duration_ns.values):.0f} ns\n"
        f"R² = {float(fit.r2.values):.4f}\nSuccess: {bool(fit.success.values)}"
        f"{flag_txt}",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.5),
    )
