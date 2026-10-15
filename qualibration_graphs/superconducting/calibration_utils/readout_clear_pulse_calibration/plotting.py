# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Visualisation utilities for the CLEAR readout-reset pulse calibration (node 08g)."""
from __future__ import annotations

from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

from qualibration_libs.analysis.models import oscillation_decay_exp

from .analysis import FitParameters


def plot_ramsey_with_fit(
    ds_fit: Dict[str, "xr.Dataset"],
    fit_results: Dict[str, FitParameters],
    signal: str = "state",
    title: str = "",
) -> plt.Figure:
    """Ramsey-vs-delay curves (data + fit) for the qubit prepared in |g> and |e>."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, label in zip(axes, ("g", "e")):
        ds = ds_fit[label]
        tau_ns = ds["idle_time"].values
        y = ds[signal].values
        ax.plot(tau_ns, y, "o", ms=3, color="C0", label="data")

        fit = ds["fit_data"]
        popt = [float(fit.sel(fit_vals=k).values) for k in ("a", "f", "phi", "offset", "decay")]
        tau_dense = np.linspace(tau_ns.min(), tau_ns.max(), 400)
        ax.plot(tau_dense, oscillation_decay_exp(tau_dense, *popt), "-", color="C1", label="fit")

        res = fit_results[label]
        ax.set_title(f"prepared |{label}⟩:  tau={res.tau_ns:.0f} ns, a={res.amplitude:.3f}")
        ax.set_xlabel("Ramsey delay [ns]")
        ax.grid(linestyle="dashed")
    axes[0].set_ylabel(signal)
    axes[0].legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_qnd_validation(qnd_result: dict, title: str = "") -> plt.Figure:
    """Second-measurement fringes conditioned on the first CLEAR-pulse outcome."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    phases_deg = np.degrees(qnd_result["phases"])
    ax.plot(phases_deg, qnd_result["fringe_g"], "o-", color="C0",
            label=f"first outcome = |g⟩  ({qnd_result['fraction_g'] * 100:.1f}%)")
    ax.plot(phases_deg, qnd_result["fringe_e"], "o-", color="C3",
            label=f"first outcome = |e⟩  ({qnd_result['fraction_e'] * 100:.1f}%)")
    ax.set_xlabel("Second x90 phase [deg]")
    ax.set_ylabel("P(e) — second measurement")
    ax.legend(fontsize=8)
    ax.grid(linestyle="dashed")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
