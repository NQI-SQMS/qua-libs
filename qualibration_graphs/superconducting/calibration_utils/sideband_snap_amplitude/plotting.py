# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the gaussian sideband SNAP tone amplitude calibration.

One axis per qubit: the measured transfer out of |f,k>, the pinned sin^2 fit over
the window it was fitted on, and the fitted a_pi against the model-free argmin
cross-check.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from quam_builder.architecture.superconducting.qubit import AnyTransmon

from .analysis import SnapAmplitudeFit


def plot_amplitude_rabi_with_fit(
    ds: xr.Dataset,
    qubits: List[AnyTransmon],
    ds_fit: xr.Dataset,
    fit_results: Dict[str, Dict],
    mode_name: str = "alice",
    transition_key: str = "",
):
    """Plot the transfer curve and its fit, one axis per qubit."""
    q_names = [str(q) for q in ds.qubit.values]
    fig, axes = plt.subplots(
        len(q_names), 1, figsize=(8.0, 4.4 * len(q_names)), squeeze=False
    )

    signal_name = "state" if "state" in ds.data_vars else "I"
    for ri, q_name in enumerate(q_names):
        res = fit_results.get(q_name)
        if isinstance(res, dict):
            res = SnapAmplitudeFit(**res)
        plot_single_qubit(
            axes[ri][0], ds, ds_fit, q_name=q_name, res=res, signal_name=signal_name
        )

    title = f"Sideband SNAP tone amplitude - {mode_name}"
    if transition_key:
        title += f" {transition_key}"
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


def plot_single_qubit(
    ax: Axes,
    ds: xr.Dataset,
    ds_fit: xr.Dataset,
    q_name: str,
    res: SnapAmplitudeFit = None,
    signal_name: str = "state",
):
    """Draw one qubit's transfer curve on *ax*."""
    scales = np.asarray(ds.amplitude_scale.values, dtype=float)
    y = np.asarray(ds[signal_name].sel(qubit=q_name).values, dtype=float)
    transfer = y[0] - y

    ax.plot(scales, transfer, ls="none", ms=4, marker="o", color="C0", label="data")

    try:
        model = np.asarray(ds_fit.fit_model.sel(qubit=q_name).values, dtype=float)
    except (AttributeError, KeyError):
        model = None
    if model is not None and np.isfinite(model).any():
        ok = np.isfinite(model)
        label = "sin^2 fit (pinned at a = 0)"
        if res is not None and np.isfinite(res.a_pi):
            label = f"sin^2 fit: a_pi = {res.a_pi:.4f} +/- {res.a_pi_error:.4f}"
        ax.plot(
            scales[ok], model[ok], "-", lw=1.6, color="C3",
            alpha=1.0 if (res is not None and res.success) else 0.4, label=label,
        )

    if res is not None:
        # The window is shaded because for n_pi > 1 only the lobe around a_pi is
        # fitted; the far fringes are walked off by the tone's own Stark shift.
        if np.isfinite(res.fit_window[1]) and res.n_pi > 1:
            ax.axvspan(
                res.fit_window[0], res.fit_window[1],
                color="0.9", zorder=0, label="fit window",
            )
        if np.isfinite(res.a_pi):
            ax.axvline(res.a_pi, color="C3", ls="-", lw=1.0, alpha=0.7)
        if np.isfinite(res.argmin_amplitude):
            ax.axvline(
                res.argmin_amplitude, color="0.4", ls="--", lw=1.0,
                label=f"argmin cross-check {res.argmin_amplitude:.3f}",
            )

    ax.axvline(1.0, color="0.7", ls=":", lw=1.0, label="stored amplitude")
    ax.set_xlabel("amplitude_scale on the gaussian SNAP tone")
    ax.set_ylabel("transfer out of |f,k>")
    ax.grid(alpha=0.3)
    ax.margins(y=0.05)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, bottom + (top - bottom) / 0.62)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.set_title(q_name, fontsize=10)

    if res is not None:
        _add_fit_text(ax, res)


def _add_fit_text(ax: Axes, res: SnapAmplitudeFit):
    text = (
        f"a_pi = {res.a_pi:.4f} +/- {res.a_pi_error:.4f}  (n_pi = {res.n_pi})\n"
        f"pi amplitude = {res.new_amplitude_v:.6f} V\n"
        f"stored = {res.stored_amplitude_v:.6f} V [{res.amplitude_source}]\n"
        f"chi2/dof = {res.chi2_dof:.2f}   contrast = {res.contrast:.3f}\n"
        f"Success: {res.success}"
    )
    if res.failure_reason:
        text += f"\n{_wrap(res.failure_reason)}"
    ax.text(
        0.03, 0.97, text,
        transform=ax.transAxes,
        fontsize=7.5,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.75, edgecolor="0.7"),
    )


def _wrap(msg: str, width: int = 44) -> str:
    """Hard-wrap a failure reason so it stays inside the annotation box."""
    words, lines, current = msg.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return "\n".join(lines)
