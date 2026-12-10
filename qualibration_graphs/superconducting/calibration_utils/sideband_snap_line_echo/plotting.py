# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the gaussian sideband SNAP line echo.

One axis per qubit: the survival lobe, its fit, and the fitted centre against
zero -- which is where the stored line sits, and where a correct centre must
come back to on the next pass.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from quam_builder.architecture.superconducting.qubit import AnyTransmon

from .analysis import SnapLineEchoFit


def plot_echo_with_fit(
    ds: xr.Dataset,
    qubits: List[AnyTransmon],
    ds_fit: xr.Dataset,
    fit_results: Dict[str, Dict],
    mode_name: str = "alice",
    transition_key: str = "",
):
    """Plot the echo lobe and its fit, one axis per qubit."""
    q_names = [str(q) for q in ds.qubit.values]
    fig, axes = plt.subplots(
        len(q_names), 1, figsize=(8.0, 4.4 * len(q_names)), squeeze=False
    )

    signal_name = "state" if "state" in ds.data_vars else "I"
    for ri, q_name in enumerate(q_names):
        res = fit_results.get(q_name)
        if isinstance(res, dict):
            res = SnapLineEchoFit(**res)
        plot_single_qubit(
            axes[ri][0], ds, ds_fit, q_name=q_name, res=res, signal_name=signal_name
        )

    title = f"Sideband SNAP line echo - {mode_name}"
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
    res: SnapLineEchoFit = None,
    signal_name: str = "state",
):
    """Draw one qubit's echo lobe on *ax*."""
    detunings = np.asarray(ds.detuning_hz.values, dtype=float) / 1e3
    y = np.asarray(ds[signal_name].sel(qubit=q_name).values, dtype=float)

    ax.plot(detunings, y, ls="none", ms=4, marker="o", color="C0", label="data")

    try:
        model = np.asarray(ds_fit.fit_model.sel(qubit=q_name).values, dtype=float)
    except (AttributeError, KeyError):
        model = None
    if model is not None and np.isfinite(model).any():
        label = "lobe fit"
        if res is not None and np.isfinite(res.correction_hz):
            label = (
                f"centre {res.correction_hz / 1e3:+.1f} +/- "
                f"{res.correction_error_hz / 1e3:.1f} kHz"
            )
        ax.plot(
            detunings, model, "-", lw=1.6, color="C3",
            alpha=1.0 if (res is not None and res.success) else 0.4, label=label,
        )

    # Zero is the stored line: a correct centre must re-measure here next pass.
    ax.axvline(0.0, color="0.4", ls="--", lw=1.0, label="stored SNAP line")
    if res is not None and np.isfinite(res.correction_hz):
        ax.axvline(res.correction_hz / 1e3, color="C3", ls=":", lw=1.2, alpha=0.8)

    ax.set_xlabel("Layer detuning from the stored SNAP line (kHz)")
    ax.set_ylabel("P(e)  =  P(|f,k> survives)" if signal_name == "state" else "I [V]")
    ax.grid(alpha=0.3)
    ax.margins(y=0.05)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, bottom + (top - bottom) / 0.62)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.set_title(q_name, fontsize=10)

    if res is not None:
        _add_fit_text(ax, res)


def _add_fit_text(ax: Axes, res: SnapLineEchoFit):
    text = (
        f"correction = {res.correction_hz / 1e3:+.2f} +/- "
        f"{res.correction_error_hz / 1e3:.2f} kHz   (N = {res.n_layers})\n"
        f"new pull = {res.new_detuning_hz / 1e3:+.1f} kHz "
        f"(stored {res.stored_detuning_hz / 1e3:+.1f})\n"
        f"HWHM = {res.hwhm_hz / 1e3:.0f} kHz (expect ~{res.expected_hwhm_hz / 1e3:.0f})\n"
        f"ptp/resid = {res.ptp_over_residual:.1f}, "
        f"{res.points_across_lobe:.1f} points across\n"
        f"Success: {res.success}   Write: {res.write_allowed}"
    )
    if res.failure_reason:
        text += f"\n{_wrap(res.failure_reason)}"
    elif res.write_reason and not res.write_allowed:
        text += f"\n{_wrap(res.write_reason)}"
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
