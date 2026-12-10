# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the gaussian sideband SNAP tone spectroscopy.

One axis per qubit, with every amplitude scale's dip and fit overlaid.  The
ladder line sits at zero on the x axis, so the pull is read straight off the
plot -- it should be negative.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from quam_builder.architecture.superconducting.qubit import AnyTransmon

from .analysis import SnapSpectroscopyFit, stark_walk_slope


def plot_spectroscopy_with_fit(
    ds: xr.Dataset,
    qubits: List[AnyTransmon],
    ds_fit: xr.Dataset,
    fit_results: Dict[str, Dict],
    mode_name: str = "alice",
    transition_key: str = "",
):
    """Plot the dip and its fit for every amplitude scale, one axis per qubit.

    Args:
        ds:          Raw (processed) dataset with dims (qubit, amplitude_scale, detuning_hz).
        qubits:      The transmons that took part.
        ds_fit:      Dataset carrying ``fit_model``.
        fit_results: Nested dict qubit -> str(amplitude_scale) -> SnapSpectroscopyFit.
        mode_name:   Cavity mode name, for the figure title.
        transition_key: e.g. "f0g1", for the figure title.
    """
    q_names = [str(q) for q in ds.qubit.values]
    fig, axes = plt.subplots(
        len(q_names), 1, figsize=(8.0, 4.4 * len(q_names)), squeeze=False
    )

    signal_name = "state" if "state" in ds.data_vars else "I"
    for ri, q_name in enumerate(q_names):
        plot_single_qubit(
            axes[ri][0],
            ds,
            ds_fit,
            q_name=q_name,
            results=fit_results.get(q_name, {}),
            signal_name=signal_name,
        )

    title = f"Sideband SNAP tone spectroscopy - {mode_name}"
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
    results: Dict[str, SnapSpectroscopyFit],
    signal_name: str = "state",
):
    """Draw every amplitude scale's dip on *ax*."""
    detunings = np.asarray(ds.detuning_hz.values, dtype=float) / 1e3
    scales = [float(a) for a in ds.amplitude_scale.values]

    for ai, scale in enumerate(scales):
        colour = f"C{ai}"
        y = ds[signal_name].sel(qubit=q_name, amplitude_scale=scale).values
        res = results.get(str(scale))
        if isinstance(res, dict):
            res = SnapSpectroscopyFit(**res)

        label = f"amp x{scale:g}"
        if res is not None and np.isfinite(res.detuning_hz):
            label += f": {res.detuning_hz / 1e3:+.0f} kHz"
            if not res.success:
                label += " (refused)"
        ax.plot(detunings, y, ls="none", ms=4, marker="o", color=colour, label=label)

        try:
            model = ds_fit.fit_model.sel(qubit=q_name, amplitude_scale=scale).values
        except (AttributeError, KeyError):
            continue
        if np.isfinite(model).any():
            ax.plot(detunings, model, "-", lw=1.4, color=colour,
                    alpha=1.0 if (res is not None and res.success) else 0.4)
        if res is not None and np.isfinite(res.detuning_hz):
            ax.axvline(res.detuning_hz / 1e3, color=colour, ls=":", lw=1.0, alpha=0.7)

    # The ladder line: the pull is the distance from here to the dip.
    ax.axvline(0.0, color="0.4", ls="--", lw=1.0, label="ladder line")

    ax.set_xlabel("Tone detuning from the ladder line (kHz)")
    ax.set_ylabel("P(e)  =  P(|f,k> not transferred)" if signal_name == "state" else "I [V]")
    ax.grid(alpha=0.3)
    ax.margins(y=0.05)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, bottom + (top - bottom) / 0.62)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.set_title(q_name, fontsize=10)

    _add_fit_text(ax, results)


def _add_fit_text(ax: Axes, results: Dict[str, SnapSpectroscopyFit]):
    primary = results.get("1.0")
    if isinstance(primary, dict):
        primary = SnapSpectroscopyFit(**primary)
    if primary is None:
        return

    text = (
        f"pull = {primary.detuning_hz / 1e3:+.1f} +/- "
        f"{primary.detuning_error_hz / 1e3:.1f} kHz\n"
        f"depth = {primary.depth:.3f} (resid {primary.residual_rms:.3f})\n"
        f"HWHM = {primary.hwhm_hz / 1e3:.0f} kHz\n"
        f"Success: {primary.success}"
    )
    if primary.provisional:
        text += "\nPROVISIONAL: tone amplitude is a seed"
    walk = stark_walk_slope(
        {k: (SnapSpectroscopyFit(**v) if isinstance(v, dict) else v) for k, v in results.items()}
    )
    if walk is not None:
        text += f"\nStark walk: {walk[0] / 1e3:+.0f} kHz per amp^2"
    if primary.failure_reason:
        text += f"\n{_wrap(primary.failure_reason)}"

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
