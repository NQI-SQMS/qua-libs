# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the sideband SNAP parasitic Stark phase calibration.

One axis per (qubit, configuration), with the test and reference fringes and
their fits overlaid so the phase shift between them is directly visible.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from quam_builder.architecture.superconducting.qubit import AnyTransmon

from .analysis import VARIANTS, StarkPhaseFit

_STYLE = {
    "test": dict(color="C3", marker="o", label="test (layer played)"),
    "reference": dict(color="C0", marker="s", label="reference (timing-matched, silent)"),
}


def plot_fringes_with_fit(
    ds: xr.Dataset,
    qubits: List[AnyTransmon],
    ds_fit: xr.Dataset,
    fit_results: Dict[str, Dict],
    mode_name: str = "alice",
):
    """Plot both fringes per configuration, with fits, on a (qubit x config) grid.

    Args:
        ds:          Raw (processed) dataset with dims (qubit, config, variant, phase_rad).
        qubits:      The transmons that took part, for the row labels.
        ds_fit:      Dataset carrying ``fit_offset`` / ``fit_contrast`` / ``fit_psi``.
        fit_results: Nested dict qubit -> configuration -> StarkPhaseFit (or its dict form).
        mode_name:   Cavity mode name, for the figure title.
    """
    q_names = [str(q) for q in ds.qubit.values]
    configs = [str(c) for c in ds_fit.config.values]

    n_rows, n_cols = len(q_names), len(configs)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.2 * n_cols, 4.2 * n_rows),
        squeeze=False,
    )

    signal_name = "state" if "state" in ds.data_vars else "I"
    for ri, q_name in enumerate(q_names):
        for ci, cfg_name in enumerate(configs):
            res = fit_results.get(q_name, {}).get(cfg_name)
            if isinstance(res, dict):
                res = StarkPhaseFit(**res)
            plot_single_configuration(
                axes[ri][ci],
                ds,
                ds_fit,
                q_name=q_name,
                cfg_name=cfg_name,
                res=res,
                signal_name=signal_name,
            )

    fig.suptitle(f"Sideband SNAP parasitic Stark phase - {mode_name}", fontsize=13)
    fig.tight_layout()
    return fig


def plot_single_configuration(
    ax: Axes,
    ds: xr.Dataset,
    ds_fit: xr.Dataset,
    q_name: str,
    cfg_name: str,
    res: StarkPhaseFit = None,
    signal_name: str = "state",
):
    """Draw the test and reference fringes of one configuration on *ax*."""
    phi = np.asarray(ds.phase_rad.values, dtype=float)
    phi_dense = np.linspace(phi.min(), phi.max(), 400)

    for variant in VARIANTS:
        style = _STYLE[variant]
        y = ds[signal_name].sel(qubit=q_name, config=cfg_name, variant=variant).values
        ax.plot(
            np.degrees(phi),
            y,
            ls="none",
            ms=4,
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
        )

        try:
            sel = dict(qubit=q_name, config=cfg_name, variant=variant)
            offset = float(ds_fit.fit_offset.sel(**sel))
            contrast = float(ds_fit.fit_contrast.sel(**sel))
            psi = float(ds_fit.fit_psi.sel(**sel))
        except (AttributeError, KeyError):
            continue
        if not np.isfinite([offset, contrast, psi]).all():
            continue
        ax.plot(
            np.degrees(phi_dense),
            offset + 0.5 * contrast * np.cos(phi_dense - psi),
            "-",
            lw=1.4,
            color=style["color"],
        )
        # Mark each fringe's phase, so the shift between them is readable by eye.
        ax.axvline(np.degrees(psi), color=style["color"], ls=":", lw=1.0, alpha=0.7)

    ax.set_xlabel("Swept decode phase (deg)")
    ax.set_ylabel("P(e)" if signal_name == "state" else "I [V]")
    ax.set_xlim(np.degrees(phi.min()), np.degrees(phi.max()))
    # Headroom above the fringes so the legend and the fit box do not sit on data.
    ax.margins(y=0.05)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, bottom + (top - bottom) / 0.58)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

    if res is None:
        ax.set_title(f"{q_name} - configuration {cfg_name}", fontsize=10)
        return

    kind = "theta" if res.addressed else "parasitic"
    ax.set_title(
        f"{q_name} - config {cfg_name}: {kind} phase on |{res.receiving_level}> "
        f"({res.transition_key} layer)",
        fontsize=10,
    )
    _add_fit_text(ax, res)


def _add_fit_text(ax: Axes, res: StarkPhaseFit):
    text = (
        f"phase = {np.degrees(res.phase_rad):+.2f} +/- "
        f"{np.degrees(res.phase_error_rad):.2f} deg\n"
        f"theta programmed = {np.degrees(res.theta_programmed):.1f} deg\n"
        f"n_rep = {res.n_rep}\n"
        f"contrast = {res.contrast_test:.3f} / {res.contrast_reference:.3f}\n"
        f"Success: {res.success}"
    )
    if res.failure_reason:
        text += f"\n{_wrap(res.failure_reason)}"
    ax.text(
        0.03,
        0.97,
        text,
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
