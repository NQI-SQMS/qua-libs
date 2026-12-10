# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting for the cavity self-Kerr calibration.

Five panels per qubit, following the chain of the analysis so a bad K can be
traced back to the step that produced it:

  1. P(n=0) vs phi for a few tau at one alpha -- are there peaks at all?
  2. phi*(tau) per alpha with the line fits -- did the unwrap work?
  3. f vs |alpha|^2 with the K fit -- is the slope real?
  4. residuals of panel 3 against |alpha|^2 -- is the quadratic the right model?
  5. contrast against tau -- which points survived, and did they collapse on time?

Panels 4 and 5 are separate axes rather than one twinned pair, because their x
axes are different quantities (|alpha|^2 and tau) and overlaying them would put
the residuals at positions that mean nothing.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from quam_builder.architecture.superconducting.qubit import AnyTransmon

from .analysis import SelfKerrFit


def plot_self_kerr(
    ds: xr.Dataset,
    qubits: List[AnyTransmon],
    ds_fit: xr.Dataset,
    fit_results: Dict[str, dict],
    mode_name: str = "alice",
):
    """Plot the whole self-Kerr analysis chain, one row of four panels per qubit."""
    q_names = [str(q) for q in ds.qubit.values]
    n_rows = len(q_names)

    fig, axes = plt.subplots(n_rows, 5, figsize=(26, 4.6 * n_rows), squeeze=False)
    signal_name = "state" if "state" in ds.data_vars else "I"

    for ri, q_name in enumerate(q_names):
        res = fit_results.get(q_name)
        if isinstance(res, dict):
            res = SelfKerrFit(**res)

        plot_phase_scans(axes[ri][0], ds, ds_fit, q_name, signal_name)
        plot_phi_star_vs_tau(axes[ri][1], ds_fit, q_name, res)
        plot_rate_vs_alpha2(axes[ri][2], res)
        plot_rate_residuals(axes[ri][3], res)
        plot_contrast_vs_tau(axes[ri][4], ds_fit, q_name)

        axes[ri][0].set_ylabel(f"{q_name}\n" + ("P(e)" if signal_name == "state" else "I [V]"))

    fig.suptitle(f"Cavity self-Kerr - {mode_name}", fontsize=13)
    fig.tight_layout()
    return fig


def plot_phase_scans(ax: Axes, ds, ds_fit, q_name: str, signal_name: str, max_curves: int = 5):
    """Panel 1: the raw phi-scans and their peak fits, at the largest alpha.

    The largest alpha is shown because that is where the peak is narrowest and the
    phase sampling is most likely to be too coarse -- the failure this panel exists
    to make visible.
    """
    phi = np.degrees(np.asarray(ds.phase_rad.values, dtype=float))
    phi_dense = np.linspace(phi.min(), phi.max(), 400)
    alpha = float(ds.alpha.values[-1])
    taus = np.asarray(ds.wait_time.values, dtype=float)

    step = max(1, len(taus) // max_curves)
    shown = range(0, len(taus), step)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(list(shown))))

    for ci, ti in enumerate(range(0, len(taus), step)):
        sel = dict(qubit=q_name, alpha=ds.alpha.values[-1], wait_time=ds.wait_time.values[ti])
        y = ds[signal_name].sel(**sel).values
        ax.plot(phi, y, ls="none", marker="o", ms=3.5, color=colors[ci],
                label=f"tau = {taus[ti] / 1e3:.0f} us")
        try:
            offset = float(ds_fit.fit_offset.sel(**sel))
            amplitude = float(ds_fit.fit_amplitude.sel(**sel))
            kappa = float(ds_fit.fit_kappa.sel(**sel))
            phi_star = float(ds_fit.fit_phi_star.sel(**sel))
        except (AttributeError, KeyError):
            continue
        if not np.isfinite([offset, amplitude, kappa, phi_star]).all():
            continue
        curve = offset + amplitude * np.exp(
            np.clip(kappa * (np.cos(np.radians(phi_dense) - phi_star) - 1.0), -700, 0)
        )
        ax.plot(phi_dense, curve, "-", lw=1.2, color=colors[ci])
        ax.axvline(np.degrees(phi_star), color=colors[ci], ls=":", lw=0.9, alpha=0.6)

    ax.set_xlabel("Return displacement phase (deg)")
    ax.set_title(f"phi scans at alpha = {alpha:.2f}", fontsize=10)
    ax.set_xlim(phi.min(), phi.max())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)


def plot_phi_star_vs_tau(ax: Axes, ds_fit, q_name: str, res: SelfKerrFit = None):
    """Panel 2: unwrapped phi*(tau) per alpha, with the fitted lines."""
    alphas = np.asarray(ds_fit.alpha.values, dtype=float)
    taus_us = np.asarray(ds_fit.wait_time.values, dtype=float) / 1e3
    colors = plt.cm.plasma(np.linspace(0, 0.85, len(alphas)))

    per_alpha = {entry["alpha"]: entry for entry in (res.per_alpha if res else [])}

    for ai, alpha in enumerate(alphas):
        sel = dict(qubit=q_name, alpha=ds_fit.alpha.values[ai])
        phi_star = np.asarray(ds_fit.fit_phi_star.sel(**sel).values, dtype=float)
        err = np.asarray(ds_fit.fit_phi_star_error.sel(**sel).values, dtype=float)
        used = np.asarray(ds_fit.fit_used.sel(**sel).values, dtype=bool)

        order = np.argsort(taus_us)
        shown = np.full_like(phi_star, np.nan)
        if used[order].any():
            shown[order[used[order]]] = np.unwrap(phi_star[order][used[order]])

        ax.errorbar(
            taus_us[used], np.degrees(shown[used]), yerr=np.degrees(err[used]),
            ls="none", marker="o", ms=4, color=colors[ai], capsize=2,
            label=f"alpha = {alpha:.2f}",
        )
        # Dropped points, shown hollow so a collapsed fringe is visible, not hidden.
        ax.plot(taus_us[~used], np.degrees(wrapped_or_nan(phi_star[~used])),
                ls="none", marker="o", ms=4, mfc="none", color=colors[ai], alpha=0.4)

        entry = per_alpha.get(float(alpha))
        if entry and entry.get("success"):
            t_dense = np.linspace(0, taus_us.max(), 200)
            # Inverse of the analysis conversion: slope = -phase_sign x 2 pi f.
            slope = -2 * np.pi * entry["rotation_rate_hz"] * int(res.phase_sign)
            line = entry["phi0_rad"] + slope * t_dense * 1e-6
            ax.plot(t_dense, np.degrees(line), "-", lw=1.2, color=colors[ai])
            if entry.get("truncated_at_ns"):
                ax.axvline(entry["truncated_at_ns"] / 1e3, color=colors[ai], ls="--", lw=0.8,
                           alpha=0.5)

    ax.set_xlabel("tau (us)")
    ax.set_ylabel("unwrapped phi* (deg)")
    ax.set_title("phi*(tau) per alpha (hollow = dropped)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, framealpha=0.9)


def wrapped_or_nan(x):
    """Pass through, so dropped points still plot at their wrapped position."""
    return np.asarray(x, dtype=float)


def plot_rate_vs_alpha2(ax: Axes, res: SelfKerrFit = None):
    """Panel 3: f vs |alpha|^2, whose slope is K and whose intercept is delta."""
    if res is None:
        ax.set_axis_off()
        return

    ok = [e for e in res.per_alpha if e.get("success")]
    if ok:
        a2 = np.array([e["alpha"] ** 2 for e in ok])
        f = np.array([e["rotation_rate_hz"] for e in ok])
        ferr = np.array([e["rotation_rate_error_hz"] for e in ok])
        ax.errorbar(a2, f, yerr=ferr, ls="none", marker="o", ms=5, color="C0", capsize=3,
                    label="measured")

        if np.isfinite(res.self_kerr_hz) and np.isfinite(res.detuning_hz):
            grid = np.linspace(0, a2.max() * 1.1, 100)
            ax.plot(grid, res.detuning_hz + res.self_kerr_hz * grid, "-", lw=1.4, color="C3",
                    label=f"K = {res.self_kerr_hz:+.1f} +/- {res.self_kerr_error_hz:.1f} Hz")
        if res.global_success and np.isfinite(res.self_kerr_hz_global):
            grid = np.linspace(0, a2.max() * 1.1, 100)
            ax.plot(grid, res.detuning_hz_global + res.self_kerr_hz_global * grid, "--", lw=1.2,
                    color="C2", label=f"global K = {res.self_kerr_hz_global:+.1f} Hz")

    if res.detuning_programmed_hz:
        ax.axhline(res.detuning_programmed_hz, color="0.5", ls=":", lw=1.0,
                   label=f"programmed delta = {res.detuning_programmed_hz:+.0f} Hz")

    ax.set_xlabel("|alpha|^2 (photons)")
    ax.set_ylabel("rotation rate f (Hz)")
    ax.set_title("f = delta + K |alpha|^2", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, framealpha=0.9)
    _add_fit_text(ax, res)


def plot_rate_residuals(ax: Axes, res: SelfKerrFit = None):
    """Panel 4: residuals of f about ``delta + K |alpha|^2``, against |alpha|^2.

    Structure here, rather than scatter, is the signature of a model that has run
    out: higher-order dispersive terms would bend f away from a pure quadratic at
    the largest alpha.
    """
    ax.set_xlabel("|alpha|^2 (photons)")
    ax.set_ylabel("f - (delta + K |alpha|^2)  (Hz)")
    ax.set_title("f-fit residuals", fontsize=10)
    ax.grid(alpha=0.3)
    ax.axhline(0.0, color="k", lw=0.9, ls=":")

    if res is None:
        return
    ok = [e for e in res.per_alpha if e.get("success")]
    if not ok or not np.isfinite(res.self_kerr_hz):
        ax.text(0.5, 0.5, "no usable line fits", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="0.4")
        return

    a2 = np.array([e["alpha"] ** 2 for e in ok])
    f = np.array([e["rotation_rate_hz"] for e in ok])
    ferr = np.array([e["rotation_rate_error_hz"] for e in ok])
    resid = f - (res.detuning_hz + res.self_kerr_hz * a2)
    ax.errorbar(a2, resid, yerr=ferr, ls="none", marker="o", ms=5, color="C0", capsize=3)
    ax.set_xlim(0, a2.max() * 1.1)
    if np.isfinite(res.kerr_fit_residual_rms_hz):
        ax.text(0.03, 0.97, f"rms = {res.kerr_fit_residual_rms_hz:.1f} Hz",
                transform=ax.transAxes, fontsize=8, verticalalignment="top",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="0.7"))


def plot_contrast_vs_tau(ax: Axes, ds_fit, q_name: str):
    """Panel 5: fitted peak contrast against tau, one curve per alpha.

    The collapse timescale should go as 1/(2 pi |K| |alpha|), so the larger alphas
    must die sooner.  Filled markers are the points that reached the line fit.
    """
    alphas = np.asarray(ds_fit.alpha.values, dtype=float)
    taus_us = np.asarray(ds_fit.wait_time.values, dtype=float) / 1e3
    colors = plt.cm.plasma(np.linspace(0, 0.85, len(alphas)))

    for ai, alpha in enumerate(alphas):
        sel = dict(qubit=q_name, alpha=ds_fit.alpha.values[ai])
        contrast = np.abs(np.asarray(ds_fit.fit_amplitude.sel(**sel).values, dtype=float))
        used = np.asarray(ds_fit.fit_used.sel(**sel).values, dtype=bool)
        ax.plot(taus_us, contrast, ls="-", lw=1.0, color=colors[ai], alpha=0.8,
                label=f"alpha = {alpha:.2f}")
        ax.plot(taus_us[used], contrast[used], ls="none", marker="s", ms=4, color=colors[ai])
        ax.plot(taus_us[~used], contrast[~used], ls="none", marker="s", ms=4,
                mfc="none", color=colors[ai], alpha=0.5)

    ax.set_xlabel("tau (us)")
    ax.set_ylabel("fitted peak contrast")
    ax.set_title("contrast vs tau (hollow = not fitted)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, framealpha=0.9, loc="upper right")


def _add_fit_text(ax: Axes, res: SelfKerrFit):
    text = (
        f"K = {res.self_kerr_hz:+.1f} +/- {res.self_kerr_error_hz:.1f} Hz\n"
        f"delta = {res.detuning_hz:+.0f} +/- {res.detuning_error_hz:.0f} Hz\n"
        f"alpha scale = {res.alpha_scale:.3f}\n"
        f"agreement = {res.agreement_sigma:.1f} sigma\n"
        f"phase_sign = {res.phase_sign:+d}\n"
        f"Success: {res.success}"
    )
    if res.sign_inverted:
        text += f"\nSIGN INVERTED -> phase_sign = {-res.phase_sign}"
    if res.failure_reason:
        text += f"\n{_wrap(res.failure_reason)}"
    ax.text(
        0.03, 0.97, text, transform=ax.transAxes, fontsize=7.5, verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.78, edgecolor="0.7"),
    )


def _wrap(msg: str, width: int = 46) -> str:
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
