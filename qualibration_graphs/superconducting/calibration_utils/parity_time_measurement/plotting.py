# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting routines for the parity-time calibration (node 28)."""
from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from .analysis import ParityTimeFit


def plot_parity_time(
    dataset,
    qubits,
    fit_results: Dict[str, ParityTimeFit],
    mode_name: str = "alice",
) -> plt.Figure:
    """Plot P_e(τ) Ramsey traces with FFT spectrum.

    Left panel  — raw signal trace with τ_parity marked.
    Right panel — FFT magnitude spectrum with χ_eff peak marked.

    Parameters
    ----------
    dataset      : xr.Dataset         Dataset with delay coordinate.
    qubits       : Qubits             Active qubit collection.
    fit_results  : dict               Output of ``fit_raw_data``.
    mode_name    : str                Cavity mode label for titles.
    """
    n_qubits = len(qubits)
    has_parity = any(
        f"parity{i + 1}" in dataset.data_vars or "parity" in dataset.data_vars
        for i in range(n_qubits)
    )
    n_cols = 3 if has_parity else 2
    fig, axes = plt.subplots(
        n_qubits, n_cols,
        figsize=(6.5 * n_cols, 4.5 * max(n_qubits, 1)),
        squeeze=False,
    )

    tau_ns = np.asarray(dataset.coords["delay"].values, dtype=float)
    tau_us = tau_ns / 1e3

    for i, qubit in enumerate(qubits):
        ax_trace = axes[i, 0]
        ax_fft   = axes[i, 1]
        res = fit_results.get(qubit.name)

        # ── Extract measured signal ───────────────────────────────────────────
        raw = None
        signal_key = None
        for key in [f"state{i + 1}", "state", f"I{i + 1}", "I"]:
            if key in dataset:
                try:
                    da = dataset[key]
                    raw = (
                        da.sel(qubit=qubit.name).values
                        if "qubit" in da.dims
                        else da.values
                    )
                    signal_key = key
                    break
                except Exception:
                    pass
        if raw is None:
            raw = np.full(len(tau_ns), np.nan)
        raw = np.asarray(raw, dtype=float).ravel()[: len(tau_ns)]
        using_iq = signal_key is not None and signal_key.startswith("I")

        # ── Left: trace ───────────────────────────────────────────────────────
        ax_trace.plot(tau_us, raw, "o", ms=3, color="steelblue",
                      alpha=0.7, label="Data")

        if res is not None and res.success:
            tau_parity_us = res.parity_time_s * 1e6

            # Fit curve (damped cosine) or FFT fallback label
            if res.fit_curve is not None and len(res.fit_curve) == len(tau_us):
                ax_trace.plot(tau_us, res.fit_curve, "-", color="tomato",
                              lw=1.5, label="Damped cosine fit")

            ax_trace.axvline(tau_parity_us, color="forestgreen", lw=1.5, ls="--",
                             label=f"τ_parity = {tau_parity_us * 1e3:.0f} ns")
            for k in range(2, 10):
                t_k = k * tau_parity_us
                if t_k <= tau_us[-1]:
                    ax_trace.axvline(t_k, color="forestgreen", lw=0.6,
                                     ls=":", alpha=0.5)

            method = "FFT" if res.used_fft_fallback else "fit"
            err_str = (
                f" ± {res.chi_eff_err_hz / 1e3:.2f}" if not np.isnan(res.chi_eff_err_hz) else ""
            )
            T2_str = (
                f"\nT₂ = {res.T2_s * 1e6:.1f} µs" if not np.isnan(res.T2_s) else ""
            )
            ann = (
                f"χ_eff/(2π) = {res.chi_eff_hz / 1e3:.2f}{err_str} kHz  [{method}]\n"
                f"τ_parity   = {res.parity_time_s * 1e9:.0f} ns"
                f"{T2_str}"
            )
            ax_trace.text(
                0.97, 0.97, ann,
                transform=ax_trace.transAxes, va="top", ha="right",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.85),
            )
        elif res is not None:
            ax_trace.text(
                0.5, 0.5, f"FFT peak not found\n{res.message}",
                transform=ax_trace.transAxes, ha="center", va="center",
                fontsize=10, color="firebrick",
            )

        ax_trace.set_xlabel("Ramsey wait time (µs)")
        ax_trace.set_ylabel("I (V)" if using_iq else "P(|e⟩)")
        ax_trace.set_title(
            f"{qubit.name} · {mode_name}: Parity-time Ramsey\n"
            f"(Fock |1⟩ via sideband → x90 → wait(τ) → x90)"
        )
        ax_trace.legend(fontsize=9, loc="lower right")
        if not using_iq:
            ax_trace.set_ylim(-0.05, 1.05)

        # ── Right: FFT spectrum (computed from raw signal) ────────────────────
        if np.any(np.isfinite(raw)) and len(tau_ns) > 1:
            dt_ns = float(tau_ns[1] - tau_ns[0])
            sig_c = raw - np.nanmean(raw)
            sig_c = np.where(np.isfinite(sig_c), sig_c, 0.0)
            fft_mag_plot = np.abs(np.fft.rfft(sig_c))
            freqs_plot = np.fft.rfftfreq(len(sig_c), d=dt_ns * 1e-9)
            freqs_khz = freqs_plot[1:] / 1e3
            ax_fft.plot(freqs_khz, fft_mag_plot[1:], "-", lw=1.2, color="slategrey")
            if res is not None and res.success:
                chi_khz = res.chi_eff_hz / 1e3
                ax_fft.axvline(chi_khz, color="tomato", lw=1.5, ls="--",
                               label=f"χ_eff/(2π) = {chi_khz:.1f} kHz")
                ax_fft.legend(fontsize=9)
                ax_fft.set_xlim(0, min(3.0 * chi_khz, float(freqs_khz[-1])))
        else:
            ax_fft.text(0.5, 0.5, "No signal data", transform=ax_fft.transAxes,
                        ha="center", va="center", color="grey")

        ax_fft.set_xlabel("Frequency (kHz)")
        ax_fft.set_ylabel("FFT magnitude (a.u.)")
        ax_fft.set_title(f"{qubit.name} · {mode_name}: FFT spectrum")

        # ── Right-most (optional): parity trace ───────────────────────────────
        if has_parity:
            ax_parity = axes[i, 2]
            parity_raw = None
            for pkey in [f"parity{i + 1}", "parity"]:
                if pkey in dataset:
                    try:
                        da = dataset[pkey]
                        parity_raw = (
                            da.sel(qubit=qubit.name).values
                            if "qubit" in da.dims
                            else da.values
                        )
                        break
                    except Exception:
                        pass

            if parity_raw is not None:
                parity_raw = np.asarray(parity_raw, dtype=float).ravel()[: len(tau_ns)]
                ax_parity.plot(tau_us, parity_raw, "o", ms=3, color="mediumpurple",
                               alpha=0.8, label="P(+1) − P(−1)")
                ax_parity.axhline(0, color="grey", lw=0.6, ls="--")

                if res is not None and res.success:
                    tau_parity_us = res.parity_time_s * 1e6
                    ax_parity.axvline(tau_parity_us, color="forestgreen", lw=1.5, ls="--",
                                      label=f"τ_parity = {tau_parity_us * 1e3:.0f} ns")
                    if not np.isnan(res.contrast):
                        ax_parity.axhline(res.contrast, color="tomato", lw=1.5, ls=":",
                                          label=f"contrast = {res.contrast:.4f}")
                        ax_parity.plot(tau_parity_us, res.contrast, "o",
                                       color="tomato", ms=8, zorder=5)

            ax_parity.set_xlabel("Ramsey wait time (µs)")
            ax_parity.set_ylabel("Parity (a.u.)")
            ax_parity.set_title(
                f"{qubit.name} · {mode_name}: Parity = P(+) − P(−)\n"
                f"(contrast at τ_parity)"
            )
            ax_parity.legend(fontsize=9, loc="lower right")
            ax_parity.set_ylim(-1.1, 1.1)

    fig.tight_layout()
    return fig
