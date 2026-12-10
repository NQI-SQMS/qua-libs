# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plots for the Fock-ladder preparation fidelity node."""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .analysis import FILTER_CHAIN, FILTER_LABELS, FockPrepFit

#: One style per cumulative filter stage, so the same colour always means the same
#: filter across every figure the node produces.
_STYLE = {
    "total": dict(color="tab:blue", marker="o", ms=3, lw=1.0, alpha=0.55),
    "vacuum": dict(color="tab:orange", marker="^", ms=4, lw=1.0),
    "vacuum_ff": dict(color="tab:green", marker="s", ms=4, lw=1.0),
    "vacuum_ff_parity": dict(color="tab:red", marker="D", ms=4, lw=1.0),
}
_BAR_COLORS = ["tab:orange", "tab:green", "tab:red"]


def plot_filtered_spectroscopy(
    detuning_hz: np.ndarray,
    traces: Dict[str, np.ndarray],
    fit: FockPrepFit,
    rf_center_hz: float,
    mode_name: str = "alice",
    num_shots: Optional[int] = None,
) -> Figure:
    """The per-Fock-level figure: filtered PNRS traces above, pass-rate bars below.

    The traces are *cumulative* — each one adds a filter to the one before — so the
    gap between two adjacent curves is what that filter removed, and the bars below say
    what it cost in shots. Reading them together is the point: a filter that lifts the
    peak but passes 1% of shots has not improved the preparation, it has selected the
    rare shots where it happened to work.

    Args:
        detuning_hz:  Sweep axis [Hz] relative to the expected ge frequency at |N>.
        traces:       Output of ``analysis.process_level`` (stages + ``"fit"``).
        fit:          The matching :class:`FockPrepFit`.
        rf_center_hz: Absolute RF frequency the sweep is centred on, for the top axis.
        mode_name:    Cavity mode, for the title.
        num_shots:    Shots per point, for the title.
    """
    x_mhz = np.asarray(detuning_hz, dtype=float) * 1e-6

    fig, (ax, ax_bar) = plt.subplots(
        2, 1, figsize=(9, 7.5), gridspec_kw={"height_ratios": [3, 1], "hspace": 0.45}
    )

    # A filter that rejects nothing, or almost nothing, leaves a trace sitting on top
    # of the stage before it and hides it completely -- which reads as "the orange line
    # is missing". Exact equality is too strict a test: FF rejecting a handful of shots
    # shifts the trace far below the shot noise but still makes the arrays differ.
    # Merge whatever is visually indistinguishable and name it in the legend instead.
    visually_same = 0.015  # in state units; well under the per-point shot noise
    drawn = []
    for stage in FILTER_CHAIN:
        if stage not in traces:
            continue
        y = np.asarray(traces[stage], dtype=float)
        if drawn:
            diff = np.abs(y - drawn[-1][1])
            same = np.allclose(y, drawn[-1][1], equal_nan=True)
            close = np.all(np.isnan(diff) | (diff < visually_same))
            if same or close:
                drawn[-1][2].append((stage, same))
                continue
        drawn.append([stage, y, [(stage, True)]])

    for stage, y, merged in drawn:
        # Label the last stage of the run: the strictest filter the curve represents.
        last = merged[-1][0]
        label = FILTER_LABELS[last]
        if len(merged) > 1:
            exact = all(flag for _, flag in merged)
            hidden = ", ".join(FILTER_LABELS[s].split()[0] for s, _ in merged[:-1])
            label += f"  ({'=' if exact else '~'} {hidden})"
        ax.plot(x_mhz, y, label=label, **_STYLE[last])

    if fit.success and "fit" in traces:
        shape = f" ({fit.lineshape})" if fit.lineshape else ""
        ax.plot(
            x_mhz,
            traces["fit"],
            "k--",
            lw=1.5,
            label=f"|{fit.fock_level}> fit{shape}, FWHM {fit.fwhm_hz * 1e-3:.0f} kHz",
        )
        ax.axvline(
            fit.frequency_hz * 1e-6,
            color="k",
            ls="--",
            lw=1.2,
            label=f"center: {rf_center_hz + fit.frequency_hz:,.0f} Hz",
        )

    ax.set_xlabel("Detuning from expected ge frequency (MHz)")
    ax.set_ylabel("State")
    ax.grid(linestyle="dashed", alpha=0.6)
    ax.legend(fontsize=8, loc="upper right")
    shots = f" (Average: {num_shots} shots/pt)" if num_shots else ""
    ax.set_title(
        f"{mode_name.capitalize()} Fock |{fit.fock_level}> preparation{shots} - filtered",
        fontweight="bold",
        pad=30,  # clear the secondary RF axis above
    )

    # Absolute RF on the top axis, detuning on the bottom.
    ax.secondary_xaxis(
        "top",
        functions=(
            lambda d, c=rf_center_hz: (c + d * 1e6) * 1e-9,
            lambda f, c=rf_center_hz: (f * 1e9 - c) * 1e-6,
        ),
    ).set_xlabel("RF frequency (GHz)", fontsize=9)

    # --- cumulative pass rates -------------------------------------------------
    stages = FILTER_CHAIN[1:]  # 'total' is 1.0 by construction; plotting it says nothing
    short = {"vacuum": "Vacuum", "vacuum_ff": "Vac+FF", "vacuum_ff_parity": "Vac+FF+Parity"}
    labels = [f"{short[s]}: {fit.pass_rates.get(s, float('nan')):.3f}" for s in stages]
    values = [fit.pass_rates.get(s, float("nan")) for s in stages]
    ypos = np.arange(len(stages))[::-1]

    ax_bar.barh(ypos, 1.0, color="lightsteelblue", alpha=0.35, height=0.6)
    ax_bar.barh(ypos, values, color=_BAR_COLORS[: len(stages)], height=0.6)
    ax_bar.set_yticks(ypos)
    ax_bar.set_yticklabels(labels, fontsize=9)
    ax_bar.set_xlim(0, 1.0)
    ax_bar.set_xlabel("Pass rate")
    ax_bar.set_title("Cumulative pass rates", fontsize=10)
    ax_bar.grid(axis="x", linestyle="dashed", alpha=0.5)

    # No tight_layout here: the secondary RF axis is not compatible with it and it warns.
    # Fixed margins also leave room for the bar panel's long y tick labels, which
    # tight_layout would not account for anyway.
    fig.subplots_adjust(left=0.19, right=0.97, top=0.85, bottom=0.08)
    return fig


def plot_prep_summary(
    fits: Dict[int, FockPrepFit],
    mode_name: str = "alice",
) -> Figure:
    """Cross-level summary: fidelity proxy, cumulative yield, and per-rung FF accept rate.

    The third panel is the diagnostic one — a cumulative pass rate only says the ladder
    is leaking, the per-rung trace says *where*. A single bad rung shows up as one dip;
    a uniformly mediocre ladder shows up as a flat line that the cumulative product then
    turns into an exponential collapse with N.
    """
    levels = sorted(fits)
    has_ff = any(fits[n].ff_rung_rates for n in levels)
    ncols = 3 if has_ff else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))

    # -- fidelity proxy vs N --
    ax = axes[0]
    heights = [fits[n].peak_height if fits[n].success else np.nan for n in levels]
    ax.plot(levels, heights, "o-", color="tab:red")
    ax.set_xlabel("Fock level N")
    ax.set_ylabel("Fitted peak height")
    ax.set_title("Preparation fidelity proxy")
    ax.grid(linestyle="dashed", alpha=0.6)
    ax.set_ylim(bottom=0)
    ax.set_xticks(levels)  # photon numbers are integers; the default ticks are not

    # -- cumulative pass rates vs N --
    ax = axes[1]
    for stage, color in zip(FILTER_CHAIN[1:], _BAR_COLORS):
        ax.plot(
            levels,
            [fits[n].pass_rates.get(stage, np.nan) for n in levels],
            "o-",
            color=color,
            label=FILTER_LABELS[stage].replace(" filtered", ""),
        )
    ax.set_xlabel("Fock level N")
    ax.set_ylabel("Cumulative pass rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Filter yield")
    ax.grid(linestyle="dashed", alpha=0.6)
    ax.set_xticks(levels)
    ax.legend(fontsize=8)

    # -- per-rung FF accept rate --
    if has_ff:
        ax = axes[2]
        max_rungs = 0
        for n in levels:
            rates = fits[n].ff_rung_rates
            if rates:
                ax.plot(range(len(rates)), rates, "o-", label=f"|{n}>")
                max_rungs = max(max_rungs, len(rates))
        ax.set_xlabel("Ladder rung j   (fj - gj+1 sideband)")
        ax.set_ylabel("FF accept rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Per-rung feedforward yield")
        ax.grid(linestyle="dashed", alpha=0.6)
        ax.set_xticks(range(max_rungs))
        ax.legend(fontsize=8)

    fig.suptitle(f"Fock preparation fidelity - mode {mode_name}", fontweight="bold")
    fig.tight_layout()
    return fig
