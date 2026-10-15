# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Plotting helpers for the Fock-prep parity diagnostic node."""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_population_vs_fock_level(
    results: dict,
    title: str = "",
    reference_results: Optional[dict] = None,
    reference_label: str = "reference",
) -> plt.Figure:
    """Plot the population proxy (and correction count, if present) vs Fock level.

    Args:
        results:            Output of analysis.process_results for the current run.
        title:               Figure title.
        reference_results:   Optional second run's results (e.g. the same sweep
                              with use_per_step_parity_correction=False) to plot
                              alongside for a raw-vs-corrected comparison.
        reference_label:     Legend label for reference_results.
    """
    levels = results["fock_levels"]
    population = results["population"]
    corrections = results.get("mean_corrections_per_shot")

    has_corrections = corrections is not None
    fig, axes = plt.subplots(1, 2 if has_corrections else 1, figsize=(11 if has_corrections else 6, 4))
    ax_pop = axes[0] if has_corrections else axes

    ax_pop.plot(levels, population, "o-", label="this run")
    if reference_results is not None:
        ax_pop.plot(
            reference_results["fock_levels"], reference_results["population"],
            "s--", label=reference_label,
        )
    ax_pop.set_xlabel("Fock level N")
    ax_pop.set_ylabel("Population proxy (parity-match fraction)")
    ax_pop.set_ylim(0, 1.05)
    ax_pop.grid(linestyle="dashed")
    ax_pop.legend()
    ax_pop.set_title("Population vs. Fock level")

    if has_corrections:
        ax_corr = axes[1]
        ax_corr.plot(levels, corrections, "o-", color="tab:red")
        ax_corr.set_xlabel("Fock level N")
        ax_corr.set_ylabel("Mean corrections per shot")
        ax_corr.grid(linestyle="dashed")
        ax_corr.set_title("Correction rate vs. Fock level")

    fig.suptitle(title)
    fig.tight_layout()
    return fig
