# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis helpers for the Fock-prep parity diagnostic node.

"Population" here is a cheap proxy, not a full state reconstruction: for each
target Fock level L, the node prepares |L> and runs one extra parity Ramsey
check (CavityTransmonPair.parity_filter_qua) against the parity expected at
|L>. The fraction of shots whose measured parity matches the expectation is
reported as the population proxy. This reuses the same primitive already used
elsewhere in this package, rather than requiring full Wigner tomography per
Fock level.
"""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np


def process_results(
    fock_levels: List[int],
    accepted_fraction: List[float],
    n_corrections: Optional[List[float]] = None,
) -> dict:
    """Package per-level results into a plain dict suitable for node.results.

    Args/results are order-matched lists (not dicts keyed by level) so this
    round-trips cleanly through JSON serialization, where dict keys would be
    coerced to strings on save/reload.

    Args:
        fock_levels:        Target Fock levels, in sweep order.
        accepted_fraction:  Population-proxy fraction, same order as fock_levels.
        n_corrections:      Mean corrections/shot, same order, or None when
                            use_per_step_parity_correction was False.

    Returns:
        {"fock_levels": [...], "population": [...], "mean_corrections_per_shot": [...] or None}
    """
    population = [float(x) for x in accepted_fraction]
    corrections = [float(x) for x in n_corrections] if n_corrections is not None else None
    return {
        "fock_levels": list(fock_levels),
        "population": population,
        "mean_corrections_per_shot": corrections,
    }


def log_results(results: dict, use_per_step_parity_correction: bool, log_callable: Callable[[str], None]) -> None:
    """Log a one-line population (and corrections, if enabled) summary per level."""
    levels = results["fock_levels"]
    population = results["population"]
    corrections = results.get("mean_corrections_per_shot")
    for i, level in enumerate(levels):
        msg = f"Fock |{level}>: population={population[i] * 100:.1f}%"
        if use_per_step_parity_correction and corrections is not None:
            msg += f", mean_corrections/shot={corrections[i]:.2f}"
        log_callable(msg)


def running_mean_estimator(partial_array: np.ndarray) -> float:
    """Convergence-detection estimator: running mean of a per-shot 0/1 outcome."""
    return float(np.mean(np.atleast_1d(partial_array)))
