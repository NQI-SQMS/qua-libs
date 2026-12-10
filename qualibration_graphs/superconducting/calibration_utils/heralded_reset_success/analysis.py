# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the heralded cavity reset success-rate node.

Three quantities per retry budget:

* ``herald_rate``   — the fraction of shots in which the herald reported the photon
  removed, per rung, and their product over rungs (the reset's own claim).
* ``p_vacuum``      — an independent measurement of the same thing, from a
  photon-number-selective pi at n = 0, normalised by the no-preparation ceiling.
* ``overclaim``     — ``herald_rate_all - p_vacuum``.  The number that matters.  A
  herald that is merely slow shows up as a low rate; a herald that is *wrong* shows up
  here, and only here.  It is expected to be ~0 at fock_level = 1 and to grow with the
  number of rungs, because the upper-rung heralds read the transmon out while photons
  are still in the cavity.
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V


@dataclass
class HeraldedResetFit:
    best_max_attempts: int
    """Smallest retry budget whose herald rate reaches the target."""

    herald_rate: float
    """Probability the herald reported success on every rung, at best_max_attempts."""

    p_vacuum: float
    """Independently measured, reference-normalised P(vacuum) at the same budget."""

    overclaim: float
    """herald_rate - p_vacuum. Positive means the herald claims more than it delivers."""

    mean_attempts: float
    """Mean attempts per rung at that budget. Close to 1 means the pi works first time."""

    per_rung_rate: Dict[str, float] = field(default_factory=dict)
    """Herald success rate per rung at best_max_attempts, keyed by rung index."""

    rate_vs_budget: Dict[str, float] = field(default_factory=dict)
    """Herald rate against retry budget, so the useful budget is readable off the run."""

    success: bool = False
    reason: str = ""


def log_fitted_results(fit_results: Dict, log_callable=None) -> None:
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, r in fit_results.items():
        status = "SUCCESS" if r["success"] else "FAIL"
        lines = [
            f"Results for qubit {q}: {status} — {r['reason']}",
            f"\tbudget chosen            : max_attempts = {r['best_max_attempts']}",
            f"\therald success rate      : {r['herald_rate']:.4f}",
            f"\tmeasured P(vacuum)       : {r['p_vacuum']:.4f}",
            f"\tOVERCLAIM                : {r['overclaim']:+.4f}",
            f"\tmean attempts per rung   : {r['mean_attempts']:.2f}",
        ]
        if r["per_rung_rate"]:
            lines.append(
                "\tper-rung herald rate     : "
                + ", ".join(f"k={k}:{v:.3f}" for k, v in sorted(r["per_rung_rate"].items()))
            )
        if r["rate_vs_budget"]:
            lines.append(
                "\trate vs budget           : "
                + ", ".join(f"{k}:{v:.3f}" for k, v in sorted(r["rate_vs_budget"].items()))
            )
        log_callable("\n".join(lines))


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Normalise the independent P(vacuum) against the no-preparation ceiling."""
    if not node.parameters.use_state_discrimination and "I" in ds.data_vars:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
        ds["p_vacuum_raw"] = ds["I"]
        if "I_ref" in ds.data_vars:
            ds["p_vacuum_ref"] = ds["I_ref"]
    else:
        if "state" in ds.data_vars:
            ds["p_vacuum_raw"] = ds["state"]
        if "state_ref" in ds.data_vars:
            ds["p_vacuum_ref"] = ds["state_ref"]

    if "p_vacuum_raw" in ds.data_vars:
        if "p_vacuum_ref" in ds.data_vars:
            ceiling = ds["p_vacuum_ref"].mean(dim="max_attempts")
            ds["p_vacuum"] = (ds["p_vacuum_raw"] / ceiling.clip(min=1e-3)).clip(max=1.5)
            ds["p_vacuum_ceiling"] = ceiling
        else:
            ds["p_vacuum"] = ds["p_vacuum_raw"]

    # The herald streams are averaged over shots by the stream processing, so
    # `success` is already a per-rung success RATE and `attempts` a mean.
    if "success" in ds.data_vars:
        ds["herald_rate_all"] = ds["success"].prod(dim="rung")
    return ds


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, HeraldedResetFit]]:
    p = node.parameters
    budgets: List[int] = [int(b) for b in ds["max_attempts"].values]
    fit_results: Dict[str, HeraldedResetFit] = {}

    for q in ds.qubit.values:
        dq = ds.sel(qubit=q)
        rate = np.asarray(dq["herald_rate_all"].values, dtype=float)
        rate_vs_budget = {str(b): float(r) for b, r in zip(budgets, rate)}

        reached = [i for i, r in enumerate(rate) if r >= p.target_success_rate]
        idx = reached[0] if reached else int(np.nanargmax(rate))
        best = budgets[idx]

        pv = float("nan")
        if "p_vacuum" in dq.data_vars:
            pv = float(np.asarray(dq["p_vacuum"].values, dtype=float)[idx])
        overclaim = float(rate[idx] - pv) if np.isfinite(pv) else float("nan")

        mean_att = float("nan")
        if "attempts" in dq.data_vars:
            mean_att = float(
                np.nanmean(np.asarray(dq["attempts"].isel(max_attempts=idx).values, dtype=float))
            )

        per_rung = {}
        if "success" in dq.data_vars and "rung" in dq.dims:
            for k in dq["rung"].values:
                per_rung[str(int(k))] = float(
                    dq["success"].isel(max_attempts=idx).sel(rung=k).values
                )

        if not reached:
            success, reason = (
                False,
                f"herald rate peaks at {rate[idx]:.3f} < {p.target_success_rate} even at "
                f"max_attempts={best}; the sideband pi or the GEF discrimination is the limit",
            )
        elif np.isfinite(overclaim) and overclaim > p.max_overclaim:
            success, reason = (
                False,
                f"herald claims {rate[idx]:.3f} but the cavity measures {pv:.3f} "
                f"(overclaim {overclaim:+.3f} > {p.max_overclaim}): the herald is reporting "
                f"successes that did not happen — suspect vacuum-calibrated GEF centres "
                f"being used with photons still in the cavity",
            )
        else:
            success, reason = (
                True,
                f"herald rate {rate[idx]:.3f} at max_attempts={best}"
                + (f", consistent with measured P(vac) {pv:.3f}" if np.isfinite(pv) else ""),
            )

        fit_results[str(q)] = HeraldedResetFit(
            best_max_attempts=best,
            herald_rate=float(rate[idx]),
            p_vacuum=pv,
            overclaim=overclaim,
            mean_attempts=mean_att,
            per_rung_rate=per_rung,
            rate_vs_budget=rate_vs_budget,
            success=success,
            reason=reason,
        )

    return ds, fit_results
