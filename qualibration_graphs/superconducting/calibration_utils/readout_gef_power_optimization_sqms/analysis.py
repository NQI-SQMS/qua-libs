# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import xarray as xr

from calibration_utils.common_utils.gef_metrics import gef_fidelity
from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V


@dataclass
class FitParameters:
    """Fit results for a single qubit's GEF readout power optimisation."""

    optimal_amp_factor: float
    optimal_amp: float
    max_fidelity: float
    """Chance-corrected 3-level fidelity at the optimum (Taeyoon's convention, chance = 0)."""
    max_assignment_fidelity: float
    """Average assignment fidelity at the optimum (mean confusion diagonal, chance = 1/3)."""
    raw_peak_amp_factor: float
    """Amplitude factor at the peak of the UNSMOOTHED curve. Differs from
    optimal_amp_factor when the rolling mean drags the argmax off the true peak."""
    raw_peak_fidelity: float
    """Chance-corrected fidelity at that unsmoothed peak."""
    confusion_matrix: list
    """Row-stochastic 3x3 confusion matrix at the optimum, ordering [g, e, f]."""
    f_is_below: bool
    """True when the f blob sits at lower rotated Q than e at the optimum."""
    success: bool


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        status = "SUCCESS" if res["success"] else "FAIL"
        cm = np.asarray(res["confusion_matrix"], dtype=float)
        log_callable(
            f"GEF readout power optimisation for qubit {q}: {status}\n"
            f"\tOptimal amp factor = {res['optimal_amp_factor']:.3f}  "
            f"(amplitude = {1e3 * res['optimal_amp']:.2f} mV)\n"
            f"\tGEF fidelity (chance-corrected) = {res['max_fidelity'] * 100:.2f} %\n"
            f"\tMean assignment fidelity        = {res['max_assignment_fidelity'] * 100:.2f} %\n"
            f"\tP(g|g), P(e|e), P(f|f) = "
            f"{cm[0, 0]:.3f}, {cm[1, 1]:.3f}, {cm[2, 2]:.3f}  "
            f"({'f below e' if res['f_is_below'] else 'f above e'} in rotated Q)"
        )
        if abs(res["raw_peak_amp_factor"] - res["optimal_amp_factor"]) > 1e-12:
            log_callable(
                f"\tNOTE: the unsmoothed curve peaks at x{res['raw_peak_amp_factor']:.3f} "
                f"({res['raw_peak_fidelity'] * 100:.2f} %), not at the chosen "
                f"x{res['optimal_amp_factor']:.3f} ({res['max_fidelity'] * 100:.2f} %). "
                f"The rolling mean moved the argmax; set smoothing_window=1 to take the "
                f"raw peak, or increase num_amps so the grid resolves it."
            )


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    ds = convert_IQ_to_V(ds, node.namespace["qubits"], IQ_list=["Ig", "Qg", "Ie", "Qe", "If", "Qf"])
    return ds


def fit_raw_data(
    ds: xr.Dataset,
    node: QualibrationNode,
) -> Tuple[xr.Dataset, Dict[str, FitParameters]]:
    """Find the amplitude that maximises the true 3-state GEF discrimination fidelity."""
    qubits = node.namespace["qubits"]
    qubit_names = [q.name for q in qubits]
    n_amp = len(ds.coords["amp_prefactor"])

    fidelity_map = np.zeros((len(qubit_names), n_amp))
    assignment_map = np.zeros((len(qubit_names), n_amp))
    # Keep the per-point analysis so the optimum can be reported without recomputing.
    results_map: Dict[str, list] = {}

    for qi, q_name in enumerate(qubit_names):
        per_amp = []
        for ai in range(n_amp):
            res = gef_fidelity(
                ds["Ig"].sel(qubit=q_name).isel(amp_prefactor=ai).values,
                ds["Qg"].sel(qubit=q_name).isel(amp_prefactor=ai).values,
                ds["Ie"].sel(qubit=q_name).isel(amp_prefactor=ai).values,
                ds["Qe"].sel(qubit=q_name).isel(amp_prefactor=ai).values,
                ds["If"].sel(qubit=q_name).isel(amp_prefactor=ai).values,
                ds["Qf"].sel(qubit=q_name).isel(amp_prefactor=ai).values,
            )
            per_amp.append(res)
            fidelity_map[qi, ai] = res.fidelity
            assignment_map[qi, ai] = res.assignment_fidelity
        results_map[q_name] = per_amp

    coords = {"qubit": qubit_names, "amp_prefactor": ds.coords["amp_prefactor"]}
    fidelity_da = xr.DataArray(
        fidelity_map,
        dims=["qubit", "amp_prefactor"],
        coords=coords,
        attrs={"long_name": "g/e/f discrimination fidelity (chance-corrected)"},
    )
    assignment_da = xr.DataArray(
        assignment_map,
        dims=["qubit", "amp_prefactor"],
        coords=coords,
        attrs={"long_name": "mean g/e/f assignment fidelity"},
    )

    ds_fit_list = []
    fit_results = {}

    for qubit in qubits:
        q = qubit.name
        fid_q = fidelity_da.sel(qubit=q)

        # Light smoothing before argmax to reduce shot noise. On a coarse grid this can
        # pull the choice off the true peak, so the raw argmax is recorded alongside it
        # and the node warns when they disagree (see `smoothing_window`).
        window = max(1, int(node.parameters.smoothing_window))
        fid_smooth = fid_q.rolling(amp_prefactor=window, center=True, min_periods=1).mean()
        best_ai = int(fid_smooth.argmax(dim="amp_prefactor"))
        raw_ai = int(fid_q.argmax(dim="amp_prefactor"))
        opt_factor = float(ds.coords["amp_prefactor"].isel(amp_prefactor=best_ai).values)
        current_amp = float(qubit.resonator.operations[node.parameters.operation].amplitude)
        opt_amp = opt_factor * current_amp

        best = results_map[q][best_ai]
        max_fid = float(best.fidelity)
        max_assignment = float(best.assignment_fidelity)

        # The metric is chance-corrected, so "better than random" is fidelity > 0,
        # i.e. a mean assignment fidelity above 1/3. Gating on `max_fid > 1/3`
        # would silently mix the two conventions and reject usable calibrations.
        success = (
            np.isfinite(opt_factor)
            and opt_factor > 0
            and np.isfinite(max_assignment)
            and max_assignment > 1.0 / 3.0
        )

        raw_factor = float(ds.coords["amp_prefactor"].isel(amp_prefactor=raw_ai).values)
        raw_fid = float(results_map[q][raw_ai].fidelity)

        fit_results[q] = FitParameters(
            optimal_amp_factor=opt_factor,
            optimal_amp=opt_amp,
            max_fidelity=max_fid,
            max_assignment_fidelity=max_assignment,
            raw_peak_amp_factor=raw_factor,
            raw_peak_fidelity=raw_fid,
            confusion_matrix=best.confusion.tolist(),
            f_is_below=best.f_is_below,
            success=success,
        )

        ds_fit_list.append(
            xr.Dataset({
                "fidelity_gef": fid_q,
                "assignment_fidelity_gef": assignment_da.sel(qubit=q),
                "optimal_amp_factor": xr.DataArray(opt_factor),
                "optimal_amp": xr.DataArray(opt_amp),
                "max_fidelity": xr.DataArray(max_fid),
                "max_assignment_fidelity": xr.DataArray(max_assignment),
                "raw_peak_amp_factor": xr.DataArray(raw_factor),
                "raw_peak_fidelity": xr.DataArray(raw_fid),
                "success": xr.DataArray(success),
            }).expand_dims(qubit=[q])
        )

    ds_fit = xr.concat(ds_fit_list, dim="qubit")
    return ds_fit, fit_results
