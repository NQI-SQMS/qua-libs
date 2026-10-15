# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the fNgN1 sideband pulse-train fidelity calibration.

Implements the "pulse train calibration" protocol of Appendix F in
`Fast Sideband Control of a Weakly Coupled Multimode Bosonic Memory
<https://arxiv.org/abs/2503.10623>`_ (Sec. S6.1): the qubit is prepared in
|f,k⟩, the calibrated f{k}g{k+1} sideband π-pulse is applied N times (N even,
so the ideal noiseless outcome is |f,k⟩ again after every N), and the
surviving |f,k⟩ population is fit to a single exponential decay vs. N.
"""

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.analysis import fit_decay_exp
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction, _get_pair_components


@dataclass
class PulseTrainFit:
    """Stores the relevant pulse-train fidelity fit parameters for a single qubit."""

    decay_ns: float
    """Population-decay time constant [ns] of the f{k}g{k+1} SWAP under the pulse train."""
    decay_ns_error: float
    """1-sigma uncertainty on ``decay_ns`` [ns]."""
    tau_pulses: float
    """Decay time constant expressed in units of number of pulses."""
    per_pulse_duration_ns: float
    """Total duration [ns] of a single sideband π-pulse (flat-top + both ramps)."""
    success: bool


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])
    return ds


def _per_pulse_duration_ns(node: QualibrationNode) -> float:
    """Return the total duration [ns] of one calibrated f{k}g{k+1} sideband π-pulse."""
    k = node.parameters.fock_level
    pair, _, sideband_drive, _ = _get_pair_components(node)

    override_ns = node.parameters.sideband_pulse_duration_ns
    if override_ns is not None:
        flat_top_ns = override_ns
    else:
        tr = pair.transitions.get(f"f{k}g{k+1}")
        if tr is None or tr.pi_flat_top_length_ns is None:
            raise ValueError(
                f"No calibrated pi_flat_top_length_ns for transition f{k}g{k+1}. "
                "Run the fNgN1 time-Rabi node (06b) first, or set sideband_pulse_duration_ns."
            )
        flat_top_ns = tr.pi_flat_top_length_ns

    ramp_ns = int(sideband_drive.operations["sideband_ramp_up"].length)
    return float(flat_top_ns + 2 * ramp_ns)


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, dict[str, PulseTrainFit]]:
    """Fit the surviving |f,k⟩ population vs. pulse-train length to an exponential decay."""
    signal = ds.state if node.parameters.use_state_discrimination else ds.I
    fit_data = fit_decay_exp(signal, "n_pulses")
    ds_fit = xr.merge([ds, fit_data.rename("fit_data")])

    per_pulse_ns = _per_pulse_duration_ns(node)

    tau_pulses = -1 / fit_data.sel(fit_vals="decay")
    tau_pulses_error = tau_pulses * (
        np.sqrt(fit_data.sel(fit_vals="decay_decay")) / np.abs(fit_data.sel(fit_vals="decay"))
    )

    decay_ns = tau_pulses * per_pulse_ns
    decay_ns_error = tau_pulses_error * per_pulse_ns

    ds_fit = ds_fit.assign_coords(
        tau_pulses=("qubit", tau_pulses.data),
        decay_ns=("qubit", decay_ns.data),
        decay_ns_error=("qubit", decay_ns_error.data),
    )
    ds_fit.decay_ns.attrs = {"long_name": "pulse-train decay", "units": "ns"}

    success = (tau_pulses.data > 2) & (decay_ns_error.data / decay_ns.data < 1) & np.isfinite(decay_ns.data)
    ds_fit = ds_fit.assign_coords(success=("qubit", success))

    fit_results = {
        q: PulseTrainFit(
            decay_ns=float(ds_fit.decay_ns.sel(qubit=q).values),
            decay_ns_error=float(ds_fit.decay_ns_error.sel(qubit=q).values),
            tau_pulses=float(ds_fit.tau_pulses.sel(qubit=q).values),
            per_pulse_duration_ns=per_pulse_ns,
            success=bool(ds_fit.success.sel(qubit=q).values),
        )
        for q in ds_fit.qubit.values
    }
    return ds_fit, fit_results


def log_fitted_results(fit_results: dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        if isinstance(res, dict):
            res = PulseTrainFit(**res)
        status = "SUCCESS" if res.success else "FAIL"
        log_callable(
            f"Results for qubit {q}: {status}\n"
            f"\tdecay = {res.decay_ns * 1e-3:.2f} ± {res.decay_ns_error * 1e-3:.2f} µs "
            f"({res.tau_pulses:.1f} pulses @ {res.per_pulse_duration_ns:.0f} ns/pulse)"
        )
