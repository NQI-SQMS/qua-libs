# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""
Analysis utilities for the cavity Fock |1> T2 echo (Hahn) experiment.

The sequence refocuses the cavity {|0>,|1>} superposition with a pi applied in
the transmon {|g,0>,|f,0>} manifold at the midpoint, so any cavity frequency
offset that is static over the sequence cancels and what is left decays purely.

There is deliberately NO artificial detuning (see the node description), so the
signal is a plain exponential rather than a decaying sinusoid:

    P(t_total) = a * exp(t_total * decay) + offset,   T2echo = -1 / decay

Note the sign: qualibration_libs.analysis.models.decay_exp is
``a * exp(t * decay) + offset``, so a decaying trace fits with decay < 0 and
T2echo = -1/decay.  (The docstring on decay_exp claims the opposite; the body
and the upstream T2echo node both use this convention.)

The time axis is the TOTAL echo time (2x the swept half delay); the node builds
it that way, so nothing here needs to apply a factor of 2.
"""

import logging
from dataclasses import dataclass
from typing import Tuple, Dict, Optional

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V
from qualibration_libs.analysis.models import decay_exp
from calibration_utils.shared import apply_confusion_matrix_correction


def apply_confusion_correction_to_dataset(ds, node):
    return apply_confusion_matrix_correction(ds, node.namespace["qubits"])


@dataclass
class Fock1T2EchoFit:
    """Fit results for a single qubit's cavity Fock |1> T2 echo experiment."""

    T2echo_ns: float
    """Cavity Fock |1> T2 echo time [ns]."""
    T2echo_err_ns: float
    """1-sigma uncertainty on T2echo_ns propagated from the curve_fit covariance [ns]."""
    contrast: float
    """Fitted initial contrast |a|.  A collapsed contrast means the sequence lost
    the state before the sweep started -- suspect the extra pulses, not T2."""
    success: bool
    chi2: float = float("nan")
    """Residual chi-squared SS_res / ((N-3) * a^2); >2 -> no clean decay detected."""


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, result in fit_results.items():
        status = "SUCCESS" if result["success"] else "FAIL"
        T2e_us = result["T2echo_ns"] * 1e-3
        err_us = result["T2echo_err_ns"] * 1e-3
        log_callable(
            f"Results for qubit {q}: {status}\n"
            f"\tCavity Fock |1> T2echo = {T2e_us:.1f} +/- {err_us:.1f} us | "
            f"contrast = {result['contrast']:.3f}"
        )


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Convert I/Q to Volts if not using state discrimination."""
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    else:
        ds = apply_confusion_correction_to_dataset(ds, node)
    return ds


def _fit_single_trace(t: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
    """Fit a * exp(t * decay) + offset to a single trace.

    ``t`` is the total echo time in ns.  Seeds the decay from the point where the
    trace has moved halfway to its final value, which is far more robust than a
    log-linear guess when the tail is noisy.

    Returns (popt, pcov, converged) where popt = [a, offset, decay].
    """
    y_start = float(np.mean(y[: max(1, len(y) // 20)]))
    y_end = float(np.mean(y[-max(1, len(y) // 20) :]))
    a0 = y_start - y_end
    off0 = y_end

    # Seed |decay| from the first crossing of the halfway point; fall back to
    # half the sweep span when the trace never gets there (T2 >> window).
    half = y_end + 0.5 * a0
    if a0 != 0:
        crossed = np.flatnonzero((y - half) * np.sign(a0) <= 0)
        t_half = float(t[crossed[0]]) if crossed.size else float(t[-1])
    else:
        t_half = float(t[-1])
    t_half = max(t_half, 1.0)
    decay0 = -np.log(2.0) / t_half

    p0 = [a0 if a0 != 0 else 1e-3, off0, decay0]

    try:
        popt, pcov = curve_fit(decay_exp, t, y, p0=p0, maxfev=20000)
        return popt, pcov, True
    except Exception:
        return np.array(p0), None, False


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, Dict[str, Fock1T2EchoFit]]:
    """Fit an exponential decay against total echo time for each qubit."""
    signal = ds.state if node.parameters.use_state_discrimination else ds.I
    t = ds.idle_time.values.astype(float)  # total echo time, ns
    N = len(t)

    fit_data = {}
    fit_results = {}

    for q in signal.qubit.values:
        y = signal.sel(qubit=q).values.astype(float)
        popt, pcov, converged = _fit_single_trace(t, y)
        a, off, decay = popt

        fit_data[q] = {"a": a, "offset": off, "decay": decay}

        if converged and decay < 0:
            T2echo_ns = float(-1.0 / decay)
            # Error propagation: T2 = -1/decay  ->  sigma_T2 = sigma_decay / decay^2
            if pcov is not None and np.isfinite(pcov[2, 2]) and pcov[2, 2] >= 0:
                T2echo_err_ns = float(np.sqrt(pcov[2, 2]) / decay**2)
            else:
                T2echo_err_ns = float("nan")
            if N > 3 and a != 0:
                y_pred = decay_exp(t, a, off, decay)
                chi2 = float(np.sum((y - y_pred) ** 2) / ((N - 3) * a**2))
            else:
                chi2 = float("inf")
            success = bool(chi2 <= 2.0)
        else:
            # decay >= 0 means the trace grew: a failed echo, not a long T2.
            T2echo_ns = float("nan")
            T2echo_err_ns = float("nan")
            chi2 = float("nan")
            success = False

        fit_results[q] = Fock1T2EchoFit(
            T2echo_ns=T2echo_ns,
            T2echo_err_ns=T2echo_err_ns,
            contrast=float(abs(a)),
            success=success,
            chi2=chi2,
        )

    fit_param_names = ["a", "offset", "decay"]
    qubit_coords = list(fit_data.keys())
    fit_array = np.array([[fit_data[q][p] for p in fit_param_names] for q in qubit_coords])
    fit_da = xr.DataArray(
        fit_array,
        dims=["qubit", "fit_vals"],
        coords={"qubit": qubit_coords, "fit_vals": fit_param_names},
    )
    ds_fit = xr.merge([ds, fit_da.rename("fit")])

    return ds_fit, fit_results
