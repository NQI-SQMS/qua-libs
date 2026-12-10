# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the Q-switch pump amplitude sweep (node 29).

The pump turns on a beam-splitter coupling ``g_bs`` between the storage mode and the
readout resonator, and ``g_bs`` is linear in the pump amplitude.  The engineered decay
rate is therefore **quadratic**:

    Gamma_qs(A) = k A^2,      k = Gamma_qs at A = 1

so at a fixed pump duration ``t`` the drained probability follows

    P0(A) = P0_inf * (1 - exp(-k A^2 t)).

That is the model fitted here.  Two numbers come out of it: ``k``, the rate per unit
amplitude squared, which is the pump's coupling efficiency and the thing to compare
between cooldowns; and ``P0_inf``, the ceiling, which is the readout and thermal floor
rather than anything about the pump.

Choosing the operating amplitude.  Not the maximum available: past the knee of this curve
extra pump power buys no measurable rate and costs Stark shift on both the qubit and the
cavity, transmon heating, and spurious conversion to other modes.  The node therefore
picks the *smallest* amplitude that reaches ``target_P0`` and stays there, applies a small
margin so drift does not drop it below target, and clamps the result to the largest
amplitude actually swept.

The failure this node exists to catch.  If ``P0`` **turns over** -- rises, peaks, then
falls -- the pump is doing something other than draining the cavity.  Two causes, and
they are distinguishable: the waveform is clipping at the converter ceiling (check
``amplitude_scale_max`` against what the channel can play, which the node validates at
build time), or the pump is heating the transmon (re-run with ``final_qubit_reset=True``
and see whether the turnover goes away).  Either way the operating point is taken at the
peak rather than beyond it, and the turnover is reported.

State update:
    pair.q_switch.amplitude_scale -> chosen operating amplitude_scale
"""
import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction
from calibration_utils.cavity_q_switch_common import first_sustained_crossing, p0_is_direct


@dataclass
class FitParameters:
    """Fit results for one qubit's Q-switch amplitude sweep."""

    amplitude_scale: float
    """Chosen operating ``amplitude_scale``, after the margin and the clamp.  This is what
    gets written to ``pair.q_switch.amplitude_scale``."""

    amplitude_at_target: float
    """Smallest swept amplitude whose P(0) reaches ``target_P0`` and stays there.  NaN when
    the target is never reached, in which case the operating point falls back to the peak."""

    amplitude_at_peak: float
    """Amplitude at which the measured P(0) is largest."""

    P0_max: float
    """Largest measured P(0) over the sweep."""

    rate_coefficient_hz: float
    """Fitted ``k`` [s^-1]: the engineered decay rate ``Gamma_qs`` at
    ``amplitude_scale = 1``.  The pump's coupling efficiency, and the number to compare
    across cooldowns or between modes."""

    rate_at_operating_hz: float
    """``k * amplitude_scale^2`` [s^-1] -- the rate expected at the chosen operating point.
    Node 30 measures this directly; the two agreeing is the end-to-end check that the
    quadratic model holds."""

    P0_inf: float
    """Fitted ceiling of the drained probability -- the readout and thermal floor, not a
    property of the pump.  A value well below 1 means the probe or the transmon reset is
    the limitation, not the Q-switch."""

    turnover: bool
    """True when P(0) falls significantly beyond its peak: the pump is clipping or heating
    the transmon.  See the module docstring for how to tell those apart."""

    success: bool
    """True when the sweep had usable contrast and an operating amplitude was chosen."""

    fit_ok: bool = False
    """True when the quadratic-exponential fit itself converged.  The operating point can
    still be chosen from the threshold crossing when this is False, so a failed fit
    degrades the diagnostics rather than the calibration."""


def p0_model(amplitude, P0_inf, k_t):
    """``P0(A) = P0_inf (1 - exp(-k_t A^2))`` with ``k_t = k * t`` dimensionless."""
    return P0_inf * (1.0 - np.exp(-k_t * np.asarray(amplitude, float) ** 2))


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        status = "SUCCESS" if res["success"] else "FAIL"
        at_target = res["amplitude_at_target"]
        target_str = f"{at_target:.3f}" if np.isfinite(at_target) else "never reached"
        lines = [
            f"Results for qubit {q}: {status}",
            f"\toperating amplitude_scale = {res['amplitude_scale']:.3f} "
            f"(target crossing at {target_str}, peak at {res['amplitude_at_peak']:.3f})",
            f"\tP(0) max = {res['P0_max']:.4f} | fitted ceiling P0_inf = {res['P0_inf']:.4f}",
        ]
        if res["fit_ok"]:
            lines.append(
                f"\trate coefficient k = {res['rate_coefficient_hz'] * 1e-3:.2f} kHz "
                f"at amplitude_scale = 1 -> "
                f"{res['rate_at_operating_hz'] * 1e-3:.2f} kHz at the operating point "
                f"(1/e time {1e6 / max(res['rate_at_operating_hz'], 1e-12):.1f} us)"
            )
        else:
            lines.append(
                "\tquadratic-exponential fit did not converge; the operating amplitude "
                "comes from the threshold crossing alone and no rate is reported"
            )
        if res["turnover"]:
            lines.append(
                "\tWARNING P(0) turns over past its peak - the pump is clipping or "
                "heating the transmon. Check amplitude_scale_max against the channel "
                "ceiling, and re-run with final_qubit_reset=True to tell them apart."
            )
        log_callable("\n".join(lines))


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Add ``P0`` to the dataset."""
    qubits = node.namespace["qubits"]
    use_state = node.parameters.use_state_discrimination

    if not use_state:
        ds = convert_IQ_to_V(ds, qubits)
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, qubits)

    var = "state" if use_state else "I"
    if var in ds.data_vars:
        ds["P0"] = ds[var] if p0_is_direct(node.parameters) else (1.0 - ds[var])
    return ds


def _detect_turnover(amps: np.ndarray, y: np.ndarray, i_peak: int) -> bool:
    """True when the curve from the peak onwards is significantly *falling*.

    Tested by fitting a straight line to the tail and asking whether its total decline
    across the tail is large compared with the scatter about that line.  Both halves of
    that matter:

    * the *slope* rather than the drop from the peak, because the peak is by construction
      the largest point and so is biased upwards by noise -- comparing against it alone
      reports a turnover on any flat plateau;
    * the residuals *about the fitted line* rather than the spread of the tail values,
      because a tail that falls steadily has a large spread purely from its slope, which
      would mask exactly the decline being looked for.

    A peak within three points of the end of the sweep leaves too little tail to fit, and
    returns False: a turnover that may be there has not been measured.
    """
    if i_peak >= len(y) - 3:
        return False
    x = np.asarray(amps[i_peak:], float)
    yy = np.asarray(y[i_peak:], float)
    good = np.isfinite(x) & np.isfinite(yy)
    x, yy = x[good], yy[good]
    if x.size < 4:
        return False

    slope, intercept = np.polyfit(x, yy, 1)
    decline = float(-slope * (x[-1] - x[0]))  # positive when the tail falls
    rms = float(np.sqrt(np.mean((yy - (slope * x + intercept)) ** 2)))
    return decline > max(3.0 * rms, 0.02)


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, FitParameters]]:
    """Fit ``P0(A)`` and choose the operating pump amplitude for every qubit."""
    params = node.parameters
    duration_s = params.q_switch_duration_ns * 1e-9
    target = params.target_P0
    margin = params.amplitude_margin

    signal = "P0" if "P0" in ds.data_vars else ("state" if "state" in ds.data_vars else "I")

    fit_results = {}
    for q in ds.qubit.values:
        ds_q = ds.sel(qubit=q)
        amps = ds_q.amplitude_scale.values.astype(float)
        y = ds_q[signal].values.astype(float)

        i_peak = int(np.nanargmax(y)) if np.isfinite(y).any() else 0
        P0_max = float(y[i_peak]) if y.size else float("nan")
        a_peak = float(amps[i_peak]) if amps.size else float("nan")
        turnover = _detect_turnover(amps, y, i_peak)

        contrast = float(np.nanmax(y) - np.nanmin(y)) if y.size else 0.0
        if not np.isfinite(contrast) or contrast < params.min_contrast:
            fit_results[q] = FitParameters(
                amplitude_scale=float("nan"),
                amplitude_at_target=float("nan"),
                amplitude_at_peak=a_peak,
                P0_max=P0_max,
                rate_coefficient_hz=float("nan"),
                rate_at_operating_hz=float("nan"),
                P0_inf=float("nan"),
                turnover=turnover,
                success=False,
            )
            continue

        # ---- Operating point from the data, not from the fit --------------------
        # The threshold crossing is what the protocol asks for and it survives a floor
        # that the model does not describe, so it leads; the fit only adds the rate.
        a_target = first_sustained_crossing(amps, y, target)
        a_chosen = a_target if np.isfinite(a_target) else a_peak
        a_chosen = float(min(a_chosen * margin, float(np.max(amps))))

        # ---- Quadratic-exponential fit, for the rate ----------------------------
        # Fit only up to the peak: beyond a turnover the model does not apply, and
        # including that tail drags the ceiling down and the rate up.
        fit_slice = slice(None, i_peak + 1) if turnover else slice(None)
        x_fit = amps[fit_slice]
        y_fit = y[fit_slice]
        k_t = float("nan")
        P0_inf = float("nan")
        fit_ok = False
        if x_fit.size >= 3:
            try:
                popt, _ = curve_fit(
                    p0_model,
                    x_fit,
                    y_fit,
                    p0=[max(P0_max, 1e-3), 1.0 / max(np.median(x_fit) ** 2, 1e-12)],
                    bounds=([0.0, 0.0], [1.5, np.inf]),
                    maxfev=5000,
                )
                P0_inf, k_t = (float(v) for v in popt)
                fit_ok = np.isfinite(P0_inf) and np.isfinite(k_t) and k_t > 0
            except Exception:
                fit_ok = False

        k_hz = k_t / duration_s if fit_ok else float("nan")
        rate_at_op = k_hz * a_chosen**2 if fit_ok else float("nan")

        fit_results[q] = FitParameters(
            amplitude_scale=a_chosen,
            amplitude_at_target=a_target,
            amplitude_at_peak=a_peak,
            P0_max=P0_max,
            rate_coefficient_hz=k_hz,
            rate_at_operating_hz=rate_at_op,
            P0_inf=P0_inf,
            turnover=turnover,
            success=bool(np.isfinite(a_chosen)),
            fit_ok=fit_ok,
        )

    return ds, fit_results
