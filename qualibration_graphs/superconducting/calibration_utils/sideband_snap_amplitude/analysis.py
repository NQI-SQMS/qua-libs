# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the gaussian sideband SNAP tone amplitude calibration.

What is measured
----------------
The shot prepares |f,k>, plays ``n_pi`` gaussian SNAP tones back to back at the
rung's stored SNAP line with the amplitude scaled, then maps back with an ef pi
and reads out.  Transfer out of |f,k> is ``baseline - P(e)``, where the baseline
is the lowest-amplitude point (no transfer).

Fitting
-------
The transfer of a saturating tone follows

    P = offset + A sin^2(n_pi * pi/2 * a / a_pi)

**pinned to zero transfer at zero amplitude**: there is no free phase and no
free frequency.  That matters, because the obvious alternative -- a parabola
across the dip -- is biased whenever the dip bottoms out, and a saturating tone's
dip does bottom out.

``a_pi`` is seeded by a *grid* rather than a single guess.  At fixed ``a_pi`` the
model is linear in ``(offset, A)``, so each candidate costs one least-squares
solve and the grid is cheap.  A single seed locks onto a wrong-period alias as
soon as ``n_pi > 1``: on injected truth, an ``n_pi = 3`` trace with a true pi of
1.03 came back as 0.78.

Fit window
----------
For ``n_pi > 1`` only the lobe around ``a_pi`` is fitted, ``(1 - 1/n_pi,
1 + 1/n_pi)``.  Away from that lobe the tone's own Stark shift (which goes as
the square of the amplitude) walks the line off the tone, the low-amplitude
fringes come out shallower than the model expects, and a constant-contrast sin^2
fitted over the whole axis misfits.

Gates
-----
* **flat**: the model swing must exceed twice the residual scatter.  A flat trace
  has no fringe to fit, and usually means the line is wrong (node 23) rather than
  the amplitude.
* **reduced chi-squared** against binomial errors, above ``chi2_max``: a sin^2
  that does not describe the trace is a detuned line, not an amplitude.  The RMS
  residual hides this; the chi-squared does not.
* **a_pi inside the fitted window**: otherwise the answer is an extrapolation.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction


@dataclass
class SnapAmplitudeFit:
    """Per-qubit result: the gaussian SNAP tone's pi amplitude."""

    transition_key: str
    """Sideband transition the tone was played on, e.g. "f0g1"."""
    rung: int
    """Transition index k (QuAM fock_level convention: 0 = f0g1)."""
    n_pi: int
    """Number of tones played back to back."""
    a_pi: float
    """Fitted amplitude scale at which one tone is a pi, relative to the stored
    ``snap_amplitude``.  A value near 1.0 means the stored amplitude was right."""
    a_pi_error: float
    """1-sigma uncertainty on ``a_pi``."""
    stored_amplitude_v: float
    """The ``snap_amplitude`` [V] the sweep was referenced to."""
    new_amplitude_v: float
    """``stored_amplitude_v * a_pi`` [V]: what gets written on success."""
    amplitude_source: str
    """"measured" or "seed": what the stored amplitude was before this run."""
    chi2_dof: float
    """Reduced chi-squared of the fit against binomial errors."""
    contrast: float
    """Peak-to-peak swing of the fitted model, in units of the measured signal."""
    residual_rms: float
    fit_window: Tuple[float, float] = (0.0, np.inf)
    """The amplitude-scale range actually fitted."""
    argmin_amplitude: float = np.nan
    """Amplitude of the deepest measured point inside the window.  For odd
    ``n_pi`` this IS a_pi, so it is a model-free cross-check on the fit."""
    flat: bool = False
    """True when the model swing is under twice the residual scatter."""
    exceeds_ceiling: bool = False
    """True when ``new_amplitude_v`` would exceed the converter ceiling."""
    success: bool = False
    """True when every sanity gate passed and the result may be written."""
    failure_reason: Optional[str] = None


def fit_transfer_curve(
    amplitude_scales: np.ndarray, transfer: np.ndarray, n_pi: int = 1
) -> dict:
    """Fit ``offset + A sin^2(n_pi * pi/2 * a / a_pi)``, pinned to zero at a = 0.

    Args:
        amplitude_scales: Amplitude axis.
        transfer:         Transfer out of |f,k>, i.e. ``baseline - P(e)``.
        n_pi:             Number of tones per shot.

    Returns:
        dict with a_pi, a_pi_error, offset, amplitude, model (on the input axis),
        residual_rms, flat and success.
    """
    from scipy.optimize import curve_fit

    a = np.asarray(amplitude_scales, dtype=float)
    y = np.asarray(transfer, dtype=float)
    bad = dict(
        a_pi=np.nan, a_pi_error=np.nan, offset=np.nan, amplitude=np.nan,
        model=np.full_like(a, np.nan), residual_rms=np.nan, flat=True, success=False,
    )

    finite = np.isfinite(a) & np.isfinite(y)
    if finite.sum() < 4:
        return bad
    af, yf = a[finite], y[finite]

    def model(x, a_pi, offset, amplitude):
        return offset + amplitude * np.sin(n_pi * 0.5 * np.pi * x / a_pi) ** 2

    # Grid seed: at fixed a_pi the model is linear in (offset, amplitude), so each
    # candidate is one lstsq.  See the module docstring on why a single seed fails.
    best = None
    lo = 0.3 * af[min(1, af.size - 1)]
    for candidate in np.linspace(max(lo, 1e-6), 2.5 * af[-1], 600):
        design = np.column_stack(
            [np.ones_like(af), np.sin(n_pi * 0.5 * np.pi * af / candidate) ** 2]
        )
        coef, *_ = np.linalg.lstsq(design, yf, rcond=None)
        sse = float(np.sum((design @ coef - yf) ** 2))
        if coef[1] > 0 and (best is None or sse < best[0]):
            best = (sse, candidate, coef)

    if best is not None:
        p0 = [best[1], float(best[2][0]), float(best[2][1])]
    else:
        span = float(np.max(yf) - np.min(yf))
        p0 = [
            float(af[np.argmax(yf)]) if n_pi == 1 else float(np.median(af)),
            float(np.min(yf)),
            span,
        ]

    try:
        popt, pcov = curve_fit(model, af, yf, p0=p0, maxfev=20000)
    except (RuntimeError, ValueError):
        return bad

    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else np.full(3, np.nan)
    fitted = model(af, *popt)
    resid = yf - fitted
    rms = float(np.sqrt(np.mean(resid**2)))
    ptp = float(np.ptp(fitted))

    return dict(
        a_pi=float(abs(popt[0])),
        a_pi_error=float(perr[0]),
        offset=float(popt[1]),
        amplitude=float(popt[2]),
        model=model(a, *popt),
        residual_rms=rms,
        contrast=ptp,
        flat=bool(ptp < 2 * rms),
        success=True,
    )


def reduced_chi2(
    transfer: np.ndarray, fitted: np.ndarray, population: np.ndarray, n_shots: int
) -> float:
    """Reduced chi-squared of a transfer fit against binomial errors.

    The RMS residual hides a misfit that the error bars make obvious, which is why
    this is gated separately.  Three free parameters, hence ``n - 3`` degrees of
    freedom.
    """
    p = np.clip(np.asarray(population, dtype=float), 0.0, 1.0)
    err = np.sqrt(np.maximum(p * (1 - p), 1e-4) / max(int(n_shots), 1))
    resid = (np.asarray(transfer, float) - np.asarray(fitted, float)) / err
    return float(np.sum(resid**2) / max(transfer.size - 3, 1))


def fit_window_for(n_pi: int) -> Tuple[float, float]:
    """The amplitude range worth fitting for ``n_pi`` tones.

    One tone: the whole axis.  More than one: only the lobe around a_pi, because
    the tone's self-Stark walk makes the far fringes shallower than a
    constant-contrast sin^2 expects.
    """
    if int(n_pi) <= 1:
        return (0.0, np.inf)
    return (1.0 - 1.0 / n_pi, 1.0 + 1.0 / n_pi)


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])
    return ds


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, SnapAmplitudeFit]]:
    """Fit the amplitude Rabi and extract the pi amplitude.

    Returns:
        ``(ds_fit, fit_results)`` where ``fit_results`` maps qubit name to a
        :class:`SnapAmplitudeFit`.
    """
    p = node.parameters
    signal = ds.state if p.use_state_discrimination else ds.I
    scales = np.asarray(ds.amplitude_scale.values, dtype=float)
    n_pi = int(p.n_pi)
    window = fit_window_for(n_pi)

    rung = int(p.rung)
    transition_key = f"f{rung}g{rung + 1}"
    stored_v = float(node.namespace.get("stored_amplitude_v", np.nan))
    amplitude_source = str(node.namespace.get("amplitude_source", "unknown"))
    ceiling = float(node.namespace.get("amplitude_ceiling_v", 0.5))

    fit_results: Dict[str, SnapAmplitudeFit] = {}
    model_arr = np.full((ds.sizes["qubit"], len(scales)), np.nan)

    for qi, q_name in enumerate(ds.qubit.values):
        y = np.asarray(signal.sel(qubit=q_name).values, dtype=float)
        # Transfer is referenced to the lowest-amplitude point, where the tone
        # does nothing.
        baseline = float(y[0])
        transfer = baseline - y

        in_window = (scales >= window[0]) & (scales <= window[1])
        fit = fit_transfer_curve(scales[in_window], transfer[in_window], n_pi=n_pi)

        res = SnapAmplitudeFit(
            transition_key=transition_key,
            rung=rung,
            n_pi=n_pi,
            a_pi=fit["a_pi"],
            a_pi_error=fit["a_pi_error"],
            stored_amplitude_v=stored_v,
            new_amplitude_v=stored_v * fit["a_pi"],
            amplitude_source=amplitude_source,
            chi2_dof=np.nan,
            contrast=fit.get("contrast", np.nan),
            residual_rms=fit["residual_rms"],
            fit_window=window,
            flat=bool(fit["flat"]),
        )

        if not fit["success"]:
            res.failure_reason = "the sin^2 transfer fit did not converge"
        else:
            model_arr[qi, in_window] = fit["model"]
            res.chi2_dof = reduced_chi2(
                transfer[in_window],
                fit["model"],
                y[in_window],
                int(node.namespace.get("n_shots_done", p.num_shots)),
            )
            res.argmin_amplitude = float(scales[in_window][np.argmin(y[in_window])])
            res.exceeds_ceiling = bool(
                np.isfinite(res.new_amplitude_v) and res.new_amplitude_v > ceiling
            )
            res.success, res.failure_reason = _gate(res, scales[in_window], p, ceiling)

        fit_results[str(q_name)] = res

    ds_fit = ds.assign({"fit_model": (("qubit", "amplitude_scale"), model_arr)})
    return ds_fit, fit_results


def _gate(
    res: SnapAmplitudeFit, fitted_scales: np.ndarray, p, ceiling: float
) -> Tuple[bool, Optional[str]]:
    """Apply the sanity gates, returning ``(success, failure_reason)``."""
    if not np.isfinite(res.a_pi):
        return False, "the fitted a_pi is not finite"
    if res.flat:
        return False, (
            "the trace is FLAT (model swing below twice the residual scatter): there "
            "is no transfer to fit. Usually a wrong line -- run node 23 -- or a wrong "
            "readout threshold, not a wrong amplitude."
        )
    if not (fitted_scales[0] < res.a_pi < fitted_scales[-1]):
        return False, (
            f"a_pi = {res.a_pi:.4f} falls outside the fitted window "
            f"[{fitted_scales[0]:.3f}, {fitted_scales[-1]:.3f}] -- the answer would be "
            f"an extrapolation. Widen the sweep, or drop n_pi to 1."
        )
    if np.isfinite(res.chi2_dof) and res.chi2_dof > p.chi2_max:
        return False, (
            f"reduced chi2 {res.chi2_dof:.1f} exceeds {p.chi2_max:g}: sin^2 does not "
            f"describe this trace. That is a detuned line (nodes 23 / 25), not an "
            f"amplitude."
        )
    if res.exceeds_ceiling:
        return False, (
            f"the fitted pi needs {res.new_amplitude_v:.4f} V, above the "
            f"{ceiling:.3f} V converter ceiling. The tone is too short to reach a pi "
            f"on this rung -- lengthen it (snap_length_ns) and re-run nodes 23 / 24."
        )
    return True, None


def log_fitted_results(
    fit_results: Dict[str, SnapAmplitudeFit], log_callable=None
) -> None:
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info

    for q_name, res in fit_results.items():
        status = "" if res.success else f"   REFUSED: {res.failure_reason}"
        log_callable(
            f"[{q_name}] {res.transition_key} ({res.n_pi} tone(s)): "
            f"a_pi = {res.a_pi:.4f} +/- {res.a_pi_error:.4f} "
            f"(argmin cross-check {res.argmin_amplitude:.3f}), "
            f"chi2/dof {res.chi2_dof:.1f}  ->  pi amplitude "
            f"{res.new_amplitude_v:.6f} V (stored {res.stored_amplitude_v:.6f} V "
            f"[{res.amplitude_source}]){status}"
        )
