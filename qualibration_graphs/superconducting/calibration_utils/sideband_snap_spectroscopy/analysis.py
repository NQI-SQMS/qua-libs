# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the gaussian sideband SNAP tone spectroscopy.

What is measured
----------------
The shot prepares |f,k>, plays ONE gaussian SNAP tone detuned by ``f`` from the
rung's ladder line, then maps back with an ef pi and reads out.  On resonance the
tone transfers |f,k> -> |g,k+1>, the ef pi finds nothing to move and the readout
sees |g>; off resonance the population stays in |f,k> and the ef pi maps it to
|e>.  So the trace is a **dip to ~0 on a baseline of ~1**, and its centre is the
tone's line.

Why that line is not the ladder line
------------------------------------
The SNAP tone carries the same pulse area as the ladder pi in a different
envelope, so it drives harder and AC-Stark-shifts its own transition.  The shift
is a level repulsion, hence negative, and scales as the square of the amplitude.
That offset -- ``snap_detuning_hz`` -- is what this node writes.

Fitting
-------
The dip is fitted as a *peak* of ``1 - y``, seeded on the deepest point.  This is
not cosmetic: a free-sign gaussian seeded by its own heuristic can settle on a
bump in the baseline and report that bump's centre with a confident error bar.
Seeding on the extremum and fixing the sign removes that failure mode.

Two gates then decide whether the result may be written:

* the fitted depth must exceed ``min_depth_sigma`` times the residual scatter --
  a flat trace has no centre to report;
* the dip must be *bounded* inside the scan, i.e. the trace must come back up on
  both sides of the fitted centre.  An unbounded fit is a plateau or a dip cut by
  the edge of the scan, and its centre is an extrapolation.

Provisional results
-------------------
When the rung's ``snap_amplitude`` is still the equal-area seed rather than a
measured pi (node 24), the pull measured here is a pull *at the wrong amplitude*.
It is still written -- node 24 needs a line to sit on -- but flagged provisional,
and the recommended order is 23 -> 24 -> 23 -> 25.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction


#: Conversion from a gaussian's 1-sigma width to its half width at half maximum.
HWHM_PER_SIGMA = float(np.sqrt(2 * np.log(2)))


@dataclass
class SnapSpectroscopyFit:
    """Per-amplitude result: where the gaussian SNAP tone's line sits."""

    amplitude_scale: float
    """Tone amplitude as a multiple of the stored ``snap_amplitude``."""
    transition_key: str
    """Sideband transition the tone was played on, e.g. "f0g1"."""
    rung: int
    """Transition index k (QuAM fock_level convention: 0 = f0g1)."""
    detuning_hz: float
    """Fitted dip centre [Hz], relative to the rung's ladder ``RF_frequency``.
    This is the quantity written to ``snap_detuning_hz`` for the 1.0 row."""
    detuning_error_hz: float
    """1-sigma uncertainty on ``detuning_hz``."""
    depth: float
    """Fitted dip depth, in units of the measured signal (0..1 for a population)."""
    hwhm_hz: float
    """Fitted half width at half maximum [Hz]."""
    residual_rms: float
    """RMS of the fit residual, the scale the depth is judged against."""
    baseline: float = np.nan
    """Fitted baseline, i.e. P(e) far from resonance.  Should be near 1."""
    bounded: bool = False
    """True when the trace comes back up on both sides of the fitted centre."""
    provisional: bool = False
    """True when the tone amplitude was still a seed rather than a measured pi."""
    success: bool = False
    """True when every sanity gate passed and the result may be written."""
    failure_reason: Optional[str] = None


def even_integer_sweep(centre_hz: float, span_hz: float, num_points: int) -> np.ndarray:
    """A frequency sweep of exactly even integer spacing, centred on ``centre_hz``.

    ``update_frequency`` takes integer Hz, and ``qualang_tools.loops.from_array``
    refuses an array whose spacing is not perfectly even.  Rounding a float
    ``linspace`` to integers does not survive that check: a 102 kHz span over 81
    points gives a 1.278 kHz step, and the rounded array alternates between 1 and
    2 kHz.  Building from an integer step instead is even by construction.

    The realised span is ``step * (num_points - 1)``, which can differ from
    ``span_hz`` by up to one step -- the price of integer spacing, and far
    cheaper than the alternative.

    Args:
        centre_hz:  Centre of the sweep [Hz].
        span_hz:    Requested full width [Hz].
        num_points: Number of points (at least 2).

    Returns:
        An integer ``np.ndarray`` of length ``num_points``.
    """
    num_points = max(int(num_points), 2)
    step = max(int(round(float(span_hz) / (num_points - 1))), 1)
    start = int(round(float(centre_hz) - step * (num_points - 1) / 2))
    return start + step * np.arange(num_points, dtype=int)


def wrap_hz(x):
    """Identity placeholder kept for symmetry with the phase nodes' ``wrap_to_pi``.

    Frequencies do not wrap; this exists so a reader looking for the usual
    normalisation helper finds an explicit statement that there is none.
    """
    return x


def fit_gaussian_peak(x: np.ndarray, y: np.ndarray, hwhm_guess: float) -> dict:
    """Fit ``y = baseline + amplitude * exp(-0.5 ((x - centre)/sigma)^2)``.

    Seeded on the maximum of ``y`` and with the amplitude held positive, so the
    fit cannot wander onto a different feature and report its centre.  The caller
    passes ``1 - signal`` for a dip.

    Args:
        x:          Sweep axis (detuning [Hz]).
        y:          Signal, already oriented so the feature is a *peak*.
        hwhm_guess: Expected half width at half maximum, used to seed sigma.

    Returns:
        dict with centre, centre_error, amplitude, sigma, baseline, residual_rms,
        model (the fitted curve on ``x``) and success.
    """
    from scipy.optimize import curve_fit

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    bad = dict(
        centre=np.nan, centre_error=np.nan, amplitude=np.nan, sigma=np.nan,
        baseline=np.nan, residual_rms=np.nan, model=np.full_like(x, np.nan),
        success=False,
    )

    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 4:
        return bad
    xf, yf = x[finite], y[finite]

    def model(xx, centre, amplitude, sigma, baseline):
        return baseline + amplitude * np.exp(-0.5 * ((xx - centre) / sigma) ** 2)

    i_max = int(np.argmax(yf))
    p0 = [
        float(xf[i_max]),
        float(np.max(yf) - np.median(yf)),
        float(max(hwhm_guess, 1.0) / HWHM_PER_SIGMA),
        float(np.median(yf)),
    ]
    try:
        popt, pcov = curve_fit(
            model, xf, yf, p0=p0, maxfev=20000,
            # amplitude >= 0 keeps this a peak fit; sigma > 0 keeps it a gaussian.
            bounds=([xf.min() - abs(xf.ptp()), 0.0, 1e-9, -np.inf],
                    [xf.max() + abs(xf.ptp()), np.inf, np.inf, np.inf]),
        )
    except (RuntimeError, ValueError):
        return bad

    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else np.full(4, np.nan)
    resid = yf - model(xf, *popt)
    return dict(
        centre=float(popt[0]),
        centre_error=float(perr[0]),
        amplitude=float(popt[1]),
        sigma=float(abs(popt[2])),
        baseline=float(popt[3]),
        residual_rms=float(np.sqrt(np.mean(resid**2))),
        model=model(x, *popt),
        success=True,
    )


def lobe_bounded(x: np.ndarray, y: np.ndarray, centre: float, frac: float = 0.25) -> bool:
    """True when ``y`` falls back by ``frac`` of its range on BOTH sides of ``centre``.

    A fit whose feature runs off the edge of the scan has a centre that is an
    extrapolation, not a measurement.  Requiring the trace to come back down on
    both sides is the cheapest way to catch that, and it also catches a plateau.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 4:
        return False
    x, y = x[finite], y[finite]

    if not (x.min() <= centre <= x.max()):
        return False
    span = float(np.max(y) - np.min(y))
    if span <= 0:
        return False
    threshold = float(np.max(y)) - frac * span
    left, right = y[x < centre], y[x > centre]
    if left.size == 0 or right.size == 0:
        return False
    return bool(np.min(left) < threshold and np.min(right) < threshold)


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])
    return ds


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, Dict[str, SnapSpectroscopyFit]]]:
    """Fit the dip at every amplitude scale.

    Returns:
        ``(ds_fit, fit_results)`` where ``fit_results`` maps qubit name to a dict
        of ``str(amplitude_scale)`` -> :class:`SnapSpectroscopyFit`.
    """
    p = node.parameters
    signal = ds.state if p.use_state_discrimination else ds.I
    detunings = np.asarray(ds.detuning_hz.values, dtype=float)
    scales = [float(a) for a in ds.amplitude_scale.values]

    rung = int(p.rung)
    transition_key = f"f{rung}g{rung + 1}"
    hwhm_guess = float(node.namespace.get("expected_hwhm_hz", 500e3))
    provisional = bool(node.namespace.get("amplitude_is_seed", False))

    fit_results: Dict[str, Dict[str, SnapSpectroscopyFit]] = {}
    dims = ("qubit", "amplitude_scale", "detuning_hz")
    model_arr = np.full((ds.sizes["qubit"], len(scales), len(detunings)), np.nan)

    for qi, q_name in enumerate(ds.qubit.values):
        per_scale: Dict[str, SnapSpectroscopyFit] = {}

        for ai, scale in enumerate(scales):
            y = np.asarray(
                signal.sel(qubit=q_name, amplitude_scale=scale).values, dtype=float
            )
            # The dip is fitted as a peak of -y (see the module docstring).  Negating
            # rather than taking 1 - y keeps this correct for a raw I quadrature as
            # well as for a population: the fit carries a free baseline, so only the
            # orientation matters, and -y is the orientation-only transform.
            dip = -y
            fit = fit_gaussian_peak(detunings, dip, hwhm_guess)

            res = SnapSpectroscopyFit(
                amplitude_scale=scale,
                transition_key=transition_key,
                rung=rung,
                detuning_hz=fit["centre"],
                detuning_error_hz=fit["centre_error"],
                depth=fit["amplitude"],
                hwhm_hz=fit["sigma"] * HWHM_PER_SIGMA,
                residual_rms=fit["residual_rms"],
                baseline=-fit["baseline"] if np.isfinite(fit["baseline"]) else np.nan,
                provisional=provisional,
            )

            if not fit["success"]:
                res.failure_reason = "the dip fit did not converge"
            else:
                # Back to the measured orientation, for plotting over the data.
                model_arr[qi, ai, :] = -fit["model"]
                res.bounded = lobe_bounded(detunings, dip, fit["centre"])
                res.baseline = -fit["baseline"]
                res.success, res.failure_reason = _gate(res, detunings, p)

            per_scale[str(scale)] = res

        fit_results[q_name] = per_scale

    ds_fit = ds.assign({"fit_model": (dims, model_arr)})
    return ds_fit, fit_results


def _gate(res: SnapSpectroscopyFit, detunings: np.ndarray, p) -> Tuple[bool, Optional[str]]:
    """Apply the sanity gates, returning ``(success, failure_reason)``."""
    if not np.isfinite(res.detuning_hz):
        return False, "the fitted centre is not finite"
    if res.depth <= p.min_depth_sigma * res.residual_rms:
        return False, (
            f"no dip resolved: depth {res.depth:.3f} is below "
            f"{p.min_depth_sigma:g} x the residual scatter {res.residual_rms:.3f}. "
            f"The line may be outside the scan, or the tone amplitude far from a pi."
        )
    if not res.bounded:
        return False, (
            "the dip is not bounded inside the scan -- a plateau, or a dip cut by "
            "the edge. Re-centre with frequency_center_hz or widen the span."
        )
    if not np.isfinite(res.detuning_error_hz) or res.detuning_error_hz > p.max_center_error_hz:
        return False, (
            f"centre uncertainty {res.detuning_error_hz:.0f} Hz exceeds the "
            f"{p.max_center_error_hz:.0f} Hz limit -- average for longer"
        )
    half_span = 0.5 * float(np.ptp(detunings))
    centre_of_scan = float(np.mean(detunings))
    if abs(res.detuning_hz - centre_of_scan) > half_span:
        return False, "the fitted centre falls outside the scan"
    return True, None


def stark_walk_slope(fit_results: Dict[str, SnapSpectroscopyFit]) -> Optional[Tuple[float, float]]:
    """Fit the self-Stark walk: dip centre against the square of the amplitude.

    The tone's own Stark shift goes as the drive power, so a series over several
    amplitude scales should be a straight line in ``scale**2``.  Returns
    ``(slope_hz_per_unit_scale_squared, intercept_hz)``, or None when fewer than
    two scales succeeded.
    """
    usable = [r for r in fit_results.values() if r.success]
    if len(usable) < 2:
        return None
    a2 = np.array([r.amplitude_scale**2 for r in usable], dtype=float)
    centres = np.array([r.detuning_hz for r in usable], dtype=float)
    slope, intercept = np.polyfit(a2, centres, 1)
    return float(slope), float(intercept)


def log_fitted_results(
    fit_results: Dict[str, Dict[str, SnapSpectroscopyFit]],
    log_callable=None,
) -> None:
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info

    for q_name, per_scale in fit_results.items():
        for key, res in per_scale.items():
            status = "" if res.success else f"   REFUSED: {res.failure_reason}"
            log_callable(
                f"[{q_name}] {res.transition_key} amp x{res.amplitude_scale:g}: "
                f"line {res.detuning_hz / 1e3:+.1f} +/- {res.detuning_error_hz / 1e3:.1f} kHz "
                f"from the ladder line, depth {res.depth:.3f}, "
                f"HWHM {res.hwhm_hz / 1e3:.0f} kHz{status}"
            )
        walk = stark_walk_slope(per_scale)
        if walk is not None:
            slope, intercept = walk
            log_callable(
                f"[{q_name}] self-Stark walk: {slope / 1e3:+.1f} kHz per unit "
                f"amplitude_scale^2 (line at zero drive {intercept / 1e3:+.1f} kHz)"
            )
