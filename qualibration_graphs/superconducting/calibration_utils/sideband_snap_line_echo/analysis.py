# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the gaussian sideband SNAP line echo.

What is measured
----------------
A theta = 0 SNAP layer is pi, flip the drive phase, pi -- a rotary echo.  On
resonance it is exactly the identity, **at any amplitude**; detuned, the two
rotations stop cancelling and population leaks out of |f,k>.  So the shot
prepares |f,k>, plays N identity layers detuned by ``d``, maps back and reads
out: the survival PEAKS at the line, and the lobe narrows as 1/N.

Why this is the line to trust
-----------------------------
Node 23's spectroscopy finds a line that moves with the tone amplitude, because
a single saturating tone pulls its own transition.  The echo's answer does not:
on resonance the pair cancels whatever the amplitude is.  That makes this the
line a SNAP sequence should actually be played at, and node 23 the first
estimate that gets it into range.

Two traps, both real
--------------------
*Side lobes.*  More layers sharpen the central lobe but also raise side lobes
either side of it.  An N = 4 scan over a span meant for N = 2 has returned a
centre 220 kHz out by fitting a side lobe.  Hence: start wide at N = 2, narrow
at N = 4, and gate the fitted width.

*Flat traces.*  A trace with no lobe still fits a confident centre with a small
error bar.  The gates below -- peak not valley, bounded inside the scan, width
within a factor of the expected 226 kHz / N, model swing over residual, and
enough points across the lobe -- are what refuse it.

The write
---------
The fitted centre is a CORRECTION to the stored line, so the node writes
``snap_detuning_hz += centre``.  A correct centre must then re-measure near zero
on the next pass; an alias comes back at minus what it moved.  A significance
gate (both ``>= write_min_sigma`` sigma and ``>= write_floor_hz``) stops a
sub-significant correction from random-walking the stored value.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction
from calibration_utils.sideband_snap_spectroscopy.analysis import (
    HWHM_PER_SIGMA,
    fit_gaussian_peak,
    lobe_bounded,
)


#: Half width at half maximum [Hz] of the echo lobe at N = 1 for a tone of
#: DEFAULT_SNAP_LENGTH_NS, measured on the reference device.  The lobe narrows as
#: 1/N and as 1/length, which is how :func:`expected_hwhm_hz` extrapolates it.
REFERENCE_HWHM_N1_HZ = 226e3


def expected_hwhm_hz(n_layers: int, tone_length_ns: float, reference_length_ns: float) -> float:
    """Expected echo-lobe HWHM [Hz] for N layers of a tone of this length.

    Scales the reference device's N = 1 number as ``1 / (N * length)``.  Used both
    to seed the fit and to gate its width -- a flat trace fits a lobe about three
    times too wide, which is the failure this catches.
    """
    n_layers = max(int(n_layers), 1)
    return REFERENCE_HWHM_N1_HZ / n_layers * (reference_length_ns / float(tone_length_ns))


def write_significance(
    delta_hz: float, error_hz: float, floor_hz: float, min_sigma: float
) -> Tuple[bool, str]:
    """Decide whether a correction is worth writing, with a human-readable reason.

    Both conditions must hold: the correction must be at least ``min_sigma`` times
    its own uncertainty, and at least ``floor_hz`` in absolute size.  The first
    stops noise being written; the second stops a very well-determined but
    physically irrelevant nudge from churning the state.
    """
    if not np.isfinite(delta_hz) or not np.isfinite(error_hz):
        return False, "the correction or its uncertainty is not finite"
    if abs(delta_hz) < floor_hz:
        return False, (
            f"|{delta_hz / 1e3:+.1f} kHz| is below the {floor_hz / 1e3:.1f} kHz floor "
            f"-- treated as noise"
        )
    if error_hz <= 0:
        return True, f"{delta_hz / 1e3:+.1f} kHz with no uncertainty estimate"
    sigma = abs(delta_hz) / error_hz
    if sigma < min_sigma:
        return False, (
            f"{delta_hz / 1e3:+.1f} +/- {error_hz / 1e3:.1f} kHz is only "
            f"{sigma:.1f} sigma (need {min_sigma:g}) -- writing it would random-walk "
            f"the stored line"
        )
    return True, f"{delta_hz / 1e3:+.1f} +/- {error_hz / 1e3:.1f} kHz, {sigma:.1f} sigma"


@dataclass
class SnapLineEchoFit:
    """Per-qubit result: the correction to the stored SNAP line."""

    transition_key: str
    """Sideband transition the layers were played on, e.g. "f0g1"."""
    rung: int
    """Transition index k (QuAM fock_level convention: 0 = f0g1)."""
    n_layers: int
    """Number of identity layers per shot."""
    correction_hz: float
    """Fitted lobe centre [Hz], relative to the STORED SNAP line.  This is a
    correction, added to ``snap_detuning_hz`` on write."""
    correction_error_hz: float
    """1-sigma uncertainty on ``correction_hz``."""
    stored_detuning_hz: float
    """``snap_detuning_hz`` before this run."""
    new_detuning_hz: float
    """``stored_detuning_hz + correction_hz``: what gets written on success."""
    hwhm_hz: float
    """Fitted lobe half width at half maximum."""
    expected_hwhm_hz: float
    """What that width should be, from ``226 kHz / N`` scaled by tone length."""
    ptp_over_residual: float
    """Fitted model's peak-to-peak swing over the residual scatter."""
    points_across_lobe: float
    """Number of sweep points spanning the fitted lobe's full width."""
    is_peak: bool = False
    """True when the fit found a maximum.  A valley is not the line."""
    bounded: bool = False
    """True when the trace falls away on both sides of the fitted centre."""
    write_allowed: bool = False
    """True when the significance gate passed (or was forced)."""
    write_reason: str = ""
    """Human-readable outcome of the significance gate."""
    success: bool = False
    """True when every fit gate passed.  Writing additionally needs
    ``write_allowed``."""
    failure_reason: Optional[str] = None


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])
    return ds


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, SnapLineEchoFit]]:
    """Fit the echo lobe and turn it into a correction to the stored line."""
    p = node.parameters
    signal = ds.state if p.use_state_discrimination else ds.I
    detunings = np.asarray(ds.detuning_hz.values, dtype=float)
    n_layers = int(p.n_layers)

    rung = int(p.rung)
    transition_key = f"f{rung}g{rung + 1}"
    stored_hz = float(node.namespace.get("stored_detuning_hz", 0.0))
    hwhm_expected = float(node.namespace.get("expected_hwhm_hz", 226e3 / max(n_layers, 1)))

    fit_results: Dict[str, SnapLineEchoFit] = {}
    model_arr = np.full((ds.sizes["qubit"], len(detunings)), np.nan)
    step = float(abs(detunings[1] - detunings[0])) if len(detunings) > 1 else np.nan

    for qi, q_name in enumerate(ds.qubit.values):
        y = np.asarray(signal.sel(qubit=q_name).values, dtype=float)
        # Survival PEAKS at the line, so this is a peak fit directly on y.
        fit = fit_gaussian_peak(detunings, y, hwhm_expected)

        hwhm = fit["sigma"] * HWHM_PER_SIGMA if np.isfinite(fit["sigma"]) else np.nan
        res = SnapLineEchoFit(
            transition_key=transition_key,
            rung=rung,
            n_layers=n_layers,
            correction_hz=fit["centre"],
            correction_error_hz=fit["centre_error"],
            stored_detuning_hz=stored_hz,
            new_detuning_hz=stored_hz + fit["centre"],
            hwhm_hz=hwhm,
            expected_hwhm_hz=hwhm_expected,
            ptp_over_residual=np.nan,
            points_across_lobe=(2 * hwhm / step) if np.isfinite(hwhm) and step else np.nan,
        )

        if not fit["success"]:
            res.failure_reason = "the lobe fit did not converge"
        else:
            model_arr[qi, :] = fit["model"]
            res.is_peak = bool(fit["amplitude"] > 0)
            res.bounded = lobe_bounded(detunings, y, fit["centre"])
            res.ptp_over_residual = float(
                np.ptp(fit["model"]) / max(fit["residual_rms"], 1e-12)
            )
            res.success, res.failure_reason = _gate(res, detunings, p)

        res.write_allowed, res.write_reason = write_significance(
            res.correction_hz, res.correction_error_hz,
            float(p.write_floor_hz), float(p.write_min_sigma),
        )
        if p.force_write and res.success:
            res.write_allowed = True
            res.write_reason += "  (FORCED)"

        fit_results[str(q_name)] = res

    ds_fit = ds.assign({"fit_model": (("qubit", "detuning_hz"), model_arr)})
    return ds_fit, fit_results


def _gate(res: SnapLineEchoFit, detunings: np.ndarray, p) -> Tuple[bool, Optional[str]]:
    """Apply the sanity gates, returning ``(success, failure_reason)``."""
    if not np.isfinite(res.correction_hz):
        return False, "the fitted centre is not finite"
    if not res.is_peak:
        return False, "the fit found a VALLEY, not the line -- survival peaks on resonance"
    if not res.bounded:
        return False, (
            "the lobe is not bounded inside the scan -- a plateau, or a lobe cut by "
            "the edge. Re-centre with frequency_center_hz, or widen the span."
        )
    ratio = res.hwhm_hz / res.expected_hwhm_hz if res.expected_hwhm_hz else np.inf
    if not (1 / p.width_tolerance <= ratio <= p.width_tolerance):
        return False, (
            f"HWHM {res.hwhm_hz / 1e3:.0f} kHz is not the lobe's expected "
            f"~{res.expected_hwhm_hz / 1e3:.0f} kHz (factor {ratio:.2f}). Either a "
            f"phantom fitted to a flat trace, or a side lobe -- lower n_layers and "
            f"widen the span."
        )
    if res.ptp_over_residual <= p.min_ptp_over_residual:
        return False, (
            f"no lobe: model swing over residual is {res.ptp_over_residual:.1f}, "
            f"below {p.min_ptp_over_residual:g}. The line is outside the scan, or the "
            f"tone amplitude is far from a pi (node 24)."
        )
    if res.points_across_lobe < p.min_points_across_lobe:
        return False, (
            f"only {res.points_across_lobe:.1f} points across the lobe (need "
            f"{p.min_points_across_lobe:g}) -- narrow the span or lower n_layers."
        )
    half_span = 0.5 * float(np.ptp(detunings))
    if abs(res.correction_hz - float(np.mean(detunings))) > half_span:
        return False, "the fitted centre falls outside the scan"
    return True, None


def log_fitted_results(
    fit_results: Dict[str, SnapLineEchoFit], log_callable=None
) -> None:
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info

    for q_name, res in fit_results.items():
        status = "" if res.success else f"   REFUSED: {res.failure_reason}"
        log_callable(
            f"[{q_name}] {res.transition_key} (N = {res.n_layers}): correction "
            f"{res.correction_hz / 1e3:+.2f} +/- {res.correction_error_hz / 1e3:.2f} kHz "
            f"relative to the stored line, HWHM {res.hwhm_hz / 1e3:.0f} kHz "
            f"(expect ~{res.expected_hwhm_hz / 1e3:.0f}), ptp/resid "
            f"{res.ptp_over_residual:.1f}  ->  new pull "
            f"{res.new_detuning_hz / 1e3:+.1f} kHz{status}"
        )
        log_callable(f"[{q_name}] write gate: {res.write_reason}")
