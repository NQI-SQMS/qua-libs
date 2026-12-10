# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the Q-switch pump spectroscopy (node 28).

The node prepares a photon, holds the Q-switch pump for a fixed duration at each swept
pump frequency, and probes whether the photon is still there.  On resonance the pump
converts the photon into the lossy readout resonator and it leaves, so ``P0`` -- the
probability that the probed level is empty -- shows a **peak** centred on the conversion
frequency.

The lineshape is Lorentzian when the width is set by the engineered decay rate
``Gamma_qs = 4 g_bs^2 / kappa`` (the usual case), which is why that is the default; a
Gaussian is offered for the case where slow pump-frequency jitter dominates instead.

Reading the width.  The fitted FWHM is *not* the bare conversion linewidth: at a pump
duration of order one 1/e time the feature is power-broadened, so the width grows with
both the pump amplitude and the duration.  It is reported as a diagnostic -- a width that
keeps growing between two passes of this node means the pump is being pushed harder than
the conversion can absorb -- not as a calibrated quantity.

State update:
    pair.q_switch.RF_frequency        -> fitted conversion frequency [Hz]
    pair.q_switch_drive.RF_frequency  -> the same, so the channel's inferred IF follows
"""
import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction, _get_pair
from calibration_utils.cavity_q_switch_common import p0_is_direct


def q_switch_rf_frequency(node: QualibrationNode) -> float:
    """Return the pump frequency [Hz] the sweep is centred on.

    Prefers ``node.namespace``, which the node fills at build time, so that a re-analysis
    after ``update_state`` has moved the stored line still reports detunings against the
    frequency the data was actually taken at.  Falls back to the QuAM state, which is the
    path a ``load_data_id`` run takes.
    """
    cached = node.namespace.get("q_switch_rf_frequency")
    if cached is not None:
        return float(cached)
    pair = _get_pair(node)
    if pair is None or pair.q_switch_drive is None:
        raise KeyError(
            "Cannot resolve the Q-switch pump frequency: neither node.namespace nor the "
            "QuAM state has it. Re-run the node, or check that mode_name matches a "
            "CavityTransmonPair with a q_switch_drive."
        )
    if pair.q_switch is not None and pair.q_switch.RF_frequency is not None:
        return float(pair.q_switch.RF_frequency)
    return float(pair.q_switch_drive.RF_frequency)


@dataclass
class FitParameters:
    """Fit results for one qubit's Q-switch pump spectroscopy."""

    frequency_hz: float
    """Fitted conversion frequency [Hz], absolute.  Written to ``q_switch.RF_frequency``."""

    center_detuning_hz: float
    """Offset of the fitted centre from the pump frequency the sweep was centred on [Hz]."""

    fwhm_hz: float
    """Fitted FWHM of the P(0) peak [Hz].  Power-broadened; a diagnostic, not a constant."""

    P0_peak: float
    """P(0) at the fitted centre -- how much of the photon the pump actually removed at
    this duration and amplitude.  Close to 1 means the duration is at or past saturation
    and the peak is flattening into a plateau whose centre means little; close to 0 means
    there is barely a feature to fit."""

    success: bool
    """True when a peak was found, fitted, and its centre lies inside the swept span."""

    lineshape: str = "lorentzian"
    """Which model was fitted: ``"lorentzian"`` or ``"gaussian"``."""

    fit_amplitude: float = float("nan")
    """Peak height above the baseline, in P(0) units."""

    fit_width_hz: float = float("nan")
    """Model width parameter [Hz]: HWHM for the Lorentzian, sigma for the Gaussian.
    Kept alongside ``fwhm_hz`` so the plot can redraw the fitted curve."""

    fit_offset: float = float("nan")
    """Fitted baseline in P(0) units -- the off-resonant floor, i.e. how much population
    is lost even with the pump far from the conversion line."""


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        status = "SUCCESS" if res["success"] else "FAIL"
        log_callable(
            f"Results for qubit {q}: {status}\n"
            f"\tQ-switch conversion line: {1e-9 * res['frequency_hz']:.6f} GHz "
            f"(detuning {1e-6 * res['center_detuning_hz']:+.3f} MHz)\n"
            f"\tFWHM: {1e-6 * res['fwhm_hz']:.3f} MHz [{res['lineshape']}, "
            f"power-broadened] | P(0) at centre: {res['P0_peak']:.4f} | "
            f"off-resonant floor: {res['fit_offset']:.4f}"
        )


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Add ``P0`` and an absolute ``full_freq`` coordinate to the dataset."""
    qubits = node.namespace["qubits"]
    use_state = node.parameters.use_state_discrimination

    if not use_state:
        ds = convert_IQ_to_V(ds, qubits)
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, qubits)

    var = "state" if use_state else "I"
    if var in ds.data_vars:
        ds["P0"] = ds[var] if p0_is_direct(node.parameters) else (1.0 - ds[var])

    # Absolute pump frequency, so the plot and the stored value speak the same units.
    rf_freq = q_switch_rf_frequency(node)
    full_freq = np.array([ds.detuning.values + rf_freq for _ in qubits])
    ds = ds.assign_coords(full_freq=(["qubit", "detuning"], full_freq))
    ds.full_freq.attrs = {"long_name": "Q-switch pump frequency", "units": "Hz"}
    return ds


def lorentzian_peak(x, amplitude, center, hwhm, offset):
    """Lorentzian peak: offset + amplitude * hwhm^2 / (hwhm^2 + (x - center)^2)."""
    return offset + amplitude * hwhm**2 / (hwhm**2 + (x - center) ** 2)


def gaussian_peak(x, amplitude, center, sigma, offset):
    """Gaussian peak: offset + amplitude * exp(-0.5 ((x - center)/sigma)^2)."""
    return offset + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def peak_model(lineshape: str):
    """Return the callable for a lineshape name, for re-drawing a fitted curve."""
    return gaussian_peak if lineshape == "gaussian" else lorentzian_peak


def _seed(x: np.ndarray, y: np.ndarray):
    """Initial guesses (amplitude, center, half-width, offset) for a peak in ``y``."""
    offset0 = float(np.percentile(y, 10))
    i_max = int(np.argmax(y))
    center0 = float(x[i_max])
    amplitude0 = max(float(np.max(y)) - offset0, 1e-12)

    half = offset0 + 0.5 * amplitude0
    above = y > half
    dx = abs(x[1] - x[0]) if len(x) > 1 else float(abs(x[-1] - x[0]))
    if np.count_nonzero(above) >= 2:
        idx = np.where(above)[0]
        left = float(x[max(idx[0] - 1, 0)])
        right = float(x[min(idx[-1] + 1, len(x) - 1)])
        width0 = max(0.5 * (right - left), dx)
    else:
        width0 = max(float((x[-1] - x[0]) / 8.0), dx)
    return amplitude0, center0, width0, offset0


def _fit_peak(x: np.ndarray, y: np.ndarray, lineshape: str):
    """Fit a peak to (x, y).

    Returns (center, fwhm, amplitude, width, offset, success), where ``width`` is the
    model's own width parameter (HWHM or sigma).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    amplitude0, center0, width0, offset0 = _seed(x, y)
    span = abs(x[-1] - x[0])

    to_fwhm = (
        (lambda w: 2.0 * np.sqrt(2.0 * np.log(2.0)) * w)
        if lineshape == "gaussian"
        else (lambda w: 2.0 * abs(w))
    )
    if lineshape == "gaussian":
        # The seed is a half-width at half maximum; a Gaussian wants sigma.
        width0 = max(width0 / np.sqrt(2.0 * np.log(2.0)), 1e-12)

    try:
        popt, _ = curve_fit(
            peak_model(lineshape),
            x,
            y,
            p0=[amplitude0, center0, width0, offset0],
            bounds=(
                [0.0, x[0] - span, 0.0, -np.inf],
                [np.inf, x[-1] + span, np.inf, np.inf],
            ),
            maxfev=5000,
        )
        amplitude, center, width, offset = (float(v) for v in popt)
        return center, to_fwhm(width), amplitude, width, offset, True
    except Exception:
        return center0, to_fwhm(width0), amplitude0, width0, offset0, False


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, FitParameters]]:
    """Fit the P(0) conversion peak for every qubit."""
    rf_freq = q_switch_rf_frequency(node)
    span_hz = node.parameters.frequency_span_in_mhz * 1e6
    min_peak = node.parameters.min_peak_fraction
    lineshape = "gaussian" if node.parameters.use_gaussian_fit else "lorentzian"

    signal = "P0" if "P0" in ds.data_vars else ("state" if "state" in ds.data_vars else "I")

    fit_results = {}
    for q in ds.qubit.values:
        ds_q = ds.sel(qubit=q)
        x = ds_q.detuning.values.astype(float)
        y = ds_q[signal].values.astype(float)

        failed = FitParameters(
            frequency_hz=rf_freq,
            center_detuning_hz=0.0,
            fwhm_hz=float("nan"),
            P0_peak=float(np.nanmax(y)) if y.size else float("nan"),
            success=False,
            lineshape=lineshape,
        )

        # Reject a flat trace before fitting: curve_fit will happily return a centre for
        # pure noise, and that centre would be written to the QuAM state.
        peak_height = float(np.nanmax(y) - np.nanmin(y))
        signal_range = max(abs(float(np.nanmax(y))), 1e-12)
        if not np.isfinite(peak_height) or peak_height < min_peak * signal_range:
            fit_results[q] = failed
            continue

        center_det, fwhm, amp, width, offset, ok = _fit_peak(x, y, lineshape)
        if not (ok and np.isfinite(center_det) and abs(center_det) < span_hz):
            fit_results[q] = failed
            continue

        fit_results[q] = FitParameters(
            frequency_hz=rf_freq + center_det,
            center_detuning_hz=center_det,
            fwhm_hz=fwhm,
            P0_peak=float(amp + offset),
            success=True,
            lineshape=lineshape,
            fit_amplitude=amp,
            fit_width_hz=width,
            fit_offset=offset,
        )

    return ds, fit_results
