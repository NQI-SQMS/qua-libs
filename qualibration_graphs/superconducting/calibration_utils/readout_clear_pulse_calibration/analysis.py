# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis routines for the CLEAR readout-reset pulse calibration (node 08g).

Physics
-------
A CLEAR pulse (McClure et al., PRApplied 5, 011001(R) (2016); see also Huang
et al., PRX 16, 011058 (2026), App. H) replaces a plain square readout pulse
with five piecewise-constant segments — two ring-up, one steady-state
(readout), two ring-down/reset — so that the intracavity field for both
qubit states returns to (near) vacuum by the end of the pulse, rather than
decaying passively over several resonator lifetimes.

This module provides:
  - a rough driven-damped-oscillator "linear model" initial guess for the
    five segments, from the resonator's calibrated linewidth and dispersive
    shift (adapt to your hardware — neither reference paper gives a complete
    recipe, and this starting point is expected to be refined empirically,
    see fit_raw_data / the node's re-run-with-overrides workflow);
  - a fit of the post-pulse Ramsey (residual-photon Stark-shift dephasing)
    trace, reusing qualibration_libs.analysis.fit_oscillation_decay_exp.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr

from qualibration_libs.analysis import fit_oscillation_decay_exp
from calibration_utils.shared import apply_confusion_matrix_correction

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Linear-model initial guess (step 4 of the calibration recipe)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClearSegments:
    """The five CLEAR pulse segments (amplitudes in Volts, lengths in ns)."""

    readout_amplitude: float
    readout_length_ns: int
    ring_up1_amplitude: float
    ring_up1_length_ns: int
    ring_up2_amplitude: float
    ring_up2_length_ns: int
    ring_down1_amplitude: float
    ring_down1_length_ns: int
    ring_down2_amplitude: float
    ring_down2_length_ns: int
    threshold: Optional[float] = None
    """State-discrimination threshold for this pulse. Initialised to the baseline
    'readout' pulse's threshold as an approximation (same qubit, similar regime);
    recalibrate with node 07_iq_blobs pointed at 'readout_clear' for best accuracy."""


def linear_model_clear_segments(
    kappa_hz: Optional[float],
    chi_hz: Optional[float],
    readout_amplitude: float,
    readout_length_ns: int,
    threshold: Optional[float] = None,
) -> ClearSegments:
    """Rough driven-damped-oscillator initial guess for the CLEAR segments.

    This is a coarse starting point only — neither McClure et al. nor Huang
    et al. give a complete closed-form recipe, and empirical optimization
    (steps 5-6 of the calibration recipe; McClure et al. report their
    optimization significantly increased the ring-down amplitudes relative
    to a linear-model start) is expected to refine it further.

    Segment length scale (~1/kappa, the cavity time constant) follows
    McClure et al.'s initial choice. The total ring-down duration is capped
    at Huang et al.'s estimate tau_r = 2*(pi - arctan(chi/kappa)) / chi
    (both chi, kappa as angular rates) when kappa_hz and chi_hz are both
    available; falls back to a fixed 200 ns cap otherwise. Ring-up segments
    overshoot the steady-state amplitude to fill the cavity faster; ring-down
    segments use small opposite-sign kicks to cancel the residual field.

    Parameters
    ----------
    kappa_hz : resonator linewidth kappa/2pi [Hz] (e.g. qubit.resonator.kappa_Hz),
               or None if uncalibrated.
    chi_hz   : per-photon dispersive shift [Hz] (e.g. abs(pair.chi)), or None.
    readout_amplitude   : calibrated steady-state readout amplitude [V].
    readout_length_ns   : calibrated steady-state readout length [ns].

    Returns
    -------
    ClearSegments
    """
    if kappa_hz is not None and kappa_hz > 0:
        cavity_time_constant_ns = 1e9 / (2 * np.pi * kappa_hz)
    else:
        cavity_time_constant_ns = 50.0  # generic fallback (~20 MHz linewidth)

    if kappa_hz is not None and kappa_hz > 0 and chi_hz is not None and chi_hz != 0:
        kappa_ang = 2 * np.pi * kappa_hz
        chi_ang = 2 * np.pi * abs(chi_hz)
        tau_r_ns = 1e9 * 2 * (np.pi - np.arctan(chi_ang / kappa_ang)) / chi_ang
    else:
        tau_r_ns = 200.0

    seg_len_ns = int(np.clip(round(cavity_time_constant_ns / 4) * 4, 16, tau_r_ns / 2))

    return ClearSegments(
        readout_amplitude=float(readout_amplitude),
        readout_length_ns=int(readout_length_ns),
        ring_up1_amplitude=float(1.5 * readout_amplitude),
        ring_up1_length_ns=seg_len_ns,
        ring_up2_amplitude=float(1.1 * readout_amplitude),
        ring_up2_length_ns=seg_len_ns,
        ring_down1_amplitude=float(-0.3 * readout_amplitude),
        ring_down1_length_ns=seg_len_ns,
        ring_down2_amplitude=float(-0.1 * readout_amplitude),
        ring_down2_length_ns=seg_len_ns,
        threshold=threshold,
    )


def resolve_clear_segments(node, qubit) -> ClearSegments:
    """Resolve CLEAR segments from Parameters overrides, falling back to the
    linear-model guess for any field left as None.

    kappa/chi are read from qubit.resonator.kappa_Hz (circle fit, e.g. node
    02a_resonator_spectroscopy) and qubit.chi (qubit-readout-resonator
    dispersive shift, e.g. node 07a_dispersive_shift) — NOT
    cavity_transmon_pairs[...].chi, which is the unrelated storage-cavity
    dispersive shift used by the Wigner-tomography chain.
    """
    p = node.parameters
    readout_op = qubit.resonator.operations["readout"]
    readout_amplitude = p.readout_amplitude if p.readout_amplitude is not None else float(readout_op.amplitude)
    readout_length_ns = p.readout_length_ns if p.readout_length_ns is not None else int(readout_op.length)

    kappa_hz = getattr(qubit.resonator, "kappa_Hz", None)
    _chi = getattr(qubit, "chi", None)
    chi_hz = abs(float(_chi)) if _chi is not None else None
    # Approximate: reuse the baseline pulse's threshold until 'readout_clear' is
    # recalibrated directly (e.g. via node 07_iq_blobs pointed at it).
    threshold = getattr(readout_op, "threshold", None)

    guess = linear_model_clear_segments(kappa_hz, chi_hz, readout_amplitude, readout_length_ns, threshold)

    overrides = {
        "ring_up1_amplitude": p.ring_up1_amplitude,
        "ring_up1_length_ns": p.ring_up1_length_ns,
        "ring_up2_amplitude": p.ring_up2_amplitude,
        "ring_up2_length_ns": p.ring_up2_length_ns,
        "ring_down1_amplitude": p.ring_down1_amplitude,
        "ring_down1_length_ns": p.ring_down1_length_ns,
        "ring_down2_amplitude": p.ring_down2_amplitude,
        "ring_down2_length_ns": p.ring_down2_length_ns,
    }
    segments = asdict(guess)
    for key, value in overrides.items():
        if value is not None:
            segments[key] = value
    segments["readout_amplitude"] = readout_amplitude
    segments["readout_length_ns"] = readout_length_ns
    return ClearSegments(**segments)


def build_clear_pulse(segments: ClearSegments):
    """Build a quam_builder ClearReadoutPulse from resolved segments (ns -> samples 1:1)."""
    from quam_builder.architecture.superconducting.components import ClearReadoutPulse

    return ClearReadoutPulse(
        threshold=segments.threshold,
        readout_amplitude=segments.readout_amplitude,
        readout_length=segments.readout_length_ns,
        ring_up1_amplitude=segments.ring_up1_amplitude,
        ring_up1_length=segments.ring_up1_length_ns,
        ring_up2_amplitude=segments.ring_up2_amplitude,
        ring_up2_length=segments.ring_up2_length_ns,
        ring_down1_amplitude=segments.ring_down1_amplitude,
        ring_down1_length=segments.ring_down1_length_ns,
        ring_down2_amplitude=segments.ring_down2_amplitude,
        ring_down2_length=segments.ring_down2_length_ns,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Ramsey-after-CLEAR-pulse fit (steps 3, 5, 6 of the calibration recipe)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FitParameters:
    """Fit results for one prepared state (g or e)."""

    decay_per_ns: float
    """Fitted Ramsey decay rate [1/ns]. Larger = faster dephasing (worse)."""
    tau_ns: float
    """1 / decay_per_ns [ns] — a T2*-like time constant for this branch."""
    amplitude: float
    """Fitted Ramsey oscillation amplitude (contrast proxy, ideally near 0.5)."""
    success: bool


def process_raw_dataset(ds: xr.Dataset, node) -> xr.Dataset:
    """Apply ge readout confusion-matrix correction to the averaged 'state' data.

    This node always uses state discrimination (the Ramsey/QND sequences need a
    thresholded outcome), unlike some other nodes that optionally fall back to
    raw I.
    """
    return apply_confusion_matrix_correction(ds, node.namespace["qubits"])


def fit_raw_data(
    ds_g: xr.Dataset, ds_e: xr.Dataset, node,
) -> Tuple[Dict[str, xr.Dataset], Dict[str, FitParameters], float]:
    """Fit the post-CLEAR-pulse Ramsey decay for the qubit prepared in |g> and |e>.

    Returns
    -------
    ds_fit      : {"g": xr.Dataset, "e": xr.Dataset} with the fit merged in
    fit_results : {"g": FitParameters, "e": FitParameters}
    cost        : decay_g + decay_e [1/ns] — lower is better (slower dephasing).
                  This is the quantity to minimise across re-runs with different
                  segment overrides (see the node description).
    """
    signal = "state"

    ds_fit = {}
    fit_results = {}
    for label, ds in (("g", ds_g), ("e", ds_e)):
        da = ds[signal]
        fit = fit_oscillation_decay_exp(da, "idle_time")
        ds_fit[label] = xr.merge([ds, fit.rename("fit_data")])

        decay = float(fit.sel(fit_vals="decay").values)
        amplitude = float(fit.sel(fit_vals="a").values)
        success = np.isfinite(decay) and decay > 0
        tau_ns = 1.0 / decay if success else float("nan")
        fit_results[label] = FitParameters(
            decay_per_ns=decay, tau_ns=tau_ns, amplitude=amplitude, success=success,
        )

    cost = fit_results["g"].decay_per_ns + fit_results["e"].decay_per_ns
    return ds_fit, fit_results, float(cost)


# ─────────────────────────────────────────────────────────────────────────────
# Readout fidelity re-check (step 7 of the calibration recipe)
# ─────────────────────────────────────────────────────────────────────────────

def compute_assignment_fidelity(p_e_given_g: float, p_g_given_e: float) -> float:
    """Simple two-state assignment fidelity from prepared-g/e readout outcomes.

    F = 1 - 0.5 * (P(measured e | prepared g) + P(measured g | prepared e))
    """
    return 1.0 - 0.5 * (float(p_e_given_g) + float(p_g_given_e))


# ─────────────────────────────────────────────────────────────────────────────
# QND validation: condition the second-measurement fringe on the first outcome
# (step 7's final test of the calibration recipe)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_qnd_validation(
    first_outcome: np.ndarray,
    second_state: np.ndarray,
    phases: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Condition the second-measurement Ramsey fringe on the first CLEAR-pulse outcome.

    A CLEAR pulse used as an ordinary readout should still act as a clean
    (QND-like) projective measurement: conditioning the post-measurement
    Ramsey fringe on the first outcome (g vs e) should give two well-separated
    fringes, each with near-full contrast.

    Parameters
    ----------
    first_outcome : (n_shots, n_phase) int array, 0=g, 1=e (first CLEAR readout)
    second_state  : (n_shots, n_phase) array, second readout outcome (0/1)
    phases        : (n_phase,) swept second-pulse phase [rad]
    """
    first_outcome = np.asarray(first_outcome)
    second_state = np.asarray(second_state, dtype=float)
    mask_g = first_outcome == 0
    mask_e = first_outcome == 1

    def _cond_mean(mask: np.ndarray) -> np.ndarray:
        out = np.full(second_state.shape[1], np.nan)
        for j in range(second_state.shape[1]):
            col_mask = mask[:, j]
            if np.any(col_mask):
                out[j] = np.mean(second_state[col_mask, j])
        return out

    return {
        "phases": np.asarray(phases),
        "fringe_g": _cond_mean(mask_g),
        "fringe_e": _cond_mean(mask_e),
        "fraction_g": float(np.mean(mask_g)),
        "fraction_e": float(np.mean(mask_e)),
    }


def log_fitted_results(fit_results: Dict[str, FitParameters], cost: float, log_callable=None) -> None:
    if log_callable is None:
        log_callable = logger.info
    for label, res in fit_results.items():
        status = "OK" if res.success else "FIT FAILED"
        log_callable(
            f"[{label}] decay={res.decay_per_ns:.3e} /ns  tau={res.tau_ns:.0f} ns  "
            f"amplitude={res.amplitude:.3f}  [{status}]"
        )
    log_callable(f"cost (decay_g + decay_e) = {cost:.3e} /ns  (lower is better)")
