# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the displacement vacuum-population calibration node (35).

Experiment:
  For each displacement amplitude scale a, the cavity is displaced to a coherent
  state |α = a · A_unit⟩, then a π-pulse is applied on the qubit (selective_x180
  or x180) and the qubit state is measured.

  The selective_x180 is spectrally tuned to the n=0 qubit transition, so it flips
  the qubit only when the cavity is in the vacuum state |0⟩.  The signal is:

      P_e(a) = amplitude · exp(-(a / sigma)²) + offset

  where sigma = A_1ph is the amplitude_scale that produces exactly 1 photon on
  average.  This follows from P(n=0) = exp(-n̄) = exp(-(a/A_1ph)²) for a coherent
  state.

State update:
  - cavity_mode.cavity_mode_drive.operations["displacement"].amplitude
    is multiplied by sigma so that amplitude_scale=1 → 1 photon.
"""
import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

from qualibrate import QualibrationNode
from calibration_utils.error_codes import DisplacementVacuumErrorCode
from qualibration_libs.data import convert_IQ_to_V
from calibration_utils.shared import apply_confusion_matrix_correction


def apply_confusion_correction_to_dataset(ds, node):
    """Apply the ge confusion-matrix correction, but only when the run asked for it.

    This used to call the correction unconditionally, ignoring
    ``node.parameters.use_confusion_matrix_correction`` entirely. The parameter is declared with a default
    of ``False`` and documented in ``parameters.py``, and three other nodes in this folder
    (``cavity_reset_test``, ``fNgN1_pulse_train``, ``sideband_snap_stark_phase``) already guard the call
    this way; node 02 was the one that did not, so the flag did nothing here.

    The symptom was a population above 1. ``p_true = cm_inv @ [1 - p, p]`` is an unbounded linear map, so
    with this device's stored matrix ``[[0.917, 0.12625], [0.083, 0.87375]]`` it sends 1.00 to **1.1597**.
    Run ``#283`` of 2026-10-09 set ``use_confusion_matrix_correction = False`` and its saved figure still
    shows six points on a flat shelf at 1.160, which is that number. A probability cannot exceed 1, and the
    shelf is the clipped peak of ``process_raw_dataset`` rescaled by a correction nobody requested.

    The correction itself is not wrong; applying it unasked is. Note also that in the ``subtract_baseline``
    path the signal has *already* been normalised so that the points nearest zero amplitude sit at 1, so a
    readout correction on top of that normalisation is correcting a quantity that was defined to be 1
    rather than a measured probability. That is why the shelf lands above unity rather than below it.

    Because the map is linear in the fitted quantity, this changes ``amplitude`` and ``offset`` and leaves
    ``sigma`` untouched: a Gaussian ``a exp(-(x/s)^2) + c`` under ``y -> alpha y + beta`` is
    ``(alpha a) exp(-(x/s)^2) + (alpha c + beta)``, same ``s``. So the displacement scale this node writes,
    and every coverage number derived from it, are unaffected.
    """
    if not getattr(node.parameters, "use_confusion_matrix_correction", False):
        return ds

    # The correction inverts the readout response, so its input must be a measured probability: a number
    # the readout could actually have produced. On this device that range is [0.083, 0.874], the readings a
    # perfectly prepared |g> and |e> give, and inside it the inversion round-trips exactly.
    #
    # The subtract_baseline path does not produce such a number. process_raw_dataset divides the
    # baseline-subtracted signal by its own value near zero amplitude, so the peak is 1 **by construction**.
    # That normalisation has already absorbed the readout contrast, and correcting it afterwards removes the
    # same contrast a second time. 1.0 is outside what the readout can give, so the inversion answers 1.1597,
    # which is not a failure of the correction: it is the correction saying no true population produces that
    # reading. Clamping the result would hide that, which is why this refuses instead.
    #
    # The single-sequence path is different and is left alone. There `state` is an average of per-shot 0/1
    # outcomes, a genuine measured probability, and the correction is exactly the right thing to do to it.
    if getattr(node.parameters, "subtract_baseline", False):
        msg = (
            "refusing the ge confusion-matrix correction: subtract_baseline normalises the signal by its "
            "own peak, so what would be corrected is a normalised signal and not a measured probability. "
            "The readout can only produce populations in roughly [0.08, 0.87] on this device; correcting a "
            "quantity defined to be 1 at its peak returns about 1.16, which is unphysical. Use "
            "subtract_baseline=False if the correction is wanted, or leave it off."
        )
        log = getattr(node, "log", None)
        if callable(log):
            log(msg)
        else:
            logging.getLogger(__name__).warning(msg)
        return ds

    return apply_confusion_matrix_correction(ds, node.namespace["qubits"])


@dataclass
class FitParameters:
    """Fit results for a single qubit."""
    sigma: float
    """Unit displacement amplitude_scale (A_1ph): the scale for exactly 1 photon."""
    amplitude: float
    """Fitted peak amplitude (ideally ~0.5 for perfect selective π-flip contrast)."""
    offset: float
    """Fitted baseline (ideally ~0 for perfect state discrimination)."""
    coverage_ratio: float
    """current_amp_max_scale / sigma_fit -- how many sigma the swept range covered."""
    error_code: int
    """DisplacementVacuumErrorCode value."""
    success: bool
    sigma_hint: float = float("nan")
    """Crude sigma estimate (in amplitude_scale units) used when error_code is
    SPAN_TOO_LARGE to guide the adaptive span-shrink. Derived from the outermost
    data point that still has signal above the noise floor."""


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        status = "SUCCESS" if res["success"] else "FAIL"
        log_callable(
            f"[35] {q}: {status} | A_1ph (sigma) = {res['sigma']:.4f} "
            f"| amplitude = {res['amplitude']:.3f} | offset = {res['offset']:.3f} "
            f"| coverage = {res['coverage_ratio']:.2f}σ"
        )


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Convert raw IQ streams to physical units, subtract the cross-Kerr baseline,
    and optionally derive a vacuum-population probability for state discrimination.

    Two modes are supported, selected by node.parameters.subtract_baseline:

    subtract_baseline = True  (dual-sequence, cross-Kerr correction)
    ----------------------------------------------------------------
    The QUA program acquires two independent sub-sequences per amplitude point:
      * Signal   (I, Q)   — cavity displaced + qubit π-pulse.
      * Baseline (Ib, Qb) — cavity displaced + NO qubit π-pulse.

    Step 1 — Convert to Volts
        Apply (×2^12 / readout_length) to I, Q, Ib, Qb so they share the same scale.

    Step 2 — Baseline subtraction  (IQ domain, BEFORE any threshold)
        I_corr(a) = I(a) − Ib(a)  ≈  P_vacuum(a) · (I_e − I_g)
        Q_corr(a) = Q(a) − Qb(a)
        Removes the amplitude-dependent cross-Kerr resonator offset.

    Step 3 — State discrimination  (optional, applied to I_corr)
        If use_state_discrimination is True, I_corr is normalised per-qubit to
        [0, 1] using the peak value at the smallest |amplitude| points as the
        reference (≈ I_e − I_g), giving a continuous P_vacuum estimate.
        A hard binary threshold is NOT used here because thresholding and
        averaging do not commute: applying I_corr > thr to the *averaged* I_corr
        (one float per point) would yield a step function, not a smooth Gaussian.
        The resulting 'state' variable is passed to the confusion-matrix correction.

    subtract_baseline = False  (original single-sequence)
    -------------------------------------------------------
    The QUA program runs only the signal sequence.  When use_state_discrimination
    is True, the binary state was computed per-shot in QUA (average of 0/1 outcomes
    = proper probability) and is already present as 'state' in the dataset.
    When use_state_discrimination is False, I is converted to Volts and used
    directly.  This path exactly reproduces the original node behaviour.
    """
    qubits = node.namespace["qubits"]

    # -----------------------------------------------------------------------
    # PATH A — dual-sequence with cross-Kerr baseline subtraction
    # -----------------------------------------------------------------------
    if node.parameters.subtract_baseline:
        # Step 1: Convert all four quadrature streams to Volts.
        # The same readout-length normalisation applies to both signal (I, Q) and
        # baseline (Ib, Qb) because they use the same readout operation.
        ds = convert_IQ_to_V(ds, qubits, IQ_list=["I", "Q", "Ib", "Qb"])

        # Step 2: Baseline subtraction in the IQ plane.
        # Ib(a) ≈ cross-Kerr shift(a) + I_g  (qubit in |g⟩, no π-pulse).
        # I(a)  = cross-Kerr shift(a) + P_vac(a)·I_e + (1−P_vac(a))·I_g.
        # I_corr = I − Ib  ≈  P_vac(a) · (I_e − I_g).
        # ds["Ib"] and ds["Qb"] are retained for diagnostics but not used further.
        ds = ds.assign(
            I=ds["I"] - ds["Ib"],   # cross-Kerr-corrected in-phase quadrature
            Q=ds["Q"] - ds["Qb"],   # cross-Kerr-corrected quadrature (informational)
        )

        # Step 3: Optional state discrimination on the baseline-corrected I.
        if node.parameters.use_state_discrimination:
            state_arrays = []
            amp_values = ds["amp"].values

            for q in qubits:
                I_q = ds["I"].sel(qubit=q.name)

                # Estimate the peak (≈ I_e − I_g) from the points closest to a = 0
                # (smallest |amplitude|), where P_vacuum ≈ 1 and the qubit is most
                # likely to be flipped.  Average the bottom 10 % (≥ 1 point) to
                # reduce noise on the estimate.
                n_peak = max(1, len(amp_values) // 10)
                peak_idx = np.argsort(np.abs(amp_values))[:n_peak]
                peak = float(I_q.values[peak_idx].mean())

                if abs(peak) < 1e-9:
                    # Degenerate / no-signal case: keep raw I_corr so the fit still
                    # has a finite signal to work with.
                    state_q = xr.DataArray(
                        I_q.values.copy(), coords=I_q.coords, dims=I_q.dims,
                    )
                else:
                    # Normalise I_corr to [0, 1]  ≈  P_vacuum(a).
                    # Clip to [0, 1] to keep the probability physically meaningful
                    # in the presence of noise or imperfect baseline cancellation.
                    state_q = xr.DataArray(
                        np.clip(I_q.values / peak, 0.0, 1.0),
                        coords=I_q.coords,
                        dims=I_q.dims,
                    )

                state_arrays.append(state_q)

            # Stack per-qubit arrays back along the qubit dimension.
            state = xr.concat(state_arrays, dim="qubit").assign_coords(qubit=ds.qubit)
            ds = ds.assign(state=state)

            # Apply confusion-matrix correction.
            # P_true = (P_meas − ge) / (ee − ge) is linear in P_meas and applies
            # equally well to the continuous probability estimate above.
            ds = apply_confusion_correction_to_dataset(ds, node)

    # -----------------------------------------------------------------------
    # PATH B — original single-sequence (no baseline subtraction)
    # -----------------------------------------------------------------------
    else:
        if node.parameters.use_state_discrimination:
            # 'state' was computed per-shot in QUA (average of 0/1 binary outcomes)
            # and is already present in the dataset as a proper probability.
            # Apply confusion-matrix correction directly.
            ds = apply_confusion_correction_to_dataset(ds, node)
        else:
            # No state discrimination: convert raw I/Q to Volts for fitting.
            ds = convert_IQ_to_V(ds, qubits)

    return ds


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def vacuum_population(a: np.ndarray, amplitude: float, sigma: float, offset: float) -> np.ndarray:
    """Vacuum state population model: Gaussian decay in displacement amplitude.

    P_e(a) = amplitude · exp(-(a / sigma)²) + offset

    Parameters
    ----------
    a : array-like
        Displacement amplitude scale values.
    amplitude : float
        Peak probability contrast (≈ 0.5 for ideal selective π-flip).
    sigma : float
        Unit displacement scale A_1ph (displacement that gives n̄ = 1).
    offset : float
        Baseline probability at large amplitudes (ideally 0).
    """
    return amplitude * np.exp(-(a / sigma) ** 2) + offset


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, FitParameters]]:
    """Fit the vacuum-population Gaussian to P_e(a) for each qubit.

    Returns the dataset (unchanged) and a dict of FitParameters per qubit.
    """
    # Choose the fit signal:
    #   'state' — normalised P_vacuum ∈ [0, 1], produced by process_raw_dataset
    #             when use_state_discrimination=True (confusion-corrected).
    #   'I'     — baseline-corrected I quadrature in Volts (continuous signal).
    # In both cases the variable follows the Gaussian model
    #   f(a) = amplitude · exp(-(a/sigma)²) + offset
    # and yields the same sigma; only the amplitude scale differs.
    signal_name = "state" if node.parameters.use_state_discrimination else "I"
    target_n_sigma = node.parameters.target_n_sigma
    fit_results: Dict[str, FitParameters] = {}

    for q in ds.qubit.values:
        ds_q = ds.sel(qubit=q)
        a_arr = ds_q.amp.values.astype(float)
        signal = ds_q[signal_name].values.astype(float)
        current_amp_max_scale = float(np.abs(a_arr).max())

        # Initial guesses
        # Use the tails at both ends for offset (works for symmetric or positive-only scans)
        tail_mask = np.abs(a_arr) > 0.8 * np.abs(a_arr).max()
        offset0 = float(np.mean(signal[tail_mask])) if tail_mask.any() else float(signal[-1])
        # Peak is at a≈0 (not at a_arr.min() which may be a large negative displacement)
        peak_idx = np.argmin(np.abs(a_arr))
        amplitude0 = float(signal[peak_idx]) - offset0
        # sigma: amplitude drops to 1/e of peak at |a| = sigma
        target = offset0 + amplitude0 / np.e
        above = np.abs(a_arr)[signal > target]
        sigma0 = float(above.max()) if len(above) > 0 else float(np.abs(a_arr).max()) * 0.5

        try:
            a_max = float(np.abs(a_arr).max())
            if node.parameters.use_state_discrimination:
                # Signal is a probability in [0, 1]: use tight, physically motivated bounds.
                fit_bounds = ([0.0, 1e-4, -0.5], [1.5, a_max * 2, 1.0])
            else:
                # Signal is raw I in Volts: amplitude can be negative (if I_e < I_g)
                # and the offset (I_g baseline) can fall anywhere on the Volt scale.
                sig_range = float(np.ptp(signal))
                offset_center = float(np.median(signal))
                fit_bounds = (
                    [-sig_range * 2, 1e-4, offset_center - 3 * sig_range],
                    [ sig_range * 2, a_max * 2, offset_center + 3 * sig_range],
                )
            popt, _ = curve_fit(
                vacuum_population,
                a_arr,
                signal,
                p0=[amplitude0, sigma0, offset0],
                bounds=fit_bounds,
                maxfev=10000,
            )
            amplitude_fit, sigma_fit, offset_fit = popt
            min_contrast = 0.02 if node.parameters.use_state_discrimination else 0.0
            fit_ok = bool(
                np.isfinite(sigma_fit)
                and sigma_fit > 0
                and abs(amplitude_fit) > min_contrast  # require at least ~2% contrast for probabilities
            )
        except Exception:
            amplitude_fit = sigma_fit = offset_fit = float("nan")
            fit_ok = False

        if not fit_ok:
            # Distinguish span-too-large from a genuinely bad fit:
            # if fewer than 4 points are above the noise floor the Gaussian peak
            # is under-sampled and the sweep must be shrunk, not the fit retried.
            noise_floor = float(np.percentile(np.abs(signal), 20))
            peak_signal = float(np.abs(signal - noise_floor).max())
            above_noise = np.abs(signal - noise_floor) > 0.1 * peak_signal
            n_above = int(above_noise.sum())
            if n_above < 4 and peak_signal > 1e-6:
                # Crude sigma estimate: outermost amplitude with signal above noise.
                above_amps = np.abs(a_arr)[above_noise]
                sigma_hint = float(above_amps.max()) if len(above_amps) > 0 else float("nan")
                fit_results[str(q)] = FitParameters(
                    sigma=float("nan"),
                    amplitude=float("nan"),
                    offset=float("nan"),
                    coverage_ratio=float("nan"),
                    error_code=int(DisplacementVacuumErrorCode.SPAN_TOO_LARGE),
                    success=False,
                    sigma_hint=sigma_hint,
                )
            else:
                fit_results[str(q)] = FitParameters(
                    sigma=float("nan"),
                    amplitude=float("nan"),
                    offset=float("nan"),
                    coverage_ratio=float("nan"),
                    error_code=int(DisplacementVacuumErrorCode.FIT_FAILED),
                    success=False,
                )
            continue

        coverage_ratio = current_amp_max_scale / sigma_fit if sigma_fit > 0 else 0.0
        needs_more_range = coverage_ratio < target_n_sigma

        fit_results[str(q)] = FitParameters(
            sigma=float(sigma_fit),
            amplitude=float(amplitude_fit),
            offset=float(offset_fit),
            coverage_ratio=float(coverage_ratio),
            error_code=int(
                DisplacementVacuumErrorCode.INSUFFICIENT_RANGE_COVERAGE
                if needs_more_range else DisplacementVacuumErrorCode.SUCCESS
            ),
            # "success" means the fit itself converged and is usable -- NOT that
            # the calibration is fully converged. update_state branches on
            # error_code (not success) to decide whether to escalate
            # amplitude/duration and retry, mirroring how should_repeat_rabi_amplitude
            # relies on error_code rather than node.outcomes for power_rabi.
            success=True,
        )

    return ds, fit_results
