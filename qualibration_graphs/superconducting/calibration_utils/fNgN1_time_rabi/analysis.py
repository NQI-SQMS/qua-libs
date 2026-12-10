# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""
Analysis utilities for the fNgN1 time Rabi experiment.

The sequence prepares the qubit in |f⟩ and the cavity in Fock |n⟩, drives the
f{n}g{n+1} sideband with a variable duration pulse, swaps back (pi_ef) and
measures.  The qubit state oscillates as a function of drive duration (Rabi-like
fringe). The pi-pulse duration is extracted from the first minimum of the fitted
sinusoid.
"""
import logging
from dataclasses import dataclass
from typing import Tuple, Dict

import numpy as np
import xarray as xr
from lmfit import Model, Parameter

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V
from calibration_utils.shared import apply_confusion_matrix_correction


def apply_confusion_correction_to_dataset(ds, node):
    return apply_confusion_matrix_correction(ds, node.namespace["qubits"])
from qualibration_libs.analysis import oscillation

# Number of free parameters in the damped model; the undamped fallback uses one fewer.
_N_PARAMS_DAMPED = 5
_N_PARAMS_PLAIN = 4


def damped_oscillation(t, a, f, phi, offset, tau):
    """``offset + a * exp(-t/tau) * cos(2*pi*f*t + phi)``.

    The sideband fringe on a lossy cavity is damped, often heavily: the drive couples
    |f,n> <-> |g,n+1> both ways, and photon loss plus transmon relaxation take population
    out of the two-level manifold, so the contrast collapses over the sweep.

    Fitting that with an undamped cosine does not merely look wrong, it biases the number
    the node exists to produce.  Least squares has to compromise between a large first
    fringe and small later ones, and it does so by stretching the period and shifting the
    phase -- which moves the extracted pi time.  Observed on q1/alice: an undamped fit
    returned 5204 ns and later 5632 ns on traces whose first minimum sat at ~4.3 us.  The
    5632 ns value was written into pi_flat_top_length_ns by update_state before anyone
    noticed.

    ``t`` is in the same units as the fit's x-axis (clock cycles here), so ``tau`` comes
    back in clock cycles too.
    """
    return offset + a * np.exp(-t / tau) * np.cos(2 * np.pi * f * t + phi)


@dataclass
class FitParameters:
    """Fit results for a single qubit's fNgN1 time Rabi experiment."""
    pi_duration_ns: float
    """Calibrated pi-pulse duration [ns] for the sideband channel."""
    num_periods: float
    """Number of Rabi oscillation periods across the duration sweep."""
    chi2: float
    """Residual chi-squared: SS_res / ((N-P)*a^2). chi2 > 2 indicates no oscillation."""
    success: bool
    decay_time_ns: float = float("nan")
    """1/e decay time [ns] of the fringe envelope.  ``inf`` when the damped fit did not
    improve on the undamped one (a genuinely flat envelope), ``nan`` when no fit
    converged.  Compare it against the cavity T1 and the transmon |f> lifetime: a tau far
    below both points at drive-induced damping rather than intrinsic decay."""
    damped: bool = False
    """True when the reported numbers come from the damped model.  False means the
    undamped fallback was used, so treat the pi time with the caution above."""


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, result in fit_results.items():
        status = "SUCCESS" if result["success"] else "FAIL"
        tau = result.get("decay_time_ns", float("nan"))
        if not np.isfinite(tau):
            tau_str = "no fit"
        elif np.isinf(tau):
            tau_str = "undamped"
        else:
            tau_str = f"{tau / 1000:.1f} us"
        model = "damped" if result.get("damped") else "PLAIN COSINE"
        log_callable(
            f"Results for qubit {q}: {status}\n"
            f"\tsideband pi-duration: {result['pi_duration_ns']:.0f} ns | "
            f"chi2: {result['chi2']:.3f} | "
            f"periods: {result['num_periods']:.2f} | "
            f"envelope tau: {tau_str} | model: {model}"
        )


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Convert I/Q to Volts (if needed) and add a duration_ns coordinate."""
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    else:
        ds = apply_confusion_correction_to_dataset(ds, node)
    duration_ns = 4 * ds.duration_cc
    ds = ds.assign_coords(duration_ns=(["duration_cc"], duration_ns.values))
    ds.duration_ns.attrs = {"long_name": "pulse duration", "units": "ns"}
    return ds


def _fit_oscillation_time(da: xr.DataArray, dim: str) -> xr.DataArray:
    """
    Fit a sinusoidal oscillation along `dim` using an FFT-based initial guess
    without a hard frequency lower-bound cutoff (suited for long-period time-Rabi).
    """
    def _fit_single(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        y_sub = y - np.mean(y)
        N = len(x)
        if N < 6:  # the damped model has 5 free parameters
            return np.full(5, np.nan)

        T = float(x[1] - x[0])
        yf = np.fft.rfft(y_sub)
        xf = np.fft.rfftfreq(N, T)

        magnitudes = np.abs(yf[1:])
        freqs = xf[1:]

        if len(freqs) == 0 or np.max(magnitudes) == 0:
            return np.full(5, np.nan)

        idx = int(np.argmax(magnitudes))
        f0 = float(freqs[idx])
        a0 = float(2 * magnitudes[idx] / N)
        phi0 = float(np.angle(yf[1:][idx]))
        offset0 = float(np.mean(y))

        nyquist = float(xf[-1])
        f_min = max(float(freqs[0]), 0.3 * f0)
        f_max = min(nyquist, 3.0 * f0 + 1e-12)
        span = float(x[-1] - x[0])

        def _ss_res(vals, fn):
            return float(np.nansum((y - fn(x, *vals)) ** 2))

        # --- undamped fit first: it is the robust one, and it seeds the damped fit ----
        plain = None
        try:
            model = Model(oscillation, independent_vars=["t"])
            result = model.fit(
                y,
                t=x,
                a=Parameter("a", value=a0, min=0),
                f=Parameter("f", value=f0, min=f_min, max=f_max),
                phi=Parameter("phi", value=phi0),
                offset=Parameter("offset", value=offset0),
            )
            plain = [result.values[k] for k in ["a", "f", "phi", "offset"]]
        except Exception:
            plain = None

        # --- damped fit, seeded from the undamped one --------------------------------
        # The envelope is the whole point, but the extra parameter can run away on a
        # genuinely flat trace, so the damped result has to earn its place below.
        damped = None
        if plain is not None:
            seed = plain
        else:
            seed = [a0, f0, phi0, offset0]
        try:
            dmodel = Model(damped_oscillation, independent_vars=["t"])
            # The first fringe carries most of the envelope information, so a half-span
            # seed converges on both heavily damped and nearly flat traces.
            dres = dmodel.fit(
                y,
                t=x,
                a=Parameter("a", value=max(seed[0], 1e-9), min=0),
                f=Parameter("f", value=seed[1], min=f_min, max=f_max),
                phi=Parameter("phi", value=seed[2]),
                offset=Parameter("offset", value=seed[3]),
                tau=Parameter("tau", value=max(0.5 * span, 1e-9), min=1e-9),
            )
            damped = [dres.values[k] for k in ["a", "f", "phi", "offset", "tau"]]
        except Exception:
            damped = None

        if damped is None:
            if plain is None:
                return np.full(5, np.nan)
            return np.array(plain + [np.inf])

        if plain is None:
            return np.array(damped)

        # Keep the damped model only when the extra parameter actually buys something.
        # An F-test is overkill here; requiring a 5% reduction in residuals keeps a noisy
        # tau from hijacking a trace whose envelope really is flat.  A tau far longer than
        # the sweep is reported as inf, which is the honest statement: this measurement
        # cannot see the decay.
        ss_plain = _ss_res(plain, oscillation)
        ss_damped = _ss_res(damped, damped_oscillation)
        tau = damped[4]
        if ss_damped < 0.95 * ss_plain and np.isfinite(tau) and tau > 0:
            if tau > 10.0 * span:
                return np.array(plain + [np.inf])
            return np.array(damped)
        return np.array(plain + [np.inf])

    fit_res = xr.apply_ufunc(
        _fit_single,
        da[dim],
        da,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[["fit_vals"]],
        vectorize=True,
    )
    return fit_res.assign_coords(
        fit_vals=("fit_vals", ["a", "f", "phi", "offset", "tau"])
    )


def _compute_chi2(ds_fit: xr.Dataset, signal_name: str) -> xr.DataArray:
    """chi2 = SS_res / ((N-P) * a^2). chi2 <= 2 indicates a valid oscillation.

    Evaluated against whichever model was actually kept, with P matched to it -- scoring
    a damped fit with the undamped curve would report residuals the fit never saw.
    """
    x = ds_fit.duration_cc.values
    N = len(x)

    chi2_values = []
    for q in ds_fit.qubit.values:
        fit_q = ds_fit.sel(qubit=q)
        y_data = getattr(fit_q, signal_name).values
        a = float(fit_q.fit.sel(fit_vals="a").item())
        f = float(fit_q.fit.sel(fit_vals="f").item())
        phi = float(fit_q.fit.sel(fit_vals="phi").item())
        offset = float(fit_q.fit.sel(fit_vals="offset").item())
        tau = float(fit_q.fit.sel(fit_vals="tau").item())

        is_damped = np.isfinite(tau) and tau > 0
        P = _N_PARAMS_DAMPED if is_damped else _N_PARAMS_PLAIN

        if not np.isfinite(a) or a <= 0.0 or N <= P:
            chi2_values.append(float("inf"))
            continue

        if is_damped:
            fitted = damped_oscillation(x, a, f, phi, offset, tau)
        else:
            fitted = oscillation(x, a, f, phi, offset)
        SS_res = float(np.nansum((y_data - fitted) ** 2))
        chi2_values.append(SS_res / ((N - P) * a ** 2))

    return xr.DataArray(chi2_values, dims=["qubit"], coords={"qubit": ds_fit.qubit})


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, FitParameters]]:
    """Fit Rabi oscillations in state (or I) vs duration_cc for each qubit."""
    signal_name = "state" if node.parameters.use_state_discrimination else "I"
    signal = getattr(ds, signal_name)

    fit_vals = _fit_oscillation_time(signal, "duration_cc")
    ds_fit = xr.merge([ds, fit_vals.rename("fit")])

    chi2 = _compute_chi2(ds_fit, signal_name)
    sweep_range = float(ds.duration_cc.values[-1] - ds.duration_cc.values[0])

    fit_results = {}
    for q in ds_fit.qubit.values:
        fit_q = ds_fit.sel(qubit=q)
        a = float(fit_q.fit.sel(fit_vals="a").item())
        f = float(fit_q.fit.sel(fit_vals="f").item())
        phi = float(fit_q.fit.sel(fit_vals="phi").item())
        tau = float(fit_q.fit.sel(fit_vals="tau").item())
        q_chi2 = float(chi2.sel(qubit=q).item())
        damped = bool(np.isfinite(tau) and tau > 0)
        # tau is fitted in clock cycles, like the x-axis.
        decay_time_ns = tau * 4 if damped else tau

        if np.isfinite(f) and abs(f) > 0:
            # First minimum of a·cos(2π·f·t + φ) + offset within the sweep window.
            # The naive formula gives the first minimum from t=0, which may be before
            # the sweep start (min_duration_ns). We shift by whole periods to find
            # the first minimum that falls within the measured range.
            period_cc = 1.0 / abs(f)
            t_start_cc = float(ds.duration_cc.values[0])
            pi_cc = ((np.pi - phi) % (2 * np.pi)) / (2 * np.pi * abs(f))
            if pi_cc < t_start_cc:
                n_shift = int(np.ceil((t_start_cc - pi_cc) / period_cc))
                pi_cc += n_shift * period_cc
            pi_duration_ns = float(round(pi_cc) * 4)
            num_periods = abs(f) * sweep_range
        else:
            pi_duration_ns = float("nan")
            num_periods = float("nan")

        nan_fail = not (np.isfinite(a) and np.isfinite(f) and np.isfinite(pi_duration_ns))
        chi2_fail = q_chi2 > 2.0
        success = not nan_fail and not chi2_fail

        fit_results[q] = FitParameters(
            pi_duration_ns=pi_duration_ns,
            num_periods=num_periods,
            chi2=q_chi2,
            success=success,
            decay_time_ns=decay_time_ns,
            damped=damped,
        )

    return ds_fit, fit_results
