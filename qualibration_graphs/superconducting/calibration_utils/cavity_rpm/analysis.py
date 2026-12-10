# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""
Analysis for the cavity Rabi Population Measurement (RPM).

All three sequences the node can run reduce to the same estimator.  Each produces
two sweeps of the same oscillation:

  reference arm  -- the transition is driven from a deterministically prepared
                    state, so its Rabi amplitude A_ref is the full contrast and
                    stands for "the population that was in Fock |n-1>" (~1).
  signal arm     -- the same drive, applied to the undisturbed thermal state, so
                    its amplitude A_sig stands for "the population that was in
                    Fock |n>".

Taking the ratio of two amplitudes measured with the *same* pulse and the *same*
readout cancels the readout contrast, the discrimination fidelity and any uniform
pulse-calibration error -- which is the whole reason RPM reaches the sub-percent
regime where a direct population readout cannot:

    P_th = A_sig / (A_sig + A_ref)

P_th is the population of |n> relative to |n> + |n-1>, so the mean photon number
follows from the two-level truncation:

    n_bar = P_th / (1 - P_th)

and the effective mode temperature from detailed balance at the cavity frequency:

    T_eff [mK] = 47.99 * f[GHz] / ln(1/P_th - 1)

Locking the signal arm to the reference
---------------------------------------
Both arms drive the same transition with the same pulse, so the signal arm has no
frequency and no phase of its own: the sequence fixes them.  The phase relation is
a property of the method -- 'sideband_duration' and 'sideband_ef_amp' put the
signal arm in antiphase with the reference (cos^2 against sin^2), while
'selective_ge_amp' puts the two arms in phase (both sin^2).

With f and phi locked, the fit is linear in the amplitude: A_sig becomes a signed
Gaussian projection of the data onto the known oscillation, centred on zero when
there is no population.  Letting them float instead makes A_sig a Rayleigh-like
magnitude with a positive bias of order its own error bar -- which at the 0.1 %
level is the entire signal.  That is why locking is the default.

Upper bounds
------------
The interesting regime is the one where the signal arm shows no oscillation at
all.  When A_sig is smaller than ``upper_bound_sigma`` standard errors (a test
that only means anything because the locked projection is signed and unbiased),
the fit is treated as a non-detection and the result is reported as the bound
obtained by inflating A_sig to A_sig + k*sigma.  This is what a published
"n_th < 0.1 %" actually is.

Success
-------
Gated on the *reference* arm: it is the one that must oscillate, and if it does
not then the denominator of the ratio is noise and any population it implies is
fiction.  A flat SIGNAL arm, by contrast, is a result, not a failure.

Source: the RPM notebooks of the SQMS two-cell cavity measurement
(``4_13_alice_f0g1_RPM``, ``3_17_alice_rabi_population_measurement_*``,
``3_6_alice_rabi_population_measurement``).
"""
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr
from lmfit import Model, Parameter

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V
from calibration_utils.shared import _get_cavity_mode


# Scale-normalised chi^2: SS_res / ((N - 4) * A^2).  Same convention as power_rabi
# and the transmon RPM node.  Above this, the reference oscillation was not resolved.
CHI2_THRESHOLD = 2.0

# Below this population the T_eff error formula diverges; the uncertainty is dropped.
_P_TH_MIN_FOR_ERR = 1e-4  # 0.01 %

# mK per GHz in T = C * f / ln(1/p - 1); C = h * 1e9 / k_B in mK.
_MK_PER_GHZ = 47.99

# A reference arm whose values never move is not a measurement at all; the
# scale-normalised chi^2 is 0/0 on such data and would wave it through.
_DEGENERATE_PTP = 1e-9

# Phase of the signal arm relative to the reference arm, set by the sequence.
# cos^2 against sin^2 is antiphase; sin^2 against sin^2 is in phase.
_SIGNAL_PHASE_OFFSET = {
    "sideband_duration": np.pi,
    "sideband_ef_amp": np.pi,
    "selective_ge_amp": 0.0,
}


@dataclass
class CavityRPMFit:
    """Fit results for one transmon's cavity RPM experiment."""

    # -- fitted amplitudes --------------------------------------------------------
    amp_ref: float = float("nan")
    """Rabi amplitude of the reference arm (full contrast)."""
    amp_ref_err: float = float("nan")
    """1-sigma uncertainty on amp_ref from the lmfit covariance."""
    amp_sig: float = float("nan")
    """Rabi amplitude of the signal arm (proportional to the probed population).
    SIGNED when the arm is locked to the reference: a negative value means the
    projection came out on the wrong side of zero, which is what noise does."""
    amp_sig_err: float = float("nan")
    """1-sigma uncertainty on amp_sig from the lmfit covariance."""

    # -- derived quantities -------------------------------------------------------
    thermal_population: float = float("nan")
    """P_th = A_sig / (A_sig + A_ref).  An upper bound when is_upper_bound is True."""
    thermal_population_err: float = float("nan")
    """1-sigma uncertainty on P_th.  NaN when the result is an upper bound."""
    is_upper_bound: bool = False
    """True when the signal arm showed no oscillation above the noise, so
    thermal_population is the k-sigma bound rather than a measured value."""
    mean_photon_number: float = float("nan")
    """n_bar = P_th / (1 - P_th), the two-level-truncated mean occupation."""
    effective_temperature_mk: float = float("nan")
    """Effective mode temperature [mK] from P_th and the cavity frequency."""
    effective_temperature_mk_err: float = float("nan")
    """1-sigma uncertainty on T_eff [mK].  NaN for upper bounds or tiny P_th."""
    mode_frequency_hz: float = float("nan")
    """Cavity mode frequency used for the temperature conversion [Hz]."""

    # -- fit quality --------------------------------------------------------------
    chi2_ref: float = float("nan")
    """Scale-normalised chi^2 of the reference arm.  > CHI2_THRESHOLD -> FAIL."""
    chi2_sig: float = float("nan")
    """Scale-normalised chi^2 of the signal arm (informational; huge when P_th ~ 0)."""

    # -- curve reconstruction (plotting) ------------------------------------------
    freq_ref: float = float("nan")
    phi_ref: float = float("nan")
    offset_ref: float = float("nan")
    freq_sig: float = float("nan")
    phi_sig: float = float("nan")
    offset_sig: float = float("nan")

    success: bool = False
    failure_reason: str = ""
    """Why the reference arm was rejected; empty when success is True."""


# -- fit helpers ------------------------------------------------------------------

def _cosine(x, A, f, phi, offset):
    return A * np.cos(2 * np.pi * f * x + phi) + offset


def _fft_seed(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (A0, f0, phi0, offset0) initial guesses from the FFT of y(x)."""
    y_sub = y - np.mean(y)
    n = len(x)
    dt = float(x[1] - x[0])
    yf = np.fft.rfft(y_sub)
    xf = np.fft.rfftfreq(n, dt)
    mags = np.abs(yf[1:])
    freqs = xf[1:]
    if len(freqs) == 0 or np.max(mags) == 0:
        return 0.0, 1.0 / (x[-1] - x[0]), 0.0, float(np.mean(y))
    idx = int(np.argmax(mags))
    return (
        float(2 * mags[idx] / n),
        float(freqs[idx]),
        float(np.angle(yf[1:][idx])),
        float(np.mean(y)),
    )


def _fit_cosine(
    x: np.ndarray,
    y: np.ndarray,
    locked_freq: Optional[float] = None,
    locked_phase: Optional[float] = None,
):
    """Fit y = A*cos(2*pi*f*x + phi) + offset.

    Free (both locks None): A, f, phi and offset all vary, with A constrained
    non-negative.  Used for the reference arm, which defines the oscillation.

    Locked (both locks given): f and phi are held, so the model is linear in A and
    offset.  A is then a SIGNED projection with a proper Gaussian error bar, which
    is what makes the "is this consistent with zero?" test meaningful.
    """
    if len(x) < 5:
        return None
    a0, f0, phi0, off0 = _fft_seed(x, y)
    model = Model(_cosine, independent_vars=["x"])

    if locked_freq is not None and locked_phase is not None and np.isfinite(locked_freq):
        basis = np.cos(2 * np.pi * locked_freq * x + locked_phase)
        a_params = dict(
            A=Parameter("A", value=float(2.0 * np.mean((y - np.mean(y)) * basis))),
            f=Parameter("f", value=float(locked_freq), vary=False),
            phi=Parameter("phi", value=float(locked_phase), vary=False),
        )
    else:
        freqs_all = np.fft.rfftfreq(len(x), x[1] - x[0])
        a_params = dict(
            A=Parameter("A", value=max(a0, 1e-9), min=0),
            f=Parameter("f", value=f0, min=float(freqs_all[1]) * 0.3,
                        max=float(freqs_all[-1]) * 3.0),
            phi=Parameter("phi", value=phi0),
        )
    try:
        return model.fit(y, x=x, offset=Parameter("offset", value=off0), **a_params)
    except Exception:
        return None


def _stderr(result, name: str) -> float:
    """1-sigma uncertainty of a fitted parameter, or NaN when unavailable."""
    if result is None or result.params[name].stderr is None:
        return float("nan")
    return abs(float(result.params[name].stderr))


def _chi2_norm(x, y, A, f, phi, offset, n_free: int = 4) -> float:
    """chi^2 = SS_res / ((N - n_free) * A^2).  inf when A <= 0."""
    if A <= 0 or len(x) <= n_free:
        return float("inf")
    residuals = y - _cosine(x, A, f, phi, offset)
    return float(np.sum(residuals**2)) / ((len(x) - n_free) * A**2)


# -- physics ----------------------------------------------------------------------

def _effective_temperature_mk(freq_hz: float, p_th: float) -> float:
    """Effective temperature [mK] from a population and a transition frequency."""
    if not np.isfinite(freq_hz) or freq_hz <= 0:
        return float("nan")
    if not np.isfinite(p_th) or p_th <= 0 or p_th >= 0.5:
        # p >= 0.5 is an inverted population: no equilibrium temperature exists.
        return float("nan")
    return (_MK_PER_GHZ * freq_hz / 1e9) / np.log(1.0 / p_th - 1.0)


def _effective_temperature_mk_err(freq_hz: float, p_th: float, p_th_err: float) -> float:
    """1-sigma uncertainty on T_eff [mK].  From T = C / ln((1-p)/p),
    dT/dp = T^2 / (C * p * (1-p))."""
    if not np.isfinite(p_th_err) or p_th < _P_TH_MIN_FOR_ERR or p_th >= 0.5:
        return float("nan")
    t_eff = _effective_temperature_mk(freq_hz, p_th)
    if not np.isfinite(t_eff) or t_eff <= 0:
        return float("nan")
    c = _MK_PER_GHZ * freq_hz / 1e9
    return t_eff**2 * p_th_err / (c * p_th * (1.0 - p_th))


def _mode_frequency_hz(node: QualibrationNode) -> float:
    """Cavity mode frequency [Hz], or NaN when it is not set in QuAM."""
    try:
        cav_mode = _get_cavity_mode(node)
        freq = getattr(cav_mode.cavity_mode_drive, "RF_frequency", None)
        return float(freq) if freq is not None else float("nan")
    except Exception:
        return float("nan")


# -- public API -------------------------------------------------------------------

def process_raw_datasets(
    ds_ref: xr.Dataset,
    ds_sig: xr.Dataset,
    node: QualibrationNode,
) -> Tuple[xr.Dataset, xr.Dataset]:
    """Convert I/Q to volts on both arms when state discrimination is off."""
    if not node.parameters.use_state_discrimination:
        ds_ref = convert_IQ_to_V(ds_ref, node.namespace["qubits"])
        ds_sig = convert_IQ_to_V(ds_sig, node.namespace["qubits"])
    return ds_ref, ds_sig


def fit_raw_data(
    ds_ref: xr.Dataset,
    ds_sig: xr.Dataset,
    node: QualibrationNode,
) -> Dict[str, CavityRPMFit]:
    """Fit both arms and extract the probed population for each transmon."""
    qubits = node.namespace["qubits"]
    discriminated = bool(node.parameters.use_state_discrimination)
    signal = "state" if discriminated else "I"
    x = ds_ref.sweep.values.astype(float)
    lock = bool(getattr(node.parameters, "lock_signal_to_reference", True))
    k_sigma = float(getattr(node.parameters, "upper_bound_sigma", 2.0))
    min_contrast = float(getattr(node.parameters, "min_reference_amplitude", 0.15))
    method = getattr(node.parameters, "rpm_method", "sideband_duration")
    phase_offset = _SIGNAL_PHASE_OFFSET.get(method, np.pi)
    f_mode = _mode_frequency_hz(node)

    fit_results: Dict[str, CavityRPMFit] = {}
    for qubit in qubits:
        q = qubit.name
        y_ref = getattr(ds_ref.sel(qubit=q), signal).values.astype(float)
        y_sig = getattr(ds_sig.sel(qubit=q), signal).values.astype(float)

        # -- reference arm: free fit, this is the one that must oscillate ---------
        if float(np.ptp(y_ref)) < _DEGENERATE_PTP:
            fit_results[q] = CavityRPMFit(
                mode_frequency_hz=f_mode,
                success=False,
                failure_reason="reference arm is constant: no oscillation to normalise against",
            )
            continue

        res_ref = _fit_cosine(x, y_ref)
        if res_ref is None or not res_ref.success:
            fit_results[q] = CavityRPMFit(
                mode_frequency_hz=f_mode, success=False,
                failure_reason="reference arm fit did not converge",
            )
            continue

        a_ref = abs(float(res_ref.values["A"]))
        a_ref_err = _stderr(res_ref, "A")
        f_ref = float(res_ref.values["f"])
        phi_ref = float(res_ref.values["phi"])
        off_ref = float(res_ref.values["offset"])
        c2_ref = _chi2_norm(x, y_ref, a_ref, f_ref, phi_ref, off_ref)

        # -- signal arm: locked to the reference unless told otherwise ------------
        res_sig = _fit_cosine(
            x, y_sig,
            locked_freq=f_ref if lock else None,
            locked_phase=phi_ref + phase_offset if lock else None,
        )
        if res_sig is None:
            fit_results[q] = CavityRPMFit(
                amp_ref=a_ref, amp_ref_err=a_ref_err,
                freq_ref=f_ref, phi_ref=phi_ref, offset_ref=off_ref,
                chi2_ref=c2_ref, mode_frequency_hz=f_mode, success=False,
                failure_reason="signal arm fit did not converge",
            )
            continue

        # Signed when locked (the sequence fixes the phase), magnitude when free.
        a_sig_raw = float(res_sig.values["A"])
        a_sig = a_sig_raw if lock else abs(a_sig_raw)
        a_sig_err = _stderr(res_sig, "A")
        f_sig = float(res_sig.values["f"])
        phi_sig = float(res_sig.values["phi"])
        off_sig = float(res_sig.values["offset"])
        c2_sig = _chi2_norm(x, y_sig, abs(a_sig), f_sig, phi_sig, off_sig,
                            n_free=2 if lock else 4)

        # -- non-detection check --------------------------------------------------
        is_bound = bool(np.isfinite(a_sig_err) and a_sig < k_sigma * a_sig_err)
        a_sig_eff = max(a_sig + k_sigma * a_sig_err, 0.0) if is_bound else a_sig

        den = a_sig_eff + a_ref
        if den > 0:
            p_th = a_sig_eff / den
            if is_bound or not (np.isfinite(a_sig_err) and np.isfinite(a_ref_err)):
                p_th_err = float("nan")
            else:
                # dP/dA_sig = A_ref/den^2, dP/dA_ref = -A_sig/den^2
                p_th_err = np.sqrt(
                    (a_ref / den**2 * a_sig_err) ** 2 + (a_sig / den**2 * a_ref_err) ** 2
                )
        else:
            p_th = float("nan")
            p_th_err = float("nan")

        n_bar = p_th / (1.0 - p_th) if np.isfinite(p_th) and p_th < 1.0 else float("nan")
        t_eff = _effective_temperature_mk(f_mode, p_th)
        t_eff_err = (
            float("nan") if is_bound else _effective_temperature_mk_err(f_mode, p_th, p_th_err)
        )

        # Gate on the reference arm only: it is the denominator of the ratio, and a
        # flat signal arm is the expected result for a cold mode.
        reason = ""
        if c2_ref > CHI2_THRESHOLD:
            reason = f"reference arm chi2 {c2_ref:.2f} exceeds {CHI2_THRESHOLD}"
        elif discriminated and a_ref < min_contrast:
            # Without a real population swing in the reference arm, the ratio is
            # dividing by noise -- which is how a dead sequence reports n_th ~ 1.
            reason = (
                f"reference arm contrast {a_ref:.3f} below min_reference_amplitude "
                f"{min_contrast:.3f}"
            )
        elif not (np.isfinite(p_th) and 0.0 <= p_th < 1.0):
            reason = "population estimate out of range"

        fit_results[q] = CavityRPMFit(
            amp_ref=a_ref, amp_ref_err=a_ref_err,
            amp_sig=a_sig, amp_sig_err=a_sig_err,
            thermal_population=p_th,
            thermal_population_err=p_th_err,
            is_upper_bound=is_bound,
            mean_photon_number=n_bar,
            effective_temperature_mk=t_eff,
            effective_temperature_mk_err=t_eff_err,
            mode_frequency_hz=f_mode,
            chi2_ref=c2_ref, chi2_sig=c2_sig,
            freq_ref=f_ref, phi_ref=phi_ref, offset_ref=off_ref,
            freq_sig=f_sig, phi_sig=phi_sig, offset_sig=off_sig,
            success=(reason == ""),
            failure_reason=reason,
        )

    return fit_results


def format_population(res: dict) -> str:
    """One-line rendering of the population, bound-aware.  Shared by log and plot."""
    p = res.get("thermal_population", float("nan"))
    p_err = res.get("thermal_population_err", float("nan"))
    if not np.isfinite(p):
        return "N/A"
    if res.get("is_upper_bound", False):
        return f"< {100 * p:.4f} %"
    if np.isfinite(p_err):
        return f"({100 * p:.4f} +/- {100 * p_err:.4f}) %"
    return f"{100 * p:.4f} %"


def format_temperature(res: dict) -> str:
    """One-line rendering of the effective temperature, bound-aware."""
    t = res.get("effective_temperature_mk", float("nan"))
    t_err = res.get("effective_temperature_mk_err", float("nan"))
    if not np.isfinite(t):
        return "N/A"
    if res.get("is_upper_bound", False):
        return f"< {t:.1f} mK"
    if np.isfinite(t_err):
        return f"({t:.1f} +/- {t_err:.1f}) mK"
    return f"{t:.1f} mK"


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        status = "SUCCESS" if res["success"] else f"FAIL ({res.get('failure_reason', '')})"
        bound_note = (
            "   (signal arm consistent with zero -> upper bound)"
            if res.get("is_upper_bound", False)
            else ""
        )
        n_bar = res.get("mean_photon_number", float("nan"))
        log_callable(
            f"Cavity RPM results for {q}: {status}{bound_note}\n"
            f"\tA_ref = {res['amp_ref']:.5f} +/- {res.get('amp_ref_err', float('nan')):.5f}\n"
            f"\tA_sig = {res['amp_sig']:.5f} +/- {res.get('amp_sig_err', float('nan')):.5f}\n"
            f"\tchi2_ref = {res.get('chi2_ref', float('nan')):.3f}  (threshold {CHI2_THRESHOLD})\n"
            f"\tchi2_sig = {res.get('chi2_sig', float('nan')):.3f}  (informational)\n"
            f"\tP_th  = {format_population(res)}\n"
            f"\tn_bar = {n_bar:.3e}\n"
            f"\tT_eff = {format_temperature(res)}"
        )
