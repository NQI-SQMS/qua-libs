# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Post-selection and peak fitting for the Fock-ladder preparation fidelity node.

The node streams, per shot and per frequency point, the measured state plus the three
filter flags. Everything here runs offline on those arrays, so the filter chain can be
re-cut without going back to the fridge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

#: Cumulative filter chain, in the order it is applied. Each stage ANDs in one more
#: flag, so the pass rates are monotonically decreasing and directly comparable.
FILTER_CHAIN = ["total", "vacuum", "vacuum_ff", "vacuum_ff_parity"]

FILTER_LABELS = {
    "total": "Total",
    "vacuum": "Vacuum filtered",
    "vacuum_ff": "Vacuum + FF filtered",
    "vacuum_ff_parity": "Vac + FF + Parity filtered",
}


@dataclass
class FockPrepFit:
    """Fit + yield summary for one Fock level."""

    fock_level: int
    frequency_hz: float = float("nan")
    """Fitted peak centre, as a detuning [Hz] from the expected ge frequency at this level."""
    delta_f_focka_hz: float = float("nan")
    """Deviation of the measured dispersive shift from the linear N x chi prediction [Hz]."""
    fwhm_hz: float = float("nan")
    peak_height: float = float("nan")
    """Lorentzian amplitude of the fitted peak — the preparation-fidelity proxy."""
    baseline: float = float("nan")
    lineshape: str = ""
    """Which model was fitted ('gaussian' follows the probe pulse envelope)."""
    pass_rates: Dict[str, float] = field(default_factory=dict)
    """Cumulative pass rate of each stage in FILTER_CHAIN (always 1.0 for 'total')."""
    ff_rung_rates: List[float] = field(default_factory=list)
    """Per-rung feedforward accept rate, rung 0 .. fock_level-1. Empty when FF is off."""
    n_accepted: float = float("nan")
    """Mean surviving shots per frequency point on the fitted trace."""
    success: bool = False
    reason: str = ""


def orient_raw(arr, n_freq: int, name: str = "array") -> np.ndarray:
    """Return a per-shot array as (n_shots, n_freq), whatever orientation it arrived in.

    The QUA ``buffer(n_freq).save_all(...)`` handles do not reliably come back as
    (shots, freq) -- on QOP/qm-qua they can arrive transposed. Assuming one orientation
    silently averaged along the wrong axis, which produced an all-NaN trace and a
    cryptic "0 finite points" fit failure instead of an error. So assert the shape
    rather than trust it.
    """
    a = np.asarray(arr)
    orig = (a.shape, a.dtype)

    # A buffered save_all handle can come back as one record per shot with the
    # n_freq vector nested inside (structured or object dtype), which np.asarray
    # leaves as a length-n_shots 1-D array. Unpack that before judging the shape.
    if a.dtype == object or a.dtype.names is not None or a.dtype.subdtype is not None:
        a = np.array(a.tolist())

    a = np.squeeze(a)  # drops stray length-1 axes, e.g. (n_shots, 1, n_freq)

    if a.ndim == 1:
        if a.size % n_freq == 0:
            a = a.reshape(-1, n_freq)
        elif a.size == n_freq:
            a = a[np.newaxis, :]
    elif a.ndim == 2:
        if a.shape[1] != n_freq and a.shape[0] == n_freq:
            a = a.T
    elif a.ndim > 2:
        # Flatten every leading axis into "shots" as long as the last one is n_freq.
        if a.shape[-1] == n_freq:
            a = a.reshape(-1, n_freq)

    if a.ndim != 2 or a.shape[1] != n_freq:
        raise ValueError(
            f"{name}: cannot orient to (n_shots, n_freq={n_freq}). "
            f"Received shape={orig[0]} dtype={orig[1]}; after unpacking shape={a.shape}. "
            "This usually means the QUA stream buffer and the sweep length disagree."
        )
    return a


def cumulative_masks(
    vac_raw: Optional[np.ndarray],
    ff_raw: Optional[np.ndarray],
    par_raw: Optional[np.ndarray],
    shape: tuple,
) -> Dict[str, np.ndarray]:
    """Build the four cumulative accept masks of FILTER_CHAIN.

    A filter that was switched off contributes an all-True mask, so its stage simply
    repeats the previous trace instead of vanishing from the plot — which keeps the
    legend and the bar chart the same shape whatever was enabled.

    Args:
        vac_raw/ff_raw/par_raw: Per-shot flag arrays (shots, freq), or None if off.
        shape:                  Shape of the state array, used for the all-True default.

    Returns:
        ``{stage_name: bool mask}`` for every stage in FILTER_CHAIN.
    """
    ones = np.ones(shape, dtype=bool)

    def _as_mask(arr):
        if arr is None:
            return ones
        m = orient_raw(arr, shape[1], "filter flag").astype(bool)
        if m.shape != shape:
            raise ValueError(f"filter flag shape {m.shape} != state shape {shape}")
        return m

    vac = _as_mask(vac_raw)
    ff = _as_mask(ff_raw)
    par = _as_mask(par_raw)

    return {
        "total": ones,
        "vacuum": vac,
        "vacuum_ff": vac & ff,
        "vacuum_ff_parity": vac & ff & par,
    }


def post_selected_trace(
    state_raw: np.ndarray,
    mask: np.ndarray,
    min_accepted_shots: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Average the per-shot states over accepted shots only, per frequency point.

    Frequency points with fewer than ``min_accepted_shots`` survivors come back as NaN
    rather than as a loud average of three shots — a filter chain that empties out at
    the peak should look empty, not look like signal.

    Args:
        state_raw:          (shots, freq) per-shot measured state.
        mask:               (shots, freq) accept mask.
        min_accepted_shots: Below this, the point is NaN.

    Returns:
        ``(trace, n_accepted)`` — both length ``freq``.
    """
    state_raw = np.asarray(state_raw, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    n_accepted = mask.sum(axis=0).astype(float)
    totals = np.where(mask, state_raw, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        trace = totals / n_accepted
    trace[n_accepted < max(1, min_accepted_shots)] = np.nan
    return trace, n_accepted


#: Gaussian FWHM / sigma.
_FWHM_PER_SIGMA = 2.3548200450309493


def _gaussian(f, a, f0, fwhm, c):
    sigma = fwhm / _FWHM_PER_SIGMA
    return c + a * np.exp(-((f - f0) ** 2) / (2.0 * sigma**2))


def _lorentzian(f, a, f0, fwhm, c):
    return c + a * (fwhm / 2) ** 2 / ((f - f0) ** 2 + (fwhm / 2) ** 2)


#: Both models take (amplitude, centre, FWHM, baseline), so the caller does not care which.
LINESHAPES = {"gaussian": _gaussian, "lorentzian": _lorentzian}


def _fit_peak(x: np.ndarray, y: np.ndarray, span_hz: float, lineshape: str = "gaussian"):
    """Fit the probe's excitation profile.

    The lineshape should follow the probe pulse, not the convention of a CW
    spectroscopy node. A number-selective pulse with a gaussian envelope gives a
    roughly gaussian profile whose width is set by its Rabi frequency (~1/2T); a
    Lorentzian has far heavier wings and visibly overshoots the tails of real data,
    which inflates the fitted FWHM and drags the baseline. Gaussian is the default
    here for that reason; 'lorentzian' stays available for a saturated/CW-like probe.
    """
    model = LINESHAPES.get(lineshape)
    if model is None:
        raise ValueError(f"unknown lineshape {lineshape!r}; expected one of {sorted(LINESHAPES)}")

    good = np.isfinite(y)
    if good.sum() < 5:
        raise ValueError(f"only {int(good.sum())} finite points")
    x, y = x[good], y[good]

    window = min(11, max(3, (len(y) // 4) * 2 + 1))
    y_smooth = savgol_filter(y, window_length=window, polyorder=2) if len(y) > window else y
    peak_idx = int(np.argmax(y_smooth))

    baseline = float(np.median(y))
    p0 = [float(y_smooth[peak_idx]) - baseline, float(x[peak_idx]), span_hz * 0.15, baseline]
    bounds = ([0, x.min(), 1e3, -np.inf], [1.5, x.max(), span_hz, np.inf])
    popt, _ = curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=5000)
    return popt, model


def process_level(
    fock_level: int,
    detuning_hz: np.ndarray,
    state_raw: np.ndarray,
    vac_raw: Optional[np.ndarray],
    ff_raw: Optional[np.ndarray],
    par_raw: Optional[np.ndarray],
    ff_rung_rates: Optional[List[float]],
    chi_hz: float,
    chi_k_estimate: float,
    span_hz: float,
    fit_on_filter: str = "vacuum_ff_parity",
    min_accepted_shots: int = 20,
    min_peak_height: float = 0.1,
    max_fwhm_fraction: float = 0.9,
    max_centre_offset_in_chi: float = 0.4,
    lineshape: str = "gaussian",
) -> tuple[Dict[str, np.ndarray], FockPrepFit]:
    """Post-select, fit and summarise one Fock level.

    Args:
        fock_level:         Photon number N this trace prepared.
        detuning_hz:        Sweep axis [Hz], relative to the expected ge frequency at |N>.
        state_raw:          (shots, freq) per-shot measured state.
        vac_raw/ff_raw/par_raw: (shots, freq) per-shot filter flags, or None if off.
        ff_rung_rates:      Per-rung feedforward accept rates, or None.
        chi_hz:             pair.chi [Hz].
        chi_k_estimate:     centre_if - ge_base_if, i.e. the shift the sweep was centred on.
        span_hz:            Sweep span, used to bound the fitted linewidth.
        fit_on_filter:      Which cumulative trace to fit.
        min_accepted_shots: Minimum survivors for a frequency point to be used.

    Returns:
        ``(traces, fit)`` where ``traces`` maps each FILTER_CHAIN stage to its averaged
        trace, plus ``"fit"`` holding the evaluated Lorentzian (NaN when the fit failed).
    """
    n_freq = len(np.asarray(detuning_hz))
    state_raw = orient_raw(state_raw, n_freq, f"state_raw_{fock_level}").astype(np.float64)
    shape = state_raw.shape

    masks = cumulative_masks(vac_raw, ff_raw, par_raw, shape)

    traces: Dict[str, np.ndarray] = {}
    pass_rates: Dict[str, float] = {}
    counts: Dict[str, np.ndarray] = {}
    for stage in FILTER_CHAIN:
        traces[stage], counts[stage] = post_selected_trace(state_raw, masks[stage], min_accepted_shots)
        pass_rates[stage] = float(np.mean(masks[stage]))

    fit = FockPrepFit(
        fock_level=fock_level,
        pass_rates=pass_rates,
        ff_rung_rates=list(ff_rung_rates) if ff_rung_rates else [],
        n_accepted=float(np.mean(counts[fit_on_filter])),
    )

    x = np.asarray(detuning_hz, dtype=float)
    y = traces.get(fit_on_filter, traces["total"])

    # Distinguish "the filter chain emptied the trace" from "the peak would not fit".
    # Both used to surface as a bare curve_fit failure, which pointed at the wrong thing.
    starved = int(np.sum(counts[fit_on_filter] < max(1, min_accepted_shots)))
    if starved == len(x):
        fit.success = False
        fit.reason = (
            f"every point has fewer than min_accepted_shots={min_accepted_shots} surviving "
            f"shots (max {int(counts[fit_on_filter].max())} of {shape[0]}); the '{fit_on_filter}' "
            f"chain passes {pass_rates[fit_on_filter] * 100:.1f}% -- raise num_shots, lower "
            f"min_accepted_shots, or fit a looser filter via fit_on_filter"
        )
        traces["fit"] = np.full(len(x), np.nan)
        return traces, fit

    try:
        popt, model = _fit_peak(x, y, span_hz, lineshape)
        fit.peak_height = float(popt[0])
        fit.frequency_hz = float(popt[1])
        fit.fwhm_hz = float(abs(popt[2]))
        fit.baseline = float(popt[3])
        fit.lineshape = lineshape
        # Deviation of the measured shift from the linear N x chi prediction.
        fit.delta_f_focka_hz = float(chi_k_estimate) + fit.frequency_hz - fock_level * float(chi_hz)
        traces["fit"] = model(x, *popt)

        # Quality gates. curve_fit returns a "successful" fit for a trace with no peak
        # in it -- the width simply rails against the bound and the centre lands
        # wherever the noise is highest. Writing that to delta_f_focka would corrupt
        # the calibration, so a railed or shallow fit counts as a failure.
        if fit.fwhm_hz >= max_fwhm_fraction * span_hz:
            fit.success = False
            fit.reason = (
                f"fitted FWHM {fit.fwhm_hz * 1e-3:.0f} kHz railed against the sweep span "
                f"({span_hz * 1e-3:.0f} kHz): there is no resolved peak in this window. "
                "Widen frequency_span_in_mhz, or fix the preparation/probe first."
            )
        elif fit.peak_height < min_peak_height:
            fit.success = False
            fit.reason = (
                f"fitted peak height {fit.peak_height:.3f} is below min_peak_height="
                f"{min_peak_height}: the trace is consistent with no peak."
            )
        elif chi_hz and abs(fit.frequency_hz) > max_centre_offset_in_chi * abs(chi_hz):
            # The sweep is centred on the expected frequency for THIS level, so a peak
            # a sizeable fraction of |chi| away is almost certainly a neighbouring Fock
            # level -- a failed preparation leaves population at n != fock_level, and
            # curve_fit will happily latch onto whichever peak is tallest.
            neighbour = fit.frequency_hz / chi_hz
            fit.success = False
            fit.reason = (
                f"fitted centre is {fit.frequency_hz * 1e-3:+.0f} kHz from the expected "
                f"frequency for |{fock_level}>, i.e. {neighbour:+.2f} x chi -- that is the "
                f"n={fock_level + round(neighbour)} peak, not n={fock_level}. The "
                "preparation is leaving population at the wrong Fock level."
            )
        else:
            fit.success = True
    except Exception as exc:  # noqa: BLE001 - a failed fit is a result, not a crash
        fit.success = False
        fit.reason = f"{type(exc).__name__}: {exc}"
        traces["fit"] = np.full(len(x), np.nan)

    return traces, fit


def log_fitted_results(fits: Dict[int, FockPrepFit], log_callable=None) -> None:
    """Report each level's yield and fitted peak."""
    if log_callable is None:
        log_callable = print

    for level in sorted(fits):
        f = fits[level]
        rates = " ".join(f"{s}={f.pass_rates.get(s, float('nan')) * 100:.1f}%" for s in FILTER_CHAIN[1:])
        if f.success:
            log_callable(
                f"Fock |{level}>: peak={f.peak_height:.3f} at {f.frequency_hz * 1e-3:+.1f} kHz "
                f"(FWHM {f.fwhm_hz * 1e-3:.1f} kHz, delta_f_focka={f.delta_f_focka_hz * 1e-3:+.1f} kHz) "
                f"| pass {rates} | {f.n_accepted:.0f} shots/pt"
            )
        else:
            log_callable(f"Fock |{level}>: FIT FAILED ({f.reason}) | pass {rates} | {f.n_accepted:.0f} shots/pt")

        if f.ff_rung_rates:
            worst = int(np.argmin(f.ff_rung_rates))
            log_callable(
                f"            FF per-rung accept: min {f.ff_rung_rates[worst] * 100:.1f}% at rung {worst} "
                f"(f{worst}g{worst + 1}); "
                + ", ".join(f"r{j}={r * 100:.0f}%" for j, r in enumerate(f.ff_rung_rates))
            )
