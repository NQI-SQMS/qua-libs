# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the fNgN1 sideband coherence / SWAP-fidelity calibration.

The qubit is prepared in |f,k> and the f{k}g{k+1} sideband is driven *continuously*
for a swept duration, with gef readout at the end.  The surviving |f,k> population
oscillates into |g,k+1> and back, and is fit to a damped vacuum-Rabi model with two
*independent* envelopes::

    P_f(t) = amp * 1/2 * exp(-kappa1 * t) * [1 + exp(-kappa_phi * t) * cos(2 g t + phase)]

Three features of one curve carry three different numbers:

* ``g``        — the oscillation frequency.  The fringe runs at ``2g``, so a window
  holding many periods pins it down very tightly (precision scales as 1/T, not as
  1/sqrt(shots)).
* ``kappa1``   — the decay of the oscillation *midline*: population leaving the
  {|f,k>, |g,k+1>} manifold altogether (f->e->g relaxation plus cavity loss).
* ``kappa_phi``— the decay of the oscillation *contrast*.  The envelope collapses at
  ``kappa1 + kappa_phi`` while the midline collapses at ``kappa1``, and it is that
  difference which makes pure dephasing separable from relaxation.

From the three, the fidelity of one full SWAP follows in closed form (see
:func:`swap_fidelity_from_rates`).

Both the model and the seeding strategy follow Taeyoon Kim's ``FitSuite.fit_beamsplitter``
and the ``alice_f0g1_fidelity`` measurement node from the DR7 run-8 tree.  The seeding
matters more than it looks: this is a five-parameter fit to a curve with ~100 fringes,
and a naive initial guess lands in a local minimum with an aliased ``g`` essentially
every time.

Distinct from the two neighbouring numbers on ``SidebandTransition``:

* ``T2ramsey`` (node 06c) is the *undriven* Ramsey coherence of the sideband.
* ``decay`` (node 20) is a single lumped constant from a train of discrete calibrated
  pi-pulses, so it also absorbs per-pulse coherent calibration error.

This node measures the continuously driven transition itself, and splits the loss into
its relaxation and dephasing parts.
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

try:  # optional, only needed for non-uniform duration sweeps
    from scipy.signal import lombscargle
except ImportError:  # pragma: no cover - scipy always ships it in practice
    lombscargle = None

from qualibrate import QualibrationNode


PARAM_NAMES = ("amp", "kappa1", "kappa_phi", "g", "phase")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def beamsplitter(t, amp, kappa1, kappa_phi, g, phase):
    """Damped vacuum-Rabi model of the driven f{k}g{k+1} sideband.

    Args:
        t: Drive duration. Any time unit; ``kappa1``/``kappa_phi``/``g`` must be
            expressed in its reciprocal (this module works in microseconds).
        amp: Overall scale. Unity for a perfect |f,k> preparation and readout.
        kappa1: Relaxation rate out of the {|f,k>, |g,k+1>} manifold.
        kappa_phi: *Pure* dephasing rate between the two levels.
        g: Sideband coupling in angular units, so the fringe runs at ``2g``.
        phase: Fringe phase offset. Absorbs the ramp-up/ramp-down time that sits
            outside the swept flat top.

    Returns:
        The |f,k> population at each ``t``.
    """
    return amp * 0.5 * np.exp(-t * kappa1) * (1 + np.exp(-t * kappa_phi) * np.cos(2 * g * t + phase))


def swap_fidelity_from_rates(kappa1: float, kappa_phi: float, g: float) -> float:
    """Fidelity of one full f{k}g{k+1} SWAP, from the fitted rates.

    A full swap takes ``t_swap = pi / (2g)``.  Over that time the coherent transfer
    loses amplitude at ``kappa1`` and phase at ``kappa_phi``; to first order in
    ``kappa * t_swap`` the two combine into an effective rate ``kappa1 + kappa_phi/2``,
    giving ``F = 1 - (pi/4) * (kappa1 + kappa_phi/2) / g``.

    The first-order form is the one used on the DR7 setup and is accurate while the
    swap is fast compared with both time constants (error ~1e-3 here); it goes
    negative, rather than saturating, if ever handed a gate slower than its own
    coherence.
    """
    return 1.0 - (np.pi / 4.0) * (kappa1 + kappa_phi / 2.0) / g


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def _bin_stats(t: np.ndarray, y: np.ndarray, nbins: int = 40):
    """Return per-bin (centre, midline, half-amplitude) of a fringed trace.

    The midline uses a median and the half-amplitude a 10-90 percentile spread, so a
    handful of outlier shots do not drag either estimate around.
    """
    if len(t) < 8:
        half = 0.5 * (np.percentile(y, 90) - np.percentile(y, 10))
        return np.array([t.mean()]), np.array([np.mean(y)]), np.array([half])

    edges = np.linspace(t.min(), t.max(), nbins + 1)
    mids, means, amps = [], [], []
    for i in range(nbins):
        upper = t < edges[i + 1] if i < nbins - 1 else t <= edges[i + 1]
        m = (t >= edges[i]) & upper
        if np.any(m):
            yy = y[m]
            mids.append(0.5 * (edges[i] + edges[i + 1]))
            means.append(np.median(yy))
            amps.append(0.5 * (np.percentile(yy, 90) - np.percentile(yy, 10)))
    return np.asarray(mids), np.asarray(means), np.asarray(amps)


def _log_slope(x: np.ndarray, y: np.ndarray, fallback_rate: float) -> Tuple[float, float]:
    """Fit ``y = A exp(-k x)`` by linear regression on log y.

    Returns ``(k, A)``, falling back to ``fallback_rate`` when there are too few
    usable points or the trend comes out rising.
    """
    msk = y > (0.05 * np.nanmax(y) if np.isfinite(np.nanmax(y)) else 0.0)
    if np.count_nonzero(msk) >= 3:
        slope, intercept = np.polyfit(x[msk], np.log(y[msk]), 1)
        if slope < 0:
            return -float(slope), float(np.exp(intercept))
        return fallback_rate, float(np.median(y[msk]))
    median = float(np.median(y)) if np.isfinite(np.median(y)) else fallback_rate
    return fallback_rate, median


def _is_uniform(t: np.ndarray, rtol: float = 1e-6) -> bool:
    if len(t) < 3:
        return True
    d = np.diff(np.sort(t))
    return bool(np.allclose(d, d[0], rtol=rtol))


def _guess_fringe_frequency(t: np.ndarray, y_ac: np.ndarray, ksum: float) -> float:
    """Seed the fringe frequency [cycles / time unit] from the AC part of the trace.

    The AC part is first re-inflated by ``exp(+ksum * t)`` so the late, heavily damped
    fringes count as much as the early ones — otherwise the periodogram is dominated
    by the first few microseconds and the frequency estimate is correspondingly poor.
    """
    span = t.max() - t.min()
    if span <= 0:
        return 1.0

    y = np.asarray(y_ac, float) * np.exp(ksum * (t - t.min()))
    dt_med = np.median(np.diff(np.sort(t))) if len(t) > 1 else span
    fmin = max(1.0 / span, 1.0 / (10 * span))
    fmax = max(0.5 / max(dt_med, span / max(len(t) - 1, 1)), fmin * 1.5)

    if _is_uniform(t):
        dt = np.median(np.diff(np.sort(t)))
        freqs = np.fft.rfftfreq(len(t), d=dt)
        spec = np.abs(np.fft.rfft(y - np.mean(y)))
        band = (freqs >= fmin) & (freqs <= fmax) & (freqs > 0)
        if np.any(band):
            return float(max(freqs[np.argmax(spec * band)], fmin))
        return float(fmin)

    freqs = np.linspace(fmin, fmax, 4000)
    if lombscargle is not None:
        power = lombscargle(t - t.min(), y - np.mean(y), 2 * np.pi * freqs, precenter=True)
        return float(freqs[np.argmax(power)])

    # Brute-force least squares if scipy.signal is unavailable.
    t0 = t - t.min()
    best_f, best_rss = float(fmin), np.inf
    for f in freqs:
        w = 2 * np.pi * f
        M = np.column_stack([np.sin(w * t0), np.cos(w * t0), np.ones_like(t0)])
        coef, *_ = np.linalg.lstsq(M, y, rcond=None)
        rss = float(np.sum((y - M @ coef) ** 2))
        if rss < best_rss:
            best_rss, best_f = rss, float(f)
    return best_f


def seed_parameters(t: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Build an initial guess ``(amp, kappa1, kappa_phi, g, phase)`` for :func:`beamsplitter`.

    Strategy: bin the trace, read ``kappa1`` off the decay of the per-bin midline and
    ``kappa1 + kappa_phi`` off the decay of the per-bin fringe amplitude, seed the
    frequency from a periodogram of the de-trended AC part, then recover amplitude and
    phase exactly by linear least squares with those three rates held fixed.
    """
    span = max(t.max() - t.min(), 1e-12)

    mids, means, amps = _bin_stats(t, y)
    k1, amp_mid = _log_slope(mids, means, fallback_rate=1.0 / (5.0 * span))
    ksum, _ = _log_slope(mids, amps, fallback_rate=2.0 / (5.0 * span))
    kphi = max(ksum - k1, 1e-9)

    y_ac = y - amp_mid * np.exp(-k1 * t)
    g = 0.5 * 2 * np.pi * _guess_fringe_frequency(t, y_ac, ksum)

    # With the rates and frequency fixed the model is linear in (midline, sin, cos).
    E_mid = np.exp(-k1 * t)
    E_osc = np.exp(-(k1 + kphi) * t)
    M = np.column_stack([E_mid, E_osc * np.sin(2 * g * t), E_osc * np.cos(2 * g * t)])
    A_mid, a, b = map(float, np.linalg.lstsq(M, y, rcond=None)[0])
    amp = 2.0 * max(0.5 * (abs(A_mid) + abs(np.hypot(a, b))), 1e-12)
    phase = float(np.arctan2(-a, b))

    return amp, k1, kphi, g, phase


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def fit_beamsplitter(t: np.ndarray, y: np.ndarray, p0=None, maxfev: int = 40_000) -> dict:
    """Fit :func:`beamsplitter` to one trace.

    Args:
        t: Drive durations [us].
        y: |f,k> population at each duration.
        p0: Optional ``(amp, kappa1, kappa_phi, g, phase)`` override for the seed.
        maxfev: Iteration budget handed to ``curve_fit``.

    Returns:
        Dict with the fitted parameters, their 1-sigma errors under ``stderr``, the
        ``r2`` of the fit, and ``success``.  On a failed fit the seed values are
        returned with ``success=False`` so callers can still plot something.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t.ndim != 1 or y.shape != t.shape:
        raise ValueError("t and y must be 1-D arrays of equal length")

    finite = np.isfinite(t) & np.isfinite(y)
    t, y = t[finite], y[finite]
    if len(t) < 8:
        raise ValueError(f"Need at least 8 finite points to fit the sideband coherence, got {len(t)}")

    seed = seed_parameters(t, y) if p0 is None else tuple(float(v) for v in p0)
    bounds = ((0.0, 0.0, 0.0, 0.0, -2 * np.pi), (np.inf, np.inf, np.inf, np.inf, 2 * np.pi))
    seed = tuple(np.clip(seed, bounds[0], bounds[1]))

    nan_stderr = {name: float("nan") for name in PARAM_NAMES}
    try:
        popt, pcov = curve_fit(beamsplitter, t, y, p0=seed, bounds=bounds, maxfev=maxfev)
    except Exception as exc:  # noqa: BLE001 - a bad trace must not kill the node
        logging.getLogger(__name__).warning("Sideband coherence fit failed: %s", exc)
        amp, k1, kphi, g, phase = seed
        return dict(
            amp=amp, kappa1=k1, kappa_phi=kphi, g=g, phase=phase,
            stderr=nan_stderr, r2=float("nan"), success=False,
        )

    amp, k1, kphi, g, phase = (float(v) for v in popt)
    resid = y - beamsplitter(t, *popt)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    diag = np.sqrt(np.clip(np.diag(pcov), 0.0, np.inf))
    stderr = {name: float(diag[i]) for i, name in enumerate(PARAM_NAMES)}

    return dict(
        amp=amp, kappa1=k1, kappa_phi=kphi, g=g, phase=phase,
        stderr=stderr, r2=r2, success=True,
    )


@dataclass
class CoherenceFit:
    """Driven-sideband coherence results for a single qubit."""

    driven_T1_ns: float
    """1/kappa1 [ns]: relaxation time out of the {|f,k>, |g,k+1>} manifold under drive."""
    driven_T1_ns_error: float
    """1-sigma uncertainty on ``driven_T1_ns`` [ns]."""
    driven_Tphi_ns: float
    """1/kappa_phi [ns]: pure dephasing time of the driven sideband transition."""
    driven_Tphi_ns_error: float
    """1-sigma uncertainty on ``driven_Tphi_ns`` [ns]."""
    g_hz: float
    """Sideband coupling g/2pi [Hz]. The measured fringe runs at twice this."""
    g_hz_error: float
    """1-sigma uncertainty on ``g_hz`` [Hz]."""
    swap_duration_ns: float
    """Full-swap time pi/(2g) [ns] implied by the fitted coupling."""
    swap_fidelity: float
    """Fidelity of one full f{k}g{k+1} SWAP implied by the fitted rates."""
    swap_fidelity_error: float
    """1-sigma uncertainty on ``swap_fidelity``."""
    n_periods: float
    """Number of fringe periods inside the swept window — a sanity check on the fit."""
    r2: float
    """Coefficient of determination of the damped-oscillation fit."""
    success: bool


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Attach the duration axis in microseconds; the gef populations arrive ready to use."""
    ds = ds.assign_coords(duration_us=("duration_ns", ds.duration_ns.values * 1e-3))
    ds.duration_us.attrs = {"long_name": "sideband drive duration", "units": "us"}
    return ds


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, dict[str, CoherenceFit]]:
    """Fit P_f vs. drive duration to the damped vacuum-Rabi model, for every qubit."""
    if "state_f" not in ds:
        raise RuntimeError(
            "The dataset must contain 'state_f' (the |f> population from gef readout). "
            "This node requires use of readout_state_gef; run nodes 14 / 15_iq_blobs_gef first."
        )

    t_us = np.asarray(ds.duration_ns.values, float) * 1e-3
    span_us = float(t_us.max() - t_us.min())
    min_r2 = float(getattr(node.parameters, "min_r2", 0.80))
    max_rel = float(getattr(node.parameters, "max_relative_error", 0.25))

    fit_results: dict[str, CoherenceFit] = {}
    fitted_curves, raw_fits = [], {}

    for q in ds.qubit.values:
        y = np.asarray(ds.state_f.sel(qubit=q).values, float)
        res = fit_beamsplitter(t_us, y)
        raw_fits[str(q)] = res

        k1, kphi, g = res["kappa1"], res["kappa_phi"], res["g"]
        s_k1 = res["stderr"]["kappa1"]
        s_kphi = res["stderr"]["kappa_phi"]
        s_g = res["stderr"]["g"]

        # Rates are per-microsecond; QuAM stores sideband times in nanoseconds.
        t1_ns = 1e3 / k1 if k1 > 0 else float("nan")
        tphi_ns = 1e3 / kphi if kphi > 0 else float("nan")
        t1_ns_err = 1e3 * s_k1 / k1**2 if k1 > 0 else float("nan")
        tphi_ns_err = 1e3 * s_kphi / kphi**2 if kphi > 0 else float("nan")

        g_hz = g * 1e6 / (2 * np.pi) if g > 0 else float("nan")
        g_hz_err = s_g * 1e6 / (2 * np.pi)
        swap_ns = 1e3 * np.pi / (2 * g) if g > 0 else float("nan")
        n_periods = g * span_us / np.pi if g > 0 else 0.0

        if g > 0:
            kappa_eff = k1 + kphi / 2.0
            fidelity = swap_fidelity_from_rates(k1, kphi, g)
            s_kappa_eff = np.sqrt(s_k1**2 + (0.5 * s_kphi) ** 2)
            fidelity_err = (np.pi / 4.0) * np.sqrt(
                (s_kappa_eff / g) ** 2 + (kappa_eff * s_g / g**2) ** 2
            )
        else:
            fidelity, fidelity_err = float("nan"), float("nan")

        success = bool(
            res["success"]
            and np.isfinite([t1_ns, tphi_ns, g_hz, fidelity]).all()
            and k1 > 0 and kphi > 0 and g > 0
            and res["r2"] >= min_r2
            # Fewer than two fringes cannot separate the two envelopes from each other.
            and n_periods >= 2.0
            and (t1_ns_err / t1_ns) < max_rel
            and (tphi_ns_err / tphi_ns) < max_rel
            and 0.0 < fidelity <= 1.0
        )

        fit_results[str(q)] = CoherenceFit(
            driven_T1_ns=t1_ns,
            driven_T1_ns_error=t1_ns_err,
            driven_Tphi_ns=tphi_ns,
            driven_Tphi_ns_error=tphi_ns_err,
            g_hz=g_hz,
            g_hz_error=g_hz_err,
            swap_duration_ns=swap_ns,
            swap_fidelity=fidelity,
            swap_fidelity_error=fidelity_err,
            n_periods=n_periods,
            r2=res["r2"],
            success=success,
        )
        fitted_curves.append(beamsplitter(t_us, res["amp"], k1, kphi, g, res["phase"]))

    ds_fit = ds.assign(
        state_f_fitted=xr.DataArray(
            np.asarray(fitted_curves),
            dims=("qubit", "duration_ns"),
            coords={"qubit": ds.qubit, "duration_ns": ds.duration_ns},
        )
    )
    ds_fit = ds_fit.assign_coords(
        {
            name: ("qubit", np.array([getattr(fit_results[str(q)], name) for q in ds.qubit.values]))
            for name in (
                "driven_T1_ns", "driven_T1_ns_error",
                "driven_Tphi_ns", "driven_Tphi_ns_error",
                "g_hz", "g_hz_error",
                "swap_duration_ns", "swap_fidelity", "swap_fidelity_error",
                # n_periods is exported so the figure can say WHICH acceptance term
                # failed rather than just "Success: False".
                "n_periods", "r2", "success",
            )
        }
    )
    # netCDF attributes only take strings and numbers, so the nested fit dict is stored
    # as JSON (same convention as qubit_spectroscopy_vs_coupler).
    ds_fit.attrs["raw_fits"] = json.dumps(raw_fits)
    return ds_fit, fit_results


def log_fitted_results(fit_results: dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        if isinstance(res, dict):
            res = CoherenceFit(**res)
        status = "SUCCESS" if res.success else "FAIL"
        log_callable(
            f"Results for qubit {q}: {status}\n"
            f"\t1/kappa1    : {res.driven_T1_ns * 1e-3:10.3f} +- {res.driven_T1_ns_error * 1e-3:.3f} us\n"
            f"\t1/kappa_phi : {res.driven_Tphi_ns * 1e-3:10.3f} +- {res.driven_Tphi_ns_error * 1e-3:.3f} us\n"
            f"\tg/2pi       : {res.g_hz * 1e-6:10.5f} +- {res.g_hz_error * 1e-6:.4e} MHz\n"
            f"\tswap time   : {res.swap_duration_ns:10.1f} ns\n"
            f"\tFidelity    : {res.swap_fidelity:10.4f} +- {res.swap_fidelity_error:.4f}\n"
            f"\t(R^2 = {res.r2:.4f}, {res.n_periods:.1f} fringe periods in the window)"
        )
