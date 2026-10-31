# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

import logging
import numpy as np
import xarray as xr
from dataclasses import dataclass
from scipy.optimize import curve_fit
from typing import Tuple
from qualibrate import QualibrationNode
from qualibration_libs.analysis import fit_decay_exp
from qualibration_libs.data import convert_IQ_to_V
from calibration_utils.shared import apply_confusion_matrix_correction


def apply_confusion_correction_to_dataset(ds, node):
    return apply_confusion_matrix_correction(ds, node.namespace["qubits"])


# Relative |T_e - T_f| below which the cascade kernel switches to its limit form. Chosen from the
# two error terms that bracket it, with d = |T_e - T_f| / T_f and x = t / T_f:
#   * switching late costs a kink of order d*x in relative terms (see cascade_pe_kernel), and
#   * switching early costs cancellation in (exp(-t/T_e) - exp(-t/T_f)), whose terms differ by
#     only ~d, so the difference loses accuracy as d approaches the float64 epsilon ~2e-16.
# At 1e-7 the kink is below 1e-6 relative out to x = 10 while the cancellation error is still
# ~1e-9, so both are far below any realistic shot noise.
_DEGENERACY_RTOL = 1e-7
_CASCADE_PARAMS = ("T_f", "T_e", "p_f0", "p_e0", "eps")
_CASCADE_FIT_VALS = list(_CASCADE_PARAMS) + [f"{k}_err" for k in _CASCADE_PARAMS]


@dataclass
class T1EfFit:
    """Stores the relevant T1_ef experiment fit parameters for a single qubit."""

    t1: float
    """T1 of the |f⟩ state in nanoseconds."""
    t1_error: float
    success: bool
    # GEF-mode-only extras. All defaulted, so the two-level path constructs T1EfFit exactly as
    # before and asdict() keeps working for node.results["fit_results"].
    t1_ge: float = float("nan")
    """GEF mode only: cascade |e⟩ -> |g⟩ time in nanoseconds."""
    t1_ge_error: float = float("nan")
    success_ge: bool = False
    p_f0: float = float("nan")
    """GEF mode only: fitted |f⟩ fraction after preparation."""
    p_e0: float = float("nan")
    """GEF mode only: fitted |e⟩ fraction after preparation."""
    readout_floor: float = float("nan")
    """GEF mode only: fitted depolarizing readout-error floor eps."""


def readout_mode(node) -> str:
    """Which readout the node used: 'gef', 'state' or 'IQ'.

    Derived, never validated: a notebook that flips node.parameters.use_gef_readout after the
    node was constructed gets the new behaviour, because nothing is cached and no validator has
    to fire. GEF mode supersedes use_state_discrimination rather than conflicting with it.

    getattr() with a default so a dataset reloaded through load_data_id, whose stored parameters
    predate this field, still takes the two-level path.
    """
    if getattr(node.parameters, "use_gef_readout", False):
        return "gef"
    return "state" if node.parameters.use_state_discrimination else "IQ"


# ---------------------------------------------------------------------------
# Three-level cascade model
# ---------------------------------------------------------------------------


def cascade_pe_kernel(t, T_f, T_e):
    """|e⟩ population at time t given unit |f⟩ population at t = 0.

    Solving dp_f/dt = -p_f/T_f and dp_e/dt = p_f/T_f - p_e/T_e with p_f(0)=1, p_e(0)=0 gives
    T_e/(T_e - T_f) * (exp(-t/T_e) - exp(-t/T_f)), which is 0/0 at T_e == T_f. Whenever
    |T_e - T_f| / max(T_f, T_e) falls below _DEGENERACY_RTOL the limit form (t/T) * exp(-t/T)
    with T = (T_e + T_f)/2 is used instead, so the kernel stays finite and curve_fit never sees
    a NaN or a blow-up while it walks T_e across T_f.

    The two forms do not agree to second order: writing T_e = T_f(1 + d) and x = t/T_f, the
    closed form expands to exp(-x) * (x + x^2 d/2) against the limit form's exp(-x) * x, so the
    mismatch at the switchover is O(d*x) in relative terms - linear in d, and growing with how
    far the sweep runs in units of T_f. That is what fixes _DEGENERACY_RTOL; see its comment.
    """
    t = np.asarray(t, dtype=float)
    scale = max(abs(T_f), abs(T_e), 1e-30)
    if abs(T_e - T_f) / scale < _DEGENERACY_RTOL:
        T = 0.5 * (T_e + T_f)
        return (t / T) * np.exp(-t / T)
    return T_e / (T_e - T_f) * (np.exp(-t / T_e) - np.exp(-t / T_f))


def cascade_populations(t, T_f, T_e, p_f0, p_e0, eps):
    """Measured (p_g, p_e, p_f) for the |f⟩ -> |e⟩ -> |g⟩ cascade.

    Preparation is a classical mixture p_f0 |f⟩ + p_e0 |e⟩ + (1 - p_f0 - p_e0) |g⟩, which the
    cascade solution extends by linearity. Readout error enters as one depolarizing floor eps,
    m = (1 - eps) * p + eps/3, chosen because it is the only one-parameter readout model that
    keeps the three measured probabilities summing to exactly 1 - which the data do by
    construction, since the three indicator streams partition every shot.

    A full 3x3 confusion matrix would add six parameters that the data cannot separate from
    p_f0/p_e0 (both are a linear remix of the same three curves), and no 3x3 matrix in the QUAM
    state matches the nearest-centre classifier that readout_state_gef() actually uses: node 15
    persists the LDA classifier's matrix.

    The model neglects direct |f⟩ -> |g⟩ decay and thermal re-excitation.
    """
    t = np.asarray(t, dtype=float)
    p_f = p_f0 * np.exp(-t / T_f)
    p_e = p_e0 * np.exp(-t / T_e) + p_f0 * cascade_pe_kernel(t, T_f, T_e)
    p_g = 1.0 - p_f - p_e
    k = eps / 3.0
    s = 1.0 - eps
    return s * p_g + k, s * p_e + k, s * p_f + k


def _one_over_e_time(t, y, y0, floor):
    """First time y crosses floor + (y0 - floor)/e, by linear interpolation.

    Crossing-based rather than log-linear: unlike qualibration_libs.analysis.guess.exp_decay this
    never touches log() and so cannot raise on non-positive or noisy data.  Returns None when no
    crossing is found, so the caller can fall back to a span-derived guess.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    target = floor + (y0 - floor) / np.e
    below = np.flatnonzero(y <= target) if y0 >= target else np.flatnonzero(y >= target)
    if below.size == 0 or below[0] == 0:
        return None
    i = int(below[0])
    y_prev, y_cur = y[i - 1], y[i]
    if y_cur == y_prev:
        return float(t[i])
    frac = (target - y_prev) / (y_cur - y_prev)
    return float(t[i - 1] + frac * (t[i] - t[i - 1]))


def _initial_cascade_guess(t, p_e, p_f):
    """Cheap sequential estimates used to seed the joint fit, and as its failure fallback.

    p_f is a pure single exponential in T_f, so it pins T_f unambiguously; p_e after its peak is
    dominated by the slower of the two rates, which is the sequential estimate of T_e. Seeding
    this way is what breaks the T_f <-> T_e bistability the joint fit would otherwise have.
    """
    t = np.asarray(t, dtype=float)
    p_e = np.asarray(p_e, dtype=float)
    p_f = np.asarray(p_f, dtype=float)
    span = float(t[-1] - t[0]) or 1.0

    tail = min(5, t.size)
    floor0 = float(np.clip(3.0 * min(np.mean(p_f[-tail:]), np.mean(p_e[-tail:])), 0.0, 0.2))

    T_f_0 = _one_over_e_time(t, p_f, float(p_f[0]), floor0 / 3.0)
    if T_f_0 is None or T_f_0 <= 0:
        T_f_0 = span / 3.0

    i_max = int(np.argmax(p_e))
    T_e_0 = None
    if i_max < t.size - 1:
        T_e_0 = _one_over_e_time(t[i_max:], p_e[i_max:], float(p_e[i_max]), floor0 / 3.0)
        if T_e_0 is not None:
            T_e_0 -= float(t[i_max])
    if T_e_0 is None or T_e_0 <= 0:
        T_e_0 = 2.0 * T_f_0

    return {
        "T_f": float(T_f_0),
        "T_e": float(T_e_0),
        "p_f0": float(np.clip(p_f[0], 0.05, 1.0)),
        "p_e0": float(np.clip(p_e[0], 0.0, 0.5)),
        "eps": floor0,
    }


def fit_cascade_for_qubit(t, p_g, p_e, p_f, fit_readout_floor: bool = True) -> dict:
    """Joint least-squares fit of the three-level cascade to one qubit's populations.

    Pure numpy in, dict out - no node, no xarray, no hardware - so the physics is unit testable.

    p_g is accepted for symmetry and for the plot, but is deliberately not part of the residual
    vector. readout_state_gef() assigns argmin over three distances, so the three indicator
    streams partition every shot and p_g + p_e + p_f == 1 exactly; the model sums to 1 too, so
    the p_g residual is identically -(r_e + r_f) and carries no independent information.
    Stacking it would double JtJ while chi2/(M-k) grew only by ~2(2N-k)/(3N-k), understating
    every sigma by about 18%. Re-including it is a one-line change to `y` below.

    Returns {"T_f", "T_e", "p_f0", "p_e0", "eps", "<name>_err"..., "converged"}, with the times
    in ns and nan errors when the covariance is unavailable.
    """
    t = np.asarray(t, dtype=float)
    y = np.concatenate([np.asarray(p_f, dtype=float), np.asarray(p_e, dtype=float)])
    span = float(t[-1] - t[0]) or 1.0

    free = list(_CASCADE_PARAMS) if fit_readout_floor else list(_CASCADE_PARAMS[:-1])
    p0_all = _initial_cascade_guess(t, p_e, p_f)
    lo = {"T_f": 4.0, "T_e": 4.0, "p_f0": 0.0, "p_e0": 0.0, "eps": 0.0}
    hi = {"T_f": 1e3 * span, "T_e": 1e3 * span, "p_f0": 1.0, "p_e0": 1.0, "eps": 0.5}

    def model(_x, *free_vals):
        v = dict(p0_all)
        v.update(zip(free, free_vals))
        if not fit_readout_floor:
            v["eps"] = 0.0
        _, m_e, m_f = cascade_populations(t, v["T_f"], v["T_e"], v["p_f0"], v["p_e0"], v["eps"])
        return np.concatenate([m_f, m_e])

    try:
        # bounds= forces the 'trf' method, which is what keeps the probabilities in range and the
        # near-degenerate T_e ~ T_f region safe. The dummy x is the standard trick for a stacked
        # residual; the real t is closed over by model().
        popt, pcov = curve_fit(
            model,
            np.arange(y.size, dtype=float),
            y,
            p0=[float(np.clip(p0_all[k], lo[k] + 1e-12, hi[k] - 1e-12)) for k in free],
            bounds=([lo[k] for k in free], [hi[k] for k in free]),
            maxfev=20000,
        )
        perr = np.sqrt(np.clip(np.diag(np.atleast_2d(pcov)), 0.0, np.inf))
        converged = bool(np.all(np.isfinite(popt)) and np.all(np.isfinite(perr)))
    except (RuntimeError, ValueError):
        # Unlike fit_decay_exp, never return None and never plot: a failure still yields a
        # well-formed row, flagged, with the seeds echoed back.
        popt = [p0_all[k] for k in free]
        perr = [float("nan")] * len(free)
        converged = False

    out = {k: float(p0_all[k]) for k in _CASCADE_PARAMS}
    out.update({f"{k}_err": float("nan") for k in _CASCADE_PARAMS})
    out.update({k: float(v) for k, v in zip(free, popt)})
    out.update({f"{k}_err": float(e) for k, e in zip(free, perr)})
    if not fit_readout_floor:
        out["eps"], out["eps_err"] = 0.0, 0.0
    out["converged"] = converged
    return out


# ---------------------------------------------------------------------------
# Node-facing analysis
# ---------------------------------------------------------------------------


def log_fitted_results(ds: xr.Dataset, log_callable=None):
    """
    Log the fitted T1_ef results for all qubits.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing 'tau', 'tau_error', 'success' coordinates.
    log_callable : callable, optional
        Function for logging. Defaults to logging.info.
    """
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q in ds.qubit.values:
        tau_us = 1e-3 * ds.sel(qubit=q).tau.values
        tau_err_us = 1e-3 * ds.sel(qubit=q).tau_error.values
        status = "SUCCESS!" if ds.sel(qubit=q).success.values else "FAIL!"
        log_callable(
            f"T1_ef for qubit {q}: {tau_us:.2f} ± {tau_err_us:.2f} µs --> {status}"
        )
        if "tau_ge" in ds.coords:
            ge_us = 1e-3 * ds.sel(qubit=q).tau_ge.values
            ge_err_us = 1e-3 * ds.sel(qubit=q).tau_ge_error.values
            ge_status = "SUCCESS!" if ds.sel(qubit=q).success_ge.values else "FAIL!"
            fv = ds.sel(qubit=q).fit_data
            log_callable(
                f"  cascade T1_ge for qubit {q}: {ge_us:.2f} ± {ge_err_us:.2f} µs --> {ge_status}"
                f" | p_f0={float(fv.sel(fit_vals='p_f0')):.3f}"
                f" p_e0={float(fv.sel(fit_vals='p_e0')):.3f}"
                f" readout floor={float(fv.sel(fit_vals='eps')):.3f}"
            )


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode):
    if readout_mode(node) == "gef":
        # The three averaged indicator streams are already populations in [0, 1]: there is no I/Q
        # to convert and no confusion correction to apply. apply_confusion_matrix_correction is
        # hard-coded two-level, and there is no 3x3 matrix in the QUAM state matching the
        # nearest-centre classifier readout_state_gef() uses, so GEF mode bypasses it; the
        # cascade fit absorbs the readout-error floor through eps instead.
        for var, label in (("pop_g", "P(|g⟩)"), ("pop_e", "P(|e⟩)"), ("pop_f", "P(|f⟩)")):
            if var in ds.data_vars:
                ds[var].attrs = {"long_name": label, "units": ""}
        return ds
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    else:
        ds = apply_confusion_correction_to_dataset(ds, node)
    return ds


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, dict[str, T1EfFit]]:
    """
    Fit the T1_ef relaxation time for each qubit.

    In the two-level modes this is a single exponential decay. In GEF mode it is the joint
    |f⟩ -> |e⟩ -> |g⟩ cascade fit, which also yields T1_ge.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing the raw I/Q, state or population data vs idle_time.
    node : QualibrationNode

    Returns
    -------
    xr.Dataset
        Dataset with fit results merged in.
    dict[str, T1EfFit]
        Per-qubit fit parameters.
    """
    if readout_mode(node) == "gef":
        return _fit_cascade_dataset(ds, node)

    if node.parameters.use_state_discrimination:
        fit_data = fit_decay_exp(ds.state, "idle_time")
    else:
        fit_data = fit_decay_exp(ds.I, "idle_time")

    ds_fit = xr.merge([ds, fit_data.rename("fit_data")])
    ds_fit, fit_results = _extract_relevant_fit_parameters(ds_fit)
    return ds_fit, fit_results


def _fit_cascade_dataset(ds: xr.Dataset, node: QualibrationNode):
    """Run the cascade fit per qubit and pack the results into the house fit_vals layout.

    An explicit Python loop rather than xr.apply_ufunc(vectorize=True), which is itself a loop:
    each qubit needs its own seeds, its own try/except and its own success flag.
    """
    t = ds.idle_time.values.astype(float)
    fit_readout_floor = getattr(node.parameters, "fit_readout_floor", True)

    rows, flags = [], []
    for q in ds.qubit.values:
        dq = ds.sel(qubit=q)
        r = fit_cascade_for_qubit(
            t,
            dq.pop_g.values,
            dq.pop_e.values,
            dq.pop_f.values,
            fit_readout_floor=fit_readout_floor,
        )
        rows.append([r[k] for k in _CASCADE_FIT_VALS])
        flags.append(r["converged"])

    fit_data = xr.DataArray(
        np.asarray(rows, dtype=float),
        dims=["qubit", "fit_vals"],
        coords={"qubit": ds.qubit, "fit_vals": _CASCADE_FIT_VALS},
    )
    ds_fit = xr.merge([ds, fit_data.rename("fit_data")])
    return _extract_cascade_fit_parameters(ds_fit, np.asarray(flags, dtype=bool))


def _extract_relevant_fit_parameters(fit: xr.Dataset):
    """Add metadata to the dataset and extract fit results."""
    fit.attrs = {"long_name": "time", "units": "ns"}

    tau = -1 / fit.fit_data.sel(fit_vals="decay")
    fit = fit.assign_coords(tau=("qubit", tau.data))
    fit.tau.attrs = {"long_name": "T1_ef", "units": "ns"}

    tau_error = -tau * (np.sqrt(fit.fit_data.sel(fit_vals="decay_decay")) / fit.fit_data.sel(fit_vals="decay"))
    fit = fit.assign_coords(tau_error=("qubit", tau_error.data))
    fit.tau_error.attrs = {"long_name": "T1_ef error", "units": "ns"}

    success_criteria = (tau.data > 16) & (tau_error.data / tau.data < 1)
    fit = fit.assign_coords(success=("qubit", success_criteria))

    fit_results = {
        q: T1EfFit(
            t1=fit.sel(qubit=q).tau.values.__float__(),
            t1_error=fit.sel(qubit=q).tau_error.values.__float__(),
            success=fit.sel(qubit=q).success.values.__bool__(),
        )
        for q in fit.qubit.values
    }
    return fit, fit_results


def _extract_cascade_fit_parameters(fit: xr.Dataset, converged: np.ndarray):
    """Add cascade metadata to the dataset and extract fit results.

    T1_ef lands in tau/tau_error/success in both modes, so log_fitted_results and the plotting
    fit text keep reading the same coordinates whichever readout was used.
    """
    fit.attrs = {"long_name": "time", "units": "ns"}

    tau = fit.fit_data.sel(fit_vals="T_f")
    tau_error = fit.fit_data.sel(fit_vals="T_f_err")
    tau_ge = fit.fit_data.sel(fit_vals="T_e")
    tau_ge_error = fit.fit_data.sel(fit_vals="T_e_err")

    fit = fit.assign_coords(tau=("qubit", tau.data))
    fit.tau.attrs = {"long_name": "T1_ef", "units": "ns"}
    fit = fit.assign_coords(tau_error=("qubit", tau_error.data))
    fit.tau_error.attrs = {"long_name": "T1_ef error", "units": "ns"}
    fit = fit.assign_coords(tau_ge=("qubit", tau_ge.data))
    fit.tau_ge.attrs = {"long_name": "T1_ge (cascade)", "units": "ns"}
    fit = fit.assign_coords(tau_ge_error=("qubit", tau_ge_error.data))
    fit.tau_ge_error.attrs = {"long_name": "T1_ge error", "units": "ns"}

    # Same shape as the two-level criteria, once per lifetime, plus convergence. success stays
    # "T1_ef is trustworthy" so node.outcomes keeps its meaning and a marginal T_e cannot
    # suppress the T1_ef this node exists to produce.
    success = _lifetime_success(tau.data, tau_error.data) & converged
    success_ge = _lifetime_success(tau_ge.data, tau_ge_error.data) & converged
    fit = fit.assign_coords(success=("qubit", success))
    fit = fit.assign_coords(success_ge=("qubit", success_ge))

    fit_results = {}
    for q in fit.qubit.values:
        fq = fit.sel(qubit=q)
        fv = fq.fit_data
        fit_results[q] = T1EfFit(
            t1=float(fq.tau.values),
            t1_error=float(fq.tau_error.values),
            success=bool(fq.success.values),
            t1_ge=float(fq.tau_ge.values),
            t1_ge_error=float(fq.tau_ge_error.values),
            success_ge=bool(fq.success_ge.values),
            p_f0=float(fv.sel(fit_vals="p_f0")),
            p_e0=float(fv.sel(fit_vals="p_e0")),
            readout_floor=float(fv.sel(fit_vals="eps")),
        )
    return fit, fit_results


def _lifetime_success(tau: np.ndarray, tau_error: np.ndarray) -> np.ndarray:
    """The two-level success criteria, nan-safe: a resolved lifetime longer than one cycle."""
    tau = np.asarray(tau, dtype=float)
    tau_error = np.asarray(tau_error, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.isfinite(tau) & np.isfinite(tau_error) & (tau > 16) & (tau_error / tau < 1)
