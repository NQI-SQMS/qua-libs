# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the Q-switch cavity reset test (node 30).

At the calibrated pump frequency and amplitude, the pump duration is swept and the
residual cavity population probed.  ``P0`` -- the probability that the probed level is
empty -- rises from the sequence's own baseline towards a floor.

Why this node fits a curve where the sideband reset test (node 12) deliberately does not.
Sideband cooling is a cascade whose approach to the floor is set by the transmon |f>
lifetime and by thermal offsets, with no clean single-rate form.  The Q-switch is linear
single-mode loss: the pump makes the storage mode decay at ``Gamma_qs = 4 g_bs^2 / kappa``
and the surviving population is a plain exponential,

    P_survive(t) = A exp(-Gamma_qs t) + c      =>      P0(t) = P0_inf - A exp(-Gamma_qs t).

So the rate is a real, comparable physical quantity here and is worth extracting.

Both numbers are reported, and they answer different questions:

* ``rate_hz`` and the 1/e time ``tau`` -- the physics.  Compare against node 29's
  ``rate_at_operating_hz``; the two agreeing is the end-to-end check that the quadratic
  amplitude model and this exponential describe the same mechanism.
* ``t_target_ns`` -- the engineering.  The shortest duration at which ``P0`` reaches
  ``target_P0`` *and stays there*, which is what the reset actually has to guarantee and
  what is written to the QuAM state.  It is taken from the data rather than from the fit,
  so a floor the exponential does not describe cannot inflate it.

The baseline point.  With ``reset_duration_start_in_ns = 0`` the first point has no pump
at all, so it measures the preparation-and-probe infidelity on its own.  ``P0_baseline``
reports it; a large value means the photon was never prepared and every rate on top of it
is suspect.

State update:
    pair.q_switch.reset_time       -> t_target_ns, rounded to 4 ns
    pair.q_switch.rate_hz          -> fitted Gamma_qs
    pair.q_switch.passive_rate_hz  -> same from the passive reference arm
    pair.q_switch.speedup          -> rate_hz / passive_rate_hz
    pair.q_switch.P0_max, .target_P0
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction
from calibration_utils.cavity_q_switch_common import (
    first_sustained_crossing,
    p0_is_direct,
    required_shots,
)

#: Crossings always reported alongside the configured target, for context.
REFERENCE_TARGETS = (0.95, 0.99, 0.995)


def p0_decay_model(t_ns, P0_inf, amplitude, rate_hz):
    """``P0(t) = P0_inf - amplitude * exp(-rate_hz * t)``, with ``t_ns`` in nanoseconds."""
    return P0_inf - amplitude * np.exp(-rate_hz * np.asarray(t_ns, float) * 1e-9)


@dataclass
class FitParameters:
    """Reset metrics for one qubit's Q-switch duration sweep."""

    t_target_ns: float
    """Shortest pump duration [ns] at which P(0) reaches ``target_P0`` and stays there.
    NaN when the target is never reached.  Written to ``q_switch.reset_time``."""

    rate_hz: float
    """Fitted engineered decay rate ``Gamma_qs`` [s^-1]."""

    tau_ns: float
    """1/e reset time ``1 / rate_hz`` [ns] -- the natural timescale of the drain, as
    opposed to ``t_target_ns``, which is the duration needed to hit a chosen fidelity."""

    P0_inf: float
    """Fitted ceiling of the drained probability: the floor set by the readout, the probe
    and residual thermal population, not by the pump."""

    P0_max: float
    """Largest measured P(0) over the sweep."""

    P0_baseline: float
    """P(0) at the shortest swept duration.  With a sweep starting at 0 ns this is the
    preparation-and-probe infidelity with no pump -- the control point for the whole
    measurement."""

    target_P0: float
    """The target ``t_target_ns`` was extracted at."""

    success: bool
    """True when ``t_target_ns`` is finite, i.e. the target was actually reached."""

    fit_ok: bool = False
    """True when the exponential fit converged.  ``t_target_ns`` comes from the data, so a
    failed fit costs the rate and the diagnostics but not the calibration."""

    crossings_ns: Dict[str, float] = field(default_factory=dict)
    """Crossing durations [ns] for :data:`REFERENCE_TARGETS`, keyed by the target as a
    string.  Reported unconditionally, so a run that misses a strict target still says
    where the looser ones landed."""

    t_target_passive_ns: float = float("nan")
    """Same crossing on the timing-matched passive reference arm, when acquired."""

    passive_rate_hz: float = float("nan")
    """Fitted decay rate of the passive arm [s^-1] -- the cavity's own loss over this
    instruction stream."""

    speedup: float = float("nan")
    """``rate_hz / passive_rate_hz`` -- how much faster the switched cavity decays than
    the unswitched one.  The figure of merit for the protocol.  NaN when no reference was
    acquired or when either rate is missing."""


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        status = "SUCCESS" if res["success"] else "FAIL"
        t_t = res["t_target_ns"]
        t_str = f"{t_t * 1e-3:.2f} us" if np.isfinite(t_t) else "never reached"
        lines = [
            f"Results for qubit {q}: {status}",
            f"\tt(P0 >= {res['target_P0']:.4g}) = {t_str}",
            f"\tP(0) max = {res['P0_max']:.4f} | fitted ceiling = {res['P0_inf']:.4f} | "
            f"no-pump baseline = {res['P0_baseline']:.4f}",
        ]
        if res["fit_ok"]:
            lines.append(
                f"\tGamma_qs = {res['rate_hz'] * 1e-3:.2f} kHz "
                f"(1/e time {res['tau_ns'] * 1e-3:.2f} us)"
            )
        else:
            lines.append(
                "\texponential fit did not converge; no rate reported "
                "(the duration target still comes from the data)"
            )
        crossings = ", ".join(
            f"t{str(tgt).replace('0.', '')}="
            + (
                f"{res['crossings_ns'][str(tgt)] * 1e-3:.2f} us"
                if np.isfinite(res["crossings_ns"].get(str(tgt), float("nan")))
                else "n/a"
            )
            for tgt in REFERENCE_TARGETS
        )
        lines.append(f"\tcrossings: {crossings}")
        if np.isfinite(res["speedup"]):
            lines.append(
                f"\tpassive reference: Gamma_0 = {res['passive_rate_hz'] * 1e-3:.3f} kHz "
                f"-> {res['speedup']:.1f}x speed-up from switching the Q"
            )
        if res["P0_baseline"] > 0.2:
            lines.append(
                f"\tWARNING the no-pump baseline is {res['P0_baseline']:.3f}: much of the "
                "population was never in the probed level, so the prepared state or the "
                "probe is the limitation rather than the reset. Check nodes 06 / 06b and "
                "the selective pulse before trusting the rate."
            )
        log_callable("\n".join(lines))


def _p0_from(ds: xr.Dataset, state_var: str, iq_var: str, use_state: bool, direct: bool):
    """Return P0 for one measurement arm, or None when that arm is absent."""
    var = state_var if use_state else iq_var
    if var not in ds.data_vars:
        return None
    return ds[var] if direct else (1.0 - ds[var])


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Add ``P0`` (and ``P0_passive`` when the reference arm was acquired)."""
    use_state = node.parameters.use_state_discrimination
    if not use_state:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])

    direct = p0_is_direct(node.parameters)

    p0 = _p0_from(ds, "state", "I", use_state, direct)
    if p0 is not None:
        ds["P0"] = p0
    p0p = _p0_from(ds, "statep", "Ip", use_state, direct)
    if p0p is not None:
        ds["P0_passive"] = p0p
    return ds


def _fit_exponential(t_ns: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, bool]:
    """Fit ``P0(t) = P0_inf - A exp(-rate t)``.

    Returns (P0_inf, amplitude, rate_hz, success).  The rate is seeded from the duration
    at which the curve has covered half its range, which keeps curve_fit away from the
    flat-and-huge-rate local minimum that a naive seed falls into.
    """
    t_ns = np.asarray(t_ns, float)
    y = np.asarray(y, float)
    good = np.isfinite(t_ns) & np.isfinite(y)
    t_ns, y = t_ns[good], y[good]
    if t_ns.size < 4:
        return float("nan"), float("nan"), float("nan"), False

    P0_inf0 = float(np.nanmax(y))
    A0 = max(P0_inf0 - float(y[0]), 1e-6)
    half = P0_inf0 - 0.5 * A0
    above = np.flatnonzero(y >= half)
    t_half = float(t_ns[above[0]]) if above.size else float(np.median(t_ns))
    rate0 = np.log(2.0) / max(t_half * 1e-9, 1e-12)

    try:
        popt, _ = curve_fit(
            p0_decay_model,
            t_ns,
            y,
            p0=[P0_inf0, A0, rate0],
            bounds=([0.0, 0.0, 0.0], [1.5, 2.0, np.inf]),
            maxfev=10000,
        )
        P0_inf, A, rate = (float(v) for v in popt)
        ok = np.isfinite(rate) and rate > 0
        return P0_inf, A, rate, ok
    except Exception:
        return P0_inf0, A0, rate0, False


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, FitParameters]]:
    """Fit the exponential drain and extract the reset duration for every qubit."""
    target = node.parameters.target_P0

    needed = required_shots(target)
    if node.parameters.num_shots < needed:
        node.log(
            f"WARNING num_shots={node.parameters.num_shots} cannot resolve "
            f"target_P0={target:g}: the binomial 1-sigma on P(0) is "
            f"{np.sqrt(target * (1 - target) / node.parameters.num_shots):.4f} versus a "
            f"residual of {1 - target:.4f}. Use num_shots >= {needed}, or relax target_P0."
        )

    signal = "P0" if "P0" in ds.data_vars else ("state" if "state" in ds.data_vars else "I")

    fit_results = {}
    for q in ds.qubit.values:
        ds_q = ds.sel(qubit=q)
        t_ns = ds_q.reset_duration.values.astype(float)
        y = ds_q[signal].values.astype(float)

        t_target = first_sustained_crossing(t_ns, y, target)
        crossings = {
            str(tgt): first_sustained_crossing(t_ns, y, tgt) for tgt in REFERENCE_TARGETS
        }
        P0_inf, _amp, rate, fit_ok = _fit_exponential(t_ns, y)

        # ---- Passive reference arm ---------------------------------------------
        t_target_passive = float("nan")
        passive_rate = float("nan")
        speedup = float("nan")
        if "P0_passive" in ds_q.data_vars:
            yp = ds_q["P0_passive"].values.astype(float)
            t_target_passive = first_sustained_crossing(t_ns, yp, target)
            _, _, passive_rate, passive_ok = _fit_exponential(t_ns, yp)
            if passive_ok and fit_ok and passive_rate > 0:
                speedup = rate / passive_rate

        fit_results[q] = FitParameters(
            t_target_ns=t_target,
            rate_hz=rate if fit_ok else float("nan"),
            tau_ns=(1e9 / rate) if (fit_ok and rate > 0) else float("nan"),
            P0_inf=P0_inf,
            P0_max=float(np.nanmax(y)) if y.size else float("nan"),
            P0_baseline=float(y[0]) if y.size else float("nan"),
            target_P0=target,
            success=bool(np.isfinite(t_target)),
            fit_ok=fit_ok,
            crossings_ns=crossings,
            t_target_passive_ns=t_target_passive,
            passive_rate_hz=passive_rate,
            speedup=speedup,
        )

    return ds, fit_results
