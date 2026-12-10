# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis utilities for the cavity active reset test.

The node holds the sideband drive on one rung (or on the whole ladder) for a swept
flat-top duration and probes how much population is left in the level being drained.
``P0`` is the probability that the probed level is *empty*; it rises from ~0 to ~1 as
the drive duration grows.

No functional form is fitted: the reset is driven dissipation whose approach to the
floor is set by the transmon |f> lifetime and by readout and thermal offsets, and a
threshold crossing is both what the protocol asks for and what survives those offsets.
The reported quantity is therefore the shortest duration at which ``P0`` reaches a
target and *stays* there (see :func:`first_sustained_crossing`).
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction

#: Crossings always reported alongside the configured target, for context.
REFERENCE_TARGETS = (0.95, 0.99, 0.995)


def apply_confusion_correction_to_dataset(ds, node):
    return apply_confusion_matrix_correction(ds, node.namespace["qubits"])


# ---------------------------------------------------------------------------
# Sweep geometry
#
# These are derived from the node parameters alone, never from node.namespace, so
# that re-analysing a loaded dataset (load_data_id) reproduces exactly the same
# axes and the same P0 sign convention as the original run.
# ---------------------------------------------------------------------------


def resolve_fock_levels(params) -> list:
    """Return the Fock levels the node sweeps, in acquisition order.

    'fock'     -> one entry per calibrated rung, 1 ... max_fock_level.
    'coherent' -> a single entry, the top of the ladder, because one shared duration
                  is applied to every rung and there is no per-rung result.
    """
    if params.test_state == "coherent":
        return [int(params.max_fock_level)]
    return list(range(1, int(params.max_fock_level) + 1))


def resolve_n_rungs(params) -> int:
    """Return how many rungs the reset drive sweeps per shot."""
    return int(params.max_fock_level) if params.test_state == "coherent" else 1


def p0_is_direct(params) -> bool:
    """True when the measured P(e) is *already* the drained probability.

    The sign depends on which level the probe addresses:

    * per-rung run — the probe addresses the level being drained, so P(e) is the
      *surviving* population and ``P0 = 1 - P(e)``;
    * coherent ladder run — the probe addresses vacuum, which is the level being
      *filled*, so ``P0 = P(e)`` directly.
    """
    return params.test_state == "coherent"


@dataclass
class LevelFit:
    """Reset metrics for one rung of the sideband ladder (or for the whole ladder)."""

    fock_level: int
    """Fock level being drained.  For a ladder run, the top of the ladder."""

    transition: str
    """Rung key, ``"f{n-1}g{n}"`` — or ``"ladder"`` for a coherent-state ladder run,
    where one shared duration is applied to every rung and so no single rung is
    being calibrated."""

    t_target_ns: float
    """Shortest duration [ns] at which P0 reaches ``target_P0`` and stays there.
    NaN when the target is never reached.  This is what is written to
    ``SidebandTransition.sideband_cooling_time``."""

    P0_max: float
    """Maximum P0 observed over the sweep."""

    success: bool
    """True when ``t_target_ns`` is finite, i.e. the target was actually reached."""

    crossings_ns: Dict[str, float] = field(default_factory=dict)
    """Crossing durations [ns] for :data:`REFERENCE_TARGETS`, keyed by the target as a
    string (``"0.95"``, ``"0.99"``, ``"0.995"``).  Reported unconditionally so a run
    that misses a strict target still says where the looser ones landed."""

    t_target_passive_ns: float = float("nan")
    """Same crossing for the timing-matched passive reference arm, when acquired."""

    speedup: float = float("nan")
    """``t_target_passive_ns / t_target_ns`` — how much faster the driven reset is than
    plain decay over the same instruction stream.  NaN when no reference was acquired
    or when either crossing is missing."""

    n_rungs: int = 1
    """Number of rungs driven per shot.  1 for a per-rung run; the ladder depth for a
    coherent-state ladder run, where the total reset time is ``n_rungs x t_target_ns``."""

    P0_initial: float = float("nan")
    """P0 at the shortest swept duration.  This is the preparation check: the test state
    was just put into the cavity, so P0 here must be LOW.  It is reported separately
    because :func:`first_sustained_crossing` uses a tail-mean rule, which a curve that
    is flat and high from the start satisfies at its very first point — a dead Fock
    preparation would otherwise be written to state as an instant reset."""

    contrast: float = float("nan")
    """``P0_max - P0_initial``.  Requires the curve to have actually risen, rather than
    merely to have a high maximum somewhere."""

    tau_ns: float = float("nan")
    """Time constant [ns] of a saturating-exponential fit, ``A(1 - exp(-t/tau)) + c``.
    Unlike the crossings, this does not inherit the sweep grid, so it is the more
    portable number and the better one to compare across runs.  ``3 x tau`` is the 95%
    point.  NaN when the fit does not converge or lands outside the swept window."""

    reason: str = ""
    """Why this level passed or failed, in words, for the log and the plot title."""

    @property
    def total_reset_time_ns(self) -> float:
        """Total reset time [ns] implied by this measurement."""
        return self.n_rungs * self.t_target_ns


@dataclass
class CavityResetFit:
    """Summary metrics for a single qubit, aggregated over the calibrated levels."""

    target_P0: float
    """The target the ``t_target_ns`` values were extracted at."""

    test_state: str
    """``"fock"`` (per-rung calibration) or ``"coherent"`` (ladder verification)."""

    probe_method: str
    """Which probe produced the curves."""

    levels: Dict[str, LevelFit] = field(default_factory=dict)
    """Per-level results, keyed by the Fock level as a decimal string so the dict
    survives JSON serialisation unchanged."""

    success: bool = False
    """True when every calibrated level reached the target."""

    P0_max: float = float("nan")
    """Worst (smallest) per-level P0_max — the weakest link in the ladder."""

    t_target_ns: float = float("nan")
    """Crossing for the lowest calibrated level, kept as the headline single number
    (and, for a single-level run, the only one)."""

    total_ladder_time_ns: float = float("nan")
    """Cost of draining the full calibrated ladder once: the sum of the per-rung
    crossings for a per-rung run, or ``n_rungs x t_target_ns`` for a ladder run.
    NaN when any contributing level missed the target."""


def first_sustained_crossing(t_ns, y, target: float) -> float:
    """Return the first duration at which ``y`` reaches ``target`` and stays there.

    A plain "first index above threshold" is fooled by a single noisy point on the
    rising edge, which would report a cooling time well short of the real one and
    silently under-drive every subsequent reset.  This instead requires that the
    remainder of the curve, from the candidate point onwards, also averages at or above
    the target — so an isolated spike is rejected, while ordinary scatter around a
    genuine plateau is not.

    Args:
        t_ns:   Sweep coordinate [ns], ascending.
        y:      Measured P0 at each duration.
        target: Threshold to cross.

    Returns:
        The crossing duration [ns], or NaN when no point qualifies.
    """
    y = np.asarray(y, dtype=float)
    t_ns = np.asarray(t_ns, dtype=float)
    if y.size == 0:
        return float("nan")

    for i in np.flatnonzero(y >= target):
        tail = y[i:]
        tail = tail[np.isfinite(tail)]
        if tail.size and float(np.mean(tail)) >= target:
            return float(t_ns[i])
    return float("nan")


def fit_saturating_exponential(t_ns, y) -> float:
    """Fit ``y = A(1 - exp(-t/tau)) + c`` and return tau [ns], or NaN.

    Grid-independent companion to the threshold crossings: a crossing can only land on
    a swept point and is biased low by the first upward fluctuation, whereas tau uses
    the whole curve.  A tau far outside the swept window is an extrapolation rather
    than a measurement, so it is rejected.
    """
    try:
        from scipy.optimize import curve_fit
    except ImportError:  # pragma: no cover
        return float("nan")

    t_ns = np.asarray(t_ns, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t_ns) & np.isfinite(y)
    if ok.sum() < 4:
        return float("nan")
    t, yy = t_ns[ok], y[ok]

    def model(t_, amp, tau, offset):
        return amp * (1.0 - np.exp(-t_ / tau)) + offset

    span = max(float(np.nanmax(yy) - np.nanmin(yy)), 1e-6)
    try:
        popt, _ = curve_fit(
            model,
            t,
            yy,
            p0=(span, max(float(np.median(t)), 1.0), float(np.nanmin(yy))),
            bounds=([0.0, max(float(t.min()) * 0.1, 1e-9), -1.0],
                    [2.0, float(t.max()) * 100.0, 1.0]),
            maxfev=20000,
        )
    except Exception:  # noqa: BLE001 - a failed fit must not break the node
        return float("nan")
    tau = float(popt[1])
    if not np.isfinite(tau) or tau > float(t.max()) * 10:
        return float("nan")
    return tau


def required_shots(target_P0: float, resolution_fraction: float = 1.0 / 3.0) -> int:
    """Shots needed to resolve ``1 - target_P0`` to ``resolution_fraction`` of itself.

    From the binomial 1-sigma on an averaged probability,
    ``sigma = sqrt(P0 (1 - P0) / N)``, requiring
    ``sigma <= resolution_fraction x (1 - target_P0)``.
    """
    residual = max(1.0 - float(target_P0), 1e-12)
    sigma_allowed = resolution_fraction * residual
    return int(np.ceil(target_P0 * residual / sigma_allowed**2))


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, result in fit_results.items():
        status = "SUCCESS" if result["success"] else "FAIL"
        target = result["target_P0"]
        lines = [
            f"Results for qubit {q}: {status}",
            f"\ttest_state = {result['test_state']}, probe = {result['probe_method']}, "
            f"target P0 = {target:.4g}",
        ]
        for key in sorted(result["levels"], key=lambda s: int(s)):
            lvl = result["levels"][key]
            t_t = lvl["t_target_ns"]
            t_str = f"{t_t * 1e-3:.1f} us" if np.isfinite(t_t) else "never reached"
            lines.append(
                f"\t[{lvl['transition']}] level {lvl['fock_level']}: "
                f"{'OK ' if lvl.get('success') else 'FAIL'} — {lvl.get('reason', '')}"
            )
            tau = lvl.get("tau_ns", float("nan"))
            tau_str = f"{tau * 1e-3:.1f} us (3tau = {3 * tau * 1e-3:.1f} us)" if np.isfinite(tau) else "no fit"
            lines.append(
                f"\t    P0 {lvl.get('P0_initial', float('nan')):.3f} -> "
                f"{lvl['P0_max']:.4f} (contrast {lvl.get('contrast', float('nan')):.3f}), "
                f"t(P0>{target:.4g}) = {t_str}, tau = {tau_str}"
            )
            crossings = ", ".join(
                f"t{str(tgt).replace('0.', '')}="
                + (
                    f"{lvl['crossings_ns'][str(tgt)] * 1e-3:.1f} us"
                    if np.isfinite(lvl["crossings_ns"].get(str(tgt), float("nan")))
                    else "n/a"
                )
                for tgt in REFERENCE_TARGETS
            )
            lines.append(f"\t    crossings: {crossings}")
            if np.isfinite(lvl["speedup"]):
                lines.append(
                    f"\t    passive reference = "
                    f"{lvl['t_target_passive_ns'] * 1e-3:.1f} us "
                    f"-> {lvl['speedup']:.1f}x speed-up"
                )
            if lvl["n_rungs"] > 1 and np.isfinite(t_t):
                lines.append(
                    f"\t    total ladder time ({lvl['n_rungs']} rungs x "
                    f"{t_t * 1e-3:.1f} us) = {lvl['n_rungs'] * t_t * 1e-6:.2f} ms"
                )
        total = result["total_ladder_time_ns"]
        if np.isfinite(total):
            lines.append(f"\tfull-ladder reset time = {total * 1e-6:.2f} ms")
        log_callable("\n".join(lines))


def _p0_from(ds: xr.Dataset, state_var: str, iq_var: str, use_state: bool, direct: bool):
    """Return P0 for one measurement arm, or None when that arm is absent."""
    var = state_var if use_state else iq_var
    if var not in ds.data_vars:
        return None
    return ds[var] if direct else (1.0 - ds[var])


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Add ``P0`` (and ``P0_passive`` when present) to the dataset.

    ``P0`` is the probability that the level being drained is empty.  Whether that is
    ``P(e)`` or ``1 - P(e)`` depends on which level the probe addresses; see
    :func:`p0_is_direct`.
    """
    use_state = node.parameters.use_state_discrimination
    if not use_state:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_correction_to_dataset(ds, node)

    direct = p0_is_direct(node.parameters)

    p0 = _p0_from(ds, "state", "I", use_state, direct)
    if p0 is not None:
        ds["P0"] = p0

    p0_passive = _p0_from(ds, "statep", "Ip", use_state, direct)
    if p0_passive is not None:
        ds["P0_passive"] = p0_passive

    return ds


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, CavityResetFit]]:
    """Extract the target crossing per qubit and per calibrated Fock level."""
    target = float(node.parameters.target_P0)
    test_state = node.parameters.test_state
    levels = resolve_fock_levels(node.parameters)
    n_rungs = resolve_n_rungs(node.parameters)

    fit_results: Dict[str, CavityResetFit] = {}
    for q in ds.qubit.values:
        q_name = str(q)
        result = CavityResetFit(
            target_P0=target,
            test_state=test_state,
            probe_method=node.parameters.probe_method,
        )

        for level in levels:
            sel = dict(qubit=q, fock_level=level)
            P0 = ds["P0"].sel(**sel).values
            t_ns = ds["reset_duration"].values

            finite = np.isfinite(P0)
            P0_max = float(np.nanmax(P0)) if finite.any() else float("nan")

            P0_arr = np.asarray(P0, dtype=float)
            P0_initial = float(P0_arr[0]) if P0_arr.size else float("nan")
            contrast = P0_max - P0_initial
            tau_ns = fit_saturating_exponential(t_ns, P0_arr)

            crossings = {
                str(tgt): first_sustained_crossing(t_ns, P0, tgt)
                for tgt in REFERENCE_TARGETS
            }
            t_target = first_sustained_crossing(t_ns, P0, target)

            # Acceptance, ordered so a failure names its own cause.  The crossing alone
            # is not enough: the tail-mean rule in first_sustained_crossing is satisfied
            # at the very first point by a curve that never rose, so a preparation that
            # silently died would otherwise be recorded as an instantaneous reset.
            max_initial = float(getattr(node.parameters, "max_initial_P0", 0.3))
            min_contrast = float(getattr(node.parameters, "min_contrast", 0.4))
            if not np.isfinite(P0_initial) or not np.isfinite(P0_max):
                ok, reason = False, "no finite data"
            elif P0_initial > max_initial:
                ok, reason = (
                    False,
                    f"P0 is already {P0_initial:.3f} at the shortest duration "
                    f"(> {max_initial}): the test state was not prepared, or the probe "
                    f"polarity is inverted. Any crossing here is meaningless.",
                )
            elif contrast < min_contrast:
                ok, reason = (
                    False,
                    f"contrast {contrast:.3f} < {min_contrast}: the curve never rose, "
                    f"so nothing here measures a reset time.",
                )
            elif not np.isfinite(t_target):
                ok, reason = (
                    False,
                    f"P0 never reached {target:.4g} (max {P0_max:.3f}). Extend the "
                    f"sweep, or the reset is genuinely incomplete — compare against the "
                    f"passive arm before concluding.",
                )
            else:
                ok, reason = True, f"crossed {target:.4g} at {t_target * 1e-3:.1f} us"

            t_passive = float("nan")
            if "P0_passive" in ds.data_vars:
                P0_p = ds["P0_passive"].sel(**sel).values
                t_passive = first_sustained_crossing(t_ns, P0_p, target)

            speedup = float("nan")
            if np.isfinite(t_passive) and np.isfinite(t_target) and t_target > 0:
                speedup = t_passive / t_target

            transition = "ladder" if test_state == "coherent" else f"f{level - 1}g{level}"
            result.levels[str(level)] = LevelFit(
                fock_level=int(level),
                transition=transition,
                t_target_ns=t_target,
                P0_max=P0_max,
                success=ok,
                crossings_ns=crossings,
                t_target_passive_ns=t_passive,
                speedup=speedup,
                n_rungs=n_rungs,
                P0_initial=P0_initial,
                contrast=contrast,
                tau_ns=tau_ns,
                reason=reason,
            )

        per_level = list(result.levels.values())
        result.success = bool(per_level) and all(lvl.success for lvl in per_level)
        result.P0_max = (
            float(np.nanmin([lvl.P0_max for lvl in per_level]))
            if per_level
            else float("nan")
        )
        lowest = result.levels.get(str(min(levels))) if levels else None
        result.t_target_ns = lowest.t_target_ns if lowest else float("nan")

        if result.success:
            if test_state == "coherent":
                result.total_ladder_time_ns = float(per_level[0].total_reset_time_ns)
            else:
                result.total_ladder_time_ns = float(
                    sum(lvl.t_target_ns for lvl in per_level)
                )

        fit_results[q_name] = result

    return ds, fit_results
