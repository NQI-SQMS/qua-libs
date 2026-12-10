# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Shared single-shot g/e/f discrimination metrics for the two-cut (I, Q) classifier.

Single source of truth for what used to be copy-pasted into every GEF optimisation
node.  The reference implementation is Taeyoon's ``2_9_three_state_threshold``
notebook (``my_util.get_threshold_optimized`` / ``discriminate_three``); the
differences below are deliberate corrections, not a change of convention.

Threshold search
    Taeyoon minimises the **error rate** ``P(a > T) + P(b <= T)``, not the raw
    misclassification *count*.  That matters for the I cut, where ``{e, f}`` is a
    pooled cloud with twice as many shots as ``g``: optimising counts silently
    weights the e/f side 2:1 and biases the threshold.  :func:`optimal_threshold`
    always normalises.

    The objective is a piecewise-constant staircase, so ``scipy.minimize_scalar``
    (Brent, bounded) is not guaranteed to find the global minimum — it assumes a
    smooth unimodal function.  :func:`optimal_threshold` instead scans every
    distinct data value, which is exact in O(n log n).

Orientation
    After the g/e rotation the ``g`` blob is pinned to low rotated-I, but nothing
    pins ``f`` relative to ``e`` along rotated Q.  Code that hard-codes "f below e"
    silently inverts the e/f assignment whenever the blobs land the other way up.
    :func:`gef_two_cut_thresholds` measures the orientation and returns it as
    ``f_is_below``, matching the convention already stored in QuAM as
    ``qubit.gef_f_is_below_ge_f``.

Fidelity conventions
    :func:`three_level_fidelity` is Taeyoon's ``1 - (sum of off-diagonals) / 2``.
    Because each row of the confusion matrix sums to one this equals
    ``(sum(diag) - 1) / 2``: it is **chance-corrected**, reading 1 for a perfect
    readout and 0 for a random 1/3-guesser.  It is NOT the average assignment
    fidelity ``sum(diag) / 3``, whose chance level is 1/3.  The two agree to
    better than a percent above ~98 % (where the convention was established) and
    diverge badly below it, so :func:`mean_assignment_fidelity` is provided for
    reporting and both are returned by :func:`gef_fidelity`.

    For *optimising* a sweep the choice is irrelevant — the two are related by a
    monotonic transform and share the same argmax.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

__all__ = [
    "optimal_threshold",
    "ge_rotation_angle",
    "rotate_iq",
    "gef_two_cut_thresholds",
    "classify_two_cut",
    "confusion_matrix_3state",
    "three_level_fidelity",
    "mean_assignment_fidelity",
    "gef_fidelity",
    "GefFidelityResult",
]


# ─────────────────────────────────────────────────────────────────────────────
# 1D threshold
# ─────────────────────────────────────────────────────────────────────────────


def optimal_threshold(below: np.ndarray, above: np.ndarray) -> Tuple[float, float]:
    """Exact 1D threshold minimising the mean of the two error rates.

    The decision rule is ``x <= T -> below``, ``x > T -> above``, and the quantity
    minimised is ``P(below > T) + P(above <= T)``; each term is normalised by its
    own sample count, so unequal cloud sizes do not bias the result.

    Every distinct value in the pooled data is tested, which is exact because the
    objective only steps at data points.  The returned threshold is nudged to the
    midpoint of the winning gap for a little extra margin.

    Parameters
    ----------
    below, above : array_like
        Single-shot values of the two clouds.  ``below`` must be the one expected
        at *lower* values; pass them the wrong way round and the returned fidelity
        collapses towards 0 (use that as the detector — see
        :func:`gef_two_cut_thresholds`).

    Returns
    -------
    threshold : float
    fidelity : float
        ``1 - P(below > T) - P(above <= T)`` at the optimum.  0 for two identical
        distributions, 1 for perfectly separated ones.
    """
    lo = np.asarray(below, dtype=float).ravel()
    hi = np.asarray(above, dtype=float).ravel()
    if lo.size == 0 or hi.size == 0:
        return float("nan"), float("nan")

    lo_sorted = np.sort(lo)
    hi_sorted = np.sort(hi)
    candidates = np.unique(np.concatenate([lo_sorted, hi_sorted]))

    # P(below > T) and P(above <= T) for every candidate, vectorised.
    n_lo_le = np.searchsorted(lo_sorted, candidates, side="right")
    n_hi_le = np.searchsorted(hi_sorted, candidates, side="right")
    err = (lo.size - n_lo_le) / lo.size + n_hi_le / hi.size

    best = int(np.argmin(err))
    thr = float(candidates[best])
    # Centre the threshold in the gap to the next distinct value (same error, more margin).
    if best + 1 < candidates.size:
        thr = 0.5 * (thr + float(candidates[best + 1]))

    return thr, float(1.0 - err[best])


# ─────────────────────────────────────────────────────────────────────────────
# Rotation
# ─────────────────────────────────────────────────────────────────────────────


def rotate_iq(I: np.ndarray, Q: np.ndarray, angle: float):
    """Rotate IQ by ``angle``: ``(I cos - Q sin, I sin + Q cos)``."""
    c, s = np.cos(angle), np.sin(angle)
    return I * c - Q * s, I * s + Q * c


def ge_rotation_angle(Ig, Qg, Ie, Qe) -> float:
    """Angle placing the g/e separation on the rotated I axis, with g at low I.

    The ``arctan2`` call lands on the correct axis up to a sign; the explicit
    check then adds pi when needed so that ``mean(Ig_rot) < mean(Ie_rot)``.  This
    sign convention is what lets the g cut be written as ``I_rot <= T -> g``.
    """
    angle = np.arctan2(np.mean(Qe) - np.mean(Qg), np.mean(Ig) - np.mean(Ie))
    c, s = np.cos(angle), np.sin(angle)
    if np.mean((Ig - Ie) * c - (Qg - Qe) * s) > 0:
        angle += np.pi
    return float(angle)


# ─────────────────────────────────────────────────────────────────────────────
# Two-cut classifier
# ─────────────────────────────────────────────────────────────────────────────


def gef_two_cut_thresholds(Ig_rot, Qg_rot, Ie_rot, Qe_rot, If_rot, Qf_rot) -> Tuple[float, float, bool]:
    """Thresholds for the sequential ``g | e | f`` classifier on rotated data.

    Cut 1 separates ``g`` from the pooled ``{e, f}`` cloud on rotated I; cut 2
    separates ``e`` from ``f`` on rotated Q among the non-g points only (which is
    the conditional the classifier actually evaluates).

    Returns
    -------
    t_i, t_q : float
    f_is_below : bool
        True when the f blob sits at lower rotated Q than e.  Measured, never
        assumed; pass it on to :func:`classify_two_cut`.
    """
    t_i, _ = optimal_threshold(Ig_rot, np.concatenate([Ie_rot, If_rot]))

    f_is_below = float(np.mean(Qf_rot)) < float(np.mean(Qe_rot))
    if f_is_below:
        t_q, _ = optimal_threshold(Qf_rot, Qe_rot)
    else:
        t_q, _ = optimal_threshold(Qe_rot, Qf_rot)

    return t_i, t_q, bool(f_is_below)


def classify_two_cut(I_rot, Q_rot, t_i: float, t_q: float, f_is_below: bool = True) -> np.ndarray:
    """Label rotated single shots as 0=g, 1=e, 2=f with the two-cut rule."""
    I_rot = np.asarray(I_rot, dtype=float)
    Q_rot = np.asarray(Q_rot, dtype=float)
    pred = np.zeros(I_rot.shape, dtype=int)  # default g
    not_g = I_rot > t_i
    if f_is_below:
        pred[not_g & (Q_rot <= t_q)] = 2
        pred[not_g & (Q_rot > t_q)] = 1
    else:
        pred[not_g & (Q_rot > t_q)] = 2
        pred[not_g & (Q_rot <= t_q)] = 1
    return pred


def confusion_matrix_3state(pred_g, pred_e, pred_f) -> np.ndarray:
    """3x3 confusion matrix from per-preparation label arrays.

    ``M[i, j] = P(measure j | prepared i)`` with ordering ``[g, e, f]``, so every
    **row** sums to one.  (Taeyoon's notebook prints the transpose; the fidelity
    is identical either way since it only uses the off-diagonal sum.)
    """
    M = np.zeros((3, 3), dtype=float)
    for i, pred in enumerate((pred_g, pred_e, pred_f)):
        pred = np.asarray(pred)
        if pred.size == 0:
            M[i, :] = np.nan
            continue
        for j in range(3):
            M[i, j] = np.mean(pred == j)
    return M


# ─────────────────────────────────────────────────────────────────────────────
# Fidelity conventions
# ─────────────────────────────────────────────────────────────────────────────


def three_level_fidelity(confusion: np.ndarray) -> float:
    """Taeyoon's ``1 - (sum of off-diagonal errors) / 2``.

    Chance-corrected: 1 for perfect discrimination, 0 for a random 1/3-guesser.
    Equivalent to ``(trace - 1) / 2`` for a row-stochastic matrix.
    """
    M = np.asarray(confusion, dtype=float)
    off_diagonal = float(M.sum() - np.trace(M))
    return float(1.0 - off_diagonal / 2.0)


def mean_assignment_fidelity(confusion: np.ndarray) -> float:
    """Average assignment fidelity ``mean(P(g|g), P(e|e), P(f|f))``; chance = 1/3."""
    return float(np.mean(np.diag(np.asarray(confusion, dtype=float))))


@dataclass
class GefFidelityResult:
    """Everything the two-cut classifier yields at one operating point."""

    fidelity: float
    """Chance-corrected 3-level fidelity (Taeyoon's convention). Chance level 0."""
    assignment_fidelity: float
    """Average assignment fidelity, mean of the confusion diagonal. Chance level 1/3."""
    angle: float
    """g/e rotation angle [rad]."""
    t_i: float
    """Rotated-I threshold, g vs {e, f}."""
    t_q: float
    """Rotated-Q threshold, e vs f."""
    f_is_below: bool
    """True when f sits at lower rotated Q than e."""
    confusion: np.ndarray
    """3x3 row-stochastic confusion matrix, ordering [g, e, f]."""


def gef_fidelity(Ig, Qg, Ie, Qe, If, Qf, *, angle: float | None = None) -> GefFidelityResult:
    """Full two-cut discrimination analysis of one set of g/e/f single-shot clouds.

    Parameters
    ----------
    Ig, Qg, Ie, Qe, If, Qf : array_like
        Single-shot quadratures for each prepared state, in consistent units.
    angle : float, optional
        Reuse a previously determined rotation angle instead of re-deriving it
        from this point's g/e clouds.  Leave as None inside a sweep, where the
        angle genuinely moves with readout power or frequency.
    """
    if angle is None:
        angle = ge_rotation_angle(Ig, Qg, Ie, Qe)

    Ig_r, Qg_r = rotate_iq(Ig, Qg, angle)
    Ie_r, Qe_r = rotate_iq(Ie, Qe, angle)
    If_r, Qf_r = rotate_iq(If, Qf, angle)

    t_i, t_q, f_is_below = gef_two_cut_thresholds(Ig_r, Qg_r, Ie_r, Qe_r, If_r, Qf_r)

    confusion = confusion_matrix_3state(
        classify_two_cut(Ig_r, Qg_r, t_i, t_q, f_is_below),
        classify_two_cut(Ie_r, Qe_r, t_i, t_q, f_is_below),
        classify_two_cut(If_r, Qf_r, t_i, t_q, f_is_below),
    )

    return GefFidelityResult(
        fidelity=three_level_fidelity(confusion),
        assignment_fidelity=mean_assignment_fidelity(confusion),
        angle=float(angle),
        t_i=float(t_i),
        t_q=float(t_q),
        f_is_below=f_is_below,
        confusion=confusion,
    )
