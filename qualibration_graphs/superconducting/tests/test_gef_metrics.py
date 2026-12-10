# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the shared g/e/f discrimination metrics.

Guards the three corrections made when the GEF nodes were consolidated onto
``common_utils.gef_metrics``:

1. the threshold search optimises error *rates*, so a pooled {e, f} cloud with twice the
   shots does not drag the g cut;
2. the search is exact over the staircase rather than a Brent approximation;
3. the e/f cut direction is measured, not assumed — the previous implementation collapsed
   to roughly half fidelity whenever f landed above e in rotated Q.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.common_utils.gef_metrics import (  # noqa: E402
    confusion_matrix_3state,
    gef_fidelity,
    mean_assignment_fidelity,
    optimal_threshold,
    three_level_fidelity,
)


def _blobs(seed=0, n=3000, sep=6.0, f_sign=-1.0, sigma=1.0, theta=0.7):
    """g at the origin, e along +x, f off-axis on the side given by ``f_sign``,
    the whole picture rotated into a generic lab frame."""
    rng = np.random.default_rng(seed)
    centers = {"g": (0.0, 0.0), "e": (sep, 0.0), "f": (sep, f_sign * sep)}
    c, s = np.cos(theta), np.sin(theta)
    out = {}
    for k, (cx, cy) in centers.items():
        x = rng.normal(cx, sigma, n)
        y = rng.normal(cy, sigma, n)
        out[k] = (x * c - y * s, x * s + y * c)
    return (*out["g"], *out["e"], *out["f"])


# ── Fidelity conventions ─────────────────────────────────────────────────────


def test_matches_taeyoon_reference_value():
    """The printed confusion matrix from 2_9_three_state_threshold must reproduce
    its printed fidelity of 0.98021."""
    # His matrix is the transpose of ours; the off-diagonal sum is the same either way.
    cm = np.array([[0.9990, 0.0100, 0.0016], [0.0010, 0.9887, 0.0257], [0.0000, 0.0013, 0.9727]])
    assert three_level_fidelity(cm.T) == pytest.approx(0.98021, abs=5e-4)


def test_chance_levels_of_the_two_conventions_differ():
    chance = np.full((3, 3), 1 / 3)
    assert three_level_fidelity(chance) == pytest.approx(0.0, abs=1e-12)
    assert mean_assignment_fidelity(chance) == pytest.approx(1 / 3, abs=1e-12)


def test_conventions_are_a_monotonic_map_so_argmax_agrees():
    fid, asg = [], []
    for sep in np.linspace(0.2, 6.0, 10):
        r = gef_fidelity(*_blobs(n=1200, sep=sep))
        fid.append(r.fidelity)
        asg.append(r.assignment_fidelity)
    assert np.allclose(np.array(fid), (3 * np.array(asg) - 1) / 2, atol=1e-12)
    assert int(np.argmax(fid)) == int(np.argmax(asg))


def test_perfect_and_random_confusion_matrices():
    assert three_level_fidelity(np.eye(3)) == pytest.approx(1.0)
    assert mean_assignment_fidelity(np.eye(3)) == pytest.approx(1.0)


# ── Threshold search ─────────────────────────────────────────────────────────


def test_threshold_is_not_biased_by_unequal_cloud_sizes():
    """Normalising by error rate is what keeps the g cut honest against pooled {e, f}."""
    rng = np.random.default_rng(1)
    below = rng.normal(-1.0, 1.0, 2000)
    above = rng.normal(+1.0, 1.0, 20000)  # 10x the shots on one side
    thr, _ = optimal_threshold(below, above)
    assert abs(thr) < 0.15  # true optimum is 0


def test_threshold_matches_brute_force_optimum():
    rng = np.random.default_rng(2)
    below = rng.normal(-0.5, 1.0, 800)
    above = rng.normal(+0.5, 1.0, 800)
    _, fid = optimal_threshold(below, above)

    grid = np.linspace(min(below.min(), above.min()), max(above.max(), below.max()), 20001)
    best = max(1.0 - (below > t).mean() - (above <= t).mean() for t in grid)
    assert fid >= best - 1e-9


def test_threshold_handles_empty_input():
    thr, fid = optimal_threshold(np.array([]), np.array([1.0, 2.0]))
    assert np.isnan(thr) and np.isnan(fid)


# ── Two-cut classifier ───────────────────────────────────────────────────────


@pytest.mark.parametrize("f_sign,expected_below", [(-1.0, True), (+1.0, False)])
def test_ef_cut_direction_is_measured_not_assumed(f_sign, expected_below):
    r = gef_fidelity(*_blobs(f_sign=f_sign))
    assert r.f_is_below is expected_below
    assert r.fidelity > 0.95
    assert np.allclose(r.confusion.sum(axis=1), 1.0)


def test_f_above_e_does_not_collapse_fidelity():
    """Regression: hard-coding "f below e" halved the fidelity on this geometry."""
    below = gef_fidelity(*_blobs(f_sign=-1.0))
    above = gef_fidelity(*_blobs(f_sign=+1.0))
    assert above.fidelity == pytest.approx(below.fidelity, abs=0.02)


def test_degenerate_blobs_land_near_chance():
    r = gef_fidelity(*_blobs(sep=0.05))
    assert r.assignment_fidelity == pytest.approx(1 / 3, abs=0.1)
    assert r.fidelity == pytest.approx(0.0, abs=0.15)


def test_reusing_a_supplied_rotation_angle():
    args = _blobs()
    auto = gef_fidelity(*args)
    reused = gef_fidelity(*args, angle=auto.angle)
    assert reused.fidelity == pytest.approx(auto.fidelity)
    assert reused.t_i == pytest.approx(auto.t_i)


def test_confusion_matrix_rows_are_prepared_states():
    pred_g = np.array([0, 0, 0, 1])
    pred_e = np.array([1, 1, 1, 1])
    pred_f = np.array([2, 2, 0, 2])
    cm = confusion_matrix_3state(pred_g, pred_e, pred_f)
    assert cm[0, 0] == pytest.approx(0.75)  # P(measure g | prepared g)
    assert cm[0, 1] == pytest.approx(0.25)  # P(measure e | prepared g)
    assert cm[1, 1] == pytest.approx(1.0)
    assert cm[2, 2] == pytest.approx(0.75)
    assert np.allclose(cm.sum(axis=1), 1.0)
