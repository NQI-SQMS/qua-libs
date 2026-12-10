# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the sideband SNAP parasitic Stark phase analysis.

These exercise the fringe fit, the test-minus-reference phase extraction, the
n_rep division and the sanity gate on synthetic fringes with known phases.  They
verify the analysis machinery and its conventions; the *physical* sign of the
measured phase is set by configuration C on real hardware and cannot be checked
here.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.sideband_snap_stark_phase.analysis import (  # noqa: E402
    CONFIGURATIONS,
    VARIANTS,
    fit_fringe,
    fit_raw_data,
    resolve_configs,
    theta_for,
    wrap_to_pi,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _params(**overrides):
    defaults = dict(
        configurations=["C", "A", "B"],
        theta_rad=np.pi / 2,
        n_rep=1,
        num_phase_points=17,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
        fit_phase_sign=1,
        min_contrast=0.30,
        max_phase_error_rad=0.20,
        theta_tolerance_rad=0.35,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _fringe(phi, psi, contrast=0.8, offset=0.5, noise=0.0, seed=0):
    y = offset + 0.5 * contrast * np.cos(phi - psi)
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, size=y.shape)
    return y


def _dataset(phase_shifts, configs=("C", "A", "B"), num_points=17, psi_ref=0.7, **fringe_kwargs):
    """Build a synthetic dataset whose test fringe leads the reference by phase_shifts[cfg]."""
    phi = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    data = np.empty((1, len(configs), num_points, len(VARIANTS)))
    for ci, cfg in enumerate(configs):
        for vi, variant in enumerate(VARIANTS):
            psi = psi_ref + (phase_shifts[cfg] if variant == "test" else 0.0)
            data[0, ci, :, vi] = _fringe(phi, psi, **fringe_kwargs)
    return xr.Dataset(
        {"state": (("qubit", "config", "phase_rad", "variant"), data)},
        coords={
            "qubit": ["q1"],
            "config": list(configs),
            "phase_rad": phi,
            "variant": list(VARIANTS),
        },
    )


def _node(ds, params):
    return SimpleNamespace(parameters=params, namespace={"qubits": []}, results={})


# ---------------------------------------------------------------------------
# Configuration table
# ---------------------------------------------------------------------------


def test_configuration_geometry():
    """A/B/C must target the levels and rungs the protocol specifies."""
    a, b, c = CONFIGURATIONS["A"], CONFIGURATIONS["B"], CONFIGURATIONS["C"]

    # A: prepare |0>+|2>, f0g1 layer -> parasitic phase on |2> (s12)
    assert (a.prep_fock, a.layer_k, a.receiving_level, a.addressed) == (2, 0, 2, False)
    assert a.transition_key == "f0g1"

    # B: prepare |0>+|1>, f1g2 layer -> parasitic phase on |1> (s21)
    assert (b.prep_fock, b.layer_k, b.receiving_level, b.addressed) == (1, 1, 1, False)
    assert b.transition_key == "f1g2"

    # C: prepare |0>+|1>, f0g1 layer -> |1> IS the addressed level
    assert (c.prep_fock, c.layer_k, c.receiving_level, c.addressed) == (1, 0, 1, True)
    assert c.transition_key == "f0g1"
    assert c.receiving_level == c.layer_k + 1, "C must measure the addressed level"


def test_addressed_level_is_layer_k_plus_one():
    for cfg in CONFIGURATIONS.values():
        assert cfg.addressed == (cfg.receiving_level == cfg.layer_k + 1)


def test_resolve_configs_puts_c_first():
    assert [c.name for c in resolve_configs(["B", "A", "C"])] == ["C", "A", "B"]
    assert [c.name for c in resolve_configs(["B", "A"])] == ["A", "B"]
    assert [c.name for c in resolve_configs(["C"])] == ["C"]


def test_resolve_configs_rejects_unknown_and_empty():
    with pytest.raises(ValueError, match="Unknown configuration"):
        resolve_configs(["Z"])
    with pytest.raises(ValueError, match="At least one"):
        resolve_configs([])


def test_theta_for_tracks_addressed_not_the_name():
    """Addressed configurations program theta; parasitic ones always play pi."""
    for name, cfg in CONFIGURATIONS.items():
        expected = 0.25 if cfg.addressed else np.pi
        assert theta_for(cfg, 0.25) == pytest.approx(expected), name


# ---------------------------------------------------------------------------
# The rung-1 and rung-2 configurations
# ---------------------------------------------------------------------------


def test_higher_rung_configuration_geometry():
    """D/E/F/G must target the levels and rungs the rung geometry implies.

    Transition f{k}g{k+1} addresses Fock level k+1, so a layer on it is
    'addressed' exactly when the prepared level equals k+1.
    """
    expected = {
        #       prep, layer_k, receiving, addressed, transition
        "D": (2, 1, 2, True, "f1g2"),
        "E": (3, 1, 3, False, "f1g2"),
        "F": (2, 2, 2, False, "f2g3"),
        "G": (3, 2, 3, True, "f2g3"),
    }
    for name, (prep, k, recv, addressed, tr) in expected.items():
        c = CONFIGURATIONS[name]
        assert (c.prep_fock, c.layer_k, c.receiving_level, c.addressed) == (prep, k, recv, addressed), name
        assert c.transition_key == tr, name


def test_addressed_flag_is_consistent_with_the_geometry():
    """`addressed` must mean 'the prepared level is the one the layer drives'."""
    for name, c in CONFIGURATIONS.items():
        assert c.addressed == (c.receiving_level == c.layer_k + 1), name
        # |0> is the phase reference, so the measured level is the prepared one.
        assert c.receiving_level == c.prep_fock, name


def test_resolve_configs_puts_addressed_first():
    """A parasitic result must never be read before the knob that validates it."""
    order = [c.name for c in resolve_configs(["E", "G", "F", "D", "C"])]
    addressed = [n for n in order if CONFIGURATIONS[n].addressed]
    parasitic = [n for n in order if not CONFIGURATIONS[n].addressed]
    assert order == addressed + parasitic
    assert order[0] == "C", "C is the global sign check and leads"


def test_resolve_configs_preserves_the_original_order():
    """The historical C, A, B ordering must be unchanged by the extension."""
    assert [c.name for c in resolve_configs(["C", "A", "B"])] == ["C", "A", "B"]
    assert [c.name for c in resolve_configs(["B", "A", "C"])] == ["C", "A", "B"]


# ---------------------------------------------------------------------------
# wrap_to_pi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, 0.0),
        (np.pi, np.pi),
        (-np.pi, np.pi),  # the interval is half-open at -pi
        (3 * np.pi / 2, -np.pi / 2),
        (-3 * np.pi / 2, np.pi / 2),
        (2 * np.pi + 0.3, 0.3),
    ],
)
def test_wrap_to_pi(value, expected):
    assert wrap_to_pi(value) == pytest.approx(expected)


def test_wrap_to_pi_stays_in_interval():
    x = np.linspace(-20, 20, 501)
    w = wrap_to_pi(x)
    assert np.all(w > -np.pi - 1e-12)
    assert np.all(w <= np.pi + 1e-12)


# ---------------------------------------------------------------------------
# Single-fringe fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("psi", [-2.5, -0.4, 0.0, 0.9, 3.0])
def test_fit_fringe_recovers_phase_and_contrast(psi):
    phi = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    fit = fit_fringe(phi, _fringe(phi, psi, contrast=0.76, offset=0.42))
    assert fit.success
    assert wrap_to_pi(fit.psi - psi) == pytest.approx(0.0, abs=1e-9)
    assert fit.contrast == pytest.approx(0.76)
    assert fit.offset == pytest.approx(0.42)
    assert fit.residual_rms == pytest.approx(0.0, abs=1e-9)


def test_fit_fringe_error_grows_with_noise():
    phi = np.linspace(0, 2 * np.pi, 17, endpoint=False)
    quiet = fit_fringe(phi, _fringe(phi, 0.5, noise=0.005, seed=1))
    noisy = fit_fringe(phi, _fringe(phi, 0.5, noise=0.05, seed=1))
    assert quiet.psi_error < noisy.psi_error
    assert quiet.psi_error > 0


def test_fit_fringe_error_is_consistent_with_scatter():
    """The analytic 1-sigma must match the empirical spread over noise seeds."""
    phi = np.linspace(0, 2 * np.pi, 17, endpoint=False)
    psi_true, noise = 0.3, 0.03
    fits = [fit_fringe(phi, _fringe(phi, psi_true, noise=noise, seed=s)) for s in range(300)]
    spread = np.std([wrap_to_pi(f.psi - psi_true) for f in fits])
    predicted = np.mean([f.psi_error for f in fits])
    assert predicted == pytest.approx(spread, rel=0.25)


def test_fit_fringe_fails_on_too_few_points():
    assert not fit_fringe(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])).success


def test_fit_fringe_fails_on_nans():
    phi = np.linspace(0, 2 * np.pi, 17, endpoint=False)
    assert not fit_fringe(phi, np.full_like(phi, np.nan)).success


def test_fit_fringe_fails_on_flat_signal():
    """A fringe with no contrast has no defined phase."""
    phi = np.linspace(0, 2 * np.pi, 17, endpoint=False)
    fit = fit_fringe(phi, np.full_like(phi, 0.5))
    assert not fit.success or fit.contrast == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# End-to-end phase extraction
# ---------------------------------------------------------------------------


def test_extracts_phase_difference_per_configuration():
    """Simulated s12 = -23 deg, s21 = +6 deg, C = +90 deg (the expected values)."""
    shifts = {"C": np.pi / 2, "A": np.radians(-23.0), "B": np.radians(6.0)}
    ds = _dataset(shifts)
    _, results = fit_raw_data(ds, _node(ds, _params()))
    per_config = results["q1"]

    assert per_config["C"].phase_rad == pytest.approx(np.pi / 2, abs=1e-6)
    assert per_config["A"].phase_rad == pytest.approx(np.radians(-23.0), abs=1e-6)
    assert per_config["B"].phase_rad == pytest.approx(np.radians(6.0), abs=1e-6)
    assert all(r.success for r in per_config.values())


def test_configuration_c_validates_and_reports_offset_source():
    """C must be flagged as the addressed level, so update_state stores an offset."""
    ds = _dataset({"C": np.pi / 2}, configs=("C",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["C"])))
    res = results["q1"]["C"]
    assert res.addressed
    assert res.transition_key == "f0g1"
    assert res.receiving_level == 1
    assert res.theta_programmed == pytest.approx(np.pi / 2)
    assert res.success


def test_reference_phase_cancels():
    """The result must not depend on the common reference phase."""
    phases = []
    for psi_ref in (-2.0, 0.0, 1.3, 3.0):
        ds = _dataset({"A": np.radians(-23.0)}, configs=("A",), psi_ref=psi_ref)
        _, results = fit_raw_data(ds, _node(ds, _params(configurations=["A"])))
        phases.append(results["q1"]["A"].phase_rad)
    assert np.allclose(phases, np.radians(-23.0), atol=1e-6)


def test_n_rep_divides_the_measured_shift():
    """A layer repeated n_rep times shifts the fringe n_rep x as far."""
    per_layer = np.radians(6.0)
    for n_rep in (1, 2, 3):
        ds = _dataset({"B": n_rep * per_layer}, configs=("B",))
        _, results = fit_raw_data(ds, _node(ds, _params(configurations=["B"], n_rep=n_rep)))
        res = results["q1"]["B"]
        assert res.phase_rad == pytest.approx(per_layer, abs=1e-6)
        assert res.n_rep == n_rep
        assert res.success


def test_phase_error_shrinks_with_n_rep():
    per_layer = np.radians(6.0)
    errors = []
    for n_rep in (1, 4):
        ds = _dataset({"B": n_rep * per_layer}, configs=("B",), noise=0.02, seed=3)
        _, results = fit_raw_data(ds, _node(ds, _params(configurations=["B"], n_rep=n_rep)))
        errors.append(results["q1"]["B"].phase_error_rad)
    assert errors[1] < errors[0] / 3


def test_fit_phase_sign_flips_the_result():
    ds = _dataset({"A": np.radians(-23.0)}, configs=("A",))
    _, pos = fit_raw_data(ds, _node(ds, _params(configurations=["A"], fit_phase_sign=1)))
    _, neg = fit_raw_data(ds, _node(ds, _params(configurations=["A"], fit_phase_sign=-1)))
    assert pos["q1"]["A"].phase_rad == pytest.approx(-neg["q1"]["A"].phase_rad, abs=1e-9)


# ---------------------------------------------------------------------------
# Sanity gate
# ---------------------------------------------------------------------------


def test_gate_rejects_low_contrast():
    ds = _dataset({"A": 0.2}, configs=("A",), contrast=0.05)
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["A"])))
    res = results["q1"]["A"]
    assert not res.success
    assert "contrast" in res.failure_reason
    assert "phase coherence" in res.failure_reason


def test_gate_rejects_large_phase_uncertainty():
    ds = _dataset({"A": 0.2}, configs=("A",), noise=0.3, seed=5)
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["A"])))
    res = results["q1"]["A"]
    assert not res.success
    assert "uncertainty" in res.failure_reason


def test_gate_detects_inverted_sign_in_configuration_c():
    """C returning -theta must name the fix rather than just failing."""
    ds = _dataset({"C": -np.pi / 2}, configs=("C",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["C"])))
    res = results["q1"]["C"]
    assert not res.success
    assert res.sign_inverted
    assert "sign is inverted" in res.failure_reason
    assert "fit_phase_sign = -1" in res.failure_reason


def test_gate_rejects_wrong_theta_without_calling_it_a_sign_error():
    ds = _dataset({"C": np.pi / 2 + 1.0}, configs=("C",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["C"])))
    res = results["q1"]["C"]
    assert not res.success
    assert not res.sign_inverted
    assert "off the programmed" in res.failure_reason


def test_failing_c_blocks_a_and_b():
    """A and B must not reach the state when C did not validate the convention."""
    shifts = {"C": -np.pi / 2, "A": np.radians(-23.0), "B": np.radians(6.0)}
    ds = _dataset(shifts)
    _, results = fit_raw_data(ds, _node(ds, _params()))
    per_config = results["q1"]

    assert not per_config["C"].success
    for name in ("A", "B"):
        assert not per_config[name].success
        assert "configuration C did not validate" in per_config[name].failure_reason
        # The measurement itself is still reported, just not trusted.
        assert np.isfinite(per_config[name].phase_rad)


def test_passing_c_does_not_block_a_and_b():
    shifts = {"C": np.pi / 2, "A": np.radians(-23.0), "B": np.radians(6.0)}
    ds = _dataset(shifts)
    _, results = fit_raw_data(ds, _node(ds, _params()))
    assert all(r.success for r in results["q1"].values())


def test_a_and_b_alone_are_not_gated():
    """Running A/B without C leaves them ungated -- C's verdict is then the user's job."""
    ds = _dataset({"A": np.radians(-23.0)}, configs=("A",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["A"])))
    assert results["q1"]["A"].success


def test_gate_flags_shift_near_the_wrap_boundary():
    """A total shift close to +/-pi makes the n_rep division ambiguous."""
    ds = _dataset({"A": 0.97 * np.pi}, configs=("A",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["A"], n_rep=4)))
    res = results["q1"]["A"]
    assert res.aliased
    assert not res.success
    assert "wrap boundary" in res.failure_reason
    assert "reduce n_rep" in res.failure_reason


def test_shift_far_from_the_boundary_is_not_flagged():
    """8 x 6 deg = 48 deg total is nowhere near the boundary and must pass."""
    per_layer = np.radians(6.0)
    ds = _dataset({"B": 8 * per_layer}, configs=("B",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["B"], n_rep=8)))
    res = results["q1"]["B"]
    assert not res.aliased
    assert res.success
    assert res.phase_rad == pytest.approx(per_layer, abs=1e-6)


def test_aliasing_is_never_flagged_at_n_rep_one():
    """With a single layer there is nothing to divide, so no ambiguity exists."""
    ds = _dataset({"A": 0.99 * np.pi}, configs=("A",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["A"], n_rep=1)))
    assert not results["q1"]["A"].aliased
    assert results["q1"]["A"].success


def test_delta_psi_is_reported_before_division():
    per_layer = np.radians(20.0)
    ds = _dataset({"B": 3 * per_layer}, configs=("B",))
    _, results = fit_raw_data(ds, _node(ds, _params(configurations=["B"], n_rep=3)))
    res = results["q1"]["B"]
    assert res.delta_psi_rad == pytest.approx(3 * per_layer, abs=1e-6)
    assert res.phase_rad == pytest.approx(per_layer, abs=1e-6)


# ---------------------------------------------------------------------------
# Dataset plumbing
# ---------------------------------------------------------------------------


def test_fit_dataset_carries_curve_parameters_for_plotting():
    ds = _dataset({"C": np.pi / 2, "A": 0.1, "B": 0.1})
    ds_fit, _ = fit_raw_data(ds, _node(ds, _params()))
    for name in ("fit_offset", "fit_contrast", "fit_psi"):
        assert name in ds_fit.data_vars
        assert ds_fit[name].dims == ("qubit", "config", "variant")
    assert list(ds_fit.config.values) == ["C", "A", "B"]
    assert np.isfinite(ds_fit.fit_contrast.values).all()


def test_fit_raw_data_uses_I_without_state_discrimination():
    ds = _dataset({"A": 0.2}, configs=("A",)).rename({"state": "I"})
    _, results = fit_raw_data(
        ds, _node(ds, _params(configurations=["A"], use_state_discrimination=False))
    )
    assert results["q1"]["A"].phase_rad == pytest.approx(0.2, abs=1e-6)
