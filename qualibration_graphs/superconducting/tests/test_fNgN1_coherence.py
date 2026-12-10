# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the fNgN1 driven-sideband coherence analysis.

These check that the five-parameter damped vacuum-Rabi fit recovers known rates from
synthetic traces, that kappa1 and kappa_phi really are separable (the whole point of
the two-envelope model), and that the closed-form SWAP fidelity reproduces the number
printed by the DR7 measurement it is ported from.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.fNgN1_coherence.analysis import (  # noqa: E402
    beamsplitter,
    fit_beamsplitter,
    fit_raw_data,
    process_raw_dataset,
    swap_fidelity_from_rates,
)

# The Alice f0g1 numbers measured on DR3-Run009, used as a realistic reference point.
REF_KAPPA1 = 1.0 / 243.402  # 1/us
REF_KAPPA_PHI = 1.0 / 244.584  # 1/us
REF_G = 2 * np.pi * 0.31294  # rad/us  (g/2pi = 0.31294 MHz)


def _params(**overrides):
    defaults = dict(min_r2=0.80, max_relative_error=0.25)
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _trace(kappa1=REF_KAPPA1, kappa_phi=REF_KAPPA_PHI, g=REF_G, phase=0.0, amp=1.0,
           t_max=200.0, n_points=1000, noise=0.0, seed=0):
    t = np.linspace(0.0, t_max, n_points)
    y = beamsplitter(t, amp, kappa1, kappa_phi, g, phase)
    if noise:
        y = y + np.random.default_rng(seed).normal(0.0, noise, size=y.shape)
    return t, y


# ---------------------------------------------------------------------------
# Fidelity
# ---------------------------------------------------------------------------


def test_swap_fidelity_matches_dr7_reference():
    """The published Alice f0g1 numbers must give back the published fidelity."""
    assert swap_fidelity_from_rates(REF_KAPPA1, REF_KAPPA_PHI, REF_G) == pytest.approx(0.9975, abs=5e-5)


def test_swap_fidelity_degrades_with_slower_coupling():
    fast = swap_fidelity_from_rates(REF_KAPPA1, REF_KAPPA_PHI, REF_G)
    slow = swap_fidelity_from_rates(REF_KAPPA1, REF_KAPPA_PHI, REF_G / 10)
    assert slow < fast


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def test_fit_recovers_known_parameters_noiseless():
    t, y = _trace()
    res = fit_beamsplitter(t, y)

    assert res["success"]
    assert res["r2"] == pytest.approx(1.0, abs=1e-6)
    assert res["kappa1"] == pytest.approx(REF_KAPPA1, rel=1e-3)
    assert res["kappa_phi"] == pytest.approx(REF_KAPPA_PHI, rel=1e-3)
    assert res["g"] == pytest.approx(REF_G, rel=1e-5)


def test_fit_recovers_known_parameters_with_shot_noise():
    # 500 shots of a binomial population give sigma ~ 0.022 at P = 0.5.
    t, y = _trace(noise=0.022, seed=3)
    res = fit_beamsplitter(t, y)

    assert res["success"]
    assert res["kappa1"] == pytest.approx(REF_KAPPA1, rel=0.10)
    assert res["kappa_phi"] == pytest.approx(REF_KAPPA_PHI, rel=0.10)
    assert res["g"] == pytest.approx(REF_G, rel=1e-4)


def test_relaxation_and_dephasing_are_separable():
    """Two traces with the same total envelope decay but different splits must not fit alike.

    If the model collapsed the two rates into one, these would be indistinguishable --
    this is exactly what a single-envelope damped cosine (as in node 06b / ramsey) cannot do.
    """
    ksum = REF_KAPPA1 + REF_KAPPA_PHI
    for k1, kphi in ((0.25 * ksum, 0.75 * ksum), (0.75 * ksum, 0.25 * ksum)):
        t, y = _trace(kappa1=k1, kappa_phi=kphi)
        res = fit_beamsplitter(t, y)
        assert res["kappa1"] == pytest.approx(k1, rel=1e-2)
        assert res["kappa_phi"] == pytest.approx(kphi, rel=1e-2)


def test_fit_handles_nonzero_phase():
    """The ramp-up/ramp-down time sits outside the swept flat top and shows up as a phase."""
    t, y = _trace(phase=0.8)
    res = fit_beamsplitter(t, y)
    assert res["success"]
    assert res["g"] == pytest.approx(REF_G, rel=1e-4)
    assert np.cos(res["phase"]) == pytest.approx(np.cos(0.8), abs=1e-3)


def test_fit_rejects_too_few_points():
    with pytest.raises(ValueError):
        fit_beamsplitter(np.arange(4.0), np.ones(4))


def test_failed_fit_returns_seed_without_raising():
    """A flat trace has no fringe; the node must still get a result object back."""
    t = np.linspace(0.0, 200.0, 500)
    res = fit_beamsplitter(t, np.zeros_like(t))
    assert set(res) >= {"amp", "kappa1", "kappa_phi", "g", "phase", "success"}


# ---------------------------------------------------------------------------
# Dataset plumbing
# ---------------------------------------------------------------------------


def _dataset(n_points=1000, t_max=200.0, noise=0.0, **trace_kwargs):
    t, y = _trace(t_max=t_max, n_points=n_points, noise=noise, **trace_kwargs)
    duration_ns = np.round(t * 1e3).astype(int)
    return xr.Dataset(
        {
            "state_f": (("qubit", "duration_ns"), y[None, :]),
            "state_g": (("qubit", "duration_ns"), (1.0 - y)[None, :]),
            "state_e": (("qubit", "duration_ns"), np.zeros_like(y)[None, :]),
        },
        coords={"qubit": ["q0"], "duration_ns": duration_ns},
    )


def test_fit_raw_data_end_to_end():
    node = SimpleNamespace(parameters=_params())
    ds = process_raw_dataset(_dataset(noise=0.01), node)
    ds_fit, fit_results = fit_raw_data(ds, node)

    res = fit_results["q0"]
    assert res.success
    assert res.driven_T1_ns == pytest.approx(243_402, rel=0.10)
    assert res.driven_Tphi_ns == pytest.approx(244_584, rel=0.10)
    assert res.g_hz == pytest.approx(0.31294e6, rel=1e-3)
    assert res.swap_duration_ns == pytest.approx(798.9, rel=1e-2)
    assert res.swap_fidelity == pytest.approx(0.9975, abs=5e-4)
    assert res.n_periods == pytest.approx(200.0 * REF_G / np.pi, rel=0.01)

    # The fitted curve is stored for plotting and lines up with the data.
    assert "state_f_fitted" in ds_fit
    assert float(np.max(np.abs(ds_fit.state_f_fitted.values - ds.state_f.values))) < 0.05


def test_fit_raw_data_requires_gef_populations():
    node = SimpleNamespace(parameters=_params())
    ds = _dataset().drop_vars("state_f")
    with pytest.raises(RuntimeError, match="state_f"):
        fit_raw_data(ds, node)


def test_too_few_fringes_is_not_reported_as_success():
    """A window holding under two periods cannot separate midline from contrast."""
    node = SimpleNamespace(parameters=_params())
    ds = process_raw_dataset(_dataset(n_points=200, t_max=2.0), node)
    _, fit_results = fit_raw_data(ds, node)
    assert not fit_results["q0"].success
