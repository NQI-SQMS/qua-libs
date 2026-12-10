# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the three-level cascade fit behind the GEF mode of node 05b_T1_ef.

The cascade is the only place in this node where two lifetimes come out of one dataset, so these
round-trip the model through the fitter at known rates rather than asserting on numbers nobody
can re-derive.  Two invariants carry most of the weight:

  * the three measured populations sum to exactly 1, which is why p_g is not in the residual
    vector (see fit_cascade_for_qubit), and
  * the |e> kernel is continuous across the T_e == T_f degeneracy, where its closed form is 0/0.
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.T1_ef.analysis import (  # noqa: E402
    cascade_pe_kernel,
    cascade_populations,
    fit_cascade_for_qubit,
    fit_raw_data,
    readout_mode,
)

# A log-spaced idle sweep on the 4 ns grid, long enough to resolve both rates and the floor.
TIMES = np.unique((np.geomspace(16, 300_000, 400) // 4).astype(int)) * 4.0


def _synthetic(t, T_f, T_e, p_f0=1.0, p_e0=0.0, eps=0.0):
    """The three populations the model predicts, as the QOP would report them."""
    p_g, p_e, p_f = cascade_populations(t, T_f, T_e, p_f0, p_e0, eps)
    return np.asarray(p_g), np.asarray(p_e), np.asarray(p_f)


def _node(**param_kwargs):
    params = {"use_state_discrimination": False, "use_gef_readout": False, "fit_readout_floor": True}
    params.update(param_kwargs)
    return SimpleNamespace(parameters=SimpleNamespace(**params), namespace={"qubits": []})


def _gef_dataset(qubits, t, **theta):
    """A GEF-mode raw dataset: pop_g/pop_e/pop_f over (qubit, idle_time)."""
    stacks = {"pop_g": [], "pop_e": [], "pop_f": []}
    for _ in qubits:
        p_g, p_e, p_f = _synthetic(t, **theta)
        stacks["pop_g"].append(p_g)
        stacks["pop_e"].append(p_e)
        stacks["pop_f"].append(p_f)
    return xr.Dataset(
        {k: (("qubit", "idle_time"), np.asarray(v)) for k, v in stacks.items()},
        coords={"qubit": list(qubits), "idle_time": t},
    )


# ----------- the model


def test_cascade_kernel_matches_the_closed_form_away_from_degeneracy():
    T_f, T_e = 20_000.0, 40_000.0
    expected = T_e / (T_e - T_f) * (np.exp(-TIMES / T_e) - np.exp(-TIMES / T_f))
    np.testing.assert_allclose(cascade_pe_kernel(TIMES, T_f, T_e), expected, rtol=1e-12)


def test_cascade_kernel_uses_the_limit_form_when_the_two_times_coincide():
    """The closed form is 0/0 at T_e == T_f; the limit form must take over, finite everywhere."""
    T = 30_000.0
    got = cascade_pe_kernel(TIMES, T, T)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, (TIMES / T) * np.exp(-TIMES / T), rtol=1e-12)


def test_cascade_kernel_is_continuous_across_the_degeneracy_guard():
    """Just outside the guard the closed form must agree with the limit form it replaced.

    The mismatch is O(d*x) relative, with d the fractional gap between the two times and x the
    sweep length in units of T_f, so this is what pins _DEGENERACY_RTOL: at 1e-7 and x up to 10
    the kink stays near 1e-6, far below any shot noise the fit will ever see.
    """
    T = 30_000.0
    inside = cascade_pe_kernel(TIMES, T, T)
    outside = cascade_pe_kernel(TIMES, T, T * (1 + 2e-7))
    np.testing.assert_allclose(inside, outside, atol=1e-6)


@pytest.mark.parametrize("eps", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("T_e", [30_000.0, 60_000.0])
def test_cascade_populations_always_sum_to_exactly_one(eps, T_e):
    """The invariant that makes p_g redundant in the fit: every shot lands in exactly one level."""
    p_g, p_e, p_f = _synthetic(TIMES, T_f=30_000.0, T_e=T_e, p_f0=0.9, p_e0=0.05, eps=eps)
    np.testing.assert_allclose(p_g + p_e + p_f, np.ones_like(TIMES), atol=1e-12)


# ----------- the fit


def test_cascade_fit_recovers_known_lifetimes_from_noiseless_populations():
    T_f, T_e = 20_000.0, 50_000.0
    p_g, p_e, p_f = _synthetic(TIMES, T_f=T_f, T_e=T_e)
    r = fit_cascade_for_qubit(TIMES, p_g, p_e, p_f)
    assert r["converged"]
    assert r["T_f"] == pytest.approx(T_f, rel=1e-4)
    assert r["T_e"] == pytest.approx(T_e, rel=1e-4)


def test_cascade_fit_recovers_imperfect_preparation_and_the_readout_floor():
    theta = dict(T_f=18_000.0, T_e=45_000.0, p_f0=0.90, p_e0=0.07, eps=0.04)
    p_g, p_e, p_f = _synthetic(TIMES, **theta)
    r = fit_cascade_for_qubit(TIMES, p_g, p_e, p_f)
    assert r["converged"]
    for name, truth in theta.items():
        assert r[name] == pytest.approx(truth, rel=1e-2), name


def test_cascade_fit_still_returns_a_lifetime_when_the_two_times_coincide():
    T = 30_000.0
    p_g, p_e, p_f = _synthetic(TIMES, T_f=T, T_e=T)
    r = fit_cascade_for_qubit(TIMES, p_g, p_e, p_f)
    assert np.isfinite(r["T_f"]) and np.isfinite(r["T_e"])
    assert r["T_f"] == pytest.approx(T, rel=0.1)
    assert r["T_e"] == pytest.approx(T, rel=0.1)


def test_cascade_fit_is_robust_to_shot_noise():
    """Binomial noise at 1000 shots must not move either lifetime beyond its stated error."""
    rng = np.random.default_rng(0)
    n_shots = 1000
    T_f, T_e = 20_000.0, 50_000.0
    p_g, p_e, p_f = _synthetic(TIMES, T_f=T_f, T_e=T_e, p_f0=0.92, p_e0=0.05, eps=0.02)
    noisy = [rng.binomial(n_shots, np.clip(p, 0, 1)) / n_shots for p in (p_g, p_e, p_f)]
    total = sum(noisy)
    noisy = [p / total for p in noisy]  # keep the partition-of-unity the hardware guarantees

    r = fit_cascade_for_qubit(TIMES, *noisy)
    assert r["converged"]
    assert r["T_f"] == pytest.approx(T_f, rel=0.05)
    assert r["T_e"] == pytest.approx(T_e, rel=0.15)
    assert abs(r["T_f"] - T_f) < 3 * r["T_f_err"]


def test_cascade_fit_reports_failure_when_the_idle_sweep_is_far_too_short():
    """A sweep that ends long before anything decays must not yield a trusted lifetime.

    The noise matters here: noiseless populations determine an exponential exactly however short
    the window, so this failure mode only exists once the ~2% decay across the window is buried
    under shot noise.  That is also why the node's success flag tests T_f_err/T_f rather than
    convergence alone.
    """
    rng = np.random.default_rng(3)
    n_shots = 1000
    T_f, T_e = 20_000.0, 50_000.0
    t = np.linspace(16, T_f / 50, 60)
    p_g, p_e, p_f = _synthetic(t, T_f=T_f, T_e=T_e)
    noisy = [rng.binomial(n_shots, np.clip(p, 0, 1)) / n_shots for p in (p_g, p_e, p_f)]
    total = sum(noisy)
    noisy = [p / total for p in noisy]

    r = fit_cascade_for_qubit(t, *noisy)
    assert (not r["converged"]) or not (r["T_f_err"] / r["T_f"] < 1)


def test_cascade_fit_reports_failure_on_structureless_noise():
    rng = np.random.default_rng(7)
    raw = rng.uniform(size=(3, TIMES.size))
    p_g, p_e, p_f = raw / raw.sum(axis=0)
    r = fit_cascade_for_qubit(TIMES, p_g, p_e, p_f)
    assert (not r["converged"]) or not (r["T_f_err"] / r["T_f"] < 1)


def test_cascade_fit_holds_the_readout_floor_at_zero_when_not_requested():
    T_f, T_e = 20_000.0, 50_000.0
    p_g, p_e, p_f = _synthetic(TIMES, T_f=T_f, T_e=T_e, p_f0=0.93, p_e0=0.04, eps=0.0)
    r = fit_cascade_for_qubit(TIMES, p_g, p_e, p_f, fit_readout_floor=False)
    assert r["eps"] == 0.0
    assert r["eps_err"] == 0.0
    assert r["T_f"] == pytest.approx(T_f, rel=1e-2)
    assert r["T_e"] == pytest.approx(T_e, rel=1e-2)


# ----------- node-facing wiring


def test_readout_mode_defaults_to_the_existing_two_level_paths():
    assert readout_mode(_node()) == "IQ"
    assert readout_mode(_node(use_state_discrimination=True)) == "state"
    assert readout_mode(_node(use_gef_readout=True)) == "gef"
    # A dataset reloaded from before use_gef_readout existed must still take the ge path.
    legacy = SimpleNamespace(parameters=SimpleNamespace(use_state_discrimination=True))
    assert readout_mode(legacy) == "state"


def test_fit_raw_data_in_gef_mode_reports_both_lifetimes_for_every_qubit():
    T_f, T_e = 22_000.0, 55_000.0
    ds = _gef_dataset(["q1", "q2"], TIMES, T_f=T_f, T_e=T_e, p_f0=0.95, p_e0=0.03, eps=0.02)
    ds_fit, fit_results = fit_raw_data(ds, _node(use_gef_readout=True))

    for coord in ("tau", "tau_error", "tau_ge", "tau_ge_error", "success", "success_ge"):
        assert coord in ds_fit.coords, coord

    for q in ("q1", "q2"):
        assert fit_results[q].success
        assert fit_results[q].success_ge
        assert fit_results[q].t1 == pytest.approx(T_f, rel=1e-2)
        assert fit_results[q].t1_ge == pytest.approx(T_e, rel=1e-2)
        assert fit_results[q].p_f0 == pytest.approx(0.95, rel=1e-2)
        assert fit_results[q].readout_floor == pytest.approx(0.02, rel=5e-2)


def test_fit_raw_data_leaves_the_two_level_state_path_on_the_decay_exp_fit():
    """The ge path must still go through fit_decay_exp and leave the GEF extras unset."""
    tau = 15_000.0
    t = TIMES[TIMES <= 80_000]
    state = 0.5 * np.exp(-t / tau) + 0.02
    ds = xr.Dataset(
        {"state": (("qubit", "idle_time"), state[None, :])},
        coords={"qubit": ["q1"], "idle_time": t},
    )
    ds_fit, fit_results = fit_raw_data(ds, _node(use_state_discrimination=True))

    assert "decay" in list(ds_fit.fit_vals.values)
    assert "T_f" not in list(ds_fit.fit_vals.values)
    assert "tau_ge" not in ds_fit.coords
    assert fit_results["q1"].t1 == pytest.approx(tau, rel=1e-2)
    assert fit_results["q1"].success_ge is False
    assert np.isnan(fit_results["q1"].t1_ge)


def test_population_stream_names_group_to_one_data_var_per_level():
    """Guards the stream-naming choice: XarrayDataFetcher must not fold pop_g/pop_e/pop_f
    together.  The pattern is copied from qualibration_libs/data/fetcher.py.
    """
    pattern = re.compile(r"([a-zA-Z_]+?(?:_(c|t)+)?)(\d+)$")
    for key, base, index in (("pop_g1", "pop_g", "1"), ("pop_e10", "pop_e", "10"), ("pop_f3", "pop_f", "3")):
        m = pattern.match(key)
        assert m is not None, key
        assert m.group(1) == base
        assert m.group(3) == index
