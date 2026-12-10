# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the cavity RPM amplitude-ratio analysis (node 31)."""

import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.cavity_rpm.analysis import (  # noqa: E402
    fit_raw_data,
    format_population,
    log_fitted_results,
    _effective_temperature_mk,
)
from calibration_utils.cavity_rpm.plotting import plot_cavity_rpm  # noqa: E402

ALICE_FREQ_HZ = 5.779e9
T_PI_NS = 800.0


def _make_node(n_bar, noise=0.0, seed=0, lock=True, n_points=120):
    """Synthesise both RPM arms for a mode with mean occupation ``n_bar``.

    Mirrors the 'sideband_duration' sequence: the reference arm starts in |f,0> and
    oscillates with full contrast, the signal arm starts in the thermal state and
    oscillates with amplitude n_bar/2 at the same frequency, in antiphase.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(16.0, 4 * T_PI_NS, n_points)
    freq = 1.0 / (2 * T_PI_NS)  # one full Rabi period is two pi-times

    y_ref = 0.5 + 0.5 * np.cos(2 * np.pi * freq * x)
    y_sig = 0.5 * n_bar - 0.5 * n_bar * np.cos(2 * np.pi * freq * x)
    if noise:
        y_ref = y_ref + rng.normal(0, noise, x.size)
        y_sig = y_sig + rng.normal(0, noise, x.size)

    def _ds(y):
        ds = xr.Dataset(
            {"state": (("qubit", "sweep"), y[None, :])},
            coords={"qubit": ["q0"], "sweep": x},
        )
        # The node attaches these via sweep_axes; plotting reads them for the label.
        ds.sweep.attrs.update({"long_name": "f0g1 sideband duration", "units": "ns"})
        return ds

    cavity_mode = SimpleNamespace(
        cavity_mode_drive=SimpleNamespace(RF_frequency=ALICE_FREQ_HZ)
    )
    node = SimpleNamespace(
        parameters=SimpleNamespace(
            use_state_discrimination=True,
            lock_signal_to_reference=lock,
            upper_bound_sigma=2.0,
            min_reference_amplitude=0.15,
            rpm_method="sideband_duration",
            mode_name="alice",
        ),
        namespace={"qubits": [SimpleNamespace(name="q0")]},
        machine=SimpleNamespace(cavities={"c1": SimpleNamespace(alice=cavity_mode)}),
    )
    return node, _ds(y_ref), _ds(y_sig)


@pytest.mark.parametrize("n_bar", [0.05, 0.01, 0.002])
def test_recovers_the_injected_mean_photon_number(n_bar):
    node, ds_ref, ds_sig = _make_node(n_bar)
    res = fit_raw_data(ds_ref, ds_sig, node)["q0"]

    assert res.success
    assert not res.is_upper_bound
    assert res.mean_photon_number == pytest.approx(n_bar, rel=0.05)
    # P_th is the population ratio, i.e. n/(1+n), not n itself.
    assert res.thermal_population == pytest.approx(n_bar / (1 + n_bar), rel=0.05)


def test_recovers_population_with_realistic_shot_noise():
    # 2000 shots per point gives a per-point sigma of about 0.011 on a binomial
    # population; the signal amplitude here (0.005) is below that, and only the
    # 120-point fit pulls it out.
    node, ds_ref, ds_sig = _make_node(0.01, noise=0.011, seed=7)
    res = fit_raw_data(ds_ref, ds_sig, node)["q0"]

    assert res.success
    assert res.mean_photon_number == pytest.approx(0.01, abs=0.004)


def test_flat_signal_arm_is_reported_as_an_upper_bound():
    node, ds_ref, ds_sig = _make_node(0.0, noise=0.01, seed=3)
    res = fit_raw_data(ds_ref, ds_sig, node)["q0"]

    assert res.success, "a cold mode is a result, not a failed measurement"
    assert res.is_upper_bound
    assert np.isnan(res.thermal_population_err)
    # The bound must be finite, small, and strictly above the fitted amplitude.
    assert 0.0 < res.thermal_population < 0.02
    assert res.thermal_population > res.amp_sig / (res.amp_sig + res.amp_ref)
    assert format_population(res.__dict__).startswith("<")


def test_locking_the_signal_arm_beats_a_free_fit_on_a_null_signal():
    """A free fit on a null arm chases noise and inflates the amplitude."""
    node_locked, ds_ref, ds_sig = _make_node(0.0, noise=0.01, seed=11, lock=True)
    node_free, _, _ = _make_node(0.0, noise=0.01, seed=11, lock=False)

    locked = fit_raw_data(ds_ref, ds_sig, node_locked)["q0"]
    free = fit_raw_data(ds_ref, ds_sig, node_free)["q0"]

    # The free fit maximises over frequency and phase, so it can only find more.
    assert abs(locked.amp_sig) <= free.amp_sig
    assert locked.freq_sig == pytest.approx(locked.freq_ref)
    assert locked.is_upper_bound


def test_flat_reference_arm_fails_instead_of_reporting_a_huge_population():
    node, ds_ref, ds_sig = _make_node(0.01)
    # Flatten the reference arm: no oscillation to normalise against.  Dividing by
    # that noise floor would otherwise report a near-unity thermal population.
    ds_ref = ds_ref.copy(deep=True)
    ds_ref["state"][:] = 0.5
    res = fit_raw_data(ds_ref, ds_sig, node)["q0"]
    assert not res.success
    assert res.failure_reason


def test_low_contrast_reference_arm_fails():
    node, ds_ref, ds_sig = _make_node(0.01, noise=0.002, seed=5)
    ds_ref = ds_ref.copy(deep=True)
    # A reference arm that swings by only 4 % of a population is a broken sequence.
    ds_ref["state"] = (ds_ref.state - 0.5) * 0.08 + 0.5
    res = fit_raw_data(ds_ref, ds_sig, node)["q0"]
    assert not res.success
    assert "min_reference_amplitude" in res.failure_reason


@pytest.mark.parametrize("n_bar", [0.01, 0.0])
def test_plot_and_log_survive_both_a_detection_and_a_null(n_bar):
    """A crash in the figure or the log would only show up after a long acquisition."""
    node, ds_ref, ds_sig = _make_node(n_bar, noise=0.01, seed=2)
    fit_results = {k: asdict(v) for k, v in fit_raw_data(ds_ref, ds_sig, node).items()}

    messages = []
    log_fitted_results(fit_results, log_callable=messages.append)
    assert len(messages) == 1
    assert "P_th" in messages[0] and "T_eff" in messages[0]

    qubits = [SimpleNamespace(name="q0", grid_location="0,0")]
    fig = plot_cavity_rpm(ds_ref, ds_sig, qubits, fit_results=fit_results)
    assert fig is not None
    ax = fig.axes[0]
    assert ax.get_xlabel() == "f0g1 sideband duration (ns)"
    # The signal arm's inset is what makes a null readable; it must be drawn.
    # Inset axes are children, so they do not show up in fig.axes.
    assert len(ax.child_axes) == 1


def test_effective_temperature_matches_detailed_balance():
    # Round-trip: p -> T -> p via the Boltzmann factor at the cavity frequency.
    p = 0.001
    t_mk = _effective_temperature_mk(ALICE_FREQ_HZ, p)
    assert np.isfinite(t_mk)
    # p = exp(-hf/kT) / (1 + exp(-hf/kT)); 47.99 mK per GHz is h*1e9/k_B.
    ratio = np.exp(-(47.99 * ALICE_FREQ_HZ / 1e9) / t_mk)
    assert ratio / (1 + ratio) == pytest.approx(p, rel=1e-6)


def test_effective_temperature_rejects_an_inverted_population():
    assert np.isnan(_effective_temperature_mk(ALICE_FREQ_HZ, 0.7))
    assert np.isnan(_effective_temperature_mk(ALICE_FREQ_HZ, 0.0))
