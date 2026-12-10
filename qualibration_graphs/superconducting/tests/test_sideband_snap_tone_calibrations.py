# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the gaussian sideband SNAP tone calibrations (nodes 23, 24, 25).

These exercise the three analyses on synthetic data with known answers: the
spectroscopy dip, the pinned sin^2 transfer curve, and the echo lobe.  Each
analysis is checked twice -- that it recovers the truth it was given, and that
every refusal gate actually fires on the degenerate input it exists to catch.

What these cannot check is the physics: whether the measured pull really is the
tone's self-Stark shift, and whether the echo centre is the line a sequence
should be played at.  Those are settled on hardware by the cross-checks the node
descriptions spell out (the A^2 scaling between nodes 23 and 24, and the
re-measurement at ~0 after a node 25 write).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.sideband_snap_spectroscopy.analysis import (  # noqa: E402
    HWHM_PER_SIGMA,
    even_integer_sweep,
    fit_gaussian_peak,
    lobe_bounded,
    stark_walk_slope,
)
from calibration_utils.sideband_snap_spectroscopy.analysis import (  # noqa: E402
    fit_raw_data as fit_spectroscopy,
)
from calibration_utils.sideband_snap_amplitude.analysis import (  # noqa: E402
    fit_transfer_curve,
    fit_window_for,
)
from calibration_utils.sideband_snap_amplitude.analysis import (  # noqa: E402
    fit_raw_data as fit_amplitude,
)
from calibration_utils.sideband_snap_line_echo.analysis import (  # noqa: E402
    expected_hwhm_hz,
    write_significance,
)
from calibration_utils.sideband_snap_line_echo.analysis import (  # noqa: E402
    fit_raw_data as fit_echo,
)


def _node(params, **namespace):
    ns = {"qubits": []}
    ns.update(namespace)
    return SimpleNamespace(parameters=params, namespace=ns, results={})


# ===========================================================================
# Node 23: spectroscopy
# ===========================================================================


def _spec_params(**overrides):
    defaults = dict(
        rung=0,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
        min_depth_sigma=3.0,
        max_center_error_hz=50e3,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _dip(detunings, centre, depth=0.9, hwhm=300e3, baseline=1.0, noise=0.0, seed=0):
    """A dip in P(e): baseline far off resonance, falling to baseline - depth."""
    sigma = hwhm / HWHM_PER_SIGMA
    y = baseline - depth * np.exp(-0.5 * ((detunings - centre) / sigma) ** 2)
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, size=y.shape)
    return y


def _spec_dataset(centres_by_scale, detunings, **dip_kwargs):
    scales = sorted(centres_by_scale)
    data = np.empty((1, len(scales), len(detunings)))
    for ai, scale in enumerate(scales):
        data[0, ai, :] = _dip(detunings, centres_by_scale[scale], **dip_kwargs)
    return xr.Dataset(
        {"state": (("qubit", "amplitude_scale", "detuning_hz"), data)},
        coords={"qubit": ["q1"], "amplitude_scale": scales, "detuning_hz": detunings},
    )


def test_spectroscopy_recovers_a_known_dip_centre():
    detunings = np.linspace(-1e6, 1e6, 81)
    ds = _spec_dataset({1.0: -324565.0}, detunings, noise=0.004, seed=1)
    node = _node(_spec_params(), expected_hwhm_hz=300e3, amplitude_is_seed=False)

    _, results = fit_spectroscopy(ds, node)
    res = results["q1"]["1.0"]

    assert res.success, res.failure_reason
    assert res.detuning_hz == pytest.approx(-324565.0, abs=5e3)
    assert res.transition_key == "f0g1"
    assert res.hwhm_hz == pytest.approx(300e3, rel=0.15)


@pytest.mark.parametrize("noise,seed", [(0.01, 2), (0.03, 6), (0.05, 7)])
def test_spectroscopy_refuses_a_flat_trace(noise, seed):
    """A trace with no dip must be refused, not fitted to a confident centre.

    Which gate catches it depends on how the noise happens to fit: a shallow
    phantom trips the depth gate, a broad one trips the centre-uncertainty gate.
    Either is a correct refusal, so the test asserts the outcome rather than the
    message.
    """
    detunings = np.linspace(-1e6, 1e6, 81)
    ds = _spec_dataset({1.0: 0.0}, detunings, depth=0.0, noise=noise, seed=seed)
    node = _node(_spec_params(), expected_hwhm_hz=300e3)

    _, results = fit_spectroscopy(ds, node)
    res = results["q1"]["1.0"]

    assert not res.success
    assert res.failure_reason


def test_spectroscopy_depth_gate_fires_on_a_shallow_dip():
    """A dip below min_depth_sigma x the scatter is explicitly not a measurement."""
    detunings = np.linspace(-1e6, 1e6, 81)
    # Depth 0.01 against noise 0.02: well inside the 3-sigma gate.
    ds = _spec_dataset({1.0: 0.0}, detunings, depth=0.01, noise=0.02, seed=8)
    node = _node(_spec_params(max_center_error_hz=1e9), expected_hwhm_hz=300e3)

    _, results = fit_spectroscopy(ds, node)
    res = results["q1"]["1.0"]

    assert not res.success
    assert "no dip resolved" in res.failure_reason


def test_spectroscopy_refuses_a_dip_cut_by_the_scan_edge():
    """An unbounded dip has a centre that is an extrapolation."""
    detunings = np.linspace(-1e6, 1e6, 81)
    # Centre well outside the scan: the trace only ever falls, never returns.
    ds = _spec_dataset({1.0: -1.8e6}, detunings, hwhm=600e3, noise=0.003, seed=3)
    node = _node(_spec_params(), expected_hwhm_hz=300e3)

    _, results = fit_spectroscopy(ds, node)
    res = results["q1"]["1.0"]

    assert not res.success
    assert res.failure_reason is not None


def test_spectroscopy_works_on_a_raw_iq_signal():
    """The dip orientation must not assume a 0..1 population.

    With use_state_discrimination=False the signal is an I quadrature in volts,
    which can sit anywhere and have any scale. Inverting by negation rather than
    by 1 - y keeps the fit correct for both.
    """
    detunings = np.linspace(-1e6, 1e6, 81)
    sigma = 300e3 / HWHM_PER_SIGMA
    # A dip in I, centred well away from zero volts and far from unity scale.
    i_volts = -0.34 - 0.021 * np.exp(-0.5 * ((detunings + 180e3) / sigma) ** 2)
    i_volts += np.random.default_rng(9).normal(0, 1e-4, size=i_volts.shape)
    ds = xr.Dataset(
        {"I": (("qubit", "amplitude_scale", "detuning_hz"), i_volts[None, None, :])},
        coords={"qubit": ["q1"], "amplitude_scale": [1.0], "detuning_hz": detunings},
    )
    node = _node(
        _spec_params(use_state_discrimination=False), expected_hwhm_hz=300e3
    )

    _, results = fit_spectroscopy(ds, node)
    res = results["q1"]["1.0"]

    assert res.success, res.failure_reason
    assert res.detuning_hz == pytest.approx(-180e3, abs=1e4)


def test_spectroscopy_marks_a_seeded_amplitude_provisional():
    detunings = np.linspace(-1e6, 1e6, 81)
    ds = _spec_dataset({1.0: -200e3}, detunings, noise=0.004, seed=4)
    node = _node(_spec_params(), expected_hwhm_hz=300e3, amplitude_is_seed=True)

    _, results = fit_spectroscopy(ds, node)
    assert results["q1"]["1.0"].provisional is True


def test_stark_walk_is_linear_in_amplitude_squared():
    """The tone's own shift goes as the power, so the walk is linear in scale^2."""
    detunings = np.linspace(-1.2e6, 6e5, 101)
    slope_truth = -400e3  # Hz per unit scale^2
    centres = {s: slope_truth * s**2 for s in (0.5, 1.0, 1.4)}
    ds = _spec_dataset(centres, detunings, noise=0.003, seed=5)
    node = _node(_spec_params(), expected_hwhm_hz=300e3)

    _, results = fit_spectroscopy(ds, node)
    walk = stark_walk_slope(results["q1"])

    assert walk is not None
    assert walk[0] == pytest.approx(slope_truth, rel=0.1)


def test_gaussian_peak_fit_ignores_a_competing_bump():
    """Seeding on the extremum is what stops the fit settling on a nearby bump."""
    x = np.linspace(-1e6, 1e6, 201)
    sigma = 200e3 / HWHM_PER_SIGMA
    y = 1.0 * np.exp(-0.5 * ((x - 100e3) / sigma) ** 2)
    y += 0.25 * np.exp(-0.5 * ((x + 700e3) / (sigma / 2)) ** 2)  # decoy
    fit = fit_gaussian_peak(x, y, 200e3)

    assert fit["success"]
    assert fit["centre"] == pytest.approx(100e3, abs=2e4)


def test_lobe_bounded_rejects_a_monotonic_trace():
    x = np.linspace(-1e6, 1e6, 81)
    assert lobe_bounded(x, np.exp(-0.5 * (x / 2e5) ** 2), 0.0)
    assert not lobe_bounded(x, np.linspace(0, 1, 81), 1e6)


# ===========================================================================
# Node 24: amplitude
# ===========================================================================


def _amp_params(**overrides):
    defaults = dict(
        rung=0,
        n_pi=1,
        num_shots=300,
        chi2_max=3.0,
        max_relative_change=0.2,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _transfer_dataset(scales, a_pi, n_pi=1, baseline=0.95, depth=0.9, noise=0.0, seed=0):
    """P(e) falling as the tone transfers population out of |f,k>."""
    transfer = depth * np.sin(n_pi * 0.5 * np.pi * scales / a_pi) ** 2
    y = baseline - transfer
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, size=y.shape)
    return xr.Dataset(
        {"state": (("qubit", "amplitude_scale"), y[None, :])},
        coords={"qubit": ["q1"], "amplitude_scale": scales},
    )


@pytest.mark.parametrize("a_pi_truth", [0.82, 1.0, 1.21])
def test_amplitude_recovers_a_known_pi(a_pi_truth):
    scales = np.linspace(0.05, 1.5, 51)
    ds = _transfer_dataset(scales, a_pi_truth, n_pi=1, noise=0.004, seed=11)
    node = _node(
        _amp_params(n_pi=1),
        stored_amplitude_v=0.3333,
        amplitude_source="seed",
        amplitude_ceiling_v=10.0,
        n_shots_done=300,
    )

    _, results = fit_amplitude(ds, node)
    res = results["q1"]

    assert res.success, res.failure_reason
    assert res.a_pi == pytest.approx(a_pi_truth, rel=0.03)
    assert res.new_amplitude_v == pytest.approx(0.3333 * a_pi_truth, rel=0.03)


def test_amplitude_grid_seed_beats_the_npi3_alias():
    """n_pi = 3 is where a single-seed fit locks onto the wrong period."""
    scales = np.linspace(0.05, 1.5, 61)
    ds = _transfer_dataset(scales, 1.03, n_pi=3, noise=0.004, seed=12)
    node = _node(
        _amp_params(n_pi=3),
        stored_amplitude_v=0.3333,
        amplitude_source="measured",
        amplitude_ceiling_v=10.0,
        n_shots_done=300,
    )

    _, results = fit_amplitude(ds, node)
    res = results["q1"]

    assert res.success, res.failure_reason
    assert res.a_pi == pytest.approx(1.03, rel=0.05)
    # The classic failure returns ~0.78; make sure we are nowhere near it.
    assert abs(res.a_pi - 0.78) > 0.1


def test_amplitude_refuses_a_flat_trace():
    scales = np.linspace(0.05, 1.5, 51)
    ds = _transfer_dataset(scales, 1.0, depth=0.0, noise=0.01, seed=13)
    node = _node(
        _amp_params(),
        stored_amplitude_v=0.3333,
        amplitude_source="seed",
        amplitude_ceiling_v=10.0,
        n_shots_done=300,
    )

    _, results = fit_amplitude(ds, node)
    res = results["q1"]

    assert not res.success
    assert "FLAT" in res.failure_reason


def test_amplitude_refuses_when_the_pi_would_clip():
    """A pi above the converter ceiling means the tone is too short, not calibrated."""
    scales = np.linspace(0.05, 1.5, 51)
    ds = _transfer_dataset(scales, 1.4, noise=0.004, seed=14)
    node = _node(
        _amp_params(),
        stored_amplitude_v=0.4,
        amplitude_source="seed",
        amplitude_ceiling_v=0.5,  # 0.4 x 1.4 = 0.56 > 0.5
        n_shots_done=300,
    )

    _, results = fit_amplitude(ds, node)
    res = results["q1"]

    assert not res.success
    assert "ceiling" in res.failure_reason


def test_transfer_fit_is_pinned_to_zero_at_zero_amplitude():
    """The model must pass through the origin: no free phase, no free offset drift."""
    scales = np.linspace(0.05, 1.5, 51)
    transfer = 0.9 * np.sin(0.5 * np.pi * scales / 1.0) ** 2
    fit = fit_transfer_curve(scales, transfer, n_pi=1)

    assert fit["success"]
    assert fit["offset"] == pytest.approx(0.0, abs=0.02)
    assert fit["a_pi"] == pytest.approx(1.0, rel=0.02)


def test_fit_window_narrows_only_for_multiple_tones():
    assert fit_window_for(1) == (0.0, np.inf)
    assert fit_window_for(3) == pytest.approx((1 - 1 / 3, 1 + 1 / 3))


# ===========================================================================
# Node 25: line echo
# ===========================================================================


def _echo_params(**overrides):
    defaults = dict(
        rung=0,
        n_layers=2,
        num_shots=200,
        width_tolerance=2.0,
        min_ptp_over_residual=2.0,
        min_points_across_lobe=4.0,
        write_min_sigma=3.0,
        write_floor_hz=6e3,
        force_write=False,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _echo_dataset(detunings, centre, hwhm, height=0.8, floor=0.1, noise=0.0, seed=0):
    """Survival PEAKS at the line."""
    sigma = hwhm / HWHM_PER_SIGMA
    y = floor + height * np.exp(-0.5 * ((detunings - centre) / sigma) ** 2)
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, size=y.shape)
    return xr.Dataset(
        {"state": (("qubit", "detuning_hz"), y[None, :])},
        coords={"qubit": ["q1"], "detuning_hz": detunings},
    )


def test_echo_recovers_a_known_centre_and_adds_it_to_the_stored_line():
    hwhm = expected_hwhm_hz(2, 1000, 1000)
    detunings = np.linspace(-400e3, 400e3, 41)
    ds = _echo_dataset(detunings, 40e3, hwhm, noise=0.004, seed=21)
    node = _node(
        _echo_params(n_layers=2),
        stored_detuning_hz=-324565.0,
        expected_hwhm_hz=hwhm,
    )

    _, results = fit_echo(ds, node)
    res = results["q1"]

    assert res.success, res.failure_reason
    assert res.correction_hz == pytest.approx(40e3, abs=5e3)
    # The write is the SUM: the stored line plus this correction.
    assert res.new_detuning_hz == pytest.approx(-324565.0 + res.correction_hz)
    assert res.write_allowed, res.write_reason


def test_echo_refuses_a_valley():
    """Survival peaks on resonance; a dip is not the line."""
    hwhm = expected_hwhm_hz(2, 1000, 1000)
    detunings = np.linspace(-400e3, 400e3, 41)
    ds = _echo_dataset(detunings, 0.0, hwhm, height=-0.6, floor=0.8, noise=0.004, seed=22)
    node = _node(_echo_params(), stored_detuning_hz=0.0, expected_hwhm_hz=hwhm)

    _, results = fit_echo(ds, node)
    assert not results["q1"].success


def test_echo_refuses_a_lobe_of_the_wrong_width():
    """A flat trace fits a lobe about three times too wide; the width gate catches it."""
    hwhm = expected_hwhm_hz(4, 1000, 1000)
    detunings = np.linspace(-400e3, 400e3, 41)
    # A lobe five times wider than N = 4 expects.
    ds = _echo_dataset(detunings, 0.0, 5 * hwhm, noise=0.003, seed=23)
    node = _node(
        _echo_params(n_layers=4), stored_detuning_hz=0.0, expected_hwhm_hz=hwhm
    )

    _, results = fit_echo(ds, node)
    res = results["q1"]

    assert not res.success
    assert "HWHM" in res.failure_reason


def test_echo_accepts_the_fit_but_refuses_an_insignificant_write():
    """A tiny correction is noise: the fit can be good and the write still refused."""
    hwhm = expected_hwhm_hz(2, 1000, 1000)
    detunings = np.linspace(-400e3, 400e3, 41)
    ds = _echo_dataset(detunings, 500.0, hwhm, noise=0.003, seed=24)
    node = _node(_echo_params(), stored_detuning_hz=-200e3, expected_hwhm_hz=hwhm)

    _, results = fit_echo(ds, node)
    res = results["q1"]

    assert res.success, res.failure_reason
    assert not res.write_allowed
    assert "floor" in res.write_reason


def test_force_write_overrides_the_significance_gate():
    hwhm = expected_hwhm_hz(2, 1000, 1000)
    detunings = np.linspace(-400e3, 400e3, 41)
    ds = _echo_dataset(detunings, 500.0, hwhm, noise=0.003, seed=25)
    node = _node(
        _echo_params(force_write=True), stored_detuning_hz=-200e3, expected_hwhm_hz=hwhm
    )

    _, results = fit_echo(ds, node)
    assert results["q1"].write_allowed
    assert "FORCED" in results["q1"].write_reason


def test_expected_hwhm_scales_as_one_over_n_and_length():
    base = expected_hwhm_hz(1, 1000, 1000)
    assert expected_hwhm_hz(2, 1000, 1000) == pytest.approx(base / 2)
    assert expected_hwhm_hz(1, 2000, 1000) == pytest.approx(base / 2)


def test_write_significance_needs_both_sigma_and_floor():
    # Big and significant: written.
    ok, _ = write_significance(50e3, 2e3, floor_hz=6e3, min_sigma=3.0)
    assert ok
    # Big but not significant.
    ok, why = write_significance(50e3, 30e3, floor_hz=6e3, min_sigma=3.0)
    assert not ok and "sigma" in why
    # Significant but below the floor.
    ok, why = write_significance(2e3, 10.0, floor_hz=6e3, min_sigma=3.0)
    assert not ok and "floor" in why


# ===========================================================================
# The frequency sweep itself
# ===========================================================================


@pytest.mark.parametrize(
    "centre,span,n",
    [
        (0.0, 102_270.0, 81),      # the 19.6 us tone that crashed on hardware
        (0.0, 10_000_000.0, 81),   # a 1000 ns tone
        (-324_565.0, 40_900.0, 41),  # node 25, N=2, offset centre
        (0.0, 1.0, 5),             # degenerate: span smaller than one Hz per step
        (0.0, 520_000.0, 2),       # the minimum point count
    ],
)
def test_sweep_spacing_is_exactly_even(centre, span, n):
    """qualang_tools' from_array refuses anything else, as a hardware run found.

    Rounding a float linspace to integer Hz leaves alternating step sizes -- a
    102 kHz span over 81 points wants a 1.278 kHz step, and the rounded array
    goes 1, 2, 1, 1, 2 ... This is the regression test for that.
    """
    sweep = even_integer_sweep(centre, span, n)

    assert sweep.dtype.kind == "i", "update_frequency needs integer Hz"
    assert len(sweep) == max(n, 2)
    diffs = np.diff(sweep)
    assert len(set(diffs.tolist())) == 1, f"uneven spacing: {sorted(set(diffs.tolist()))}"
    assert diffs[0] >= 1


def test_sweep_is_accepted_by_from_array():
    """The actual gate: the loop helper the nodes hand these arrays to."""
    from qualang_tools.loops import from_array
    from qm.qua import program, declare, for_, fixed  # noqa: F401

    sweep = even_integer_sweep(0.0, 102_270.0, 81)
    with program():
        var = declare(int)
        # Raises "The spacing of the input array must be even" on a bad array.
        from_array(var, sweep)


def test_sweep_is_centred_and_spans_what_was_asked():
    sweep = even_integer_sweep(0.0, 520_000.0, 81)
    step = int(sweep[1] - sweep[0])
    # Centred: the midpoint sits at the requested centre, within half a step.
    assert abs(0.5 * (sweep[0] + sweep[-1])) <= step
    # The realised span is within one step of the request -- the cost of integers.
    assert abs(int(sweep[-1] - sweep[0]) - 520_000) <= step


def test_sweep_centred_on_zero_reaches_both_signs():
    """A scan for an unknown pull must not exclude the ladder line itself.

    The first hardware attempt ran -111..-9 kHz and could not have found a dip
    near zero detuning, which is where a long, weak tone puts it.
    """
    sweep = even_integer_sweep(0.0, 520_000.0, 81)
    assert sweep[0] < 0 < sweep[-1]
    assert 0 in sweep.tolist(), "an odd point count should land exactly on centre"
