# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""Tests for the Q-switch cavity reset calibrations (nodes 28, 29, 30).

These exercise the three analyses on synthetic data with known answers: the conversion
peak, the quadratic-in-amplitude saturation curve, and the exponential drain.  Each is
checked twice -- that it recovers the truth it was given, and that every refusal gate
fires on the degenerate input it exists to catch.

What these cannot check is the physics: whether the fitted line really is the
cavity-to-resonator conversion rather than some other parametric process the pump also
drives, and whether the fitted rate is the engineered loss rather than the probe washing
out.  Those are settled on hardware by the cross-checks the node descriptions spell out:
the A^2 scaling between nodes 29 and 30 (node 29's rate_at_operating_hz against node 30's
rate_hz), the Stark pull between the two passes of node 28, the no-pump baseline point,
and the passive reference arm.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.cavity_q_switch_common import (  # noqa: E402
    AMP_MAX,
    first_sustained_crossing,
    p0_is_direct,
    required_shots,
)
from calibration_utils.cavity_q_switch_spectroscopy.analysis import (  # noqa: E402
    gaussian_peak,
    lorentzian_peak,
    process_raw_dataset as process_spectroscopy,
)
from calibration_utils.cavity_q_switch_spectroscopy.analysis import (  # noqa: E402
    fit_raw_data as fit_spectroscopy,
)
from calibration_utils.cavity_q_switch_amplitude.analysis import p0_model  # noqa: E402
from calibration_utils.cavity_q_switch_amplitude.analysis import (  # noqa: E402
    fit_raw_data as fit_amplitude,
)
from calibration_utils.cavity_q_switch_reset_test.analysis import (  # noqa: E402
    p0_decay_model,
)
from calibration_utils.cavity_q_switch_reset_test.analysis import (  # noqa: E402
    fit_raw_data as fit_reset,
)

RF = 5.2e9  # nominal pump frequency the sweeps are centred on


def _node(params, **namespace):
    ns = {"qubits": [SimpleNamespace(name="q1")]}
    ns.update(namespace)
    return SimpleNamespace(parameters=params, namespace=ns, results={}, log=lambda *_: None)


# ===========================================================================
# Shared helpers
# ===========================================================================


def test_first_sustained_crossing_rejects_an_isolated_spike():
    """A single noisy point on the rising edge must not be taken as the crossing.

    This is the gate that keeps a stored reset duration from being far too short.
    """
    x = np.arange(10, dtype=float)
    y = np.array([0.0, 0.0, 0.99, 0.1, 0.2, 0.3, 0.5, 0.95, 0.99, 0.99])
    # Index 2 reaches 0.99 but its tail averages well below the target, so it is rejected;
    # index 7 is the first point whose remaining curve holds up.
    assert first_sustained_crossing(x, y, 0.95) == pytest.approx(7.0)


def test_first_sustained_crossing_accepts_scatter_on_a_plateau():
    """Ordinary scatter around a genuine plateau still counts as sustained."""
    x = np.arange(6, dtype=float)
    y = np.array([0.1, 0.5, 0.96, 0.94, 0.97, 0.95])
    assert first_sustained_crossing(x, y, 0.95) == pytest.approx(2.0)


def test_first_sustained_crossing_returns_nan_when_never_reached():
    x = np.arange(5, dtype=float)
    assert np.isnan(first_sustained_crossing(x, np.linspace(0, 0.5, 5), 0.95))


def test_required_shots_grows_as_the_target_tightens():
    assert required_shots(0.95) < required_shots(0.99) < required_shots(0.995)


def test_p0_is_direct_follows_the_probed_level():
    # Fock run: the probe addresses the drained level, so P(e) is the survivor.
    assert not p0_is_direct(SimpleNamespace(test_state="fock"))
    # Coherent run: the probe addresses vacuum, the level being filled.
    assert p0_is_direct(SimpleNamespace(test_state="coherent"))


# ===========================================================================
# Node 28: Q-switch pump spectroscopy
# ===========================================================================


def _spec_params(**overrides):
    defaults = dict(
        frequency_span_in_mhz=20.0,
        min_peak_fraction=0.05,
        use_gaussian_fit=False,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
        test_state="fock",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _spec_dataset(detunings, y):
    return xr.Dataset(
        {"P0": (("qubit", "detuning"), y[None, :])},
        coords={"qubit": ["q1"], "detuning": detunings},
    )


def test_spectroscopy_recovers_a_lorentzian_conversion_peak():
    detunings = np.arange(-10e6, 10e6, 0.1e6)
    truth_center, truth_hwhm = 2.3e6, 0.4e6
    y = lorentzian_peak(detunings, 0.9, truth_center, truth_hwhm, 0.03)

    ds, fits = fit_spectroscopy(
        _spec_dataset(detunings, y),
        _node(_spec_params(), q_switch_rf_frequency=RF),
    )
    res = fits["q1"]
    assert res.success
    assert res.center_detuning_hz == pytest.approx(truth_center, abs=20e3)
    assert res.frequency_hz == pytest.approx(RF + truth_center, abs=20e3)
    assert res.fwhm_hz == pytest.approx(2 * truth_hwhm, rel=0.05)
    assert res.P0_peak == pytest.approx(0.93, abs=0.02)
    assert res.fit_offset == pytest.approx(0.03, abs=0.02)
    assert res.lineshape == "lorentzian"


def test_spectroscopy_recovers_a_gaussian_conversion_peak():
    detunings = np.arange(-10e6, 10e6, 0.1e6)
    truth_center, truth_sigma = -1.5e6, 0.5e6
    y = gaussian_peak(detunings, 0.8, truth_center, truth_sigma, 0.05)

    _, fits = fit_spectroscopy(
        _spec_dataset(detunings, y),
        _node(_spec_params(use_gaussian_fit=True), q_switch_rf_frequency=RF),
    )
    res = fits["q1"]
    assert res.success
    assert res.lineshape == "gaussian"
    assert res.center_detuning_hz == pytest.approx(truth_center, abs=20e3)
    assert res.fwhm_hz == pytest.approx(
        2 * np.sqrt(2 * np.log(2)) * truth_sigma, rel=0.05
    )


def test_spectroscopy_refuses_a_flat_trace():
    """No peak means the pump never drained anything; the stored line must not move."""
    detunings = np.arange(-10e6, 10e6, 0.1e6)
    y = np.full_like(detunings, 0.02)
    _, fits = fit_spectroscopy(
        _spec_dataset(detunings, y),
        _node(_spec_params(), q_switch_rf_frequency=RF),
    )
    assert not fits["q1"].success
    # The reported frequency falls back to the unmoved centre.
    assert fits["q1"].frequency_hz == pytest.approx(RF)
    assert fits["q1"].center_detuning_hz == 0.0


def test_spectroscopy_refuses_a_centre_outside_the_span():
    """A peak fitted beyond the swept span is an extrapolation, not a measurement."""
    detunings = np.arange(-1e6, 1e6, 0.02e6)
    # A monotonic ramp: the best peak sits off the edge of the data.
    y = 0.05 + 0.9 * (detunings - detunings[0]) / (detunings[-1] - detunings[0])
    _, fits = fit_spectroscopy(
        _spec_dataset(detunings, y),
        _node(_spec_params(frequency_span_in_mhz=0.5), q_switch_rf_frequency=RF),
    )
    assert not fits["q1"].success


def test_spectroscopy_adds_an_absolute_frequency_coordinate():
    detunings = np.arange(-1e6, 1e6, 0.1e6)
    ds = xr.Dataset(
        {"state": (("qubit", "detuning"), np.zeros((1, len(detunings))))},
        coords={"qubit": ["q1"], "detuning": detunings},
    )
    out = process_spectroscopy(ds, _node(_spec_params(), q_switch_rf_frequency=RF))
    assert "full_freq" in out.coords
    assert float(out.full_freq.values[0][0]) == pytest.approx(RF + detunings[0])
    # Fock run: P0 is 1 - P(e).
    assert np.allclose(out["P0"].values, 1.0)


def test_spectroscopy_p0_sign_flips_for_a_coherent_test_state():
    detunings = np.arange(-1e6, 1e6, 0.1e6)
    ds = xr.Dataset(
        {"state": (("qubit", "detuning"), np.zeros((1, len(detunings))))},
        coords={"qubit": ["q1"], "detuning": detunings},
    )
    out = process_spectroscopy(
        ds,
        _node(_spec_params(test_state="coherent"), q_switch_rf_frequency=RF),
    )
    # Coherent run probes vacuum, the level being filled, so P0 is P(e) directly.
    assert np.allclose(out["P0"].values, 0.0)


# ===========================================================================
# Node 29: Q-switch pump amplitude
# ===========================================================================


def _amp_params(**overrides):
    defaults = dict(
        q_switch_duration_ns=20_000,
        target_P0=0.99,
        amplitude_margin=1.1,
        min_contrast=0.1,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
        test_state="fock",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _amp_dataset(amps, y):
    return xr.Dataset(
        {"P0": (("qubit", "amplitude_scale"), y[None, :])},
        coords={"qubit": ["q1"], "amplitude_scale": amps},
    )


def test_amplitude_recovers_the_quadratic_rate_coefficient():
    """P0 = P0_inf (1 - exp(-k A^2 t)) must give back the k it was built from."""
    amps = np.arange(0.1, 1.25, 0.025)
    duration_s = 20_000e-9
    truth_k_hz = 150e3  # Gamma_qs at amplitude_scale = 1
    y = p0_model(amps, 1.0, truth_k_hz * duration_s)

    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params()))
    res = fits["q1"]
    assert res.success and res.fit_ok
    assert res.rate_coefficient_hz == pytest.approx(truth_k_hz, rel=0.02)
    assert res.P0_inf == pytest.approx(1.0, abs=0.02)
    # The rate at the chosen operating point follows the same quadratic.
    assert res.rate_at_operating_hz == pytest.approx(
        truth_k_hz * res.amplitude_scale**2, rel=1e-6
    )
    assert not res.turnover


def test_amplitude_picks_the_smallest_amplitude_that_reaches_the_target():
    """Not the largest available: past the knee, extra power is only Stark shift.

    k = 300 kHz at A=1 over a 20 us pump puts the 0.99 crossing near A = 0.88, i.e.
    comfortably inside the sweep -- at 150 kHz the target is never reached at all, which
    is the case the next-but-one test covers.
    """
    amps = np.arange(0.1, 1.25, 0.05)
    y = p0_model(amps, 1.0, 300e3 * 20_000e-9)

    params = _amp_params(amplitude_margin=1.0)
    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(params))
    res = fits["q1"]

    crossing = first_sustained_crossing(amps, y, params.target_P0)
    assert res.amplitude_at_target == pytest.approx(crossing)
    assert res.amplitude_scale == pytest.approx(crossing)
    # Strictly inside the sweep, i.e. it did not just take the endpoint.
    assert res.amplitude_scale < amps[-1]


def test_amplitude_margin_is_applied_and_clamped_to_the_sweep():
    amps = np.arange(0.1, 1.25, 0.05)
    y = p0_model(amps, 1.0, 300e3 * 20_000e-9)

    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params(amplitude_margin=1.1)))
    res_margin = fits["q1"]
    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params(amplitude_margin=1.0)))
    res_plain = fits["q1"]
    assert res_margin.amplitude_scale == pytest.approx(
        min(res_plain.amplitude_scale * 1.1, amps.max())
    )

    # A margin that would run off the end of the sweep is clamped, never extrapolated.
    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params(amplitude_margin=99.0)))
    assert fits["q1"].amplitude_scale == pytest.approx(amps.max())


def test_amplitude_detects_a_turnover_from_clipping_or_heating():
    """P0 rising then falling is the signature this node exists to catch."""
    amps = np.arange(0.1, 1.25, 0.05)
    y = p0_model(amps, 1.0, 150e3 * 20_000e-9)
    # Degrade the top third, as pump-induced heating or a clipped waveform would.
    y = y - np.clip(amps - 0.6, 0, None) * 0.8

    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params()))
    res = fits["q1"]
    assert res.turnover
    # The operating point is not taken beyond the peak.
    assert res.amplitude_scale <= res.amplitude_at_peak * 1.1 + 1e-9


def test_amplitude_does_not_cry_turnover_on_a_noisy_saturated_plateau():
    """The common case must not be flagged: the curve saturates and then just sits there.

    The peak is the largest point by construction, so a detector comparing against the
    peak alone would report a turnover on every noisy plateau and send the operator
    chasing clipping that is not there.
    """
    amps = np.arange(0.1, 1.25, 0.025)
    y = p0_model(amps, 1.0, 300e3 * 20_000e-9)
    y = y + np.random.default_rng(0).normal(0, 0.01, size=y.shape)

    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params()))
    assert not fits["q1"].turnover


def test_amplitude_does_not_claim_a_turnover_it_cannot_measure():
    """A peak at the end of the sweep leaves no tail: unknown, not a turnover."""
    amps = np.arange(0.1, 1.25, 0.05)
    # Still rising at the last point.
    y = 0.6 * amps
    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params()))
    assert not fits["q1"].turnover


def test_amplitude_refuses_a_flat_sweep():
    """No amplitude dependence: either the pump is off-resonant or it is all saturated."""
    amps = np.arange(0.1, 1.25, 0.05)
    y = np.full_like(amps, 0.5)
    _, fits = fit_amplitude(_amp_dataset(amps, y), _node(_amp_params()))
    assert not fits["q1"].success
    assert np.isnan(fits["q1"].amplitude_scale)


def test_amplitude_scale_ceiling_is_the_qua_limit():
    """AMP_MAX is the QUA amplitude_scale bound the nodes validate against."""
    assert AMP_MAX < 2.0
    assert AMP_MAX == pytest.approx(2.0 - 2**-16)


# ===========================================================================
# Node 30: Q-switch reset test
# ===========================================================================


def _reset_params(**overrides):
    defaults = dict(
        target_P0=0.99,
        num_shots=5000,
        use_state_discrimination=True,
        use_confusion_matrix_correction=False,
        test_state="fock",
        measure_passive_reference=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _reset_dataset(t_ns, y, y_passive=None):
    data = {"P0": (("qubit", "reset_duration"), y[None, :])}
    if y_passive is not None:
        data["P0_passive"] = (("qubit", "reset_duration"), y_passive[None, :])
    return xr.Dataset(data, coords={"qubit": ["q1"], "reset_duration": t_ns})


def test_reset_recovers_the_engineered_decay_rate():
    """P0 = P0_inf - A exp(-Gamma t) must give back the Gamma it was built from."""
    t_ns = np.arange(0, 100_000, 1_000, dtype=float)
    truth_rate = 120e3  # s^-1 -> 1/e time 8.3 us
    y = p0_decay_model(t_ns, 1.0, 1.0, truth_rate)

    _, fits = fit_reset(_reset_dataset(t_ns, y), _node(_reset_params()))
    res = fits["q1"]
    assert res.fit_ok
    assert res.rate_hz == pytest.approx(truth_rate, rel=0.02)
    assert res.tau_ns == pytest.approx(1e9 / truth_rate, rel=0.02)
    assert res.P0_inf == pytest.approx(1.0, abs=0.02)
    assert res.P0_baseline == pytest.approx(0.0, abs=0.02)


def test_reset_duration_target_comes_from_the_data_not_the_fit():
    """t_target is a sustained crossing, so a floor the model misses cannot inflate it."""
    t_ns = np.arange(0, 100_000, 1_000, dtype=float)
    y = p0_decay_model(t_ns, 1.0, 1.0, 120e3)

    params = _reset_params()
    _, fits = fit_reset(_reset_dataset(t_ns, y), _node(params))
    res = fits["q1"]
    assert res.success
    assert res.t_target_ns == pytest.approx(
        first_sustained_crossing(t_ns, y, params.target_P0)
    )
    # Analytically, reaching 1 - 1/e^(Gamma t) = 0.99 takes ln(100)/Gamma = 38.4 us.
    assert res.t_target_ns == pytest.approx(np.log(100) / 120e3 * 1e9, rel=0.05)


def test_reset_reports_the_looser_crossings_even_when_the_target_is_missed():
    # At Gamma = 120 kHz, 0.95 is reached at ln(20)/Gamma = 25 us and 0.995 at
    # ln(200)/Gamma = 44 us, so a sweep stopping at 35 us brackets the two.
    t_ns = np.arange(0, 35_000, 500, dtype=float)
    y = p0_decay_model(t_ns, 1.0, 1.0, 120e3)

    _, fits = fit_reset(_reset_dataset(t_ns, y), _node(_reset_params(target_P0=0.995)))
    res = fits["q1"]
    assert not res.success
    assert np.isnan(res.t_target_ns)
    # The rate is still fitted, which is what tells you how much longer to sweep.
    assert res.fit_ok
    assert res.rate_hz == pytest.approx(120e3, rel=0.05)
    assert np.isfinite(res.crossings_ns["0.95"])
    assert np.isnan(res.crossings_ns["0.995"])


def test_reset_passive_reference_gives_the_speedup():
    """The two arms are fitted independently and their ratio is the speed-up.

    The passive rate here is only 10x slower than the driven one, so it decays
    appreciably inside the window and the fit is well constrained.  On a real SRF cavity
    the passive arm barely moves over a sweep sized for the driven one, so its fitted
    rate is loose and the reported speed-up is effectively a lower bound -- which is why
    the node logs both rates rather than the ratio alone.
    """
    t_ns = np.arange(0, 100_000, 1_000, dtype=float)
    driven = p0_decay_model(t_ns, 1.0, 1.0, 120e3)
    passive = p0_decay_model(t_ns, 1.0, 1.0, 12e3)

    _, fits = fit_reset(
        _reset_dataset(t_ns, driven, passive),
        _node(_reset_params(measure_passive_reference=True)),
    )
    res = fits["q1"]
    assert res.rate_hz == pytest.approx(120e3, rel=0.05)
    assert res.passive_rate_hz == pytest.approx(12e3, rel=0.05)
    assert res.speedup == pytest.approx(10.0, rel=0.1)


def test_reset_speedup_is_loose_when_the_passive_arm_barely_decays():
    """A high-Q passive arm cannot be fitted tightly, and must not crash the analysis.

    Over 100 us a cavity at 240 s^-1 loses 2.4% of its photon, which does not constrain a
    rate.  The requirement is only that the analysis still returns finite numbers of the
    right order and never reaches the target on that arm.
    """
    t_ns = np.arange(0, 100_000, 1_000, dtype=float)
    driven = p0_decay_model(t_ns, 1.0, 1.0, 120e3)
    passive = p0_decay_model(t_ns, 1.0, 1.0, 240.0)

    _, fits = fit_reset(
        _reset_dataset(t_ns, driven, passive),
        _node(_reset_params(measure_passive_reference=True)),
    )
    res = fits["q1"]
    assert np.isfinite(res.passive_rate_hz)
    assert res.passive_rate_hz < 1e3  # orders of magnitude below the driven rate
    assert res.speedup > 100
    assert np.isnan(res.t_target_passive_ns)


def test_reset_reports_a_bad_no_pump_baseline():
    """A high baseline means the photon was never prepared, not that the reset works."""
    t_ns = np.arange(0, 100_000, 1_000, dtype=float)
    # Only 40% of the population was ever in the probed level.
    y = p0_decay_model(t_ns, 1.0, 0.6, 120e3)

    _, fits = fit_reset(_reset_dataset(t_ns, y), _node(_reset_params()))
    assert fits["q1"].P0_baseline == pytest.approx(0.4, abs=0.02)


def test_reset_survives_a_rate_that_cannot_be_fitted():
    """A failed fit must cost the rate, not the calibration."""
    t_ns = np.arange(0, 10_000, 1_000, dtype=float)
    # A step: crosses the target, but no exponential describes it.
    y = np.where(t_ns >= 5_000, 1.0, 0.0)

    _, fits = fit_reset(_reset_dataset(t_ns, y), _node(_reset_params()))
    res = fits["q1"]
    # The duration target still comes out of the data.
    assert res.success
    assert res.t_target_ns == pytest.approx(5_000.0)


def test_reset_p0_sign_flips_for_a_coherent_test_state():
    from calibration_utils.cavity_q_switch_reset_test.analysis import (
        process_raw_dataset as process_reset,
    )

    t_ns = np.arange(0, 4_000, 1_000, dtype=float)

    def _ds():
        # A fresh dataset per call: process_raw_dataset assigns into the dataset it is
        # given and returns it, so reusing one object would alias the two results.
        return xr.Dataset(
            {"state": (("qubit", "reset_duration"), np.full((1, len(t_ns)), 0.25))},
            coords={"qubit": ["q1"], "reset_duration": t_ns},
        )

    fock = process_reset(_ds(), _node(_reset_params(test_state="fock")))
    coherent = process_reset(_ds(), _node(_reset_params(test_state="coherent")))
    assert np.allclose(fock["P0"].values, 0.75)
    assert np.allclose(coherent["P0"].values, 0.25)


def test_reset_picks_up_the_passive_arm_from_raw_state_variables():
    from calibration_utils.cavity_q_switch_reset_test.analysis import (
        process_raw_dataset as process_reset,
    )

    t_ns = np.arange(0, 4_000, 1_000, dtype=float)
    ds = xr.Dataset(
        {
            "state": (("qubit", "reset_duration"), np.full((1, len(t_ns)), 0.1)),
            "statep": (("qubit", "reset_duration"), np.full((1, len(t_ns)), 0.9)),
        },
        coords={"qubit": ["q1"], "reset_duration": t_ns},
    )
    out = process_reset(ds, _node(_reset_params(measure_passive_reference=True)))
    assert np.allclose(out["P0"].values, 0.9)
    assert np.allclose(out["P0_passive"].values, 0.1)
