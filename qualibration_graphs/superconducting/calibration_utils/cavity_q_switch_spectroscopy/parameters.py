# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import (
    CommonNodeParameters,
    QubitsExperimentNodeParameters,
)
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 200
    """Number of averages per pump-frequency point."""

    mode_name: str = "alice"
    """Which cavity mode to drain: attribute name on the Cavity object ('alice' or 'bob')."""

    # ------------------------------------------------------------------
    # Pump frequency sweep
    # ------------------------------------------------------------------

    frequency_span_in_mhz: float = 20.0
    """Span swept around the current Q-switch pump frequency [MHz].

    Wide on a first pass: before any calibration the pump frequency is only known from
    the cavity-to-resonator detuning, which the dispersive and self-Kerr shifts move by
    several MHz.  Narrow it to a few MHz once the line has been found once, because the
    conversion resonance is much narrower than this span and a coarse step can step
    straight over it."""

    frequency_step_in_mhz: float = 0.1
    """Step of the pump-frequency sweep [MHz].

    The conversion linewidth is set by ``Gamma_qs`` plus the pump-induced broadening, and
    is typically tens to hundreds of kHz, so a step above ~0.2 MHz risks missing the line
    entirely on a wide scan."""

    # ------------------------------------------------------------------
    # Pump pulse
    # ------------------------------------------------------------------

    q_switch_duration_ns: int = 20_000
    """Pump flat-top duration held at every frequency point [ns]. Must be a multiple of 4.

    This is a deliberate compromise and the main knob on the shape of the resonance.  Too
    short and nothing drains even on resonance, so there is no feature to fit.  Too long
    and the drain saturates over the whole span -- P(0) pins at 1 and the peak flattens
    into a plateau whose centre is meaningless.  Aim for roughly one 1/e time: the
    default 20 us is a starting guess for a first pass, and once node 30 has measured
    ``rate_hz`` the right value is ``1e9 / rate_hz``."""

    q_switch_amplitude_scale: Optional[float] = None
    """Pump ``amplitude_scale`` during the sweep.  ``None`` uses the calibrated
    ``pair.q_switch.amplitude_scale`` (node 29), falling back to the stored pulse
    amplitude on a first pass.

    Note the coupling between this and the measured line: ``Gamma_qs`` is quadratic in
    the pump amplitude and the pump Stark-shifts its own conversion resonance, so the
    line measured at a seed amplitude is not the line at the operating amplitude.  That
    is why the bring-up graph (node 32) runs this node again after node 29."""

    # ------------------------------------------------------------------
    # Test state
    # ------------------------------------------------------------------

    test_state: Literal["fock", "coherent"] = "fock"
    """Which state the pump has to drain.

    'fock'     - prepare Fock |fock_level> via the sideband ladder and probe that level.
                 The sharpest feature, because all the population starts in one level.
    'coherent' - displace to |alpha> and probe the vacuum population.  Broader but
                 closer to how the reset is actually used; needs node 02."""

    fock_level: int = 1
    """Fock level prepared and probed when ``test_state='fock'``.

    The Q-switch rate is a property of the mode, not of a rung, so level 1 is the
    cheapest and usually sufficient probe.  Raise it only to check that the line does not
    move with photon number (it does move, through the cavity's self-Kerr)."""

    displacement_alpha: float = 2.0
    """Coherent-state amplitude for ``test_state='coherent'``.  Smaller than node 30's
    default: a broad photon distribution smears the resonance through the self-Kerr
    shift, which is the opposite of what a line measurement wants."""

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    probe_method: Literal["selective_fock", "inverse_sideband"] = "selective_fock"
    """How the residual cavity population is read out.

    'selective_fock'    - (default) narrow ``selective_x180`` at the photon-number-
                          resolved qubit frequency of the probed level, so P(e) reads
                          that level's population directly.  Requires a calibrated
                          ``selective_x180`` and |chi| well above the pulse bandwidth.
    'inverse_sideband'  - replay the rung pi then an ef pi, mapping a surviving photon
                          |g,n> -> |f,n-1> -> |e,n-1>.  Needs no selective pulse but
                          folds the sideband pi infidelity in, and is blind to population
                          that moved to a level the rung does not address.

    Forced to 'selective_fock' when ``test_state='coherent'``."""

    min_peak_fraction: float = 0.05
    """Minimum peak height in P(0), as a fraction of the signal range, for the fit to be
    attempted at all.  A flat trace means the pump never drained anything: raise
    ``q_switch_duration_ns`` or the amplitude, or widen the span."""

    use_gaussian_fit: bool = False
    """Fit the P(0) resonance with a Gaussian instead of the default Lorentzian.

    The conversion resonance is Lorentzian when its width is set by the engineered decay
    rate, which is the usual case.  Switch to a Gaussian when the observed width is
    instead dominated by slow pump-frequency jitter or by inhomogeneity across the
    averaging window."""

    # ------------------------------------------------------------------
    # Readout
    # ------------------------------------------------------------------

    use_state_discrimination: bool = True
    """True -> measure qubit state (recommended). False -> measure raw I/Q."""

    use_displaced_threshold: bool = False
    """Use ``pair.ge_iq_threshold_displaced`` (node 06j) instead of the vacuum readout
    threshold.  Relevant at the off-resonant end of the sweep, where the cavity still
    holds its photons at readout time."""

    use_confusion_matrix_correction: bool = False
    """Apply ge confusion matrix correction to averaged state probabilities."""

    # ------------------------------------------------------------------
    # Per-shot initialisation
    # ------------------------------------------------------------------

    cavity_pre_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        "q_switch",
    ] = "thermal"
    """How to empty the cavity before each shot's test-state preparation.

    Keep 'thermal' for a first calibration: 'q_switch' uses the very numbers this node
    produces, and the sideband options need the cooling times from node 12."""

    cavity_active_cooling_fock_n: int = 1
    """Highest photon number any cavity reset has to clear.

    Active sideband resets walk the ladder down from this level.  The **thermal** reset
    uses it too: clearing |n> by passive decay needs ``(factor + ln n) x T1``, not
    ``factor x T1``, because what survives the cascade is its last photon, which decays
    at the bare rate.  Leaving this at 1 reproduces the old single-photon wait exactly.

    Set it to the largest photon number the sequence actually populates -- e.g. a
    spectroscopy that prepares |k> and then drives f{k}g{k+1} ends at |k+1>."""

    cavity_active_cooling_n_repeats: int = 3
    """(GEF-reset -> f0g1-pi -> GEF-reset) cycles per level for 'sideband_cooling_gef';
    reused as ``max_attempts`` for 'sideband_feedforward'."""

    final_qubit_reset: bool = False
    """Apply an active GEF transmon reset after the pump and before the probe.

    Off by default, unlike the sideband reset test: the Q-switch moves the photon into the
    resonator rather than through |f>, so the transmon should still be in |g>.  Turn it on
    if P(0) saturates well below 1, which is the signature of pump-induced heating.
    Needs a calibrated ``readout_GEF`` and ``EF_x180``."""

    resonator_settle_time_ns: Optional[int] = None
    """Wait between the pump and the probe, for the readout resonator to ring down [ns].
    ``None`` uses 10 x ``resonator.depletion_time``, else 1 us.

    This is not optional padding: the pump dumps the cavity's photons into the resonator,
    so reading out too early measures the dump instead of the cavity."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband flat-top duration [ns] for the state-preparation and probe
    pulses.  ``None`` uses the calibrated ``pi_flat_top_length_ns`` per rung."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    """Parameter set for 28_cavity_q_switch_spectroscopy."""
