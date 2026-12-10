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
    num_shots: int = 500
    """Number of averages per pump-duration point.

    The binomial 1-sigma on P(0) near the target is sqrt(P0(1-P0)/num_shots), so resolving
    the default target_P0=0.99 to better than a third of its residual needs roughly 400
    shots, and the stricter 0.995 needs about 2000.  The node logs the required count
    when num_shots is too small; raising it or relaxing target_P0 are both valid."""

    mode_name: str = "alice"
    """Which cavity mode to drain: attribute name on the Cavity object ('alice' or 'bob')."""

    # ------------------------------------------------------------------
    # Pump duration sweep
    # ------------------------------------------------------------------

    reset_duration_start_in_ns: int = 0
    """Start of the pump flat-top duration sweep [ns]. Must be a multiple of 4.

    Starting at 0 is deliberate and worth keeping: that point measures the test-state
    preparation and the probe with no pump at all, which is the only direct read of the
    sequence's own infidelity.  A P(0) well above 0 there means the prepared photon was
    never there, and every rate fitted on top of that baseline is suspect."""

    reset_duration_end_in_ns: int = 200_000
    """End of the pump flat-top duration sweep [ns]. Must be a multiple of 4.

    Should reach several 1/e times so the exponential has visibly flattened; node 29's
    ``rate_at_operating_hz`` is the best guide (aim for roughly ``5e9 / rate_hz``).  This
    dominates the runtime, so trim it once the rate is known."""

    reset_duration_step_in_ns: int = 2_000
    """Step of the pump-duration sweep [ns]. Must be a multiple of 4."""

    # ------------------------------------------------------------------
    # Pump pulse
    # ------------------------------------------------------------------

    q_switch_amplitude_scale: Optional[float] = None
    """Pump ``amplitude_scale``.  ``None`` uses the calibrated
    ``pair.q_switch.amplitude_scale`` from node 29, which is the intended path -- this
    node measures the rate at the operating point chosen there."""

    # ------------------------------------------------------------------
    # Targets and reference
    # ------------------------------------------------------------------

    target_P0: float = 0.99
    """Residual-population target.  The reported ``t_target_ns`` is the shortest swept
    duration at which P(0) reaches this value *and stays there*, and it is what gets
    written to ``pair.q_switch.reset_time``.

    The 0.95 / 0.99 / 0.995 crossings are always reported alongside, so a run that misses
    a strict target is still informative."""

    measure_passive_reference: bool = False
    """Also acquire a timing-matched arm with the pump ``amplitude_scale`` set to zero.

    The instruction stream and the total duration are identical, so the difference between
    the two curves separates the engineered decay from the cavity's own -- and their ratio
    is the speed-up, the figure of merit for the whole protocol.  For a high-Q SRF cavity
    the passive arm will barely decay over this sweep, which is the point.  Doubles the
    acquisition time."""

    # ------------------------------------------------------------------
    # Test state
    # ------------------------------------------------------------------

    test_state: Literal["fock", "coherent"] = "fock"
    """'fock' prepares Fock |fock_level> and probes it -- the clean single-rate
    measurement.  'coherent' displaces to |alpha> and probes the vacuum population: the
    end-to-end verification, and the one that demonstrates the protocol's real advantage,
    since a single pump pulse drains the whole photon distribution and the duration does
    not grow with the highest occupied level the way a sideband cascade does."""

    fock_level: int = 1
    """Fock level prepared and probed when ``test_state='fock'``.

    Worth sweeping manually across 1, 2, 3 once: the Q-switch rate should be essentially
    level-independent (it is a property of the mode), and a rate that falls with level
    points at the cavity's self-Kerr detuning the conversion out of resonance."""

    displacement_alpha: float = 4.0
    """Coherent-state amplitude for ``test_state='coherent'``.  alpha=4 gives nbar=16, a
    broad distribution that exercises the drain well past the single-photon case."""

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    probe_method: Literal["selective_fock", "inverse_sideband"] = "selective_fock"
    """How the residual cavity population is read out; see node 28.  Forced to
    'selective_fock' when ``test_state='coherent'``."""

    # ------------------------------------------------------------------
    # Readout
    # ------------------------------------------------------------------

    use_state_discrimination: bool = True
    """True -> measure qubit state (recommended). False -> measure raw I/Q."""

    use_displaced_threshold: bool = False
    """Use ``pair.ge_iq_threshold_displaced`` (node 06j) instead of the vacuum threshold.
    Relevant over the early part of this sweep, where the cavity still holds photons at
    readout time -- which is the whole point of those points."""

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
    """How to empty the cavity before each shot.  Keep 'thermal' on a first calibration:
    'q_switch' would use the very ``reset_time`` this node produces."""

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

    Off by default: the Q-switch moves the photon into the resonator, not through |f>, so
    there is no cascade to wait out.  Turn it on if P(0) saturates well below 1 -- that is
    the signature of pump-induced transmon heating, and it will also show up as a
    ``P0_inf`` below the readout floor in node 29."""

    resonator_settle_time_ns: Optional[int] = None
    """Wait between the pump and the probe for the resonator to ring down [ns].  ``None``
    uses 10 x ``resonator.depletion_time``, else 1 us.

    Getting this wrong biases the fitted rate in both directions -- too-early readout
    sees the dump, which looks like residual population at short durations and like
    success at long ones -- so it is held constant across the sweep and logged."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband flat-top duration [ns] for state preparation and probe."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    """Parameter set for 30_cavity_q_switch_reset_test."""
