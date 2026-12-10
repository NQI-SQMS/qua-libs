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
    """Number of averages per pump-amplitude point."""

    mode_name: str = "alice"
    """Which cavity mode to drain: attribute name on the Cavity object ('alice' or 'bob')."""

    # ------------------------------------------------------------------
    # Pump amplitude sweep
    # ------------------------------------------------------------------

    amplitude_scale_min: float = 0.1
    """Smallest pump ``amplitude_scale`` to sweep.

    Start well below the knee: the whole point of the sweep is to see the quadratic rise
    of ``Gamma_qs ~ A^2`` before it saturates, and a sweep that begins above the knee
    shows a flat line from which no operating point can be chosen."""

    amplitude_scale_max: float = 1.2
    """Largest pump ``amplitude_scale`` to sweep.

    The node refuses a value above what the channel can actually play -- the QUA limit of
    2 - 2^-16, and the converter ceiling divided by the amplitude stored on
    ``q_switch_square``.  That check matters here more than anywhere else: a clipped
    waveform produces a flattening curve that is indistinguishable by eye from the rate
    genuinely saturating, which is the one thing this node is meant to measure."""

    amplitude_scale_step: float = 0.05
    """Step of the pump-amplitude sweep."""

    # ------------------------------------------------------------------
    # Pump pulse
    # ------------------------------------------------------------------

    q_switch_duration_ns: int = 20_000
    """Pump flat-top duration held at every amplitude point [ns]. Must be a multiple of 4.

    Fixed throughout, because the fit uses it to turn the dimensionless exponent into a
    rate: ``Gamma(A) = k A^2`` with ``k`` extracted from ``P0 = P0_inf (1 - exp(-k A^2 t))``.
    Choose it so the curve both rises and saturates inside the amplitude range -- roughly
    the 1/e time at the middle of the sweep.  Once node 30 has measured ``rate_hz``, a
    good value is ``1e9 / rate_hz``."""

    # ------------------------------------------------------------------
    # Operating-point choice
    # ------------------------------------------------------------------

    target_P0: float = 0.99
    """Drained-probability target used to pick the operating amplitude.

    The chosen point is the *smallest* amplitude that reaches this and stays there, not
    the largest amplitude available: past the knee, extra pump power buys no more rate
    and only adds Stark shift on the qubit and the cavity, heating, and spurious
    conversion to other modes."""

    amplitude_margin: float = 1.1
    """Factor applied to the chosen amplitude, to sit just above the knee rather than
    exactly on it, so that ordinary drift does not drop the reset below target.  Clamped
    to the largest swept amplitude -- the node never writes an amplitude it has not
    measured."""

    min_contrast: float = 0.1
    """Minimum rise in P(0) across the sweep for the fit to be attempted.  A flat trace
    means either the pump is off-resonant (re-run node 28) or the whole sweep sits past
    saturation (lower ``amplitude_scale_min`` or ``q_switch_duration_ns``)."""

    # ------------------------------------------------------------------
    # Test state
    # ------------------------------------------------------------------

    test_state: Literal["fock", "coherent"] = "fock"
    """'fock' prepares Fock |fock_level> and probes it; 'coherent' displaces to |alpha>
    and probes the vacuum population."""

    fock_level: int = 1
    """Fock level prepared and probed when ``test_state='fock'``."""

    displacement_alpha: float = 2.0
    """Coherent-state amplitude for ``test_state='coherent'``."""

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
    Relevant at the low-amplitude end, where the cavity still holds its photon."""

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
    """How to empty the cavity before each shot.  Keep 'thermal' until nodes 28-30 have
    produced the numbers 'q_switch' would depend on."""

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

    Off by default (the Q-switch does not route population through |f>).  Turning it on
    is the diagnostic for the characteristic failure of *this* node: if P(0) turns over
    at high amplitude, either the pump is heating the transmon -- which this removes --
    or the waveform is clipping, which it will not."""

    resonator_settle_time_ns: Optional[int] = None
    """Wait between the pump and the probe for the resonator to ring down [ns].  ``None``
    uses 10 x ``resonator.depletion_time``, else 1 us.  Held constant across the sweep so
    that any amplitude dependence is the cavity's, not the readout's."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband flat-top duration [ns] for state preparation and probe."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    """Parameter set for 29_cavity_q_switch_amplitude."""
