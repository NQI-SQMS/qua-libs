# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 1000
    """Number of averages per amplitude point."""
    mode_name: str = "alice"
    """Which cavity mode to calibrate: 'alice' or 'bob'."""
    amp_min: float = 0.0
    """Minimum displacement amplitude in photon units (α).
    The QUA amplitude_scale is computed as amp_min / displacement_alpha_max,
    so the physical sweep always covers [amp_min, amp_max] photons regardless
    of the current calibration.  Use 0.0 to sweep only positive amplitudes."""
    amp_max: float = 2.0
    """Maximum displacement amplitude in photon units (α).
    See amp_min for details."""
    amp_points: int = 51
    """Number of amplitude points (linearly spaced from amp_min to amp_max)."""
    qubit_pulse: str = "selective_x180"
    """Qubit π-pulse operation to use for the vacuum-state probe.
    'selective_x180' — spectrally narrow, flips qubit only when cavity is in |0⟩.
    'x180'           — broadband π-pulse (use when selective_x180 is not yet calibrated)."""
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity before each displacement.
    'thermal'           — passive decay (wait thermalization_time_factor × T1).
    'active_sideband'   — drive f0g1 π-pulses to actively remove photons; requires a
                          calibrated f0g1_pi on the sideband_drive of the CavityTransmonPair.
    'active_sideband_v2'— long SB pulse then N×(GEF reset → f0g1 π → GEF reset) per Fock level."""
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
    sideband_pulse_duration_ns: Optional[int] = None
    """Override the f0g1 sideband pulse duration [ns] during active cooling.
    When None (default), the calibrated f0g1_pi pulse length is used.
    Set to a longer value (e.g. several ms) to ensure the cavity photon
    decoheres fully during each cooling step, at the cost of longer reset time.
    Must be a multiple of 4 ns."""
    subtract_baseline: bool = True
    """If True, run a second sub-sequence WITHOUT the qubit π-pulse at every amplitude
    point and subtract its averaged IQ from the signal IQ before any state-discrimination
    threshold is applied.  This removes the amplitude-dependent IQ offset caused by
    cross-Kerr coupling between the cavity mode and the readout resonator.
    If False, only the standard single-sequence protocol (with π-pulse) is executed,
    matching the original behaviour with no cross-Kerr correction."""
    use_state_discrimination: bool = True
    """True → measure qubit state (0/1). False → measure raw I quadrature."""
    use_displaced_threshold: bool = False
    """When True and use_state_discrimination is True, use pair.ge_iq_threshold_displaced
    instead of the vacuum readout threshold (calibrated by node 26j)."""
    use_confusion_matrix_correction: bool = False
    """Apply ge confusion matrix correction to averaged state probabilities."""
    target_n_sigma: float = 5.0
    """Target Gaussian-tail coverage: when use_adaptive is True, the adaptive
    loop tries to ensure the swept amplitude_scale range reaches at least
    target_n_sigma * sigma_fit before accepting the calibration as final."""
    displacement_pulse_duration_ns: Optional[int] = None
    """Play-time override of the displacement pulse duration [ns] (must be a
    multiple of 4 ns). None -> use the calibrated/default pulse length.

    NOTE: this is a `duration=` argument on play() and is NOT written back to
    QUAM, so downstream nodes (which call cavity_mode.displacement() without a
    length) keep playing the stored pulse length.  To *choose* the gate length
    use displacement_pulse_length_ns instead.

    Mutually exclusive with displacement_pulse_length_ns, and rejected together
    with use_adaptive=True (whose escalation grows the stored length, which this
    override would then mask)."""
    displacement_pulse_length_ns: Optional[int] = None
    """Desired displacement gate length [ns] (must be a multiple of 4 ns, >= 16).

    Unlike displacement_pulse_duration_ns, this redefines the stored QUAM pulse
    before the QUA config is generated and is recorded as a state update, so the
    chosen length persists and every downstream node inherits it.  All time-like
    envelope attributes (sigma, flat_length) are scaled by the same factor as the
    length, so the pulse keeps its shape.

    The displacement amplitude is NOT a free parameter: update_state always parks
    it at MAX_VOLTAGE / AMP_SCALE_LIMIT (the DAC ceiling).  Changing the length
    therefore rescales alpha_max, roughly linearly (alpha_max ∝ length), which is
    the physically meaningful trade-off: a shorter gate reaches fewer photons.

    With use_adaptive=True this is a *starting* length rather than an exact one:
    the escalation only grows the stored pulse, and a stored pulse that is already
    longer is left alone so a previous escalation is not undone.  Set
    use_adaptive=False to force the gate to exactly this length."""
    use_adaptive: bool = False
    """Enable the amplitude/duration escalation loop in update_state (mirrors
    04b_power_rabi.py's use_adaptive). When False, update_state behaves
    exactly as before (single fixed-amplitude calibration, no escalation)."""
    normalize_plot: bool = False
    """When True and use_state_discrimination=False, normalize the plotted I signal
    to [0, 1] so the peak at a=0 is 1 and the baseline is 0.
    Has no effect when use_state_discrimination=True."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
