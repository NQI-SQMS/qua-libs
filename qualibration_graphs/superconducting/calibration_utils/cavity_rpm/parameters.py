# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import (
    QubitsExperimentNodeParameters,
    CommonNodeParameters,
)
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 2000
    """Number of averages per sweep point, per arm.  The signal arm's amplitude is
    ~n_th times the reference arm's, so resolving a 0.1 % population needs a lot of
    averaging: this is the knob that sets the floor."""

    mode_name: str = "alice"
    """Which cavity mode to probe: attribute name on the Cavity object ('alice' or 'bob').
    Both modes are measured the same way -- run the node twice, once per mode."""

    rpm_method: Literal["sideband_duration", "sideband_ef_amp", "selective_ge_amp"] = "sideband_duration"
    """Which of the three equivalent RPM sequences to run.

    'sideband_duration'  -- sweep the f{k}g{k+1} sideband DURATION.
        reference: pi_ge -> pi_ef -> sideband(t)      (starts in |f,k>, full contrast)
        signal:    sideband(t)                        (starts in the thermal state)
        Fewest pulses, so the fewest ways to fake a photon.  Needs only a calibrated
        sideband frequency -- not even a calibrated pi length (it is swept).

    'sideband_ef_amp'    -- map the photon onto |e> with the sideband, then do a
        standard EF-amplitude RPM on the transmon.
        prefix:    sideband_pi -> pi_ef               (|g,k+1> -> |f,k> -> |e,k>)
        reference: pi_ge -> ef(a) -> ef_pi -> pi_ge
        signal:    ef(a) -> pi_ge
        Reuses the transmon RPM sequence verbatim (node 24); useful when the EF
        amplitude axis is better characterised than the sideband duration axis.
        Needs a calibrated sideband pi length.

    'selective_ge_amp'   -- no sideband at all.  Sweep the amplitude of a
        photon-number-selective ge pulse, at the n=k dressed frequency (reference)
        and at the n=k+1 dressed frequency (signal).
        Needs |chi| comfortably larger than the selective pulse bandwidth, and a
        calibrated chi (node 04).  Slowest, because the selective pulse is long."""

    probe_fock_level: int = 1
    """Fock level n whose population is measured, relative to level n-1.
    n=1 (the default) gives the thermal population; the sideband rung used is
    f{n-1}g{n}.  Values above 1 are available for diagnostics but carry no thermal
    meaning -- an equilibrium P(2) is P(1)^2 and far below the noise floor."""

    # -- 'sideband_duration' sweep ------------------------------------------------
    min_duration_ns: int = 16
    """First sideband flat-top duration [ns].  Rounded down to a multiple of 4 ns."""
    max_duration_ns: Optional[int] = None
    """Last sideband flat-top duration [ns].  When None, derived as
    n_rabi_periods x 2 x pi_flat_top_length_ns from the calibrated rung."""
    n_rabi_periods: float = 2.0
    """Number of full Rabi periods to cover when max_duration_ns is None."""
    duration_num_points: int = 120
    """Number of duration points (linearly spaced, snapped to the 4 ns grid)."""

    # -- amplitude sweeps ('sideband_ef_amp', 'selective_ge_amp') -----------------
    min_amp_factor: float = 0.0
    """Minimum amplitude scale factor (0 = no rotation)."""
    max_amp_factor: float = 4.0
    """Maximum amplitude scale factor (4 = two full Rabi oscillations)."""
    amp_factor_step: float = 0.04
    """Step size for the amplitude scale sweep."""

    ef_operation: str = "EF_x180"
    """Name of the EF pi-pulse operation on qubit.xy ('sideband_ef_amp' only)."""
    selective_operation: str = "selective_x180"
    """Name of the photon-number-selective ge operation on qubit.xy
    ('selective_ge_amp' only)."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband pi flat-top duration [ns] for the mapping pulse in
    'sideband_ef_amp', and for the active cooling steps.  Must be a multiple of 4 ns.
    When None the calibrated pi_flat_top_length_ns is used."""

    # -- resets -------------------------------------------------------------------
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How the cavity is prepared before each shot.

    IMPORTANT: 'thermal' (the default) is the only setting that measures the
    EQUILIBRIUM thermal population.  The active settings measure the residual
    photon left by the reset instead -- a legitimate and useful number (it is what
    the 'with cooling' variants of the source notebook report, and what bounds a
    Fock-prep experiment in practice), but it is NOT n_th.  The node logs which of
    the two it is measuring."""

    cavity_thermalization_time_ns: Optional[int] = None
    """Explicit cavity wait [ns] before each shot, used when cavity_reset_type='thermal'.
    When None, cav_mode.reset('thermal') waits thermalization_time_factor x T1.
    The reference measurement used 100 ms."""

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

    reset_type: Literal["thermal", "active", "active_gef"] = "active_gef"
    """Transmon reset between shots. Defaults to "active_gef" here because this node's
    sequence routes through |f>, which a thermal or ge-only reset cannot clear."""

    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """

    # -- readout ------------------------------------------------------------------
    use_state_discrimination: bool = True
    """True -> measure the discriminated ge state (recommended).  False -> raw I/Q."""
    use_displaced_threshold: bool = False
    """Use pair.ge_iq_threshold_displaced instead of the vacuum readout threshold."""
    use_confusion_matrix_correction: bool = False
    """Apply the ge confusion matrix correction to averaged state probabilities.
    Harmless here: the ratio estimator already divides out a uniform contrast loss."""

    # -- analysis -----------------------------------------------------------------
    lock_signal_to_reference: bool = True
    """Lock the signal-arm fit to the reference arm's Rabi frequency AND phase.
    Both arms drive the same transition with the same pulse, so neither is free:
    the frequency is shared and the phase relation is fixed by the method (antiphase
    for the sideband methods, in phase for the selective one).  Locking makes the
    fitted amplitude a signed, unbiased projection; leaving it free turns it into a
    magnitude with a positive bias the size of its own error bar, which at the 0.1 %
    level is the entire signal.  Turn off only to diagnose the fit."""

    upper_bound_sigma: float = 2.0
    """When the fitted signal amplitude is smaller than this many standard errors,
    the result is reported as an upper bound (A_sig -> A_sig + k*sigma) rather than a
    value.  This is the regime the published '< 0.1 %' numbers live in."""

    min_reference_amplitude: float = 0.15
    """Minimum reference-arm Rabi amplitude (in population units) for the run to
    count as successful.  Applies only with state discrimination, where the scale is
    known.  The reference amplitude is the denominator of the ratio: when the
    reference arm does not actually oscillate, dividing by it turns noise into a
    spuriously enormous population, so this gate refuses the result outright."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
