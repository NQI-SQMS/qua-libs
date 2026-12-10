# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import (
    QubitsExperimentNodeParameters,
    CommonNodeParameters,
    IdleTimeNodeParameters,
)


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 1000
    """Number of averages per wait time point.  Higher than the Ramsey node (500)
    because the echo loses contrast to the extra pulses and the interesting part of
    the curve is the low-contrast tail."""

    mode_name: str = "alice"
    """Which cavity mode to probe: attribute name on the Cavity object ('alice' or 'bob')."""

    # --- Idle-time sweep overrides -----------------------------------------
    # IMPORTANT: following the upstream 06b_echo convention, min/max_wait_time_in_ns
    # are the HALF delay (one arm of the echo).  The total echo time -- and the
    # x axis the fit runs against -- is 2x this.  The defaults below therefore
    # sweep a total echo time of 32 ns ... 45 ms.
    min_wait_time_in_ns: int = 16
    """Minimum HALF delay [ns].  Total echo time is twice this."""
    max_wait_time_in_ns: int = 22_500_000
    """Maximum HALF delay [ns].  Total echo time is twice this, so the default
    reaches 45 ms -- roughly 2x the measured cavity T2ramsey, which is where an
    exponential and a Gaussian envelope finally separate."""
    wait_time_num_points: int = 101
    """Number of wait-time points."""
    log_or_linear_sweep: Literal["log", "linear"] = "linear"
    """Linear by default: an exponential fit over a linear grid weights the tail
    properly, which is the part that distinguishes echo from Ramsey."""

    cavity_reset_type: Literal["thermal", "active_sideband", "active_sideband_v2"] = "thermal"
    """How to reset the cavity before each shot.
    'thermal'           - wait thermalization_time_factor x T1 (passive decay).
    'active_sideband'   - cascade sideband pi-pulses to actively remove photons;
                          requires calibrated sideband operations on the
                          CavityTransmonPair sideband_drive (nodes 26 / 26b).
    'active_sideband_v2'- long SB pulse then N x (GEF reset -> f0g1 pi -> GEF reset)
                          per Fock level."""

    cavity_active_cooling_fock_n: int = 1
    """Highest photon number any cavity reset has to clear.

    Active sideband resets walk the ladder down from this level.  The **thermal** reset
    uses it too: clearing |n> by passive decay needs ``(factor + ln n) x T1``, not
    ``factor x T1``, because what survives the cascade is its last photon, which decays
    at the bare rate.  Leaving this at 1 reproduces the old single-photon wait exactly.

    Set it to the largest photon number the sequence actually populates -- e.g. a
    spectroscopy that prepares |k> and then drives f{k}g{k+1} ends at |k+1>."""

    cavity_active_cooling_n_repeats: int = 3
    """Number of (GEF-reset -> f0g1-pi -> GEF-reset) cycles per Fock level.
    Only used when cavity_reset_type='active_sideband_v2'."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband pulse flat-top duration [ns] during active cooling.
    When None (default), the calibrated pi_flat_top_length_ns from pair.transitions
    is used.  Must be a multiple of 4 ns."""

    use_state_discrimination: bool = True
    """True -> measure qubit state (recommended).  False -> measure raw I/Q."""
    use_displaced_threshold: bool = False
    """When True and use_state_discrimination is True, use pair.ge_iq_threshold_displaced
    instead of the vacuum readout threshold (calibrated by node 26j)."""
    use_confusion_matrix_correction: bool = False
    """Apply ge confusion matrix correction to averaged state probabilities."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    IdleTimeNodeParameters,
    QubitsExperimentNodeParameters,
):
    pass
