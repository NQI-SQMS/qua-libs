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
    """Number of averages per time point."""

    mode_name: str = "alice"
    """Which cavity mode to probe: attribute name on the Cavity object (e.g. 'alice' or 'bob')."""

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
    'thermal'           — wait thermalization_time_factor × T1 (passive decay).
    'active_sideband'   — drive f0g1 π-pulses to actively remove photons; requires a
                          calibrated f0g1_pi operation on the sideband_drive of the
                          corresponding CavityTransmonPair.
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
    Must be a multiple of 4 ns."""

    ramsey_detuning_hz: float = 1000.0
    """Artificial detuning applied via frame rotation [Hz]. Creates Ramsey oscillation fringes
    needed to extract T2ramsey. Should be >> 1/T2 to resolve several oscillation periods."""

    displacement_alpha: float = 1.0
    """Desired coherent-state amplitude |α|.
    amplitude_scale = displacement_alpha / displacement_alpha_max
    (displacement_alpha_max is read from the CavityTransmonPair QuAM state,
    calibrated by node 22/32). With displacement_alpha=1 and a calibrated
    alpha_max, this corresponds to ~1 mean photon."""

    qubit_probe_operation: str = "x180"
    """Qubit operation to play after the reverse displacement.
    Use 'x180' (non-selective) for a standard pi-pulse, or 'selective_x180'
    for a narrow-bandwidth pulse sensitive to cavity photon number."""

    use_state_discrimination: bool = True
    """True -> measure qubit state (recommended). False -> measure raw I/Q."""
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
