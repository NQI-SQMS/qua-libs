# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    fock_level: int = 0
    """Which sideband transition to calibrate (0=f0g1, 1=f1g2, ...). Internally prepares |fock_level+1⟩ photons."""
    num_shots: int = 200
    """Number of averages."""
    mode_name: str = "alice"
    """Which cavity mode: 'alice' or 'bob'."""
    frequency_span_in_mhz: float = 2.0
    """Frequency span to sweep around the ef_chi_focka-shifted ef frequency [MHz]."""
    frequency_step_in_mhz: float = 0.05
    """Step size for the frequency sweep [MHz]."""
    operation: str = "saturation"
    """Pulse name on the qubit xy channel to play."""
    operation_amplitude_factor: float = 1.0
    """Pre-factor applied to the operation amplitude."""
    operation_len_in_ns: Optional[int] = None
    """Override pulse length [ns]. None → use the pulse's own length."""
    use_state_discrimination: bool = True
    """True → measure qubit state. False → measure raw I/Q."""
    use_displaced_threshold: bool = False
    """When True and use_state_discrimination is True, use pair.ge_iq_threshold_displaced
    instead of the vacuum readout threshold (calibrated by node 26j)."""
    use_confusion_matrix_correction: bool = False
    """Apply ge confusion matrix correction to averaged state probabilities."""
    cavity_reset_type: Literal["thermal", "active_sideband"] = "thermal"
    """How to reset the cavity at the end of each shot.
    'thermal'         – wait thermalization_time_factor × T1 (passive decay).
    'active_sideband' – cascade sideband π-pulses to actively remove photons."""
    cavity_active_cooling_fock_n: int = 1
    """Starting Fock level for active sideband cooling (only used when
    cavity_reset_type='active_sideband').  Set to 1 for thermal state cooling."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband pulse flat-top duration [ns] during active cooling.
    When None, the calibrated pi_flat_top_length_ns from pair.transitions is used."""
    use_active_gef_qubit_reset: bool = False
    """Use qubit.reset_qubit_active_gef() instead of the standard passive
    thermalization wait between shots. Recommended when sideband drives can leave
    the qubit outside the g/e subspace (leaked to |f⟩), since GEF active reset
    corrects f→e→g; a plain wait does not distinguish |f⟩ from |e⟩/|g⟩.
    Requires qubit.resonator.gef_centers to be calibrated (node 15_active_gef_reset_test
    / GEF IQ blobs)."""
    use_per_step_parity_correction: bool = False
    """Use CavityTransmonPair.fock_prep_qua_pc instead of the plain open-loop
    fock_prep_qua to prepare Fock |fock_level+1⟩. Runs a parity check +
    real-time correction after every sideband step, improving signal contrast
    at high Fock levels (prep errors otherwise compound step-by-step).
    Requires pair.parity_time (or pair.chi) to be calibrated. Default False
    preserves the existing open-loop preparation exactly."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
