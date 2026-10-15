# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    fock_level: int = 0
    """Which sideband transition (0=f0g1, 1=f1g2, …). Internally prepares Fock |fock_level+1⟩.
    Ignored when preparation_type='displacement'."""
    mode_name: str = "alice"
    """Which cavity mode to prepare: 'alice' or 'bob'."""
    num_shots: int = 2000
    """Number of single-shot measurements per blob (|g⟩ and |e⟩)."""
    operation: str = "readout"
    """Readout operation name on the resonator channel."""
    cavity_reset_type: Literal["thermal", "active_sideband"] = "thermal"
    """How to reset the cavity between shots.
    'thermal'         - passive decay (wait thermalization time).
    'active_sideband' - cascade sideband π-pulses to actively remove photons."""
    cavity_active_cooling_fock_n: int = 1
    """Starting Fock level for active sideband cooling (only used when
    cavity_reset_type='active_sideband')."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband pulse flat-top duration [ns] during active cooling.
    None → use the calibrated pi_flat_top_length_ns from pair.transitions."""
    cavity_thermalization_time_ns: Optional[int] = None
    """Explicit cavity thermal wait [ns]. None → delegate to cav_mode.reset."""
    preparation_type: Literal["sideband", "displacement"] = "sideband"
    """How to prepare the cavity state before measuring the IQ blobs.
    'sideband'    - Fock |fock_level+1⟩ via the standard sideband ladder (default).
    'displacement' - coherent state |α⟩ via a single displacement pulse."""
    displacement_alpha: float = 1.0
    """Desired coherent-state amplitude α for preparation_type='displacement'.
    amplitude_scale = displacement_alpha / displacement_alpha_max from QuAM state."""
    use_active_gef_qubit_reset: bool = False
    """Use qubit.reset_qubit_active_gef() instead of the standard passive
    thermalization wait between shots. Recommended when sideband drives can leave
    the qubit outside the g/e subspace (leaked to |f⟩), since GEF active reset
    corrects f→e→g; a plain wait does not distinguish |f⟩ from |e⟩/|g⟩.
    Requires qubit.resonator.gef_centers to be calibrated (node 15_active_gef_reset_test
    / GEF IQ blobs)."""
    use_per_step_parity_correction: bool = False
    """[preparation_type='sideband' only] Use CavityTransmonPair.fock_prep_qua_pc
    instead of the plain open-loop fock_prep_qua to prepare Fock |fock_level+1⟩.
    Runs a parity check + real-time correction after every sideband step,
    improving blob purity at high Fock levels (prep errors otherwise compound
    step-by-step). Requires pair.parity_time (or pair.chi) to be calibrated.
    Default False preserves the existing open-loop preparation exactly."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
