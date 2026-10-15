# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    fock_level: int = 0
    """Cavity Fock level k of the target f{k}g{k+1} sideband transition (0 = f0g1)."""
    num_shots: int = 200
    """Number of averages per pulse-count point."""
    min_pulses: int = 0
    """Minimum number of sideband π-pulses in the train. Rounded down to an even number."""
    max_pulses: int = 60
    """Maximum number of sideband π-pulses in the train. Rounded down to an even number."""
    step_pulses: int = 2
    """Step between consecutive pulse-train lengths. Rounded up to an even number ≥ 2."""
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""
    use_state_discrimination: bool = True
    """Use thresholded state discrimination instead of raw I/Q."""
    use_displaced_threshold: bool = False
    """Use pair.ge_iq_threshold_displaced instead of the vacuum readout threshold."""
    use_confusion_matrix_correction: bool = False
    """Apply readout confusion-matrix correction to the fitted population."""
    cavity_reset_type: Literal["thermal", "active_sideband"] = "thermal"
    """Cavity reset strategy applied before each shot."""
    cavity_active_cooling_fock_n: int = 1
    """Fock level targeted by active sideband cavity cooling (if used)."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Override for the sideband π-pulse flat-top duration [ns]. Defaults to the calibrated pi_flat_top_length_ns."""
    use_active_gef_qubit_reset: bool = False
    """Use active GEF reset instead of a passive wait for qubit reset between shots."""
    use_per_step_parity_correction: bool = False
    """Use CavityTransmonPair.fock_prep_qua_pc instead of the plain open-loop
    fock_prep_qua to build the Fock |fock_level⟩ prefix before the pulse train.
    Runs a parity check + real-time correction after every sideband step of the
    prefix, improving signal contrast at high Fock levels (prep errors otherwise
    compound step-by-step). Requires pair.parity_time (or pair.chi) to be
    calibrated. Default False preserves the existing open-loop prefix exactly."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
