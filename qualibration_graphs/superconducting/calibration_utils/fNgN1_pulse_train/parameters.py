# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters
from calibration_utils.common_parameters import FockPrepFilterParameters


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
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """Cavity reset strategy applied before each shot."""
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
    """Override for the sideband π-pulse flat-top duration [ns]. Defaults to the calibrated pi_flat_top_length_ns."""
    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """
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
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
