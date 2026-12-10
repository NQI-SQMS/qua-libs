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
    """Which sideband transition (0=f0g1, 1=f1g2, …). Internally prepares Fock |fock_level+1⟩.
    Ignored when preparation_type='displacement'."""
    mode_name: str = "alice"
    """Which cavity mode to prepare: 'alice' or 'bob'."""
    num_shots: int = 2000
    """Number of single-shot measurements per blob (|g⟩ and |e⟩)."""
    operation: str = "readout"
    """Readout operation name on the resonator channel."""
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity between shots.
    'thermal'         - passive decay (wait thermalization time).
    'active_sideband' - cascade sideband π-pulses to actively remove photons."""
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
    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """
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
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
