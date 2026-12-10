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
    num_shots: int = 500
    """Number of averages per duration point."""
    min_duration_ns: int = 16
    """Shortest sideband flat-top duration [ns]. Rounded down to a multiple of 4; floored at 16
    (the QUA minimum play duration)."""
    max_duration_ns: int = 200_000
    """Longest sideband flat-top duration [ns]. Must span at least ~1/kappa1 for the envelope
    decay to be separable from the oscillation; a few hundred microseconds is typical."""
    duration_step_ns: int = 200
    """Step between consecutive durations [ns]. Rounded down to a multiple of 4. Must be well
    below the swap period pi/g (~1.6 us at g/2pi = 0.31 MHz) — aim for >= 8 points per period,
    since an undersampled fringe aliases into a wrong g and a wrong fidelity."""
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""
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
    cavity_thermalization_time_ns: Optional[int] = None
    """Explicit cavity thermalization wait [ns]. Only used when cavity_reset_type is 'thermal';
    None delegates to CavityMode.reset."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Flat-top duration [ns] handed to active sideband cooling. Unrelated to the swept drive
    duration of this node."""
    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """
    use_per_step_parity_correction: bool = False
    """Use CavityTransmonPair.fock_prep_qua_pc instead of the open-loop fock_prep_qua to build
    the Fock |fock_level> prefix. Only relevant for fock_level > 0."""
    min_r2: float = 0.80
    """Minimum coefficient of determination of the damped-oscillation fit for the node to
    report success."""
    max_relative_error: float = 0.25
    """Maximum tolerated relative 1-sigma error on 1/kappa1 and 1/kappa_phi for success."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
