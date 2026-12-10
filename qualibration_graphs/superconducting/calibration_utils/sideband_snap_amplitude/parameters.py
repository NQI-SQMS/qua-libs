# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""
    rung: int = 0
    """Transition index k of the rung under test: the tone is played on f{k}g{k+1}.
    QuAM fock_level convention, so k=0 is f0g1."""

    n_pi: int = 1
    """Number of SNAP tones played back to back per shot.

    Use 1 to find the pi from scratch and 3 to refine it once you are close: the
    transfer then follows sin^2(n_pi * pi/2 * a/a_pi), so an error in a_pi is
    amplified n_pi-fold.  Keep it ODD, so the endpoint of the fit window is a
    maximum of transfer rather than a return to the start."""
    amplitude_scale_min: float = 0.05
    """Lowest amplitude scale in the sweep.  Not 0: the lowest point is used as the
    transfer baseline, and a genuinely zero-amplitude point adds no information
    while costing a shot."""
    amplitude_scale_max: float = 1.5
    """Highest amplitude scale.  Must stay below 2.0 (the QUA ``amp()`` limit);
    exactly 2.0 is a per-point runtime error.  The axis must pass 1.0 whatever
    ``n_pi`` is, because for odd ``n_pi`` the transfer peak sits at a_pi itself."""
    num_amplitude_points: int = 51
    """Number of points on the amplitude axis."""

    num_shots: int = 300
    """Averages per amplitude point."""

    chi2_max: float = 3.0
    """Sanity gate: reduced chi-squared above this refuses the fit whatever its
    error bar says.  A sin^2 that does not describe the trace usually means a
    detuned line (run node 23 / 25), not a wrong amplitude."""
    max_relative_change: float = 0.2
    """Warn when the fitted a_pi differs from 1.0 by more than this.

    A large amplitude change moves the tone's own Stark shift, and therefore the
    line it should be played at, so node 23 has to be re-run before the new
    amplitude means anything.  This only warns; it does not refuse."""

    use_state_discrimination: bool = True
    """Use thresholded state discrimination instead of raw I/Q."""
    use_displaced_threshold: bool = False
    """Use pair.ge_iq_threshold_displaced instead of the vacuum readout threshold."""
    use_confusion_matrix_correction: bool = False
    """Apply readout confusion-matrix correction to the averaged population."""
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """Cavity reset strategy applied at the end of each shot."""
    cavity_active_cooling_fock_n: Optional[int] = None
    """Fock level targeted by active sideband cavity cooling.  ``None`` uses
    ``rung + 1``."""
    cavity_active_cooling_n_repeats: int = 3
    """(GEF-reset -> f0g1-pi -> GEF-reset) cycles per level for 'sideband_cooling_gef';
    reused as ``max_attempts`` for 'sideband_feedforward'."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Flat-top duration [ns] for the sideband pulses used by active cavity
    cooling.  Unrelated to the tone under test."""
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
    fock_prep_qua for the Fock prefix."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
