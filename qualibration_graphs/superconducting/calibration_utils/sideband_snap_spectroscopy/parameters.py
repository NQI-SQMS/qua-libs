# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List, Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""
    rung: int = 0
    """Transition index k of the rung under test: the tone is played on f{k}g{k+1}
    and drives |f,k> <-> |g,k+1>.  QuAM fock_level convention, so k=0 is f0g1."""

    frequency_center_hz: float = 0.0
    """Centre of the sweep [Hz], relative to the rung's *ladder* line
    (``transitions[...].RF_frequency``).

    Zero by default, i.e. centred on the ladder line.  The pull is always negative
    (level repulsion), so it is tempting to offset the scan downward -- but its
    *size* is not known in advance.  It goes as the square of the tone amplitude,
    and the equal-area seed makes a longer tone a weaker one (A ~ 1/L, so the pull
    goes as 1/L^2), which means a long tone on a weakly coupled sideband can sit
    within a linewidth of the ladder line.  An offset scan then misses it
    entirely.  Offset this only once you know roughly where the dip is."""

    span_in_linewidths: float = 20.0
    """Full width of the sweep, in units of the tone's own expected linewidth.

    The expected HWHM is ``1 / (2 * tone length)``, so this scales itself with the
    pulse: a 1000 ns tone gets a 10 MHz scan, a 19.6 us tone a 520 kHz one, and
    both see the same number of points across the dip.  That is the right way to
    scale a scan whose *width* follows 1/length while its *centre* does not.

    20 linewidths with the default ``num_points`` puts ~8 points across the FWHM
    and still covers a pull several linewidths out."""
    num_points: int = 81
    """Number of points in the sweep."""
    frequency_span_hz: Optional[float] = None
    """Explicit full sweep width [Hz], overriding ``span_in_linewidths``.  Use when
    you already know where the dip is and want a tight scan."""

    amplitude_scales: List[float] = [1.0]
    """Tone amplitude scales to sweep, as multiples of the stored SNAP amplitude.

    Only the 1.0 row is ever written to the state.  Extra rows map the tone's own
    Stark walk: the line moves as the square of the amplitude, so a series over
    several scales both measures that slope and cross-checks a measured pi against
    the line it predicts.  Must stay below 2.0 (the QUA ``amp()`` limit)."""

    num_shots: int = 300
    """Averages per (amplitude, frequency) point."""

    min_depth_sigma: float = 3.0
    """Sanity gate: the fitted dip depth must exceed this many times the residual
    scatter.  A flat trace otherwise fits a confident centre for a dip that is not
    there."""
    max_center_error_hz: float = 50e3
    """Sanity gate: the 1-sigma uncertainty on the fitted centre."""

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
    ``rung + 1``, which is the level this measurement can leave populated."""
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
