# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List, Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters

from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Which cavity mode to probe ('alice' or 'bob')."""

    fock_levels: List[int] = [1]
    """Target Fock levels (photon numbers) to measure. Level 0 is always prepended as
    the baseline — it shares the readout and the vacuum filter but climbs no rungs, so
    it separates 'the ladder is bad' from 'the readout/probe is bad'.

    Each level needs its own differently-unrolled ladder, so levels are emitted
    straight-line inside one QUA program rather than swept; cost grows linearly."""

    num_shots: int = 1000
    """Shots per (Fock level, frequency point). The filters throw shots away, so the
    surviving count on the most-filtered trace is num_shots x the cumulative pass rate —
    at a 10% pass rate, 1000 shots leaves 100."""

    probe_pulse: str = "selective_x180"
    """Number-selective ge pi used for the PNRS probe. Its bandwidth sets the default
    sweep span, and it must be narrow compared to |chi| to resolve one Fock peak."""

    frequency_span_in_mhz: Optional[float] = None
    """Sweep width [MHz] around the expected ge frequency at each Fock level.

    None (default) derives it from probe_pulse's length as ~4/T — a few times the
    pulse's own ~1/T linewidth, enough to sit the peak in the window with baseline on
    both sides, and clamped to |chi| so the sweep never reaches the neighbouring Fock
    peak. Set a number to override. This is deliberately much narrower than node 04's
    multi-peak chi scan: we already know which peak we are looking for."""

    frequency_step_in_mhz: float = 0.01
    """Sweep step [MHz]. Should give >= ~10 points across the probe's FWHM."""

    use_state_discrimination: bool = True
    use_displaced_threshold: bool = False
    use_confusion_matrix_correction: bool = False

    fit_on_filter: Literal["total", "vacuum", "vacuum_ff", "vacuum_ff_parity"] = "vacuum_ff_parity"
    """Which filtered trace the Lorentzian fit (and therefore the delta_f_focka state
    update) is taken from. The most-filtered trace is the cleanest peak and the right
    default; fall back to a looser one if the strictest filter leaves too few shots."""

    min_accepted_shots: int = 20
    """Refuse to fit a frequency point with fewer surviving shots than this, rather than
    fitting noise and reporting a confident wrong frequency."""

    lineshape: Literal["gaussian", "lorentzian"] = "gaussian"
    """Model fitted to the probe's excitation profile. This should follow the probe
    PULSE, not spectroscopy convention: a number-selective pulse with a gaussian
    envelope gives a roughly gaussian profile, whose width is set by its Rabi frequency
    (~1/2T) rather than by a decay rate. A Lorentzian has much heavier wings, visibly
    overshoots the tails, and inflates the fitted FWHM. Use 'lorentzian' only for a
    saturated / CW-like probe."""

    min_peak_height: float = 0.1
    """Reject a fit whose Lorentzian amplitude is below this. curve_fit happily returns
    a 'successful' fit for a trace with no peak in it, and delta_f_focka would then be
    written from noise."""

    max_centre_offset_in_chi: float = 0.4
    """Reject a fit whose centre lands further than this fraction of |chi| from the
    expected frequency for the level. The sweep is centred on the target level, so a
    peak ~|chi| away is a NEIGHBOURING Fock level -- which is what you get when the
    preparation fails and curve_fit latches onto the tallest peak instead."""

    max_fwhm_fraction: float = 0.9
    """Reject a fit whose width reaches this fraction of the sweep span -- the width has
    railed against its bound, which means no peak was resolved in the window."""

    # --- cavity + qubit reset (same block the other cavity nodes use) ---
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        "q_switch",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity between shots."""

    cavity_active_cooling_fock_n: int = 1
    """Highest photon number any cavity reset has to clear. Set it to the largest level
    in fock_levels — this node deliberately leaves photons in the cavity."""

    cavity_active_cooling_n_repeats: int = 3
    """(GEF-reset -> f0g1-pi -> GEF-reset) cycles per level for 'sideband_cooling_gef';
    reused as ``max_attempts`` for 'sideband_feedforward'."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override sideband flat-top duration [ns] for active cavity reset."""

    reset_type: Literal["thermal", "active", "active_gef"] = "active_gef"
    """Transmon reset between shots. Defaults to "active_gef" here because this node's
    sequence routes through |f>, which a thermal or ge-only reset cannot clear."""

    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
