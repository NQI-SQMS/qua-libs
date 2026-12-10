# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List, Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Which cavity mode to probe ('alice' or 'bob')."""

    fock_levels: List[int] = [1, 2, 4, 8]
    """Target Fock levels to sweep. Each level requires its own (differently-
    unrolled) sideband ladder, so all levels are prepared once per shot,
    straight-line, inside a single QUA program (not a QUA-level sweep)."""

    num_shots: int = 1000
    """Number of shots per Fock level. Acts as the hard upper bound (n_max)
    when use_convergence_detection is True."""

    fock_prep_protocol: Literal["sfo", "sfp"] = "sfo"
    """Fock state preparation protocol:

    'sfo' — plain sideband ladder, no mid-sequence correction (default).
    'sfp' — per-step feedforward retry using qubit.readout_state_gef
            (CavityTransmonPair.fock_prep_qua_sfp). Requires node 15
            (qubit_gef_thresholds).
    """

    use_per_step_parity_correction: bool = False
    """After every individual f{j}g{j+1} sideband step, run a parity check and
    correct a wrong-parity step in real time (CavityTransmonPair.fock_prep_qua_pc).
    Mutually exclusive with fock_prep_protocol='sfp' (pick one correction
    strategy). Default False: plain 'sfo'/'sfp' preparation, unchanged."""

    sfp_ff_repeat: int = 1
    """[fock_prep_protocol='sfp' only] Consecutive successful feedforward
    measurements required at each sideband step before advancing."""

    sfp_max_retries: int = 20
    """[fock_prep_protocol='sfp' only] Hard cutoff on feedforward attempts per
    sideband step."""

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

    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity between shots."""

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
    """Override sideband pulse flat-top duration [ns] for active cavity reset."""

    readout_pulse_name: str = "readout"
    """Name of the resonator readout operation used for the final parity check."""

    use_convergence_detection: bool = False
    """Stop averaging early once the running mean of the per-shot population
    proxy (parity-match outcome at the highest requested Fock level) stabilizes,
    instead of always running the fixed num_shots. Default False preserves
    exact fixed-shot-count behaviour and timing."""

    convergence_chunk_size: int = 50
    """[use_convergence_detection only] Shots between convergence checks."""

    convergence_rel_tol: float = 0.02
    """[use_convergence_detection only] Relative change in the running-mean
    estimator between successive checks below which a check 'passes'."""

    convergence_n_consecutive: int = 3
    """[use_convergence_detection only] Consecutive passing checks required to
    declare convergence."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
