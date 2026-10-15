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

    use_active_gef_qubit_reset: bool = True
    """Use qubit.reset_qubit_active_gef() instead of the standard qubit.reset()
    between shots. Recommended whenever sideband operations can leave the
    qubit in |f>."""

    cavity_reset_type: Literal["thermal", "active_sideband", "active_sideband_v2"] = "thermal"
    """How to reset the cavity between shots."""

    cavity_active_cooling_fock_n: int = 1
    """Starting Fock level for active sideband cavity reset."""

    cavity_active_cooling_n_repeats: int = 3
    """Number of (GEF-reset -> f0g1-pi -> GEF-reset) cycles per Fock level,
    only used when cavity_reset_type='active_sideband_v2'."""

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
