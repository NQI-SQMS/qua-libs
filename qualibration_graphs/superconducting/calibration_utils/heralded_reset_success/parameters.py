# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List, Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import (
    QubitsExperimentNodeParameters,
    CommonNodeParameters,
)
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 1000
    """Averages per retry-budget point.  The herald statistics are binomial, so the
    1-sigma on a success rate near 0.95 is sqrt(0.95*0.05/N) — about 0.7% at N = 1000."""

    mode_name: str = "alice"
    """Which cavity mode to test: attribute name on the Cavity object."""

    fock_level: int = 1
    """Fock state prepared before the reset, and so the number of rungs it walks.

    1 is the clean case: the herald then always fires with the cavity already empty.
    Above 1 the heralds on the upper rungs read the transmon out with photons still in
    the cavity, which is precisely what this node exists to quantify."""

    max_attempts_sweep: List[int] = [1, 2, 3, 5]
    """Retry budgets to compare.  Each is a separate build of the sequence (the budget
    is a Python loop bound, not a QUA variable), so keep the list short."""

    # ------------------------------------------------------------------
    # Independent verification
    # ------------------------------------------------------------------
    verify_with_selective_pi: bool = True
    """After the reset, measure P(vacuum) independently with a photon-number-selective
    qubit pi.  This is the point of the node.  The herald reports whether the transmon
    ended in |f>, which is a PROXY for the photon having left; this measures the cavity
    itself.  Their difference is the only way to catch a herald that is confidently
    wrong, which is the failure expected above fock_level = 1 where vacuum-calibrated
    GEF centres misclassify."""

    selective_pulse_name: str = "selective_x180"
    """Narrow-band ge pi for the independent readout.  Must be well inside |chi|."""

    measure_reference: bool = True
    """Also run a no-preparation trace, giving the readout ceiling that P(vacuum) is
    normalised against.  Without it the comparison against the herald is biased by
    selective-pulse and readout error rather than by the reset."""

    # ------------------------------------------------------------------
    # Acceptance
    # ------------------------------------------------------------------
    target_success_rate: float = 0.95
    """Herald success rate (every rung reported drained) below which the run fails."""

    max_overclaim: float = 0.05
    """The run FAILS if the herald's claimed success rate exceeds the independently
    measured P(vacuum) by more than this.  A positive overclaim means the herald is
    declaring successes that did not happen — worse than a slow reset, because it
    silently corrupts every experiment downstream that trusts it."""

    use_state_discrimination: bool = True

    # ------------------------------------------------------------------
    # Conditioning
    # ------------------------------------------------------------------
    cavity_pre_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        "q_switch",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to empty the cavity before preparing the test state.  Keep 'thermal':
    using the heralded reset to condition a measurement of the heralded reset would be
    circular."""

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
    reused as ``max_attempts`` for a 'sideband_feedforward' PRE-reset.  The budget under
    test comes from ``max_attempts_sweep``, not from here."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override for the pre-reset sideband flat-top [ns].  None uses the calibrated value."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
