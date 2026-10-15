# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import (
    CommonNodeParameters,
    IdleTimeNodeParameters,
    QubitsExperimentNodeParameters,
)


class NodeSpecificParameters(RunnableParameters):
    """CLEAR readout-reset pulse calibration.

    Segment amplitude/length fields left as None are filled in from a
    driven-damped-oscillator linear-model guess (McClure et al., PRApplied 5,
    011001(R) (2016); Huang et al., PRX 16, 011058 (2026), App. H) computed
    from the resonator's calibrated linewidth (kappa, from T2 ring-down /
    qubit.resonator) and dispersive shift (pair.chi). To refine a previous
    run's near-optimal pulse (coordinate-descent-by-rerun, since this repo
    has no hardware-in-the-loop optimizer), copy the segment values logged by
    that run back into these fields as explicit overrides before re-running.
    """

    num_shots: int = 1000
    """Number of averages per (prepared state, Ramsey delay) point. Default is 1000."""

    residual_wait_ns: int = 0
    """Extra fixed wait [ns] after the CLEAR pulse, before the Ramsey sandwich starts,
    on top of the pulse's own ring-down segments. Huang et al. add ~2000 ns when
    residual photons remain after tuning; start at 0 and increase only if the Ramsey
    contrast plateau (step 5 of the calibration recipe) isn't reached."""

    readout_amplitude: Optional[float] = None
    """Steady-state (readout) segment amplitude [V]. None -> reuse the calibrated
    qubit.resonator.operations['readout'].amplitude."""

    readout_length_ns: Optional[int] = None
    """Steady-state (readout) segment length [ns]. None -> reuse the calibrated
    qubit.resonator.operations['readout'].length."""

    ring_up1_amplitude: Optional[float] = None
    """First ring-up segment amplitude [V]. None -> linear-model guess."""

    ring_up1_length_ns: Optional[int] = None
    """First ring-up segment length [ns]. None -> linear-model guess (~1/kappa)."""

    ring_up2_amplitude: Optional[float] = None
    """Second ring-up segment amplitude [V]. None -> linear-model guess."""

    ring_up2_length_ns: Optional[int] = None
    """Second ring-up segment length [ns]. None -> linear-model guess (~1/kappa)."""

    ring_down1_amplitude: Optional[float] = None
    """First ring-down/reset segment amplitude [V]. None -> linear-model guess.
    This is typically the segment the empirical optimization (step 6) adjusts most,
    per McClure et al."""

    ring_down1_length_ns: Optional[int] = None
    """First ring-down/reset segment length [ns]. None -> linear-model guess (~1/kappa)."""

    ring_down2_amplitude: Optional[float] = None
    """Second ring-down/reset segment amplitude [V]. None -> linear-model guess."""

    ring_down2_length_ns: Optional[int] = None
    """Second ring-down/reset segment length [ns]. None -> linear-model guess (~1/kappa)."""

    verify_readout_fidelity: bool = True
    """Re-check g/e assignment fidelity with the tuned readout_clear pulse against the
    baseline 'readout' pulse (step 7 of the calibration recipe) before writing state."""

    validate_qnd: bool = True
    """Run the final validation sequence: x90 -> readout_clear (first outcome) ->
    Ramsey (phase-swept) -> second readout. Plots second-measurement fringes
    conditioned on the first outcome (g vs e) to confirm the CLEAR pulse still gives
    a clean, QND-like projective readout (step 7 of the calibration recipe)."""

    num_shots_qnd: int = 2000
    """Number of shots for the QND validation sequence (split by first-outcome and by
    phase point downstream, so needs more shots than the Ramsey-fit sweep)."""

    ramsey_phase_num_points: int = 21
    """Number of second-pulse phase points swept in the QND validation Ramsey, over
    [0, 2*pi)."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    IdleTimeNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
