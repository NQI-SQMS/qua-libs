# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 200
    """Number of averages per amplitude point. Default is 200."""
    min_amp_factor: float = 0.1
    """Minimum readout amplitude scale factor (relative to current amplitude). Default is 0.1."""
    max_amp_factor: float = 1.9
    """Maximum readout amplitude scale factor (relative to current amplitude). Default is 1.9."""
    num_amps: int = 30
    """Number of amplitude steps. Default is 30."""
    operation: str = "readout_GEF"
    """Readout operation name. Default is 'readout_GEF'."""
    smoothing_window: int = 3
    """Rolling-mean window (in amplitude points) applied before taking the argmax.

    Suppresses shot noise at low num_shots, but it averages over +/- (window-1)/2 sweep
    steps, so on a coarse grid it drags the chosen amplitude towards the shallower side of
    an asymmetric peak. Set to 1 to take the argmax of the raw curve, which is the right
    choice whenever the curve is already smooth (high num_shots) or the grid is coarse.
    Default is 3."""
    reuse_readout_for_reset: bool = True
    """With reset_type='active_gef', seed the reset from this shot's own readout.

    The shot already measured the qubit, so the usual extra `readout_state_gef` inside
    `reset_qubit_active_gef` is redundant — one full readout per prepared state is saved.
    Set False to fall back to the stock macro (an independent measurement each time).
    Ignored when reset_type='thermal'. Default is True."""
    reset_verify_rounds: int = 1
    """Confirmation measure-and-correct rounds after the seeded active reset.

    0 trusts the seeded correction outright, which is fastest and fine once the GEF
    centres are well calibrated; 1 is a safe default. Ignored unless the active reset is
    both selected and seeded. Default is 1."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
