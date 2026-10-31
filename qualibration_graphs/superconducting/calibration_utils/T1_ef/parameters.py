# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters, IdleTimeNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 1000
    """Number of averages to perform. Default is 1000."""
    ef_x180_operation: str = "EF_x180"
    """Name of the EF pi pulse operation used to prepare |f⟩. Default is 'EF_x180'."""
    use_gef_readout: bool = False
    """Read out g/e/f with three-level discrimination instead of the ge threshold, record all
    three populations against idle time, and fit the full |f⟩ -> |e⟩ -> |g⟩ cascade for both
    T1_ef and T1_ge. The final ge x180 mapping pulse is not played in this mode. Requires
    qubit.resonator.gef_centers (node 15_iq_blobs_gef). Default is False, which keeps the
    two-level behaviour and ignores the two fields below entirely."""
    gef_readout_operation: str = "readout_GEF"
    """Resonator operation used for the three-level readout. Only read when use_gef_readout is
    True. Default is 'readout_GEF'."""
    fit_readout_floor: bool = True
    """Fit a single depolarizing readout-error floor in the cascade model, so the long-time
    asymptote of p_e and p_f is not forced to zero. Set False when the idle sweep does not extend
    past roughly 3x T1_ge, where the floor is not separately identifiable from p_e0 and T1_ge.
    Only read when use_gef_readout is True. Default is True."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    IdleTimeNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
