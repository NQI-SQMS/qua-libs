# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    operation: str = "readout_GEF"
    """Readout pulse used for the verification measurement.

    Must be the same pulse readout_state_gef() plays inside reset_qubit_active_gef(),
    and the same pulse node 15 (iq_blobs_gef) used to calibrate gef_centers -- otherwise
    the measured I/Q lands on a different scale than the centres it is classified
    against. "readout" has ~2.5x less amp*length than "readout_GEF", which collapses
    the g/e/f separation and makes every case report the same populations.
    """
    num_shots: int = 5000
    """Single-shot measurements per case (6 cases total: g/e/f × no-reset/reset)."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
