# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 2000
    """Number of averages per division point. Default is 2000."""
    max_readout_length_in_ns: int = 4000
    """Longest readout length to sweep [ns]. Default is 4000 ns.

    Rounded down to a whole number of `division_length_in_ns` chunks, since the accumulated
    demodulation has to tile the readout pulse exactly; the node logs it when that happens."""
    division_length_in_ns: int = 16
    """Accumulated demodulation chunk size [ns]. Must be a multiple of 4. Default is 16 ns."""
    readout_operation: str = "readout_GEF"
    """Name of the readout operation. Default is 'readout_GEF'."""
    cos_weight_name: str = "iw1"
    """Name of the cosine integration weight used for accumulated demodulation."""
    sin_weight_name: str = "iw2"
    """Name of the sine integration weight used for accumulated demodulation."""
    minus_sin_weight_name: str = "iw3"
    """Name of the minus-sine integration weight used for accumulated demodulation."""
    reuse_readout_for_reset: bool = True
    """With reset_type='active_gef', seed the reset from the measurement just taken.

    The accumulated-demod arrays already contain a full readout result, so the extra
    `readout_state_gef` inside `reset_qubit_active_gef` is redundant — one readout per
    prepared state is saved. The seed is taken at the division matching the calibrated
    readout_GEF length, since that is the integration time gef_centers was calibrated at;
    qubits whose calibrated length is not a whole number of chunks fall back to the stock
    macro. Ignored when reset_type='thermal'. Default is True."""
    reset_verify_rounds: int = 1
    """Confirmation measure-and-correct rounds after the seeded active reset.

    0 trusts the seeded correction outright; 1 is a safe default. Ignored unless the
    active reset is both selected and seeded. Default is 1."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
