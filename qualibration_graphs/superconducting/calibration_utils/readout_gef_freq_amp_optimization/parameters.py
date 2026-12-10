# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 500
    """Number of single-shot samples per (frequency, amplitude) grid point. Default is 500."""
    frequency_span_in_mhz: float = 2.0
    """Span of the frequency sweep around the current GEF operating frequency, in MHz. Default is 2 MHz."""
    frequency_step_in_mhz: float = 0.1
    """Frequency step size, in MHz. Default is 0.1 MHz."""
    min_amp_factor: float = 0.5
    """Minimum readout amplitude as a scale factor of the current amplitude. Default is 0.5."""
    max_amp_factor: float = 1.5
    """Maximum readout amplitude as a scale factor of the current amplitude. Default is 1.5."""
    num_amps: int = 11
    """Number of amplitude steps (linearly spaced). Default is 11."""
    max_readout_amplitude_v: Optional[float] = None
    """Hard cap on the absolute readout amplitude (V). Amplitude steps exceeding this are skipped. Default is None."""
    operation: str = "readout_GEF"
    """Readout operation name. Default is 'readout_GEF'."""
    ef_pi_pulse: str = "EF_x180"
    """Name of the EF π pulse used to prepare the |f⟩ state. Default is 'EF_x180'."""
    reuse_readout_for_reset: bool = True
    """With reset_type='active_gef', seed the reset from the previous shot's own readout.

    Each shot already measures the qubit, so the extra `readout_state_gef` inside
    `reset_qubit_active_gef` is redundant — one full readout per shot is saved. Set False
    to fall back to the stock macro. Ignored when reset_type='thermal'. Default is True."""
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
