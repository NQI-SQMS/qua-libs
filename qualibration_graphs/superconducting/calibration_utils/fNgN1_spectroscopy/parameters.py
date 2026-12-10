# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    fock_level: int = 0
    """Which |n⟩→|n+1⟩ sideband transition to calibrate (0=f0g1, 1=f1g2, ...)."""
    num_shots: int = 100
    """Number of averages to perform."""
    frequency_span_in_mhz: float = 10.0
    """Frequency span to sweep around the centre RF frequency [MHz]."""
    frequency_step_in_mhz: float = 0.05
    """Step size for the frequency sweep [MHz]."""
    operation: str = "saturation"
    """Pulse name on the sideband channel to play during the sweep."""
    operation_amplitude_factor: float = 1.0
    """Pre-factor applied to the operation amplitude."""
    operation_len_in_ns: Optional[int] = None
    """Override pulse length [ns]. None → use the pulse's own length."""
    mode_name: str = "alice"
    """Which cavity mode: 'alice' or 'bob'."""
    min_dip_fraction: float = 0.1
    """Minimum dip depth as a fraction of the state-population range."""
    use_state_discrimination: bool = True
    """True → measure qubit state. False → measure raw I/Q."""
    use_displaced_threshold: bool = False
    """When True and use_state_discrimination is True, use pair.ge_iq_threshold_displaced
    instead of the vacuum readout threshold (calibrated by node 26j)."""
    use_confusion_matrix_correction: bool = False
    """Apply ge confusion matrix correction to averaged state probabilities."""
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity at the end of each shot.
    'thermal'         - wait thermalization_time_factor × T1 (passive decay).
    'active_sideband' - cascade sideband π-pulses to actively remove photons;
                        requires calibrated sideband operations (nodes 26 / 26b)."""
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
    """Override the sideband pulse flat-top duration [ns] during active cooling.
    When None, the calibrated pi_flat_top_length_ns from pair.transitions is used.
    Must be a multiple of 4 ns."""
    use_theoretical_frequency_estimate: bool = False
    """If True, seed the sweep center from the theoretical formula (2·f_ge + anharmonicity − f_cav for k=0,
    or f0g1 − k·|chi| for k>0). If False (default), use the RF_frequency saved in the state."""
    update_chi_if_absent: bool = False
    """If True and fock_level > 0, derive chi from the measured sideband shift
    (chi = (f_fkgk+1 − f_f0g1) / k) and save it to the pair state when chi is currently absent (None)."""
    use_gaussian_fit: bool = False
    """If True, fit the sideband dip with a Gaussian instead of the default peaks_dips (Lorentzian-based)
    detector. The Gaussian gives a cleaner fit when the linewidth is set by the pulse bandwidth rather
    than the natural decay rate. The extracted center frequency and FWHM are used identically."""
    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """
    use_per_step_parity_correction: bool = False
    """Use CavityTransmonPair.fock_prep_qua_pc instead of the plain open-loop
    fock_prep_qua to build the Fock-state prefix before this node's sweep/fit.
    Runs a parity check + real-time correction after every sideband step of the
    prefix, improving signal contrast at high Fock levels (prep errors otherwise
    compound step-by-step). Requires pair.parity_time (or pair.chi) to be
    calibrated. Default False preserves the existing open-loop prefix exactly."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
