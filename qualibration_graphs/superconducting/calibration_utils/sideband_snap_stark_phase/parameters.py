# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

import numpy as np

from typing import List, Literal, Optional
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""
    configurations: List[Literal["C", "A", "B"]] = ["C", "A", "B"]
    """Which measurement configurations to run, in the order given.

    'C' is the validity check and should come first: it programs a known theta on
    the level the layer *does* address, so it fixes the overall sign of the phase
    knob and the fit, and reveals any offset in the knob.  The state update for
    'A' and 'B' is gated on 'C' passing when 'C' is part of the same run.

      C - prepare |0>+|1>, layer on f0g1 with theta = theta_rad
          -> must return +theta_rad on |1> (the addressed level)
      A - prepare |0>+|2>, layer on f0g1 with theta = pi
          -> parasitic phase on |2> (s12)
      B - prepare |0>+|1>, layer on f1g2 with theta = pi
          -> parasitic phase on |1> (s21)
    """
    theta_rad: float = np.pi / 2
    """Programmed SNAP phase [rad] for configuration C.  Configurations A and B
    always use theta = pi, since they measure the phase left on a level the layer
    does not address and a pi layer is the one a D-SNAP sequence actually plays."""
    n_rep: int = 1
    """Number of SNAP layers stacked in the middle of the Ramsey.

    The measured fringe shift is n_rep x the per-layer phase, so n_rep > 1
    amplifies a small phase at the cost of contrast.  s21 is small (a few
    degrees), so n_rep = 2 or 3 may be needed to resolve it.  The analysis
    divides the measured shift by n_rep.  Note the result aliases once
    |n_rep x phase| > pi, since the fringe only determines the shift modulo a
    full turn; the analysis flags this."""
    num_phase_points: int = 17
    """Number of points in the swept decode phase, spanning exactly one full turn."""
    num_shots: int = 200
    """Number of averages per (configuration, variant, phase) point."""
    sideband_flat_top_length_ns: Optional[int] = None
    """Override the flat-top duration [ns] of the layer's sideband pi-pulse.

    When None (default) the calibrated ``pi_flat_top_length_ns`` of the layer's own
    transition is used -- 4208 ns for f0g1, 2908 ns for f1g2 on this sample -- so
    each layer is a true pi-pulse on its own rung.  The value actually used is
    recorded alongside the measured phase, because the phase scales roughly as
    1 / (pulse length).  Must be a multiple of 4 ns."""
    reference_mode: Literal["zero_amplitude", "wait"] = "zero_amplitude"
    """How to build the timing-matched reference branch.

    'zero_amplitude' (default) replays the identical layer with
    ``amplitude_scale=0.0``: same pulses, same lengths, same frame rotations, so
    the timing matches by construction while no drive is applied.
    'wait' instead waits the layer's total duration on the sideband element, which
    is arithmetically equal but not instruction-for-instruction identical, and is
    only a true match while ``strict_timing_layer`` keeps the pulses contiguous.

    Equal timing is what makes the measurement work: the sideband tones run at
    different frequencies, so the fringe also rotates with elapsed time at a
    deterministic rate, and the cavity self-Kerr adds its own time-dependent
    phase.  Both are common to the two branches and cancel in the difference,
    leaving the AC-Stark phase alone -- which is the quantity worth storing."""
    layer_phase_sign: Literal[1, -1] = 1
    """Sign of the phase advance between the two pi-pulses of a layer.

    +1 (default) advances the second pulse by (pi - theta), matching both the
    derivation in ``CavityTransmonPair.play_sideband_snap_layer_qua`` and the
    existing selective-transmon ``SNAPGate.apply``.  Set to -1 to advance by
    (theta - pi) instead.  Only configuration C can decide which is right on real
    hardware; leave this at +1 and use ``fit_phase_sign`` to absorb an overall
    sign, unless you specifically want to change the gate itself."""
    fit_phase_sign: Literal[1, -1] = 1
    """Overall sign applied to the extracted phase.

    This is the knob configuration C calibrates.  If C returns -theta_rad instead
    of +theta_rad, the swept-phase direction and the fit convention disagree with
    the layer convention: set this to -1 and re-run.  The node detects this case
    and says so explicitly in the log rather than just failing."""
    strict_timing_layer: bool = True
    """Wrap each repetition's two pi-pulses in ``strict_timing_()`` so they are
    played back to back with no scheduling gap.  A gap would add its own
    ``2 pi f dt`` phase to the layer, which would then be counted as part of the
    measured Stark phase.  Whether the QOP compiler can meet the constraint around
    the intervening frame rotation can only be found out on the real compiler, so
    this is left adjustable; set False if compilation fails on strict timing."""
    min_contrast: float = 0.30
    """Sanity gate: the smaller of the two fringe contrasts must reach this.

    A contrast far below the expected value points at state preparation or at the
    phase coherence between the prepare and decode sideband pulses, not at the
    Stark phase."""
    max_phase_error_rad: float = 0.20
    """Sanity gate: the 1-sigma uncertainty on the extracted per-layer phase must
    be below this (0.20 rad is about 11 degrees)."""
    theta_tolerance_rad: float = 0.35
    """Sanity gate for configuration C only: |measured - theta_rad| must be below
    this (0.35 rad is about 20 degrees).  When C fails this, A and B are measured
    and plotted but not written to the state, because the sign and the phase knob
    are not trustworthy."""
    use_state_discrimination: bool = True
    """Use thresholded state discrimination instead of raw I/Q."""
    use_displaced_threshold: bool = False
    """Use pair.ge_iq_threshold_displaced instead of the vacuum readout threshold."""
    use_confusion_matrix_correction: bool = False
    """Apply readout confusion-matrix correction to the averaged population."""
    cavity_reset_type: Literal["thermal", "active_sideband"] = "thermal"
    """Cavity reset strategy applied at the end of each shot."""
    cavity_active_cooling_fock_n: int = 1
    """Fock level targeted by active sideband cavity cooling (if used)."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Flat-top duration [ns] for the sideband pulses used by active cavity
    cooling.  Unrelated to ``sideband_flat_top_length_ns``, which sets the layer
    under test."""
    use_active_gef_qubit_reset: bool = False
    """Use active GEF reset instead of a passive wait for qubit reset between shots."""
    use_per_step_parity_correction: bool = False
    """Use CavityTransmonPair.fock_prep_qua_pc instead of the plain open-loop
    fock_prep_qua for the Fock prefix.  Not used by this node's own preparation
    (which is an explicit superposition, not a Fock state), kept for symmetry
    with the other sideband nodes."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
