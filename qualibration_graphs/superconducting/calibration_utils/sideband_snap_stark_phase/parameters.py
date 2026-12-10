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
    configurations: List[Literal["C", "A", "B", "D", "E", "F", "G"]] = ["C", "A", "B"]
    """Which measurement configurations to run.  Addressed ones are always
    measured first, whatever order they are requested in.

    An *addressed* configuration programs a known theta on the level the layer
    actually addresses, so it validates the sign and reveals the knob offset.
    A *parasitic* one plays theta = pi and measures the phase left on a level
    the layer never meant to touch.  'C' additionally gates every other
    configuration in the same run: if it fails, nothing is written.

    Rungs 0 and 1 (need the ladder to Fock 2):

      C - |0>+|1>, layer f0g1, theta = theta_rad   -> addressed, must return +theta
      A - |0>+|2>, layer f0g1, theta = pi          -> s12, phase on |2>
      B - |0>+|1>, layer f1g2, theta = pi          -> s21, phase on |1>
      D - |0>+|2>, layer f1g2, theta = theta_rad   -> addressed, knob for f1g2

    Rung 2 (needs the ladder to Fock 3, i.e. f2g3 calibrated):

      F - |0>+|2>, layer f2g3, theta = pi          -> s32, phase on |2>
      E - |0>+|3>, layer f1g2, theta = pi          -> s23, phase on |3>
      G - |0>+|3>, layer f2g3, theta = theta_rad   -> addressed, knob for f2g3

    Preparing |m> needs a selective SNAP element for every level 1..m-1 and the
    sideband pi for every rung 0..m-1, so the higher configurations cost more
    preparation and carry more preparation error.  Start with C (and D, G) to
    confirm each knob before trusting the parasitic numbers above it."""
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
    pulse_variant: Literal["flattop", "gaussian"] = "flattop"
    """Which sideband waveform the SNAP layer under test is built from.

    'flattop' (default) is the composed sin^2-ramp + square envelope that also
    plays the ladder pi; each rung reaches its pi by varying the flat-top duration.
    'gaussian' is the dedicated fixed-length SNAP tone (operation
    ``f{k}g{k+1}_snap``), whose per-rung pi amplitude, Stark-pulled line and length
    come from ``snap_amplitude`` / ``snap_detuning_hz`` / ``snap_length_ns`` on the
    transition.

    The two are different pulses with different parasitic phases -- the phase
    scales roughly as 1 / (pulse length) -- so a run measures one or the other, and
    the ``stark_pulse_record`` written alongside records which, so a later compile
    step cannot apply a flat-top phase to a gaussian layer.

    'gaussian' requires nodes 23-25 to have run for every rung involved; without a
    calibrated ``snap_amplitude`` the tone is only an equal-area seed and the
    measured phase is correspondingly provisional."""
    sideband_flat_top_length_ns: Optional[int] = None
    """Override the flat-top duration [ns] of the layer's sideband pi-pulse.

    When None (default) the calibrated ``pi_flat_top_length_ns`` of the layer's own
    transition is used -- 4208 ns for f0g1, 2908 ns for f1g2 on this sample -- so
    each layer is a true pi-pulse on its own rung.  The value actually used is
    recorded alongside the measured phase, because the phase scales roughly as
    1 / (pulse length).  Must be a multiple of 4 ns.

    With ``pulse_variant = 'gaussian'`` this overrides the tone *length* instead,
    and leaving it None uses the transition's ``snap_length_ns``."""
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
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """Cavity reset strategy applied at the end of each shot."""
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
    """Flat-top duration [ns] for the sideband pulses used by active cavity
    cooling.  Unrelated to ``sideband_flat_top_length_ns``, which sets the layer
    under test."""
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
