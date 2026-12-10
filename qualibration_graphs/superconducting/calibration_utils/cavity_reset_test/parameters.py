# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import (
    QubitsExperimentNodeParameters,
    CommonNodeParameters,
)
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 500
    """Number of averages per (Fock level, reset-duration) point.

    The binomial 1-sigma on P(0) near the target is sqrt(P0(1-P0)/num_shots), so
    resolving the default target_P0=0.995 to better than a third of its residual
    (0.005/3) needs roughly 2000 shots.  The node logs a warning with the required
    count when num_shots is too small for the requested target; raising num_shots
    or relaxing target_P0 are both valid answers."""

    mode_name: str = "alice"
    """Which cavity mode to test: attribute name on the Cavity object (e.g. 'alice' or 'bob')."""

    # ------------------------------------------------------------------
    # What to calibrate
    # ------------------------------------------------------------------

    max_fock_level: int = 1
    """Highest Fock level to calibrate.  Levels n = 1 ... max_fock_level are swept, and
    each one calibrates its own rung f{n-1}g{n}, writing a separate
    ``sideband_cooling_time`` per transition.

    This matters because the active-reset routines
    (``CavityMode.reset_cavity_active_sideband`` and ``..._v2``) walk the ladder
    n = fock_n ... 1 and look up ``sideband_cooling_time`` **per rung**.  Calibrating
    only f0g1 (max_fock_level=1) leaves every higher rung falling back to a coherent
    pi length, which is far too short to drain the level.  Set this to the highest Fock
    level your experiments actually populate.

    Ignored when test_state='coherent', which drives the whole ladder at once."""

    test_state: Literal["fock", "coherent"] = "fock"
    """Which state the reset is tested against.

    'fock'     - per-rung calibration (default).  For each level n, prepare Fock |n>
                 via the sideband ladder and hold the drive on rung n only.  This
                 isolates one rung and is what produces a per-rung cooling time.
    'coherent' - end-to-end verification.  Displace the cavity to |alpha> (a broad
                 Poisson photon distribution, so every rung is exercised) and run the
                 full ladder max_fock_level ... 1 with the same tau on every rung,
                 probing the vacuum population.  This is the Appendix E measurement of
                 arXiv:2506.03286 and reports a total reset time; it does **not** write
                 per-rung cooling times, because one tau is shared by all rungs."""

    displacement_alpha: float = 4.0
    """Coherent-state amplitude alpha for test_state='coherent'.  The reference uses
    alpha=4 (nbar=16), whose photon distribution is broad enough to populate every rung.
    amplitude_scale = displacement_alpha / pair.displacement_alpha_max, which must stay
    inside the QUA +/-2 limit."""

    # ------------------------------------------------------------------
    # Duration sweep
    # ------------------------------------------------------------------

    reset_duration_start_in_ns: int = 100
    """Start of the reset flat-top duration sweep [ns]. Must be a multiple of 4."""

    reset_duration_end_in_ns: int = 5_000_000
    """End of the reset flat-top duration sweep [ns]. Must be a multiple of 4.

    Expect the crossing around 2 x T1_f per level (~160 us for a transmon with
    T1_f ~ 80 us), so the default range is deliberately generous.  Note the sweep is
    now one axis of a multi-axis acquisition: total shot time scales as
    num_shots x n_levels x n_durations x (2 if measure_passive_reference else 1),
    so trimming this range is the cheapest way to shorten a multi-level run."""

    reset_duration_step_in_ns: int = 10_000
    """Step size of the reset flat-top duration sweep [ns]. Must be a multiple of 4.

    Ignored when reset_duration_spacing='log', which uses num_reset_durations instead."""

    reset_duration_spacing: Literal["linear", "log"] = "linear"
    """Spacing of the reset flat-top duration sweep.

    'linear' - (default) arange(start, end, step).  Use when the cooling time is already
               known to within a factor of ~2 and you want uniform resolution around it.
    'log'    - geomspace(start, end, num_reset_durations).  P0 approaches its floor as a
               saturating exponential, so before tau is known to better than a decade a
               linear grid either misses the rise (step too coarse) or wastes most of its
               points on a flat tail (range too long).  Geometric spacing resolves the
               rise and still reaches the tail with the same point count.

    The sweep is played with for_each_, which takes an arbitrary value list, so the
    spacing is free: nothing downstream assumes a uniform grid.  Run time is essentially
    unchanged either way — it is dominated by the per-shot cavity thermalization wait
    (~5 x T1_cavity, order 100 ms), not by the swept durations.  Log spacing buys
    resolution, not time: over 100 ns ... 2 ms with 100 points it puts ~47 points below
    10 us, where a linear sweep of the same range and count puts 1.

    Durations are rounded down to a multiple of 4 ns and de-duplicated, so a log sweep
    whose short end is denser than 4 ns yields fewer points than requested; the node
    logs the collapsed count."""

    num_reset_durations: int = 100
    """Number of points when reset_duration_spacing='log'.  Ignored for linear spacing.

    This is the count *requested*; rounding to the 4 ns grid can collapse neighbouring
    short points, so the acquired sweep may be shorter (the node logs it)."""

    delay_repeats: int = 1
    """Emit each swept hold as this many back-to-back flat-top segments.

    Extends the reachable range: total hold = delay_repeats x per-segment duration.
    reset_duration_start/end/step_in_ns therefore define the *per-segment* range, and
    the sweep spans [start, delay_repeats x end] ns.  The x-axis, the fit and the
    ``sideband_cooling_time`` written back to the state are all in TOTAL time, so
    nothing downstream needs adjusting by hand.

    Only the square segments repeat -- ``sideband_ramp_up``/``ramp_down`` are still
    played once each, so the drive is one continuous envelope rather than N separate
    pulses.  Same role as ``delay_repeats`` in nodes 03 and 10, except those repeat a
    ``wait()`` and this repeats a ``play()``.  Leave at 1 for the current behaviour."""

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    reset_amplitude_scale: Optional[float] = None
    """Scale applied to the swept reset drive (ramp_up + flat_top + ramp_down).

    ``None`` uses the calibrated amplitude, i.e. the previous behaviour exactly.

    Lower it.  At full amplitude the tone drives an *empty* cavity back out of vacuum, so
    the reset converges on a balance between draining and refilling rather than on vacuum.
    Reducing the scale suppresses that refill faster than it slows the cooling, so the
    steady state improves monotonically (q1/alice, raw probe units, ceiling ~0.75)::

        scale   steady-state P(vacuum)   refill depth   hold for best P(vac)
        1.00            0.29                 0.46             75 us
        0.60            0.38                 0.30             75 us
        0.35            0.53                 0.23            300 us
        0.20            0.70                 0.02            600 us

    At 0.20 the refill is gone within error.  Cooling slows roughly as the square of the
    scale, so ``reset_duration_*`` has to be extended to match -- lowering this without
    lengthening the sweep will simply look like the reset stopped working.

    The passive reference arm always uses 0.0 regardless of this setting."""

    probe_method: Literal["selective_fock", "inverse_sideband"] = "selective_fock"
    """How the residual cavity population is read out.

    'selective_fock'    - (default) play the spectrally narrow ``selective_x180`` at the
                          photon-number-resolved qubit frequency of the probed level
                          (``pair.ge_if_at_fock``), then read the qubit ge.  The qubit
                          flips only if the cavity is still in that level, so
                          P(e) = P(level occupied) directly.  This is the
                          number-selective probe of the reference protocol.  Requires a
                          calibrated ``selective_x180`` and chi >> 1 / pulse length.
    'inverse_sideband'  - the original probe: replay the rung's f0g1 pi, then an ef pi,
                          then read ge, so a surviving photon maps |g,n> -> |f,n-1> ->
                          |e,n-1> and reads |e>.  Cheaper and needs no selective pulse,
                          but it folds the sideband pi infidelity into the result and it
                          cannot see a photon that moved to a level the rung does not
                          address (e.g. |n+1>), which reads as a false success.

    'selective_fock' is forced when test_state='coherent' (the probed level is vacuum,
    which the inverse sideband cannot address)."""

    target_P0: float = 0.995
    """Residual-population target.  The reported ``t_target_ns`` is the shortest swept
    duration at which the drained-population probability reaches this value, and it is
    what gets written to ``sideband_cooling_time``.

    The default 0.995 is the reference target (nbar < 0.005, i.e. >= 99.5% drained).
    The node also always reports the 0.95 and 0.99 crossings for comparison, so a run
    that misses 0.995 is still informative.  Loosen this if the readout floor or the
    transmon thermal population puts 0.995 out of reach."""

    max_initial_P0: float = 0.3
    """A level FAILS if P0 at the shortest swept duration already exceeds this.

    This is the preparation check.  ``first_sustained_crossing`` accepts a point whose
    tail averages above the target, which a curve that is flat and high from the very
    first duration satisfies immediately — so without this guard a Fock preparation
    that silently died is recorded as an instantaneous reset and the shortest swept
    duration is written to ``sideband_cooling_time``."""

    min_contrast: float = 0.4
    """A level FAILS if ``P0_max - P0_initial`` is smaller than this, i.e. the curve
    never rose.  Complements ``max_initial_P0``: together they require the measurement
    to have started from a populated cavity and to have visibly drained it."""

    measure_passive_reference: bool = False
    """Also acquire a timing-matched passive reference arm, in which the sideband pulses
    are played with ``amplitude_scale=0.0``.  The instruction stream and total duration
    are identical, so the difference between the two curves isolates the driven
    dissipation from plain cavity decay, and the node reports the speed-up.  Doubles the
    acquisition time."""

    # ------------------------------------------------------------------
    # Readout
    # ------------------------------------------------------------------

    use_state_discrimination: bool = True
    """True -> measure qubit state (recommended). False -> measure raw I/Q."""

    use_displaced_threshold: bool = False
    """When True and use_state_discrimination is True, use pair.ge_iq_threshold_displaced
    instead of the vacuum readout threshold (calibrated by node 06j).  Relevant whenever
    the cavity still holds photons at readout time, which is the whole point of the early
    part of this sweep."""

    use_confusion_matrix_correction: bool = False
    """Apply ge confusion matrix correction to averaged state probabilities."""

    # ------------------------------------------------------------------
    # Per-shot initialisation
    # ------------------------------------------------------------------

    cavity_pre_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity before each shot (before the test-state preparation).
    'thermal'           - wait thermalization_time_factor x T1.
    'active_sideband'   - cascade sideband pi-pulses to actively remove photons.
    'active_sideband_v2'- long SB pulse then N x (GEF reset -> f0g1 pi -> GEF reset) per
                          Fock level.

    Note the chicken-and-egg: the active options use the very ``sideband_cooling_time``
    this node calibrates.  Keep 'thermal' for a first calibration."""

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

    final_qubit_reset: bool = True
    """Apply an active GEF transmon reset after the reset drive and before the probe.

    The f->e->g cascade that carries the reset leaves the transmon excited, and strong
    sideband drives heat it further, so without this the probe starts from a
    contaminated qubit state and P(0) saturates below 1.  Needs a calibrated
    ``readout_GEF`` and ``EF_x180``; turn it off to fall back on the passive
    thermalization wait alone."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the sideband pulse flat-top duration [ns] for the state-preparation and
    probe pulses (not for the swept reset drive itself).  When None, uses the calibrated
    pi_flat_top_length_ns from pair.transitions."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
