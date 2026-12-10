# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List, Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""

    alphas: List[float] = [1.0, 1.5, 2.0, 2.5]
    """Coherent-state amplitudes |alpha| to measure, in photon-number units.

    K is the slope of the rotation rate against |alpha|^2, so this list needs at
    least two entries and ideally four -- with two there is no redundancy left to
    tell a bad point from a real curvature.

    Keep the largest at or below about 2.5.  Above that the next-order dispersive
    terms (chi' and the n-dependence the sideband ladder already measures) stop
    being negligible and get absorbed into K, and the contrast collapses too fast
    to leave usable wait times.  Each entry is played as
    ``amplitude_scale = alpha / pair.displacement_alpha_max``, so the achievable
    maximum is set by the displacement calibration: with
    ``displacement_alpha_max = 4.49`` on this sample, alpha = 2.5 is
    amplitude_scale = 0.557, comfortably inside the hardware ceiling.

    Each alpha is a separate compile-time branch (the amplitude is a Python float,
    not a QUA variable), so the list length multiplies the program size."""

    wait_times_ns: List[int] = [
        10_000,
        30_000,
        60_000,
        100_000,
        150_000,
        220_000,
        350_000,
        550_000,
    ]
    """Free-evolution times tau [ns].  Must be multiples of 4 ns and >= 16 ns.

    Deliberately short-biased rather than uniform, for two independent reasons:

    * **Contrast.** Kerr spreads the state, so the fringe dies on a timescale
      ~1/(2 pi |K| |alpha|): about 380 us at alpha = 1 but only ~150 us at
      alpha = 2.5 (for K = -420 Hz).  A uniform 10-600 us grid would leave barely
      two usable points at the largest alpha, which is not enough for a line fit.
    * **Unwrapping.** phi* only comes back modulo a turn, so consecutive tau must
      not advance it by more than pi.  At alpha = 2.5 the rate is ~2.6 kHz, i.e.
      189 deg per 200 us -- so the spacing has to stay well under that.  The
      defaults keep the largest step to about 47 deg at alpha = 2.5.

    The analysis drops low-contrast points per alpha, so it is safe to leave the
    long times in for the benefit of the small alphas."""

    num_phase_points: int = 32
    """Number of swept return-displacement phases, spanning exactly one full turn.

    P(n=0) vs phi is not a sinusoid: it is a peak of concentration 2|alpha|^2,
    whose width shrinks as alpha grows (FWHM ~95 deg at alpha = 1 but only ~38 deg
    at alpha = 2.5).  32 points gives ~3 samples across the narrowest peak;
    drop to 24 only if the largest alpha is 2 or below, and raise it if you push
    alpha higher."""

    num_shots: int = 200
    """Number of averages per (alpha, tau, phase) point."""

    detuning_hz: float = 0.0
    """Intentional offset [Hz] applied to the cavity drive element for the whole run.

    The fit's intercept is the detuning delta between the element and the true
    cavity frequency, so K does not depend on the cavity frequency being exactly
    right.  That also makes the intercept a free sign reference: programme a known
    non-zero detuning, run at the smallest alpha, and the fitted delta must come
    back with this sign and magnitude.  The analysis checks exactly that and uses
    it to validate ``phase_sign`` -- see ``detuning_tolerance_hz``.

    0.0 (the default) leaves the element on its calibrated frequency and skips the
    ``update_frequency`` call entirely, so the node reads the existing calibration
    without touching it.  A few kHz is a good choice for a sign-check run: large
    enough to dominate K|alpha|^2 at alpha = 1, small enough not to wrap between
    neighbouring tau."""

    phase_sign: Literal[1, -1] = 1
    """Sign relating the swept frame rotation to the mathematical phase of the
    return displacement.

    The measured quantity is ``f(alpha) = phase_sign x slope(phi* vs tau) / 2 pi``,
    fitted as ``delta + K |alpha|^2``.  Whether ``frame_rotation_2pi`` advances or
    retards the drive phase relative to ``exp(+i phi)`` cannot be settled from the
    code alone, and getting it wrong flips the sign of *both* K and delta.

    Leave this at +1 and settle it on hardware the way node 22 settles its
    equivalent knob: run once with a known ``detuning_hz`` at the smallest alpha.
    If the fitted delta comes back with the opposite sign, set this to -1 and
    re-run.  The analysis detects that case, reports ``sign_inverted`` and refuses
    to write K, rather than quietly storing a Kerr of the wrong sign."""

    strict_timing_wait: bool = True
    """Wrap the free-evolution wait and the return frame rotation in
    ``strict_timing_``, as node 07 does for the same sequence.

    It makes the gap between the two displacement pulses deterministic.  Note that
    any *constant* overhead only shifts phi0 and never the slope K is taken from,
    so this is belt-and-braces rather than load-bearing: if the QOP compiler
    objects to a variable-duration wait inside a strict-timing block, set this to
    False and nothing about the measurement changes."""

    probe_pulse: str = "selective_x180"
    """Qubit operation used to read P(n=0), played on the n=0 line.

    Must be narrow enough to resolve the photon-number peaks: the calibrated
    ``selective_x180`` is 10 us long (~100 kHz bandwidth) against |chi| = 495 kHz,
    so it addresses n=0 alone.  ``x180`` would be insensitive to photon number and
    makes the measurement meaningless; it is accepted only for diagnostics."""

    # -- Fit gates ----------------------------------------------------------
    min_contrast: float = 0.25
    """Minimum fitted peak height (in P(e) units) for a (alpha, tau) point to enter
    the per-alpha line fit.

    Once the Kerr has sheared the state there is no peak left, and what the fitter
    latches onto instead is noise structure whose position means nothing -- so this
    is a correctness gate, not just a signal-quality one.  A healthy coherent peak
    is 0.8-0.9 of full contrast here, and a collapsed fringe is well under 0.2;
    0.25 sits between them.  The transmon's thermal population lowers the contrast
    without moving the peak, so lower it if the whole dataset comes in weak, but
    check the phi-scan panel before trusting what comes out."""

    max_unwrap_step_turns: float = 0.4
    """Largest phi* advance between neighbouring tau, in turns, that the unwrap is
    trusted over.

    phi* is only known modulo a turn, so a step past half a turn comes back aliased
    and the unwrapped track bends rather than continuing straight -- biasing the
    slope downward while nothing visibly fails.  True aliasing is undetectable from
    the data (a step of x and one of x + 2 pi give identical scans), but proximity
    to the boundary is not, so the per-alpha window is cut at the first step that
    exceeds this.  The same reasoning as node 22's alias flag.

    0.4 leaves headroom below 0.5.  Hitting it means the tau grid is too coarse for
    that alpha: add shorter waits rather than raising this."""

    min_points_per_line: int = 3
    """Minimum number of surviving tau points needed to fit phi*(tau) for one alpha.

    Three is the floor at which the residual says anything about whether the line
    is real; two always fits perfectly and hides a failed unwrap."""

    min_alphas_for_kerr: int = 2
    """Minimum number of alphas with a successful line fit before K is reported.

    Two gives a slope with no redundancy.  Three or more is what makes the
    f-vs-|alpha|^2 residual meaningful."""

    min_abs_kerr_hz: float = 10.0
    """Lower plausibility bound on |K| [Hz].  Below this the slope is more likely a
    drifting detuning than a Kerr."""

    max_abs_kerr_hz: float = 50_000.0
    """Upper plausibility bound on |K| [Hz].  Above this something other than the
    self-Kerr is rotating the state -- a mis-set drive frequency, or an alpha far
    outside the calibrated range."""

    max_alpha_scale_dev: float = 0.10
    """Maximum fractional deviation of the globally fitted alpha scale from 1.

    K is a slope against |alpha|^2, so a 5% error in alpha is a 10% error in K.
    The global fit lets the alpha axis float; if it lands more than this far from
    1, the displacement calibration (node 02) disagrees with the contrast this run
    actually saw and K should not be written until that is resolved.

    Note the alpha scale is only weakly determined -- it is degenerate with K in
    the small-tau limit and is pinned mainly by how the contrast falls with alpha
    -- so treat it as a consistency check, not a precise measurement."""

    max_kerr_phase_rad: float = 0.35
    """How far the Kerr phase ``2 pi K tau`` may run before a tau point is dropped
    from the *straight-line* fit.

    phi*(tau) really goes as ``sin(2 pi K tau)``, which falls below its tangent by
    ``x^2/6``, so a line fitted too far out underestimates |K| -- by 32% at
    x = 1.45 rad, which is where the default tau grid ends for K = -420 Hz.  The
    analysis fits once to locate K, then refits inside
    ``tau <= max_kerr_phase_rad / (2 pi |K|)``.

    0.35 rad leaves a residual bias of about 2%, comfortably below the ~10% the
    displacement calibration contributes.  Lower it for less bias at the cost of
    fewer points; the global fit uses the exact expression and is not affected
    either way."""

    agreement_n_sigma: float = 3.0
    """How many combined sigma the linear and global estimates of K may differ by.

    They use genuinely different information: the linear route takes only the peak
    positions inside the short-tau window, the global route fits every phase point
    including the contrast collapse.  Agreement is therefore a real check that the
    simple picture holds; disagreement usually means the long-tau points are biased."""

    agreement_rel_tol: float = 0.10
    """Fractional difference between the two K estimates that is always tolerated,
    whatever the error bars say.

    The statistical errors on K come out small (sub-1% with a few hundred shots),
    but the linear route carries a leading-order systematic of a couple of percent
    that no covariance captures, and both routes sit on the same displacement
    calibration.  Without this floor the sigma test would reject perfectly healthy
    data for disagreeing at the 1% level.  The gate passes when the two agree
    within ``agreement_n_sigma`` sigma *or* within this fraction."""

    detuning_tolerance_hz: float = 0.0
    """Tolerance [Hz] when checking the fitted delta against ``detuning_hz``.

    0.0 (the default) means ``max(200 Hz, 10% of |detuning_hz|)``, chosen at
    analysis time.  Only applied when ``detuning_hz`` is non-zero; a run at zero
    detuning has no independent sign reference and says so in the log."""

    # -- Reset --------------------------------------------------------------
    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        "q_switch",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to return the cavity to vacuum between shots.

    'thermal' matches every other cavity node's default, but note what it costs
    here: alice's T1 is 9.6 ms, so a passive reset is 48 ms per shot and the full
    default sweep takes around two hours.  Active sideband cooling brings that down
    to minutes and is what the calibration notebook actually sets."""

    cavity_active_cooling_fock_n: int = 12
    """Highest photon number any cavity reset has to clear.

    Higher than the usual 1 on purpose: a coherent state at alpha = 2.5 has
    n_bar = 6.25 and a Poissonian tail well past 10, so a reset sized for |1>
    leaves photons behind that join the next shot and flatten the fringe.  Size it
    to the largest alpha you run -- roughly ``alpha^2 + 3 alpha``.  The node logs a
    warning when this is smaller than that."""

    cavity_active_cooling_n_repeats: int = 3
    """(GEF-reset -> f0g1-pi -> GEF-reset) cycles per level for 'sideband_cooling_gef';
    reused as ``max_attempts`` for 'sideband_feedforward'."""

    sideband_pulse_duration_ns: Optional[int] = None
    """Override the f0g1 sideband pulse duration [ns] during active cooling.
    When None (default) the calibrated f0g1_pi pulse length is used.
    Must be a multiple of 4 ns."""

    reset_type: Literal["thermal", "active", "active_gef"] = "thermal"
    """How to reset the transmon between shots."""

    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type``.  Kept so saved runs still load.  ``None``
    (default) defers to ``reset_type``; ``True``/``False`` force "active_gef" /
    "thermal" and log that they did."""

    # -- Readout ------------------------------------------------------------
    use_state_discrimination: bool = True
    """True -> measure the qubit state, giving P(e) directly.  False -> raw I/Q,
    in which case the fits run on I and the contrast is in volts, not probability
    (so ``min_contrast`` needs rescaling)."""

    use_displaced_threshold: bool = False
    """When True, use ``pair.ge_iq_threshold_displaced`` instead of the vacuum
    readout threshold.  Not calibrated on this sample yet (node 06j); while it is
    None this silently falls back to the vacuum threshold."""

    use_confusion_matrix_correction: bool = False
    """Apply the ge confusion-matrix correction to the averaged state probabilities."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
