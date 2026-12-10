# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the cavity self-Kerr calibration.

Physics
-------
With a self-Kerr the mode Hamiltonian is ``H/h = f_c n + (K/2) n (n-1)``, so the
cavity transition frequency drops by K for every photon already there.  A coherent
state does not just rotate under that -- it shears, because each photon-number
component picks up a different phase.  To leading order in K tau, in the frame of
the cavity drive element,

    <a>(tau) = alpha exp(-2 pi i delta tau) exp(|alpha|^2 (exp(-2 pi i K tau) - 1))

where delta is the detuning between the element and the true cavity frequency.
The phase of <a> advances at ``delta + K |alpha|^2``, so

    **K is the slope of the rotation rate against |alpha|^2, and delta is the
    intercept.**

That is what makes the measurement insensitive to the cavity frequency being set
exactly: a wrong f_c moves the intercept, not the slope.

Measurement
-----------
Displace to |alpha>, wait tau, displace back along a swept direction
``-alpha exp(i phi)``, then read P(n=0) with a selective pi on the n=0 line.  The
return displacement cancels the evolved state when it points along ``<a>(tau)``,
so P(n=0) vs phi is a peak at ``phi*(tau, alpha)``.  Ignoring the shearing, the
returned state is coherent with amplitude ``gamma = <a>(tau) - alpha e^{i phi}``
and

    P(n=0) = exp(-|gamma|^2) = exp(-2 |alpha|^2 (1 - cos(phi - phi*)))

-- a peak of concentration ``2 |alpha|^2``, *not* a sinusoid.  Its width therefore
shrinks as alpha grows (FWHM ~95 deg at alpha = 1, ~38 deg at alpha = 2.5), which
is why this module fits that profile rather than reusing the cosine fringe fit of
the Stark-phase node.

Two estimates of K, deliberately independent
--------------------------------------------
1. **Linear route** (the one written to the state).  Fit each phi-scan for
   ``phi*``, unwrap along tau per alpha, fit a straight line over the points that
   still have contrast, convert the slope to ``f(alpha)``, then fit
   ``f = delta + K |alpha|^2``.  This uses only peak *positions* at short tau,
   where the leading-order picture is good.
2. **Global route** (the cross-check).  Fit every phase point at once to the exact
   displaced-overlap expression :func:`coherent_overlap_p0`, with K, delta, an
   alpha scale factor and an overall contrast free.  This additionally uses the
   contrast collapse and the shearing, so agreement between the two is a real test
   that nothing else is rotating the state.

The two agreeing within :attr:`agreement_n_sigma` is one of the gates on writing K.

Sign convention
---------------
``K < 0`` means the 1->2 transition sits below 0->1.  Whether the hardware's
``frame_rotation_2pi`` advances or retards the drive phase relative to
``exp(+i phi)`` cannot be settled from the code, and getting it wrong flips the
sign of both K and delta.  ``phase_sign`` absorbs it, and a run with a programmed
``detuning_hz`` settles it: the fitted delta must come back with the programmed
sign and size.  :func:`fit_raw_data` checks that and reports ``sign_inverted``
rather than quietly storing a Kerr of the wrong sign.

Error sources
-------------
* **Displacement calibration.** K is a slope against |alpha|^2, so a 5% error in
  alpha becomes a 10% error in K.  alpha is taken from
  ``pair.displacement_alpha_max``; the global fit's ``alpha_scale`` reports what
  the data thought of it.  That scale is degenerate with K at short tau and is
  pinned mainly by how the contrast falls with alpha, so treat it as a consistency
  check rather than a measurement.
* **Transmon thermal population.** While the transmon sits in |e> the cavity runs
  ~chi off resonance and that shot's phase is scrambled.  This lowers the contrast
  but does not move the peak, so it is reported and not corrected.
* **Contrast collapse.** Kerr shearing kills the fringe on ~1/(2 pi |K| |alpha|):
  ~380 us at alpha = 1, ~150 us at alpha = 2.5 for K = -420 Hz.  Points below
  ``min_contrast`` are excluded from the linear fit.
* **Cavity decay.** 6.1% of the amplitude over 600 us at T1 = 9.6 ms.  It shrinks
  alpha slowly with tau; the global fit includes it as ``alpha exp(-tau/2T1)``,
  which is the leading-order treatment (decay is not unitary, so the evolved state
  is really a mixture).
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import least_squares
from scipy.special import gammaln

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def wrap_to_pi(x):
    """Wrap an angle [rad] to (-pi, pi]."""
    wrapped = -np.mod(-np.asarray(x, dtype=float) + np.pi, 2 * np.pi) + np.pi
    return wrapped if np.ndim(x) else float(wrapped)


def _weighted_line_fit(x, y, sigma=None):
    """Weighted least-squares fit of ``y = c0 + c1 x``.

    Returns ``(c0, c1, err0, err1, residual_rms)``, all NaN when the fit is
    degenerate.  When *sigma* is None (or non-finite anywhere) the fit is
    unweighted and the errors come from the residual scatter, which is the honest
    thing to do when the per-point uncertainties are not trustworthy.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nan5 = (np.nan,) * 5

    good = np.isfinite(x) & np.isfinite(y)
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)
        if not (np.isfinite(sigma).all() and np.all(sigma > 0)):
            sigma = None
        else:
            good &= np.isfinite(sigma)
    if good.sum() < 2:
        return nan5
    x, y = x[good], y[good]
    w = np.ones_like(x) if sigma is None else 1.0 / sigma[good] ** 2

    design = np.column_stack([np.ones_like(x), x])
    normal = design.T @ (w[:, None] * design)
    try:
        coef = np.linalg.solve(normal, design.T @ (w * y))
        normal_inv = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return nan5

    resid = y - design @ coef
    dof = max(len(x) - 2, 1)
    if sigma is None:
        # Scale the covariance by the observed scatter.
        cov = normal_inv * float(resid @ (w * resid)) / dof
    else:
        cov = normal_inv
    rms = float(np.sqrt(float(resid @ resid) / dof))
    return (
        float(coef[0]),
        float(coef[1]),
        float(np.sqrt(max(cov[0, 0], 0.0))),
        float(np.sqrt(max(cov[1, 1], 0.0))),
        rms,
    )


# ---------------------------------------------------------------------------
# The exact displaced-overlap model
# ---------------------------------------------------------------------------


def coherent_overlap_p0(
    alpha: float,
    phi: np.ndarray,
    tau_s: np.ndarray,
    kerr_hz: float,
    detuning_hz: float,
    phase_sign: int = 1,
    t1_s: Optional[float] = None,
    n_max: Optional[int] = None,
) -> np.ndarray:
    """P(n=0) after displace / Kerr-evolve / displace-back, computed exactly.

    The sequence is ``D(-beta) U(tau) D(alpha) |0>`` with
    ``beta = alpha exp(i phase_sign phi)``, so

        P(n=0) = |<beta| U(tau) |alpha>|^2

    and the overlap has a closed form as a Fock-basis series::

        <beta|U|alpha> = e^{-(|a|^2+|b|^2)/2} sum_n (conj(b) a)^n / n!
                         x exp(-2 pi i [delta n + (K/2) n (n-1)] tau)

    which is evaluated in log-space for the weights.  Unlike the Gaussian
    approximation this stays correct once the Kerr has sheared the state, so it
    describes the contrast collapse as well as the peak position -- that is what
    makes it worth fitting as an independent cross-check.

    Cavity decay enters as ``a = alpha exp(-tau / 2 T1)`` on the evolved ket only.
    That is leading order: real decay makes the state a mixture, not a smaller
    coherent state.  Over 600 us at T1 = 9.6 ms it is a 6% effect on the
    amplitude, so the approximation is well inside the other error bars.

    Args:
        alpha:       Coherent-state amplitude (real, already alpha-scaled).
        phi:         Swept return phases [rad], shape (n_phi,).
        tau_s:       Free-evolution times [s], shape (n_tau,).
        kerr_hz:     Self-Kerr K [Hz], with the sign convention of this module.
        detuning_hz: Detuning delta [Hz] between element and cavity.
        phase_sign:  +1 or -1, relating the swept frame rotation to exp(+i phi).
        t1_s:        Cavity T1 [s]; None disables the decay term.
        n_max:       Series truncation; derived from alpha when None.

    Returns:
        Array of shape ``(n_tau, n_phi)`` with P(n=0) in [0, 1].
    """
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    tau_s = np.atleast_1d(np.asarray(tau_s, dtype=float))
    alpha = float(abs(alpha))

    if alpha == 0.0:
        return np.ones((tau_s.size, phi.size))

    decay = np.ones_like(tau_s) if not t1_s else np.exp(-tau_s / (2.0 * t1_s))
    a = alpha * decay  # (n_tau,) evolved amplitude magnitude
    b = alpha  # programmed return amplitude magnitude

    if n_max is None:
        peak = alpha * alpha
        n_max = int(np.ceil(peak + 10.0 * np.sqrt(peak) + 20.0))
    n = np.arange(n_max + 1)

    # Weights (|a||b|)^n / n!, in log-space so large alpha does not overflow.
    log_ab = np.log(np.maximum(a[:, None] * b, 1e-300))  # (n_tau, 1)
    weights = np.exp(n[None, :] * log_ab - gammaln(n + 1.0)[None, :])  # (n_tau, n)

    # Phase of each Fock component: the n-linear part is the detuning, the
    # n(n-1) part is the Kerr.  The swept phase enters as -n * phase_sign * phi.
    theta = 2.0 * np.pi * tau_s[:, None] * (
        detuning_hz * n[None, :] + 0.5 * kerr_hz * n[None, :] * (n[None, :] - 1.0)
    )  # (n_tau, n)

    swept = int(phase_sign) * phi[:, None] * n[None, :]  # (n_phi, n)

    # sum_n w_n exp(-i(n s phi + theta_n)), vectorised over (tau, phi).
    total_phase = theta[:, None, :] + swept[None, :, :]  # (n_tau, n_phi, n)
    series = np.sum(weights[:, None, :] * np.exp(-1j * total_phase), axis=-1)

    prefactor = np.exp(-(a[:, None] ** 2 + b**2))  # (n_tau, 1)
    return np.clip(prefactor * np.abs(series) ** 2, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Per-fringe peak fit
# ---------------------------------------------------------------------------


@dataclass
class PhasePeakFit:
    """One phi-scan fitted to ``offset + amplitude exp(kappa (cos(phi - phi*) - 1))``."""

    phi_star: float
    """Peak position [rad], wrapped to (-pi, pi]."""
    phi_star_error: float
    """1-sigma uncertainty on ``phi_star`` [rad]."""
    amplitude: float
    """Peak height above the baseline; its absolute value is the contrast."""
    offset: float
    """Baseline away from the peak."""
    kappa: float
    """Fitted peak concentration.  Expected ~2 |alpha|^2 while the state is still
    roughly coherent; it falls as the Kerr shears the state."""
    residual_rms: float
    success: bool


def _peak_model(phi, phi_star, kappa):
    """The unit-height peak profile ``exp(kappa (cos(phi - phi*) - 1))``."""
    return np.exp(np.clip(kappa * (np.cos(phi - phi_star) - 1.0), -700.0, 0.0))


def _project_linear(phi, y, phi_star, kappa):
    """Solve the linear (offset, amplitude) part for fixed (phi_star, kappa)."""
    g = _peak_model(phi, phi_star, kappa)
    design = np.column_stack([np.ones_like(phi), g])
    try:
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None, None, None
    return float(coef[0]), float(coef[1]), design @ coef


def _guess_phi_star(phi, y):
    """Circular centroid of the deviation from the median, for either orientation.

    Returns the guess whose resultant is longer, so a peak and a dip are both
    found without assuming which way the signal goes (P(e) peaks, but a raw I
    quadrature may dip).
    """
    centred = y - np.median(y)
    best, best_len = 0.0, -1.0
    for sign in (1.0, -1.0):
        w = np.clip(sign * centred, 0.0, None)
        if w.sum() <= 0:
            continue
        cx, cy = float(np.sum(w * np.cos(phi))), float(np.sum(w * np.sin(phi)))
        length = np.hypot(cx, cy) / w.sum()
        if length > best_len:
            best, best_len = float(np.arctan2(cy, cx)), length
    return best


def fit_phase_peak(phi, y, kappa_guess: float = 2.0) -> PhasePeakFit:
    """Fit one phi-scan for the peak position.

    The model has two nonlinear parameters (``phi_star``, ``kappa``) and two
    linear ones, so the starting point is found by projecting the linear part out
    over a coarse grid in both nonlinear parameters.  That removes the usual
    failure mode of a narrow peak with a bad initial guess: a four-parameter
    curve_fit started at the wrong phi* happily returns a flat line.

    Args:
        phi:          Swept phases [rad], one full turn.
        y:            Signal at each phase (P(e), or I in volts).
        kappa_guess:  Expected concentration, ``2 |alpha|^2``.

    Returns:
        A :class:`PhasePeakFit`; ``success`` is False when there are too few
        finite points or the fit does not converge.
    """
    phi = np.asarray(phi, dtype=float)
    y = np.asarray(y, dtype=float)

    bad = PhasePeakFit(
        phi_star=np.nan,
        phi_star_error=np.nan,
        amplitude=np.nan,
        offset=np.nan,
        kappa=np.nan,
        residual_rms=np.nan,
        success=False,
    )

    finite = np.isfinite(phi) & np.isfinite(y)
    if finite.sum() < 5:
        return bad
    phi, y = phi[finite], y[finite]
    if np.ptp(y) == 0:
        return bad

    # -- Coarse grid over the nonlinear parameters --------------------------
    kappa_guess = float(max(kappa_guess, 0.2))
    phi_grid = np.concatenate([phi, [_guess_phi_star(phi, y)]])
    kappa_grid = kappa_guess * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    start, best_cost = None, np.inf
    for p0 in phi_grid:
        for k0 in kappa_grid:
            _, _, model = _project_linear(phi, y, p0, k0)
            if model is None:
                continue
            cost = float(np.sum((y - model) ** 2))
            if cost < best_cost:
                start, best_cost = (float(p0), float(k0)), cost
    if start is None:
        return bad

    offset0, amplitude0, _ = _project_linear(phi, y, *start)
    if offset0 is None:
        return bad

    # -- Refine all four parameters together -------------------------------
    def residuals(p):
        offset, amplitude, phi_star, kappa = p
        return y - (offset + amplitude * _peak_model(phi, phi_star, kappa))

    try:
        res = least_squares(
            residuals,
            x0=[offset0, amplitude0, start[0], start[1]],
            bounds=(
                [-np.inf, -np.inf, start[0] - np.pi, 1e-3],
                [np.inf, np.inf, start[0] + np.pi, 1e4],
            ),
            max_nfev=4000,
        )
    except (ValueError, RuntimeError):
        return bad
    if not res.success:
        return bad

    offset, amplitude, phi_star, kappa = (float(v) for v in res.x)
    dof = max(len(phi) - 4, 1)
    sigma2 = 2.0 * float(res.cost) / dof
    try:
        cov = sigma2 * np.linalg.inv(res.jac.T @ res.jac)
        phi_err = float(np.sqrt(max(cov[2, 2], 0.0)))
    except np.linalg.LinAlgError:
        phi_err = np.nan

    return PhasePeakFit(
        phi_star=wrap_to_pi(phi_star),
        phi_star_error=phi_err,
        amplitude=amplitude,
        offset=offset,
        kappa=kappa,
        residual_rms=float(np.sqrt(sigma2)),
        success=True,
    )


# ---------------------------------------------------------------------------
# Fit results
# ---------------------------------------------------------------------------


@dataclass
class AlphaLineFit:
    """The ``phi*(tau) = phi0 - 2 pi f tau`` line fit for one alpha.

    The minus sign is the handedness of the return displacement: it is programmed
    as ``exp(+i phi)``, and it cancels the evolved state when it points *along*
    ``<a>(tau)``, whose phase is ``-2 pi (delta + K |alpha|^2) tau``.  So
    ``f = -phase_sign x slope / 2 pi`` and ``f = delta + K |alpha|^2`` as written
    in the node description -- the sign lives here rather than in the physics.
    """

    alpha: float
    rotation_rate_hz: float
    """``f(alpha) = -phase_sign x slope / 2 pi`` [Hz], expected ``delta + K alpha^2``."""
    rotation_rate_error_hz: float
    phi0_rad: float
    n_points_used: int
    n_points_total: int
    residual_rms_rad: float
    """Scatter of phi* about the line.  A large value usually means the unwrap
    joined up the wrong way because tau was spaced too coarsely."""
    tau_used_ns: List[int] = field(default_factory=list)
    contrast_used: List[float] = field(default_factory=list)
    truncated_at_ns: Optional[int] = None
    """Set when the window was cut short because phi* advanced too far between
    neighbouring tau for the unwrap to be trusted past that point."""
    success: bool = False
    failure_reason: Optional[str] = None


@dataclass
class SelfKerrFit:
    """Per-qubit result: the cavity self-Kerr from the rotation rate vs |alpha|^2."""

    mode_name: str
    self_kerr_hz: float = np.nan
    """K [Hz] from the linear route.  This is the value written to the state."""
    self_kerr_error_hz: float = np.nan
    detuning_hz: float = np.nan
    """Fitted intercept delta [Hz]: the element-to-cavity detuning."""
    detuning_error_hz: float = np.nan
    detuning_programmed_hz: float = 0.0

    self_kerr_hz_global: float = np.nan
    """K [Hz] from the global fit to the exact overlap expression (cross-check)."""
    self_kerr_error_hz_global: float = np.nan
    detuning_hz_global: float = np.nan
    alpha_scale: float = np.nan
    """Alpha axis scale found by the global fit; 1 means the displacement
    calibration agrees with the data."""
    alpha_scale_error: float = np.nan
    global_residual_rms: float = np.nan
    global_success: bool = False

    agreement_sigma: float = np.nan
    """``|K_linear - K_global|`` in combined sigma."""
    kerr_snr: float = np.nan
    """``|K| / sigma_K`` from the linear route."""
    alphas_fitted: List[float] = field(default_factory=list)
    per_alpha: List[dict] = field(default_factory=list)
    """One :class:`AlphaLineFit` per alpha, as dicts, in the order measured."""
    kerr_fit_residual_rms_hz: float = np.nan
    """Scatter of f(alpha) about ``delta + K alpha^2``."""
    contrast_max: float = np.nan
    contrast_min_used: float = np.nan
    linear_window_tau_max_ns: Optional[float] = None
    """Upper tau bound the per-alpha lines were fitted inside, chosen from a first-pass
    K so that the straight-line approximation stays good.  None when the first pass
    could not locate K, or when the tighter window left too few points."""
    curvature_window_applied: bool = False

    displacement_alpha_max: Optional[float] = None
    """The displacement calibration this run relied on, recorded because a 5%
    error in alpha is a 10% error in K."""
    displacement_k: Optional[float] = None
    cavity_t1_s: Optional[float] = None
    wait_times_ns: List[int] = field(default_factory=list)
    phase_sign: int = 1

    sign_inverted: bool = False
    """True when a programmed detuning came back with the opposite sign, i.e.
    ``phase_sign`` should be flipped."""
    success: bool = False
    failure_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])
    return ds


def _fit_one_alpha(
    alpha: float,
    phi: np.ndarray,
    tau_s: np.ndarray,
    signal: np.ndarray,
    p,
    tau_max_s: Optional[float] = None,
) -> Tuple[AlphaLineFit, List[PhasePeakFit]]:
    """Fit every phi-scan at one alpha, then the phi*(tau) line.

    Three filters decide which tau points reach the line fit, and they guard against
    different failures:

    * **Curvature** (*tau_max_s*, supplied on the second pass).  phi*(tau) is not
      actually a straight line: it is ``-(2 pi delta tau + |alpha|^2 sin(2 pi K tau))``,
      and ``sin x`` falls below ``x`` by ``x^2/6``.  Over the default tau grid at
      K = -420 Hz the argument reaches 1.45 rad by 550 us, where sin x is only 68%
      of x -- so a line fitted over the whole window underestimates |K| badly, and
      does so quietly because the curved track still looks straight through noise.
      :func:`fit_raw_data` therefore fits once to get a rough K, then refits inside
      ``tau <= max_kerr_phase_rad / (2 pi |K|)``.

    * **Contrast.**  Once the Kerr has sheared the state the peak is gone, and what
      the fitter latches onto at that point is noise structure whose position means
      nothing.  Points below ``min_contrast`` are dropped.
    * **Unwrap step.**  phi* is only ever known modulo a turn, so a step of more
      than half a turn between neighbouring tau comes back aliased, and the
      unwrapped track bends instead of continuing straight -- which biases the
      slope downward without failing anything.  True aliasing cannot be detected
      from the data (a step of x and one of x + 2 pi give identical scans), but
      *proximity* to the boundary can: the window is cut at the first step that
      exceeds ``max_unwrap_step_turns`` of a turn.  Because phi*(tau) is monotonic,
      cutting the tail and keeping the short-tau points is exactly the right
      domain -- it is where the leading-order picture holds anyway.
    """
    peaks = [fit_phase_peak(phi, signal[ti], kappa_guess=2.0 * alpha**2) for ti in range(tau_s.size)]

    contrasts = np.array([abs(pk.amplitude) if pk.success else np.nan for pk in peaks])
    order = np.argsort(tau_s)

    line = AlphaLineFit(
        alpha=alpha,
        rotation_rate_hz=np.nan,
        rotation_rate_error_hz=np.nan,
        phi0_rad=np.nan,
        n_points_used=0,
        n_points_total=int(tau_s.size),
        residual_rms_rad=np.nan,
    )

    # Keep, in increasing tau, the points that still have a real peak and sit
    # inside the window where the leading-order straight line is valid.
    kept = [
        int(i)
        for i in order
        if peaks[i].success
        and contrasts[i] >= p.min_contrast
        and (tau_max_s is None or tau_s[i] <= tau_max_s)
    ]
    if len(kept) < p.min_points_per_line:
        line.n_points_used = len(kept)
        window = "" if tau_max_s is None else f" within tau <= {tau_max_s * 1e6:.0f} us"
        line.failure_reason = (
            f"only {len(kept)} of {tau_s.size} tau points reached contrast "
            f">= {p.min_contrast:g}{window} (need {p.min_points_per_line}); "
            f"add shorter wait_times_ns"
        )
        return line, peaks

    # Unwrap, then truncate at the first step too close to the aliasing boundary.
    unwrapped = np.unwrap(np.array([peaks[i].phi_star for i in kept]))
    steps_turns = np.abs(np.diff(unwrapped)) / (2.0 * np.pi)
    unsafe = np.nonzero(steps_turns > p.max_unwrap_step_turns)[0]
    if unsafe.size:
        cut = int(unsafe[0]) + 1
        line.truncated_at_ns = int(round(tau_s[kept[cut]] * 1e9))
        kept, unwrapped = kept[:cut], unwrapped[:cut]

    line.n_points_used = len(kept)
    line.tau_used_ns = [int(round(tau_s[i] * 1e9)) for i in kept]
    line.contrast_used = [float(contrasts[i]) for i in kept]

    if len(kept) < p.min_points_per_line:
        line.failure_reason = (
            f"phi* advanced more than {p.max_unwrap_step_turns:g} turns between tau points, "
            f"leaving only {len(kept)} usable (need {p.min_points_per_line}); "
            f"add shorter wait_times_ns below {line.truncated_at_ns} ns"
        )
        return line, peaks

    tau_kept = np.array([tau_s[i] for i in kept])
    err_kept = np.array([peaks[i].phi_star_error for i in kept])
    phi0, slope, _, slope_err, rms = _weighted_line_fit(tau_kept, unwrapped, err_kept)
    if not np.isfinite(slope):
        line.failure_reason = "phi*(tau) line fit was degenerate"
        return line, peaks

    line.phi0_rad = phi0
    # The minus sign is the exp(+i phi) handedness of the return displacement --
    # see the class docstring.  phase_sign absorbs the hardware's frame direction.
    line.rotation_rate_hz = float(-int(p.phase_sign) * slope / (2.0 * np.pi))
    line.rotation_rate_error_hz = float(slope_err / (2.0 * np.pi))
    line.residual_rms_rad = rms
    line.success = True
    return line, peaks


def _global_fit(alphas, phi, tau_s, signal, p, k_guess, delta_guess, t1_s):
    """Fit every phase point at once to the exact overlap model.

    Free parameters: K, delta, an alpha scale factor, an overall contrast and a
    background.

    **Why this is a scan and not just a least_squares call.**  The cost surface has
    secondary minima in K, and they are not shallow: on synthetic data generated at
    K = -420 Hz with a 2 kHz detuning, a plain solver started from the linear
    estimate converges confidently to K = -361 Hz with an alpha scale of 1.06, at
    more than twice the cost of the true minimum.  Every scaling and tolerance
    setting lands in the same place, because it is a real local minimum and not a
    convergence tolerance -- the solver trades K against alpha_scale^2, which are
    nearly degenerate at short tau.

    So K, the one badly behaved parameter, is scanned on a coarse 1-D grid first,
    with the alpha scale held at 1 and the two linear parameters projected out
    analytically at each point.  That grid is clean and single-minimum, and the
    refinement from its best point reaches the true minimum regardless of where
    the alpha scale starts.

    Returns ``(params, errors, residual_rms, success)``.
    """
    stack = np.asarray(signal, dtype=float)  # (n_alpha, n_tau, n_phi)
    finite = np.isfinite(stack)
    if finite.sum() < 10:
        return None, None, np.nan, False
    flat_data = stack[finite]

    def overlap_stack(kerr, delta, a_scale):
        out = np.empty_like(stack)
        for ai, alpha in enumerate(alphas):
            out[ai] = coherent_overlap_p0(
                a_scale * alpha,
                phi,
                tau_s,
                kerr_hz=kerr,
                detuning_hz=delta,
                phase_sign=int(p.phase_sign),
                t1_s=t1_s,
            )
        return out

    def project(kerr, delta, a_scale):
        """Solve (background, contrast) analytically at fixed nonlinear parameters."""
        basis = overlap_stack(kerr, delta, a_scale)[finite]
        design = np.column_stack([np.ones_like(basis), basis])
        try:
            coef = np.linalg.lstsq(design, flat_data, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None, None, np.inf
        cost = float(np.sum((design @ coef - flat_data) ** 2))
        return float(coef[1]), float(coef[0]), cost

    def residuals(theta):
        kerr, delta, a_scale, contrast, background = theta
        return (background + contrast * overlap_stack(kerr, delta, a_scale))[finite] - flat_data

    # The alpha scale is bounded at three times the deviation the gate tolerates:
    # we know the displacement calibration to far better than a factor of two, and
    # saying so keeps the solver out of the degenerate valley.  A displacement that
    # really is far off runs into the bound and trips the alpha-scale gate, which is
    # the intended outcome rather than a silently rescaled K.
    scale_bound = max(3.0 * p.max_alpha_scale_dev, 0.15)
    lo = [-p.max_abs_kerr_hz, -1e7, 1.0 - scale_bound, -np.inf, -np.inf]
    hi = [p.max_abs_kerr_hz, 1e7, 1.0 + scale_bound, np.inf, np.inf]

    # -- Coarse 1-D scan in K ------------------------------------------------
    if np.isfinite(k_guess) and abs(k_guess) >= p.min_abs_kerr_hz:
        k_grid = k_guess * np.linspace(0.4, 2.0, 33)
    else:
        # No usable guess: sweep both signs over the plausible decades.
        magnitudes = np.logspace(
            np.log10(max(p.min_abs_kerr_hz, 1.0)), np.log10(p.max_abs_kerr_hz), 24
        )
        k_grid = np.concatenate([-magnitudes[::-1], magnitudes])
    k_grid = k_grid[(k_grid >= lo[0]) & (k_grid <= hi[0])]
    if k_grid.size == 0:
        return None, None, np.nan, False

    scanned = [(project(float(k), delta_guess, 1.0)[2], float(k)) for k in k_grid]
    best_cost, k_start = min(scanned)
    if not np.isfinite(best_cost):
        return None, None, np.nan, False
    contrast0, background0, _ = project(k_start, delta_guess, 1.0)

    # -- Refine all five parameters -----------------------------------------
    best = None
    for scale0 in (1.0, 1.0 - 0.5 * scale_bound, 1.0 + 0.5 * scale_bound):
        # Start each run at the degenerate partner of k_start, so no start is
        # unfairly favoured along the K / alpha_scale^2 valley.
        x0 = [k_start / scale0**2, delta_guess, scale0, contrast0, background0]
        x0 = [float(np.clip(v, l, h)) for v, l, h in zip(x0, lo, hi)]
        try:
            res = least_squares(
                residuals,
                x0=x0,
                bounds=(lo, hi),
                x_scale="jac",
                ftol=1e-12,
                xtol=1e-12,
                max_nfev=4000,
            )
        except (ValueError, RuntimeError) as exc:
            logger.debug("global self-Kerr fit failed from scale0=%s: %s", scale0, exc)
            continue
        if res.success and (best is None or res.cost < best.cost):
            best = res
    if best is None:
        return None, None, np.nan, False
    res = best

    n_params = len(res.x)  # K, delta, alpha_scale, contrast, background
    dof = max(int(finite.sum()) - n_params, 1)
    sigma2 = 2.0 * float(res.cost) / dof
    try:
        cov = sigma2 * np.linalg.inv(res.jac.T @ res.jac)
        errors = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        errors = np.full(n_params, np.nan)

    return res.x, errors, float(np.sqrt(sigma2)), True


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, Dict[str, SelfKerrFit]]:
    """Extract the self-Kerr from the (alpha, tau, phase) dataset.

    Returns:
        ``(ds_fit, fit_results)``, where ``ds_fit`` carries the per-(alpha, tau)
        peak-fit arrays the plotting module draws, and ``fit_results`` maps qubit
        name to a :class:`SelfKerrFit`.
    """
    p = node.parameters
    signal_all = ds.state if p.use_state_discrimination else ds.I

    alphas = np.asarray(ds.alpha.values, dtype=float)
    tau_s = np.asarray(ds.wait_time.values, dtype=float) * 1e-9
    phi = np.asarray(ds.phase_rad.values, dtype=float)

    t1_s = node.namespace.get("cavity_t1_s")
    alpha_max = node.namespace.get("displacement_alpha_max")
    disp_k = node.namespace.get("displacement_k")

    shape = (ds.sizes["qubit"], alphas.size, tau_s.size)
    peak_arrays = {
        name: np.full(shape, np.nan)
        for name in ("phi_star", "phi_star_error", "amplitude", "offset", "kappa")
    }
    used = np.zeros(shape, dtype=bool)

    fit_results: Dict[str, SelfKerrFit] = {}

    for qi, q_name in enumerate(ds.qubit.values):
        result = SelfKerrFit(
            mode_name=p.mode_name,
            detuning_programmed_hz=float(p.detuning_hz),
            displacement_alpha_max=alpha_max,
            displacement_k=disp_k,
            cavity_t1_s=t1_s,
            wait_times_ns=[int(t) for t in ds.wait_time.values],
            phase_sign=int(p.phase_sign),
            alphas_fitted=[float(a) for a in alphas],
        )

        signal = np.asarray(
            signal_all.sel(qubit=q_name).transpose("alpha", "wait_time", "phase_rad").values,
            dtype=float,
        )

        # Pass 1 uses every point that has contrast, which is enough to locate K to
        # within a factor; pass 2 then restricts each line to the window where the
        # straight-line approximation is good for *that* K.  Two passes is enough:
        # the window depends on K only through 1/|K|, so a 20% error in the first
        # estimate moves the boundary by 20% and the second estimate is already
        # inside its own window.
        def fit_all(tau_max_s):
            out = []
            for ai, alpha in enumerate(alphas):
                out.append(_fit_one_alpha(float(alpha), phi, tau_s, signal[ai], p, tau_max_s))
            return out

        rough = fit_all(None)
        rough_ok = [ln for ln, _ in rough if ln.success]
        tau_max_s = None
        if len(rough_ok) >= 2:
            _, k_rough, _, _, _ = _weighted_line_fit(
                np.array([ln.alpha**2 for ln in rough_ok]),
                np.array([ln.rotation_rate_hz for ln in rough_ok]),
                np.array([ln.rotation_rate_error_hz for ln in rough_ok]),
            )
            if np.isfinite(k_rough) and abs(k_rough) > 0:
                tau_max_s = p.max_kerr_phase_rad / (2 * np.pi * abs(k_rough))

        fitted = fit_all(tau_max_s) if tau_max_s is not None else rough
        if tau_max_s is not None:
            result.linear_window_tau_max_ns = float(tau_max_s * 1e9)
            # If the tighter window starved the fit, the looser one is still the
            # better answer available -- say so rather than reporting nothing.
            if sum(1 for ln, _ in fitted if ln.success) < p.min_alphas_for_kerr <= len(rough_ok):
                fitted = rough
                result.linear_window_tau_max_ns = None
                result.curvature_window_applied = False
            else:
                result.curvature_window_applied = True

        lines: List[AlphaLineFit] = []
        for ai, alpha in enumerate(alphas):
            line, peaks = fitted[ai]
            lines.append(line)
            # fit_used marks the points that actually entered the line fit, which is
            # narrower than "had contrast": the curvature and unwrap windows cut it
            # further. The plot draws these filled and the rest hollow, so it has to
            # be the final selection or the figure overstates what was used.
            tau_used = set(line.tau_used_ns)
            for ti, pk in enumerate(peaks):
                peak_arrays["phi_star"][qi, ai, ti] = pk.phi_star
                peak_arrays["phi_star_error"][qi, ai, ti] = pk.phi_star_error
                peak_arrays["amplitude"][qi, ai, ti] = pk.amplitude
                peak_arrays["offset"][qi, ai, ti] = pk.offset
                peak_arrays["kappa"][qi, ai, ti] = pk.kappa
                used[qi, ai, ti] = int(round(tau_s[ti] * 1e9)) in tau_used

        result.per_alpha = [vars(line).copy() for line in lines]
        contrasts = peak_arrays["amplitude"][qi]
        if np.isfinite(contrasts).any():
            result.contrast_max = float(np.nanmax(np.abs(contrasts)))
        used_contrasts = [c for line in lines for c in line.contrast_used]
        if used_contrasts:
            result.contrast_min_used = float(min(used_contrasts))

        ok = [line for line in lines if line.success]
        if len(ok) < p.min_alphas_for_kerr:
            result.failure_reason = (
                f"only {len(ok)} of {len(lines)} alphas gave a usable phi*(tau) line "
                f"(need {p.min_alphas_for_kerr}); "
                + "; ".join(f"alpha={ln.alpha:g}: {ln.failure_reason}" for ln in lines if not ln.success)
            )
            fit_results[q_name] = result
            continue

        # -- f(alpha) = delta + K alpha^2 -----------------------------------
        a2 = np.array([line.alpha**2 for line in ok])
        f_hz = np.array([line.rotation_rate_hz for line in ok])
        f_err = np.array([line.rotation_rate_error_hz for line in ok])
        delta, kerr, delta_err, kerr_err, kerr_rms = _weighted_line_fit(a2, f_hz, f_err)

        result.self_kerr_hz = kerr
        result.self_kerr_error_hz = kerr_err
        result.detuning_hz = delta
        result.detuning_error_hz = delta_err
        result.kerr_fit_residual_rms_hz = kerr_rms
        if np.isfinite(kerr) and np.isfinite(kerr_err) and kerr_err > 0:
            result.kerr_snr = float(abs(kerr) / kerr_err)

        # -- Global cross-check ---------------------------------------------
        k_guess = kerr if np.isfinite(kerr) else -420.0
        d_guess = delta if np.isfinite(delta) else float(p.detuning_hz)
        theta, errors, g_rms, g_ok = _global_fit(
            alphas, phi, tau_s, signal, p, k_guess, d_guess, t1_s
        )
        if g_ok:
            result.self_kerr_hz_global = float(theta[0])
            result.self_kerr_error_hz_global = float(errors[0])
            result.detuning_hz_global = float(theta[1])
            result.alpha_scale = float(theta[2])
            result.alpha_scale_error = float(errors[2])
            result.global_residual_rms = g_rms
            result.global_success = True

        fit_results[q_name] = _apply_gates(result, p)

    dims = ("qubit", "alpha", "wait_time")
    ds_fit = ds.assign(
        {
            **{f"fit_{name}": (dims, arr) for name, arr in peak_arrays.items()},
            "fit_used": (dims, used),
        }
    )
    return ds_fit, fit_results


def _apply_gates(result: SelfKerrFit, p) -> SelfKerrFit:
    """Decide whether this K may be written to the state, and say why not."""
    reasons: List[str] = []
    kerr = result.self_kerr_hz

    if not np.isfinite(kerr):
        reasons.append("the f-vs-|alpha|^2 fit did not produce a finite K")
    else:
        if not (p.min_abs_kerr_hz <= abs(kerr) <= p.max_abs_kerr_hz):
            reasons.append(
                f"|K| = {abs(kerr):.1f} Hz is outside the plausible window "
                f"[{p.min_abs_kerr_hz:g}, {p.max_abs_kerr_hz:g}] Hz"
            )
        if np.isfinite(result.kerr_snr) and result.kerr_snr < 3.0:
            reasons.append(f"K is only {result.kerr_snr:.1f} sigma from zero")

    # Sign reference: a programmed detuning must come back with its own sign.
    if result.detuning_programmed_hz != 0.0:
        tol = p.detuning_tolerance_hz or max(200.0, 0.1 * abs(result.detuning_programmed_hz))
        if not np.isfinite(result.detuning_hz):
            reasons.append("no finite delta, so the programmed detuning could not validate the sign")
        else:
            mismatch = abs(result.detuning_hz - result.detuning_programmed_hz)
            if np.sign(result.detuning_hz) == -np.sign(result.detuning_programmed_hz) and abs(
                abs(result.detuning_hz) - abs(result.detuning_programmed_hz)
            ) <= tol:
                result.sign_inverted = True
                reasons.append(
                    f"delta came back as {result.detuning_hz:+.0f} Hz against a programmed "
                    f"{result.detuning_programmed_hz:+.0f} Hz -- the magnitude matches but the "
                    f"sign is inverted, so set phase_sign = {-result.phase_sign} and re-run"
                )
            elif mismatch > tol:
                reasons.append(
                    f"delta = {result.detuning_hz:+.0f} Hz does not match the programmed "
                    f"{result.detuning_programmed_hz:+.0f} Hz within {tol:.0f} Hz"
                )

    # Global cross-check.
    if not result.global_success:
        reasons.append("the global fit did not converge, so K has no cross-check")
    else:
        if np.isfinite(result.alpha_scale):
            dev = abs(result.alpha_scale - 1.0)
            if dev > p.max_alpha_scale_dev:
                reasons.append(
                    f"the fitted alpha scale is {result.alpha_scale:.3f}, {100 * dev:.1f}% from 1 "
                    f"(limit {100 * p.max_alpha_scale_dev:.0f}%) -- check the displacement calibration"
                )
        combined = np.hypot(result.self_kerr_error_hz, result.self_kerr_error_hz_global)
        if np.isfinite(combined) and combined > 0 and np.isfinite(result.self_kerr_hz_global):
            difference = abs(kerr - result.self_kerr_hz_global)
            result.agreement_sigma = float(difference / combined)
            # Either test passing is enough: the sigma test is the sensitive one when
            # the statistics are poor, the relative one keeps a sub-percent
            # statistical error from rejecting data over a known few-percent
            # systematic the covariance cannot see.
            within_sigma = result.agreement_sigma <= p.agreement_n_sigma
            within_rel = difference <= p.agreement_rel_tol * abs(kerr)
            if not (within_sigma or within_rel):
                reasons.append(
                    f"linear K = {kerr:.1f} Hz and global K = {result.self_kerr_hz_global:.1f} Hz "
                    f"differ by {result.agreement_sigma:.1f} sigma and "
                    f"{100 * difference / abs(kerr):.1f}% (limits {p.agreement_n_sigma:g} sigma "
                    f"or {100 * p.agreement_rel_tol:.0f}%)"
                )

    result.success = not reasons
    result.failure_reason = None if result.success else "; ".join(reasons)
    return result


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def log_fitted_results(fit_results: Dict[str, SelfKerrFit], log_callable=None) -> None:
    """Report the fit, per qubit, in a form that is readable in the node log."""
    if log_callable is None:
        log_callable = logger.info

    for q_name, res in fit_results.items():
        if isinstance(res, dict):
            res = SelfKerrFit(**res)

        log_callable(f"[{q_name}] cavity self-Kerr on '{res.mode_name}':")
        log_callable(
            f"    K      = {res.self_kerr_hz:+.1f} +/- {res.self_kerr_error_hz:.1f} Hz "
            f"(linear route, {res.kerr_snr:.1f} sigma)"
        )
        log_callable(
            f"    delta  = {res.detuning_hz:+.0f} +/- {res.detuning_error_hz:.0f} Hz "
            f"(programmed {res.detuning_programmed_hz:+.0f} Hz)"
        )
        if res.global_success:
            log_callable(
                f"    global K = {res.self_kerr_hz_global:+.1f} +/- "
                f"{res.self_kerr_error_hz_global:.1f} Hz, delta = {res.detuning_hz_global:+.0f} Hz, "
                f"alpha scale = {res.alpha_scale:.3f} +/- {res.alpha_scale_error:.3f} "
                f"(agreement {res.agreement_sigma:.1f} sigma)"
            )
        else:
            log_callable("    global fit: did not converge")

        for entry in res.per_alpha:
            if entry.get("success"):
                note = ""
                if entry.get("truncated_at_ns"):
                    note = (
                        f", window cut at tau = {entry['truncated_at_ns'] / 1e3:.0f} us "
                        f"(phi* stepping too far to unwrap past it)"
                    )
                log_callable(
                    f"    alpha = {entry['alpha']:.2f}: f = {entry['rotation_rate_hz']:+.1f} +/- "
                    f"{entry['rotation_rate_error_hz']:.1f} Hz from "
                    f"{entry['n_points_used']}/{entry['n_points_total']} tau points "
                    f"(phi* residual {np.degrees(entry['residual_rms_rad']):.1f} deg){note}"
                )
            else:
                log_callable(f"    alpha = {entry['alpha']:.2f}: no line -- {entry['failure_reason']}")

        log_callable(
            f"    contrast: max {res.contrast_max:.3f}, "
            f"lowest used {res.contrast_min_used:.3f} "
            f"(not corrected for transmon thermal population)"
        )
        if res.displacement_alpha_max is not None:
            log_callable(
                f"    alpha axis from displacement_alpha_max = {res.displacement_alpha_max:.4f} "
                f"(displacement_k = {res.displacement_k})"
            )
        if res.success:
            log_callable("    -> gates passed; K will be written to the state")
        else:
            log_callable(f"    -> NOT written: {res.failure_reason}")
