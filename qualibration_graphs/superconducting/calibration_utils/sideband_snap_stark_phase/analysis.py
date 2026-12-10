# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Analysis for the sideband SNAP parasitic Stark phase calibration.

A sideband SNAP layer on rung k is two back-to-back pi-pulses on the f{k}g{k+1}
transition, the second one's drive phase advanced so that the closed loop
|g,k+1> -> |f,k> -> |g,k+1> writes exp(i theta) on Fock |k+1> and returns the
transmon to |g>.  Because the rung spacing on this sample is only -0.882 MHz,
that tone also drives the *neighbouring* rung off-resonantly and AC-Stark-shifts
it, leaving a parasitic phase on a level the layer never meant to touch.

This module turns the two interleaved Ramsey fringes into that phase.

Method
------
Each (configuration, variant) pair gives a fringe in the swept decode phase.
The fringe is exactly one period over a full turn by construction, so instead of
a general oscillation fit we solve the *linear* least-squares problem

    y = a + A cos(phi) + B sin(phi)

which is exact (no initial guess, no convergence failure) and yields an analytic
covariance.  Writing it as ``a + (V/2) cos(phi - psi)``:

    V   = 2 sqrt(A^2 + B^2)        fringe contrast
    psi = atan2(B, A)              fringe phase

The parasitic phase is then ``(psi_test - psi_ref) / n_rep``, wrapped to
(-pi, pi].  The reference branch has identical timing to the test branch, so the
deterministic ``2 pi f t`` rotation of the sideband tones and the cavity
self-Kerr phase are common to both and cancel in the difference -- what survives
is the AC-Stark phase alone.

Sign convention
---------------
Phases follow ``|m> -> exp(i phi_m) |m>`` with ``phi_0 = 0``, in radians.
Whether the fit returns +phi or -phi depends on the swept-phase direction and on
how the layer's frame rotation maps onto the drive phase, which cannot be settled
from the code alone.  Configuration C settles it: it programs a known theta on
the level the layer *does* address, so it must return +theta.  If it returns
-theta, set ``fit_phase_sign = -1``.  :func:`fit_raw_data` detects that case and
says so explicitly instead of merely reporting a failure.

Note that fitting P(e) rather than P(g) shifts *both* fringes by pi and so leaves
``psi_test - psi_ref`` untouched; only configuration C's absolute sign depends on
that choice, which is exactly what ``fit_phase_sign`` absorbs.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.shared import apply_confusion_matrix_correction, _get_pair_components


# ---------------------------------------------------------------------------
# Configuration table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StarkPhaseConfig:
    """One of the three measurement configurations A / B / C.

    Attributes:
        name:            "A", "B" or "C".
        prep_fock:       Cavity Fock level m of the prepared superposition
                         ``(|0> + |m>)/sqrt(2)``.
        layer_k:         Transition index k of the layer under test, i.e. the layer
                         is played on ``f{k}g{k+1}``.  This is the QuAM
                         ``fock_level`` convention: k=0 is f0g1 ("rung 1"), k=1 is
                         f1g2 ("rung 2").
        receiving_level: Fock level whose phase the fringe measures.  Always equal
                         to ``prep_fock``, since |0> is the phase reference.
        addressed:       True when ``receiving_level`` is the level the layer
                         addresses (``layer_k + 1``), i.e. the measured phase is
                         the programmed theta rather than a parasitic phase.
        label:           Short human-readable description for logs and plots.
    """

    name: str
    prep_fock: int
    layer_k: int
    receiving_level: int
    addressed: bool
    label: str

    @property
    def transition_key(self) -> str:
        return f"f{self.layer_k}g{self.layer_k + 1}"


#: ``layer_k`` is the QuAM fock_level index, one less than the brief's "rung":
#: rung 1 = f0g1 = layer_k 0, rung 2 = f1g2 = layer_k 1.
CONFIGURATIONS: Dict[str, StarkPhaseConfig] = {
    "A": StarkPhaseConfig(
        name="A",
        prep_fock=2,
        layer_k=0,
        receiving_level=2,
        addressed=False,
        label="s12: phase on |2> from an f0g1 layer",
    ),
    "B": StarkPhaseConfig(
        name="B",
        prep_fock=1,
        layer_k=1,
        receiving_level=1,
        addressed=False,
        label="s21: phase on |1> from an f1g2 layer",
    ),
    "C": StarkPhaseConfig(
        name="C",
        prep_fock=1,
        layer_k=0,
        receiving_level=1,
        addressed=True,
        label="validity check: programmed theta on |1> from an f0g1 layer",
    ),
    # --- rungs 1 and 2 -----------------------------------------------------
    # The same geometry one and two rungs up.  Transition f{k}g{k+1} addresses
    # Fock level k+1, so a layer on it is "addressed" when the prepared
    # superposition is (|0> + |k+1>)/sqrt2 and "parasitic" when the prepared
    # level is a neighbour the layer never meant to touch.
    #
    # These need the ladder calibrated as far as the level they prepare:
    #   D, F  ->  Fock 2  (f0g1, f1g2)
    #   E, G  ->  Fock 3  (f0g1, f1g2, f2g3)
    # and a selective SNAP element for every level below the prepared one.
    "D": StarkPhaseConfig(
        name="D",
        prep_fock=2,
        layer_k=1,
        receiving_level=2,
        addressed=True,
        label="validity check: programmed theta on |2> from an f1g2 layer",
    ),
    "E": StarkPhaseConfig(
        name="E",
        prep_fock=3,
        layer_k=1,
        receiving_level=3,
        addressed=False,
        label="s23: phase on |3> from an f1g2 layer",
    ),
    "F": StarkPhaseConfig(
        name="F",
        prep_fock=2,
        layer_k=2,
        receiving_level=2,
        addressed=False,
        label="s32: phase on |2> from an f2g3 layer",
    ),
    "G": StarkPhaseConfig(
        name="G",
        prep_fock=3,
        layer_k=2,
        receiving_level=3,
        addressed=True,
        label="validity check: programmed theta on |3> from an f2g3 layer",
    ),
}

#: The variant axis: index 0 plays the layer, index 1 is the timing-matched silent
#: reference.  Kept as an explicit constant because the QUA program, the dataset
#: coordinate and the analysis all have to agree on the order.
VARIANTS = ("test", "reference")

#: Fraction of pi the total fringe shift may reach before the division by n_rep is
#: declared unsafe.  See :attr:`StarkPhaseFit.aliased`.
ALIAS_MARGIN = 0.9


def resolve_configs(names) -> list:
    """Return the :class:`StarkPhaseConfig` objects for *names*, C first if present.

    Configuration C is the validity check, so it is always measured before A and
    B regardless of the order it was requested in.
    """
    unknown = [n for n in names if n not in CONFIGURATIONS]
    if unknown:
        raise ValueError(f"Unknown configuration(s) {unknown}; expected a subset of {list(CONFIGURATIONS)}")
    if not names:
        raise ValueError("At least one configuration must be requested.")
    # Addressed (validity) configurations first, so a parasitic measurement is
    # never read before the knob that validates its sign.  Alphabetical within
    # each group, which reproduces the original C, A, B order.
    ordered = sorted(set(names), key=lambda n: (not CONFIGURATIONS[n].addressed, n))
    return [CONFIGURATIONS[n] for n in ordered]


def theta_for(cfg: StarkPhaseConfig, theta_rad: float) -> float:
    """Return the programmed layer phase [rad] for *cfg*.

    An *addressed* configuration programs the user-supplied theta on the level
    the layer actually addresses -- that is the whole point of it, and the only
    way to validate the sign and the phase knob.  A *parasitic* configuration
    always uses pi, the layer a D-SNAP step actually plays.
    """
    return float(theta_rad) if cfg.addressed else float(np.pi)


# ---------------------------------------------------------------------------
# Fit results
# ---------------------------------------------------------------------------


@dataclass
class FringeFit:
    """Single-fringe fit of ``y = offset + (contrast/2) cos(phi - psi)``."""

    offset: float
    contrast: float
    contrast_error: float
    psi: float
    psi_error: float
    residual_rms: float
    success: bool


@dataclass
class StarkPhaseFit:
    """Per-configuration result: the phase one SNAP layer leaves on a Fock level."""

    configuration: str
    """"A", "B" or "C"."""
    label: str
    transition_key: str
    """Sideband transition the layer was played on, e.g. "f0g1"."""
    layer_k: int
    """Transition index k of the layer (QuAM fock_level convention: 0 = f0g1)."""
    receiving_level: int
    """Fock level whose phase was measured."""
    addressed: bool
    """True when the measured level is the one the layer addresses (configuration C)."""
    theta_programmed: float
    """Programmed layer phase [rad]."""
    phase_rad: float
    """Measured per-layer phase [rad] on ``receiving_level``, wrapped to (-pi, pi]."""
    phase_error_rad: float
    """1-sigma uncertainty on ``phase_rad`` [rad]."""
    contrast: float
    """The smaller of the two fringe contrasts (the limiting one)."""
    contrast_test: float
    contrast_reference: float
    n_rep: int
    delta_psi_rad: float = np.nan
    """The raw fringe shift ``psi_test - psi_ref`` [rad], wrapped to (-pi, pi].
    This is the total shift from all ``n_rep`` layers, before dividing."""
    fit_test: dict = field(default_factory=dict)
    fit_reference: dict = field(default_factory=dict)
    aliased: bool = False
    """True when the total shift sits close enough to the +/-pi wrap boundary that
    the division by ``n_rep`` is unsafe.

    The fringe only ever determines the total shift *modulo* a full turn, so true
    aliasing cannot be detected from the data -- a shift of ``delta_psi`` and one
    of ``delta_psi + 2 pi`` give identical fringes, and they divide to per-layer
    phases differing by ``2 pi / n_rep``.  What can be detected is proximity to
    the boundary: when ``|delta_psi| > ALIAS_MARGIN x pi`` with ``n_rep > 1``, the
    amplification has been pushed too far and ``n_rep`` should be reduced."""
    sign_inverted: bool = False
    """Configuration C only: True when the result matches -theta rather than +theta."""
    success: bool = False
    """True when every sanity gate passed and the result may be written to the state."""
    failure_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Fringe fitting
# ---------------------------------------------------------------------------


def wrap_to_pi(x):
    """Wrap an angle [rad] to (-pi, pi]."""
    wrapped = -np.mod(-np.asarray(x, dtype=float) + np.pi, 2 * np.pi) + np.pi
    return wrapped if np.ndim(x) else float(wrapped)


def fit_fringe(phi: np.ndarray, y: np.ndarray) -> FringeFit:
    """Fit one fringe to ``offset + (contrast/2) cos(phi - psi)`` by linear least squares.

    The design matrix is ``[1, cos(phi), sin(phi)]``, so the fit is exact and the
    parameter covariance is analytic.  ``psi`` and ``contrast`` are derived from
    the linear coefficients, and their uncertainties propagated through that
    derivation.

    Args:
        phi: Swept decode phase [rad], one full turn.
        y:   Measured signal at each phase (population or I quadrature).

    Returns:
        A :class:`FringeFit`.  ``success`` is False when the input contains
        non-finite values, there are too few points, or the fit is degenerate.
    """
    phi = np.asarray(phi, dtype=float)
    y = np.asarray(y, dtype=float)

    bad = FringeFit(
        offset=np.nan,
        contrast=np.nan,
        contrast_error=np.nan,
        psi=np.nan,
        psi_error=np.nan,
        residual_rms=np.nan,
        success=False,
    )

    finite = np.isfinite(phi) & np.isfinite(y)
    if finite.sum() < 4:
        return bad
    phi, y = phi[finite], y[finite]

    design = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])
    try:
        normal = design.T @ design
        coef = np.linalg.solve(normal, design.T @ y)
        normal_inv = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return bad

    resid = y - design @ coef
    dof = max(len(phi) - 3, 1)
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * normal_inv

    offset, a_cos, b_sin = (float(c) for c in coef)
    radius = float(np.hypot(a_cos, b_sin))
    if not np.isfinite(radius) or radius <= 0:
        return bad

    # contrast = 2 R, so d(2R)/dA = 2A/R and d(2R)/dB = 2B/R.
    grad_contrast = np.array([0.0, 2 * a_cos / radius, 2 * b_sin / radius])
    # psi = atan2(B, A), so dpsi/dA = -B/R^2 and dpsi/dB = A/R^2.
    grad_psi = np.array([0.0, -b_sin / radius**2, a_cos / radius**2])

    return FringeFit(
        offset=offset,
        contrast=2 * radius,
        contrast_error=float(np.sqrt(max(grad_contrast @ cov @ grad_contrast, 0.0))),
        psi=float(np.arctan2(b_sin, a_cos)),
        psi_error=float(np.sqrt(max(grad_psi @ cov @ grad_psi, 0.0))),
        residual_rms=float(np.sqrt(sigma2)),
        success=True,
    )


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    elif node.parameters.use_confusion_matrix_correction:
        ds = apply_confusion_matrix_correction(ds, node.namespace["qubits"])
    return ds


def fit_raw_data(
    ds: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, Dict[str, StarkPhaseFit]]]:
    """Fit both fringes of every configuration and extract the per-layer phases.

    Returns:
        ``(ds_fit, fit_results)`` where ``fit_results`` maps qubit name to a dict
        of configuration name -> :class:`StarkPhaseFit`.
    """
    p = node.parameters
    configs = resolve_configs(p.configurations)
    signal = ds.state if p.use_state_discrimination else ds.I
    phi = np.asarray(ds.phase_rad.values, dtype=float)
    n_rep = int(p.n_rep)

    fit_results: Dict[str, Dict[str, StarkPhaseFit]] = {}
    # Arrays mirrored into ds_fit so the plotting module can draw the fitted curves.
    dims = ("qubit", "config", "variant")
    shape = (ds.sizes["qubit"], len(configs), len(VARIANTS))
    curve_params = {name: np.full(shape, np.nan) for name in ("offset", "contrast", "psi")}

    for qi, q_name in enumerate(ds.qubit.values):
        per_config: Dict[str, StarkPhaseFit] = {}

        for ci, cfg in enumerate(configs):
            theta = theta_for(cfg, p.theta_rad)
            fits = {}
            for vi, variant in enumerate(VARIANTS):
                y = signal.sel(qubit=q_name, config=cfg.name, variant=variant).values
                fits[variant] = fit_fringe(phi, y)
                curve_params["offset"][qi, ci, vi] = fits[variant].offset
                curve_params["contrast"][qi, ci, vi] = fits[variant].contrast
                curve_params["psi"][qi, ci, vi] = fits[variant].psi

            per_config[cfg.name] = _combine(cfg, theta, fits, n_rep, p)

        # Configuration C gates A and B when it was measured in this same run.
        gate = per_config.get("C")
        if gate is not None and not gate.success:
            for name, res in per_config.items():
                if name == "C" or not res.success:
                    continue
                res.success = False
                res.failure_reason = (
                    f"configuration C did not validate the sign/phase knob "
                    f"({gate.failure_reason}); not trusting A/B"
                )
        fit_results[q_name] = per_config

    ds_fit = ds.assign(
        {f"fit_{name}": (dims, arr) for name, arr in curve_params.items()}
    )
    ds_fit = ds_fit.assign_coords(config=[c.name for c in configs])
    return ds_fit, fit_results


def _combine(
    cfg: StarkPhaseConfig,
    theta: float,
    fits: Dict[str, FringeFit],
    n_rep: int,
    p,
) -> StarkPhaseFit:
    """Turn a test/reference fringe pair into a per-layer phase, and gate it."""
    test, ref = fits["test"], fits["reference"]

    delta_psi = wrap_to_pi(test.psi - ref.psi) if (test.success and ref.success) else np.nan
    phase = wrap_to_pi(int(p.fit_phase_sign) * delta_psi / n_rep)
    phase_error = float(np.hypot(test.psi_error, ref.psi_error) / n_rep)
    contrast = float(min(test.contrast, ref.contrast))

    res = StarkPhaseFit(
        configuration=cfg.name,
        label=cfg.label,
        transition_key=cfg.transition_key,
        layer_k=cfg.layer_k,
        receiving_level=cfg.receiving_level,
        addressed=cfg.addressed,
        theta_programmed=theta,
        phase_rad=float(phase),
        phase_error_rad=phase_error,
        contrast=contrast,
        contrast_test=float(test.contrast),
        contrast_reference=float(ref.contrast),
        n_rep=n_rep,
        delta_psi_rad=float(delta_psi),
        fit_test=vars(test).copy(),
        fit_reference=vars(ref).copy(),
        # Dividing the wrapped total shift by n_rep is only safe while that shift
        # stays clear of the +/-pi wrap boundary.  See StarkPhaseFit.aliased.
        aliased=bool(
            n_rep > 1 and np.isfinite(delta_psi) and abs(delta_psi) > ALIAS_MARGIN * np.pi
        ),
    )

    # -- sanity gate ----------------------------------------------------------
    if not (test.success and ref.success):
        res.failure_reason = "one or both fringe fits failed"
        return res
    if not np.isfinite(phase):
        res.failure_reason = "extracted phase is not finite"
        return res
    if contrast < float(p.min_contrast):
        res.failure_reason = (
            f"fringe contrast {contrast:.3f} below min_contrast {p.min_contrast:.3f} "
            "- suspect state preparation or sideband phase coherence"
        )
        return res
    if phase_error > float(p.max_phase_error_rad):
        res.failure_reason = (
            f"phase uncertainty {phase_error:.3f} rad above "
            f"max_phase_error_rad {p.max_phase_error_rad:.3f} rad"
        )
        return res
    if res.aliased:
        res.failure_reason = (
            f"total fringe shift {delta_psi:+.3f} rad is within "
            f"{(1 - ALIAS_MARGIN) * 180:.0f} deg of the +/-pi wrap boundary, so "
            f"dividing by n_rep = {n_rep} is ambiguous by "
            f"{np.degrees(2 * np.pi / n_rep):.1f} deg - reduce n_rep"
        )
        return res

    if cfg.addressed:
        # Configuration C: the measured phase must be the programmed theta.
        off_by = abs(wrap_to_pi(phase - theta))
        if off_by > float(p.theta_tolerance_rad):
            inverted = abs(wrap_to_pi(phase + theta)) <= float(p.theta_tolerance_rad)
            res.sign_inverted = inverted
            if inverted:
                res.failure_reason = (
                    f"returned {np.degrees(phase):+.1f} deg instead of "
                    f"{np.degrees(theta):+.1f} deg - the sign is inverted. "
                    f"Set fit_phase_sign = {-int(p.fit_phase_sign)} and re-run; "
                    "do not trust A/B until C returns +theta."
                )
            else:
                res.failure_reason = (
                    f"returned {np.degrees(phase):+.1f} deg, off the programmed "
                    f"{np.degrees(theta):+.1f} deg by {np.degrees(off_by):.1f} deg "
                    f"(tolerance {np.degrees(p.theta_tolerance_rad):.1f} deg)"
                )
            return res

    res.success = True
    return res


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def log_fitted_results(fit_results: Dict, log_callable=None):
    """Log one block per qubit, one line per configuration."""
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info

    for q_name, per_config in fit_results.items():
        lines = [f"Results for qubit {q_name}:"]
        for name, res in per_config.items():
            if isinstance(res, dict):
                res = StarkPhaseFit(**res)
            status = "SUCCESS" if res.success else "FAIL"
            kind = "theta (addressed)" if res.addressed else "parasitic"
            lines.append(
                f"\t[{name}] {status} {res.label}\n"
                f"\t\t{kind} phase on |{res.receiving_level}> from a "
                f"{res.transition_key} layer (theta = {np.degrees(res.theta_programmed):.1f} deg, "
                f"n_rep = {res.n_rep}):\n"
                f"\t\t{np.degrees(res.phase_rad):+.2f} +/- "
                f"{np.degrees(res.phase_error_rad):.2f} deg "
                f"({res.phase_rad:+.4f} +/- {res.phase_error_rad:.4f} rad)\n"
                f"\t\ttotal fringe shift: {np.degrees(res.delta_psi_rad):+.2f} deg "
                f"over {res.n_rep} layer(s)\n"
                f"\t\tcontrast: test {res.contrast_test:.3f} / "
                f"reference {res.contrast_reference:.3f}"
            )
            if res.failure_reason:
                lines.append(f"\t\t-> {res.failure_reason}")
        log_callable("\n".join(lines))
