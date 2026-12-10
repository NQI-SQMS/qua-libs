# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters
from calibration_utils.common_parameters import FockPrepFilterParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Cavity mode ('alice' or 'bob') whose CavityTransmonPair is targeted."""
    rung: int = 0
    """Transition index k of the rung under test: layers are played on f{k}g{k+1}.
    QuAM fock_level convention, so k=0 is f0g1."""

    n_layers: int = 2
    """Number of theta = 0 (rotary echo) layers per shot.

    The lobe narrows as 1/N, so more layers mean a sharper answer -- and side
    lobes.  Start at 2 with a wide span, then go to 4 with a narrow one.  An N = 4
    scan over a span meant for N = 2 has been seen to return a centre 220 kHz out
    by locking onto a side lobe, which is why the span default below is tied to
    this value."""

    frequency_center_hz: float = 0.0
    """Centre of the scan [Hz], relative to the STORED SNAP line.

    Leave at 0 after a successful write: a correct centre must re-measure near
    zero on the next pass, and that is the check that the write was right."""
    frequency_span_hz: Optional[float] = None
    """Full width of the scan [Hz] at the reference tone length.  ``None`` picks
    800 kHz for ``n_layers <= 2`` and 300 kHz above, then scales by
    ``DEFAULT_SNAP_LENGTH_NS / snap_length_ns`` because the lobe goes as
    1 / (pulse length)."""
    num_points: int = 41
    """Number of points across the scan."""
    scale_span_with_length: bool = True
    """Apply the 1/length scaling to the span.  Set False to use
    ``frequency_span_hz`` literally."""

    num_shots: int = 200
    """Averages per detuning point."""

    width_tolerance: float = 2.0
    """Sanity gate: the fitted lobe's HWHM must sit within this factor of the
    expected ``226 kHz / n_layers`` (scaled by tone length).  A flat trace fits a
    lobe about three times too wide, so this catches what the depth gate misses."""
    min_ptp_over_residual: float = 2.0
    """Sanity gate: the fitted model's peak-to-peak swing over the residual
    scatter.  Below this there is no lobe, only noise with a confident centre."""
    min_points_across_lobe: float = 4.0
    """Sanity gate: at least this many points must span the fitted lobe's full
    width.  Fewer and the centre is interpolation between two samples."""

    write_min_sigma: float = 3.0
    """Write gate: the correction must be this many sigma from zero.

    A sub-3-sigma rewrite does not improve the stored value, it random-walks it.
    Both this and ``write_floor_hz`` must be satisfied."""
    write_floor_hz: float = 6e3
    """Write gate: corrections smaller than this are treated as noise and not
    written, however tight the error bar."""
    force_write: bool = False
    """Write a correction the significance gate calls noise.  Only with a reason
    you can name -- for instance a deliberate re-centre after a large amplitude
    change."""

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
    cavity_active_cooling_fock_n: Optional[int] = None
    """Fock level targeted by active sideband cavity cooling.  ``None`` uses
    ``rung + 1``."""
    cavity_active_cooling_n_repeats: int = 3
    """(GEF-reset -> f0g1-pi -> GEF-reset) cycles per level for 'sideband_cooling_gef';
    reused as ``max_attempts`` for 'sideband_feedforward'."""
    sideband_pulse_duration_ns: Optional[int] = None
    """Flat-top duration [ns] for the sideband pulses used by active cavity
    cooling.  Unrelated to the layers under test."""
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
    fock_prep_qua for the Fock prefix."""
    strict_timing_layer: bool = True
    """Wrap each layer's two tones in ``strict_timing_()`` so they are played back
    to back.  A scheduling gap adds its own 2 pi f dt phase, which in an echo is
    exactly the thing being measured."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    FockPrepFilterParameters,
    QubitsExperimentNodeParameters,
):
    pass
