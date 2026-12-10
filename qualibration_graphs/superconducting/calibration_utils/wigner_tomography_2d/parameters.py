# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import List, Literal, Optional

from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    mode_name: str = "alice"
    """Which cavity mode to probe ('alice' or 'bob')."""

    num_shots: int = 400
    """Number of averages per probe point."""

    n_fock_cutoff: int = 4
    """Hilbert-space truncation N_ph used for state reconstruction.
    The density matrix will be (N_ph × N_ph). Set to the highest
    relevant photon number + a few extra levels."""

    n_probe_points: Optional[int] = None
    """Number of optimised probe displacements (default: N_ph² + 30)."""

    probe_displacements_path: Optional[str] = None
    """Path to a pre-computed .npz file produced by a previous run.
    If the file exists the optimisation is skipped and the stored
    displacements are loaded (must have been computed for the same
    n_fock_cutoff). If None or the file does not exist, the
    optimisation runs and the result is saved there (or to a default
    location inside the node results directory). Copy the path from
    node.results['probe_displacements_path'] after the first run to
    reuse on subsequent runs."""

    fock_prep_method: Literal["sideband", "snap_displacement"] = "sideband"
    """Fock state preparation method.

    'sideband': ladder of f{j}g{j+1} sideband pi-pulses
      (requires calibrated sideband transitions in QuAM).

    'snap_displacement': sequential Displacement–SNAP protocol
      (requires snap_displacement_photons to be set, and a
       'selective_x180' operation on the qubit xy element)."""

    target_fock_level: int = 0
    """Cavity Fock state |n⟩ to prepare before tomography.
    0 → vacuum; requires increasing sideband calibrations for n > 1."""

    snap_displacement_photons: Optional[List[float]] = None
    """[snap_displacement only] Displacement amplitudes in photon units
    for each step of the D-SNAP sequence:
      [α₀, α₁, …, αₙ]   (length = target_fock_level + 1)

    The sequence applied is:
      D(α₀) → SNAP|0⟩ → D(α₁) → SNAP|1⟩ → … → D(αₙ)

    Obtain these values from prior D-SNAP calibration or from
    published optimal values for your system."""

    parity_time_ns: Optional[int] = None
    """Parity measurement wait time [ns], rounded to nearest 4 ns.
    If None, computed from chi_hz: t = 1 / (4 · |chi_hz|).
    Prefer setting this directly from node 28 results."""

    chi_hz: Optional[float] = None
    """Per-photon dispersive shift [Hz]. Used to compute parity_time_ns
    when parity_time_ns is None. Falls back to pair.chi from QuAM
    when also None."""

    use_state_discrimination: bool = True
    """True → use qubit threshold for 0/1 classification.
    False → use raw I quadrature (not recommended for Wigner tomography)."""
    use_displaced_threshold: bool = False
    """When True and use_state_discrimination is True, use pair.ge_iq_threshold_displaced
    instead of the vacuum readout threshold (calibrated by node 26j)."""

    use_confusion_matrix_correction: bool = False
    """Apply ge readout confusion matrix correction to averaged
    excitation probabilities before computing parity."""

    use_contrast_rescaling: bool = True
    """Rescale the reconstructed parity by cavity_transmon_pairs[...].parity_contrast
    (calibrated by node 08_parity_time_measurement at the same parity_time_ns) to
    compensate for ancilla decoherence and finite measurement bandwidth during the
    parity Ramsey (arXiv:2503.10623, Sec. S8 A). Falls back to a no-op (contrast=1.0,
    logged as a warning) when pair.parity_contrast is unset — e.g. node 08 has not
    been (re)run for the currently resolved parity_time_ns."""

    use_post_selection: bool = False
    """Add a herald readout right after Fock-state preparation (before the probe
    displacement) and discard shots where the ancilla is not in |g> — mitigates
    corruption of the prepared cavity state from ancilla leakage during preparation
    (arXiv:2503.10623, Sec. VI). This is opt-in because it adds one extra
    measurement + resonator depletion wait per shot per probe point. When True, the
    herald result is streamed per-shot into ds_raw so post-selection can be
    re-applied/undone in post-processing without re-running hardware. When False,
    no herald data is collected at all (raw state/parity arrays are still always
    saved regardless of this flag)."""

    herald_discrimination: Literal["ge", "gef"] = "ge"
    """[use_post_selection only] 'ge': simple ge-threshold check (default, no extra
    prerequisites). 'gef': 3-state g/e/f discrimination via qubit.readout_state_gef,
    also catching |f> leakage — requires node 15 (qubit_gef_thresholds) calibration."""

    readout_pulse_name: str = "readout"
    """Name of the resonator readout operation used for every measurement in this
    node (the herald readout and the final parity readout)."""

    wigner_range: float = 0.0
    """Half-range of the Wigner function plot in photon units.
    0 → auto-scaled from sqrt(N_ph) + 1.5."""

    n_grid: int = 101
    """Grid resolution for the reconstructed Wigner function heatmap."""

    cavity_reset_type: Literal[
        "thermal",
        "sideband_cooling",
        "sideband_cooling_gef",
        "sideband_feedforward",
        # deprecated spellings, kept so saved runs still load
        "active_sideband",
        "active_sideband_v2",
    ] = "thermal"
    """How to reset the cavity between shots.
    'thermal'           - wait thermalization_time_factor × T1.
    'active_sideband'   - cascade sideband pi-pulses to actively remove photons.
    'active_sideband_v2'- long SB pulse then N×(GEF reset → f0g1 π → GEF reset) per Fock level."""

    fock_prep_protocol: Literal["sfo", "sfp", "sfp_pf"] = "sfo"
    """Fock state preparation protocol (applies only when fock_prep_method='sideband'):

    'sfo'     — plain sideband ladder, no mid-sequence correction (default, existing
                behaviour).  No extra calibration required beyond sideband bringup.

    'sfp'     — Sideband Fock Preparation with Feedforward: after each sideband step,
                measure the qubit and retry if the transfer failed.  Requires node 37
                (qubit_gef_thresholds) to calibrate 3-state IQ thresholds first.

    'sfp_pf'  — SFP + Parity Filter: after the SFP ladder, a real-time parity Ramsey
                verifies the prepared Fock parity; the program retries up to
                pf_max_retries times before accepting the shot.  Requires node 37.
    """

    sfp_ff_repeat: int = 1
    """[sfp / sfp_pf] Consecutive successful feedforward measurements required at each
    sideband step before advancing.  1 = a single success suffices; increase to 2–3
    for higher confidence at the cost of longer preparation time."""

    sfp_max_retries: int = 20
    """[sfp / sfp_pf] Hard cutoff on feedforward attempts per sideband step.
    If this many GEF measurements pass without achieving ff_repeat consecutive
    successes, the loop exits and preparation continues to the next step.
    Prevents the program from blocking indefinitely when readout or sideband
    calibration is imperfect.  Default 20 is ~10× the expected number of
    retries for a well-calibrated system."""

    pf_max_retries: int = 30
    """[sfp_pf only] Maximum parity-filter retry attempts per shot.  If the loop
    exhausts this count without passing, the shot proceeds with an improperly prepared
    state, contributing as noise.  Increase for high-Fock targets where fidelity is
    lower and more retries are expected."""

    use_per_step_parity_correction: bool = False
    """[fock_prep_method='sideband' only] After every individual f{j}g{j+1} sideband
    step, run a parity Ramsey check (expected parity of Fock |j+1>) and, on mismatch,
    force the qubit to |f> (EF_x180 if measured |e>; x180+EF_x180 if measured |g>)
    and replay that step's sideband pi-pulse once — see
    CavityTransmonPair.fock_prep_qua_pc. This corrects a wrong-parity step in real
    time at each step of the ladder, rather than only checking once at the end of
    the whole chain and restarting it (as 'sfp_pf' does). Only valid with
    fock_prep_protocol='sfo' (the default); create_qua_program raises ValueError
    if combined with 'sfp' or 'sfp_pf', since those are different per-step/
    whole-chain correction strategies at the same granularity. Default False
    preserves the current 'sfo'/'sfp' behaviour and saved-data format exactly."""

    reset_type: Optional[Literal["thermal", "active", "active_gef"]] = None
    """Transmon reset between shots. ``None`` (default) lets the node choose from
    ``fock_prep_protocol``: "active_gef" for 'sfp'/'sfp_pf', whose sideband prep can
    strand the transmon in |f>, and "thermal" for 'sfo', which cannot. Set a value to
    override that policy."""

    use_active_gef_qubit_reset: Optional[bool] = None
    """DEPRECATED -- use ``reset_type`` instead; this is kept so saved runs still load.

    It predates ``reset_type`` gaining the ``"active_gef"`` value and does exactly the
    same thing (``qubit.reset("active_gef")`` dispatches to the very method this flag
    called), so the two were redundant and this one silently won.

    ``None`` (default) defers to ``reset_type``. ``True`` forces "active_gef" and
    ``False`` forces "thermal", both overriding ``reset_type`` and logging that they did.
    """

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
    """Override sideband pulse flat-top duration [ns] for active cavity reset.
    When None, uses the calibrated pi_flat_top_length_ns from pair.transitions."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass
