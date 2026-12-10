# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Shared sequence machinery for the Q-switch cavity reset nodes (28, 29, 30).

The three Q-switch nodes sweep three different axes of the *same* experiment:

    28  pump frequency      (duration and amplitude fixed)
    29  pump amplitude      (frequency and duration fixed)
    30  pump duration       (frequency and amplitude fixed)

Everything around the swept axis — the pre-reset, the Fock or coherent test state, the
pump envelope, the resonator settle, the probe — is identical, and a drift between the
three would show up as a calibration that does not reproduce rather than as an error.
So the sequence lives here once and each node supplies only its sweep.

Physics, in one paragraph.  The Q-switch pump turns on a beam-splitter coupling
``g_bs (a† b + a b†)`` between the storage mode ``a`` and the readout resonator ``b``,
whose linewidth ``kappa`` is some four orders of magnitude larger.  In the overdamped
limit ``g_bs << kappa`` the storage mode adiabatically inherits the resonator's loss at
the rate

    Gamma_qs = 4 g_bs^2 / kappa,

so the cavity's Q is *switched* down for as long as the pump is on, and the photons leave
through the resonator's output line.  Two consequences shape all three nodes:

* ``Gamma_qs`` is **quadratic in the pump amplitude**, which is why node 29 fits
  ``P0(A) = 1 - exp(-k A^2 t)`` rather than something linear, and why the conversion line
  Stark-pulls with power — the frequency and amplitude calibrations are coupled and node
  28 is worth re-running at the operating amplitude.
* The drain is **exponential in time** and **state-agnostic**: one pulse empties an
  arbitrary photon distribution, and the duration does not grow with the highest occupied
  level the way a sideband-cooling cascade does.

The one trap this module exists to enforce: the pump dumps the photons *into the
resonator*, so a readout that starts before the resonator has rung down measures the dump
and not the cavity.  :func:`make_sequence_helpers` always inserts the settle wait.
"""
import numpy as np

from qm.qua import align

from quam_config.instrument_limits import instrument_limits

#: QUA hardware ceiling on ``amplitude_scale``.
AMP_MAX = 2.0 - 2**-16

#: Pump operations created by ``quam_builder...pulses.add_q_switch_pulses``.
Q_SWITCH_OPS = ("q_switch_ramp_up", "q_switch_square", "q_switch_ramp_down")


def max_amplitude_scale(q_switch_drive) -> float:
    """Return the largest ``amplitude_scale`` the pump channel can actually play.

    Two ceilings apply and the smaller wins: the QUA ``amplitude_scale`` limit of
    :data:`AMP_MAX`, and the converter's own output ceiling divided by the amplitude
    stored on ``q_switch_square`` (0.5 V on an OPX+/LF-FEM IQ pair, normalised 1.0 on an
    MW-FEM, from :func:`quam_config.instrument_limits.instrument_limits`).

    A sweep that runs past this returns clipped waveforms, which look exactly like the
    rate saturating — the failure mode node 29 is otherwise designed to detect.
    """
    stored = float(q_switch_drive.operations["q_switch_square"].amplitude)
    if stored <= 0:
        return AMP_MAX
    ceiling = instrument_limits(q_switch_drive).max_wf_amplitude
    return float(min(AMP_MAX, ceiling / stored))


def resolve_q_switch_context(node, pair, cavity_mode, qubits):
    """Validate the Q-switch prerequisites and return the shared sequence context.

    Raises on anything that would otherwise surface as an opaque QUA build error, and
    logs a warning for anything that merely degrades the measurement.  Called from each
    node's ``create_qua_program`` action before the program is built.

    Returns:
        dict with keys ``pair``, ``cavity_mode``, ``q_switch_drive``, ``chi_hz``,
        ``probe_method``, ``displaced_threshold``, ``amplitude_scale``,
        ``max_amplitude_scale`` and ``is_coherent`` — consumed by
        :func:`make_sequence_helpers`.
    """
    params = node.parameters

    if pair is None:
        raise ValueError(
            f"No CavityTransmonPair found for mode '{params.mode_name}'. The Q-switch "
            f"pump and its calibration live on the pair."
        )

    q_switch_drive = getattr(pair, "q_switch_drive", None)
    if q_switch_drive is None:
        raise ValueError(
            f"No q_switch_drive on pair {pair.name}. Add a 'q_switch' line to the wiring "
            f"(CavityConnectivity.add_cavity_q_switch_lines) and re-run build_quam."
        )
    missing_ops = [op for op in Q_SWITCH_OPS if op not in q_switch_drive.operations]
    if missing_ops:
        raise KeyError(
            f"{q_switch_drive.name} is missing the Q-switch operations "
            f"{', '.join(missing_ops)}. Run "
            f"quam_builder.builder.superconducting.pulses.add_q_switch_pulses(pair)."
        )

    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0

    # ---- Test state -------------------------------------------------------------
    is_coherent = params.test_state == "coherent"
    amplitude_scale = None
    if is_coherent:
        alpha_max = getattr(pair, "displacement_alpha_max", None)
        if alpha_max is None:
            raise ValueError(
                "test_state='coherent' needs pair.displacement_alpha_max. Run node 02 "
                "(displacement calibration) first."
            )
        amplitude_scale = params.displacement_alpha / float(alpha_max)
        if abs(amplitude_scale) > AMP_MAX:
            raise ValueError(
                f"displacement_alpha={params.displacement_alpha} / "
                f"alpha_max={alpha_max} = {amplitude_scale:.4f} exceeds the QUA hardware "
                f"limit +/-{AMP_MAX:.6f}. Reduce displacement_alpha."
            )
        node.log(
            f"Coherent test state: alpha={params.displacement_alpha} "
            f"(nbar={params.displacement_alpha ** 2:.1f}), "
            f"amplitude_scale={amplitude_scale:.4f}"
        )
    else:
        level = int(params.fock_level)
        if level < 1:
            raise ValueError(f"fock_level must be >= 1; got {level}")
        # Fock prep walks rungs 0 .. level-1, and the selective probe needs the rung
        # below the probed level for its Fock-conditioned frequency.
        missing = []
        for k in range(level):
            tr = pair.transitions.get(f"f{k}g{k+1}")
            if tr is None or tr.RF_frequency is None or not tr.pi_flat_top_length_ns:
                missing.append(f"f{k}g{k+1}")
        if missing:
            raise ValueError(
                f"Sideband rungs {', '.join(missing)} lack a calibrated RF_frequency or "
                f"pi_flat_top_length_ns, which preparing Fock |{level}> needs. Run nodes "
                f"06 / 06b for those rungs, or lower fock_level."
            )

    # ---- Probe ------------------------------------------------------------------
    probe_method = params.probe_method
    if is_coherent and probe_method != "selective_fock":
        # The probed level is vacuum; the inverse sideband cannot address it.
        node.log(
            "test_state='coherent' probes the vacuum population, which the inverse "
            "sideband cannot address - forcing probe_method='selective_fock'."
        )
        probe_method = "selective_fock"

    for qubit in qubits:
        if probe_method == "selective_fock" and "selective_x180" not in qubit.xy.operations:
            raise ValueError(
                f"{qubit.name}: probe_method='selective_fock' needs a calibrated "
                f"'selective_x180' operation on qubit.xy. Calibrate it, or set "
                f"probe_method='inverse_sideband'."
            )
        if params.final_qubit_reset and not getattr(qubit.resonator, "gef_centers", None):
            node.log(
                f"WARNING {qubit.name}: final_qubit_reset=True but "
                f"qubit.resonator.gef_centers is unset - run 1Q node 15 (GEF IQ blobs), "
                f"or set final_qubit_reset=False."
            )

    # Selectivity sanity check: the selective pulse must resolve the chi spacing.
    if probe_method == "selective_fock" and chi_hz:
        sel = qubits[0].xy.operations["selective_x180"]
        sel_len_ns = float(sel.length)
        sel_sigma_ns = float(getattr(sel, "sigma", sel_len_ns / 5.0))
        fwhm_hz = 2.0 * np.sqrt(2.0 * np.log(2.0)) / (2.0 * np.pi * sel_sigma_ns * 1e-9)
        node.log(
            f"Selective probe: selective_x180 sigma={sel_sigma_ns:.0f} ns -> "
            f"FWHM~{fwhm_hz * 1e-3:.0f} kHz vs |chi|={abs(chi_hz) * 1e-3:.0f} kHz "
            f"(ratio {abs(chi_hz) / fwhm_hz:.1f})"
        )
        if abs(chi_hz) < 2.0 * fwhm_hz:
            node.log(
                "WARNING the selective pulse bandwidth is not small compared with chi; "
                "the probe will pick up neighbouring photon-number peaks and P(0) will "
                "read low. Lengthen selective_x180 or use "
                "probe_method='inverse_sideband'."
            )

    # ---- Readout threshold ------------------------------------------------------
    displaced_threshold = None
    if params.use_state_discrimination and params.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    # ---- Settle wait ------------------------------------------------------------
    # The pump drains the cavity *into* the readout resonator. Measuring before that has
    # rung down reads the dump, which mimics a failed reset at short durations and a
    # successful one at long durations - i.e. it biases the fitted rate in both
    # directions. Err long: the wait costs ns, a wrong rate costs a recalibration.
    # ``depletion_time`` is by definition the calibrated time for this resonator to empty,
    # so it is the right scale; the pump injects more photons than a readout pulse does,
    # but the ring-down is exponential, so a large multiple buys little and costs a lot --
    # at a typical 40 us depletion time, 10x would put 400 us of dead time in every shot
    # of a sweep that already runs num_shots x n_points.
    settle_ns = params.resonator_settle_time_ns
    if settle_ns is None:
        depletion = getattr(qubits[0].resonator, "depletion_time", None)
        settle_ns = int(depletion) if depletion else 1000
    node.log(
        f"Resonator settle after the pump: {settle_ns} ns "
        f"({'explicit' if params.resonator_settle_time_ns is not None else 'from resonator.depletion_time'}). "
        f"If P(0) comes out nearly independent of the swept axis, raise this first: the "
        f"probe may be reading the dump in the resonator rather than the cavity."
    )

    return {
        "pair": pair,
        "cavity_mode": cavity_mode,
        "q_switch_drive": q_switch_drive,
        "chi_hz": chi_hz,
        "probe_method": probe_method,
        "displaced_threshold": displaced_threshold,
        "amplitude_scale": amplitude_scale,
        "max_amplitude_scale": max_amplitude_scale(q_switch_drive),
        "is_coherent": is_coherent,
        "settle_ns": int(settle_ns),
    }


def make_sequence_helpers(node, ctx):
    """Return the QUA sequence stages shared by nodes 28, 29 and 30.

    Each returned callable emits QUA statements for one stage of a shot.  They are plain
    Python closures, so a node's driven and passive arms share exactly one definition of
    the sequence and cannot diverge.

    Returns:
        dict with callables ``pre_reset(qubit)``, ``prepare_test_state(qubit)``,
        ``drive_q_switch(detuning, duration_clk, amp)``, ``settle(qubit)``,
        ``reset_qubit_before_probe(qubit)`` and ``probe(qubit)``.
    """
    from qm.qua import wait  # local: keeps this module importable without a QUA context

    params = node.parameters
    pair = ctx["pair"]
    cavity_mode = ctx["cavity_mode"]
    q_switch_drive = ctx["q_switch_drive"]
    probe_method = ctx["probe_method"]
    is_coherent = ctx["is_coherent"]
    settle_clk = max(ctx["settle_ns"] // 4, 4)
    level = int(params.fock_level)

    sideband_drive = getattr(pair, "sideband_drive", None)

    def _elements(qubit):
        els = [qubit.xy.name, qubit.resonator.name, q_switch_drive.name]
        if sideband_drive is not None:
            els.append(sideband_drive.name)
        return els

    def pre_reset(qubit):
        """Empty the cavity and thermalize the transmon before the test state."""
        reset_type = params.cavity_pre_reset_type
        if reset_type == "q_switch":
            # Self-referential on a first calibration, which is why 'thermal' is the
            # default; useful once nodes 28-30 have run, to keep the shot short.
            kwargs = dict(pair=pair, qubit=qubit)
        else:
            kwargs = dict(
                sideband_drive=sideband_drive,
                qubit_thermalization_time=qubit.thermalization_time,
                fock_n=params.cavity_active_cooling_fock_n,
                sideband_pulse_duration_ns=params.sideband_pulse_duration_ns,
                chi_hz=ctx["chi_hz"],
                pair=pair,
                qubit=qubit,
            )
            if reset_type == "sideband_cooling_gef":
                kwargs["n_repeats"] = params.cavity_active_cooling_n_repeats
            elif reset_type == "sideband_feedforward":
                # This protocol heralds on a readout and retries, so it takes attempts
                # rather than a blind repeat count, and owns its own qubit reset.
                # sideband_drive, qubit and pair are required: the herald runs on the
                # transmon, and the per-rung frequencies and pi lengths come from pair.
                kwargs = dict(
                    sideband_drive=sideband_drive,
                    qubit=qubit,
                    pair=pair,
                    fock_n=params.cavity_active_cooling_fock_n,
                    max_attempts=params.cavity_active_cooling_n_repeats,
                    qubit_thermalization_time=qubit.thermalization_time,
                    sideband_pulse_duration_ns=params.sideband_pulse_duration_ns,
                    chi_hz=ctx["chi_hz"],
                )
        cavity_mode.reset(
            reset_type,
            params.simulate,
            log_callable=node.log,
            **kwargs,
        )
        qubit.xy.wait(qubit.thermalization_time // 4)

    def prepare_test_state(qubit):
        """Put the cavity in the state the pump has to drain."""
        align(*_elements(qubit))
        if is_coherent:
            align()
            cavity_mode.cavity_mode_drive.play(
                "displacement", amplitude_scale=ctx["amplitude_scale"]
            )
            align()
        else:
            # ge pi -> ef pi -> f{j}g{j+1} pi for j = 0 .. level-1, leaving the qubit |g>.
            pair.fock_prep_qua(level, qubit)
        align(*_elements(qubit))

    def drive_q_switch(detuning=0, duration_clk=None, amp=None):
        """Hold the pump on for ``duration_clk``, detuned by ``detuning`` from the line.

        ``detuning``, ``duration_clk`` and ``amp`` may each be a Python value or a QUA
        variable: whichever one the calling node sweeps, it passes as a QUA variable and
        leaves the other two fixed.
        """
        q_switch_drive.update_frequency(pair.q_switch_target_if() + detuning)
        pair.play_q_switch_flattop(
            flat_top_duration_clk=duration_clk, amplitude_scale=amp
        )

    def settle(qubit):
        """Let the readout resonator ring down after the photon dump."""
        align(*_elements(qubit))
        wait(settle_clk, qubit.resonator.name)
        align(*_elements(qubit))

    def reset_qubit_before_probe(qubit):
        """Optionally re-prepare |g> before probing.

        Unlike sideband cooling, the Q-switch routes nothing through |f>, so the transmon
        should still be in |g> and this defaults off.  A strong pump can still heat it,
        so turn it on if P(0) saturates below the readout floor.
        """
        align(*_elements(qubit))
        if params.final_qubit_reset:
            qubit.reset_qubit_active_gef()
            align(*_elements(qubit))

    def probe(qubit):
        """Map the residual cavity population onto the transmon."""
        qubit_IF = int(qubit.xy.intermediate_frequency)
        if probe_method == "selective_fock":
            # Narrow-band pi at the photon-number-resolved frequency of the probed level:
            # |e> iff that level is still occupied (vacuum, for a coherent-state run).
            probe_level = 0 if is_coherent else level
            qubit.xy.update_frequency(pair.ge_if_at_fock(qubit, probe_level))
            qubit.xy.play("selective_x180")
            qubit.xy.update_frequency(qubit_IF)
        else:
            # Inverse sideband: |g,n> -> |f,n-1> -> |e,n-1> if the photon survived.
            k = level - 1
            sb_rf = pair.get_transition_rf(k)
            sideband_drive.update_frequency(
                int(sideband_drive.intermediate_frequency)
                + int(sb_rf - float(sideband_drive.RF_frequency))
            )
            pair.play_sideband_flattop(
                flat_top_duration_clk=pair.resolve_flat_top_clk(
                    k, override_ns=params.sideband_pulse_duration_ns
                )
            )
            align(sideband_drive.name, qubit.xy.name)
            qubit.xy.update_frequency(pair.ef_if_at_fock(qubit, k))
            qubit.xy.play("EF_x180")
            qubit.xy.update_frequency(qubit_IF)
        align(qubit.xy.name, qubit.resonator.name)

    return {
        "pre_reset": pre_reset,
        "prepare_test_state": prepare_test_state,
        "drive_q_switch": drive_q_switch,
        "settle": settle,
        "reset_qubit_before_probe": reset_qubit_before_probe,
        "probe": probe,
    }


def p0_is_direct(params) -> bool:
    """True when the measured P(e) is *already* the drained probability.

    The sign depends on which level the probe addresses:

    * Fock run — the probe addresses the level being drained, so P(e) is the *surviving*
      population and ``P0 = 1 - P(e)``;
    * coherent run — the probe addresses vacuum, which is the level being *filled*, so
      ``P0 = P(e)`` directly.
    """
    return params.test_state == "coherent"


def required_shots(target_P0: float, resolution_fraction: float = 1.0 / 3.0) -> int:
    """Shots needed to resolve ``1 - target_P0`` to ``resolution_fraction`` of itself.

    From the binomial 1-sigma on an averaged probability,
    ``sigma = sqrt(P0 (1 - P0) / N)``, requiring
    ``sigma <= resolution_fraction * (1 - target_P0)``.
    """
    residual = max(1.0 - float(target_P0), 1e-12)
    sigma_allowed = resolution_fraction * residual
    return int(np.ceil(target_P0 * residual / sigma_allowed**2))


def first_sustained_crossing(x, y, target: float) -> float:
    """Return the first ``x`` at which ``y`` reaches ``target`` and stays there.

    A plain "first index above threshold" is fooled by a single noisy point on the rising
    edge, which would report a reset time well short of the real one and silently
    under-drive every subsequent reset.  This additionally requires the remainder of the
    curve to average at or above the target, so an isolated spike is rejected while
    ordinary scatter around a genuine plateau is not.

    Returns:
        The crossing coordinate, or NaN when no point qualifies.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.size == 0:
        return float("nan")
    for i in np.flatnonzero(y >= target):
        tail = y[i:]
        tail = tail[np.isfinite(tail)]
        if tail.size and float(np.mean(tail)) >= target:
            return float(x[i])
    return float("nan")
