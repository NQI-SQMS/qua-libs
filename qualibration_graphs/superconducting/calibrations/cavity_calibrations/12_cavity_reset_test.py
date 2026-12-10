# %% {Imports}
import matplotlib.pyplot as plt
from dataclasses import asdict

import numpy as np
import xarray as xr

from qm.qua import *
from qm.qua.lib import Cast

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import SidebandTransition
from calibration_utils.shared import (
    _get_cavity_mode,
    _get_pair,
)
from qualibration_libs.parameters import get_qubits
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam
from calibration_utils.cavity_reset_test import (
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
    required_shots,
    resolve_fock_levels,
    resolve_n_rungs,
)
from calibration_utils.cavity_reset_test.parameters import Parameters

_AMP_MAX = 2.0 - 2**-16  # QUA hardware limit for amplitude_scale
_MIN_FLAT_TOP_NS = 16  # QUA minimum play duration: 4 clock cycles

# %% {Node initialisation}
description = """
        CAVITY ACTIVE RESET TEST
Calibrates the sideband cooling time of the active cavity reset: the flat-top
duration the sideband drive must be held on a rung to drain that photon level.

The reset is driven dissipation, not a coherent gate.  Holding the drive on
|g,n⟩ ↔ |f,n−1⟩ mixes the two states, the transmon's f→e decay makes the photon
removal irreversible, and the effective rate saturates at about Γ_fe/2 — so the
duration that matters is of order 2·T1^f per level (hundreds of µs), three orders
of magnitude longer than the coherent π time on the same rung.  That is why
``sideband_cooling_time`` is a separate QuAM field from ``pi_flat_top_length_ns``.

Two acquisition modes:

  test_state='fock'  (default) — PER-RUNG CALIBRATION.
    For every level n = 1 … max_fock_level: prepare Fock |n⟩ via the sideband
    ladder, hold the drive on rung f{n−1}g{n} alone for a swept duration t, then
    probe how much population is left in |n⟩.  Each rung gets its own
    ``sideband_cooling_time``.  This matters because both active-reset routines
    walk the ladder n = fock_n … 1 and look the duration up per rung; with only
    f0g1 calibrated, every higher rung silently falls back to a π length and does
    not drain.

  test_state='coherent' — END-TO-END VERIFICATION (Appendix E of arXiv:2506.03286).
    Displace the cavity to |α⟩ (α=4 ⇒ n̄=16, a broad Poisson distribution that
    exercises every rung), run the full ladder max_fock_level … 1 with the same t
    on every rung, and probe the vacuum population.  Reports the total reset time
    (n_rungs × t) and writes the shared t to every rung in the ladder.

Sequence (per Fock level, per duration t, per shot):
  1. Pre-reset the cavity (``cavity_pre_reset_type``) and thermalize the qubit.
  2. Prepare the test state — Fock |n⟩ via ``pair.fock_prep_qua``, or D(α).
  3. Hold the sideband drive for flat-top duration t, on rung n only ('fock') or
     on every rung from the top down ('coherent').
  4. Active GEF transmon reset (``final_qubit_reset``), so the probe starts from
     |g⟩ rather than from the |e⟩/|f⟩ left behind by the cooling cascade.
  5. Probe the residual population (``probe_method``) and measure the qubit ge.

Probes:
  'selective_fock'   (default) — narrow-band ``selective_x180`` at the
      photon-number-resolved qubit frequency of the probed level.  P(e) reads that
      level's population directly, so a photon that moved elsewhere in the ladder
      cannot masquerade as a success.  Needs |chi| comfortably above the pulse
      bandwidth.
  'inverse_sideband' — replay the rung π then an ef π, so a surviving photon maps
      |g,n⟩ → |f,n−1⟩ → |e,n−1⟩.  Needs no selective pulse, but folds the sideband
      π infidelity into the result and is blind to population that left the rung.

P(0), the probability that the drained level is empty, rises from ≈0 to ≈1 with t.
The reported t_target is the shortest duration at which P(0) reaches ``target_P0``
*and stays there* (a single noisy point on the rising edge is rejected), with the
0.95 / 0.99 / 0.995 crossings always logged for comparison.

Set ``measure_passive_reference`` to also acquire a timing-matched arm with the
sideband amplitude scaled to zero, which separates driven dissipation from plain
cavity decay and yields the speed-up factor.

Runtime scales as num_shots × n_levels × n_durations × (2 if passive reference) ×
shot time, and shot time is dominated by t itself.  Trimming
reset_duration_end_in_ns is the cheapest way to shorten a multi-level run.

Prerequisites:
  - Calibrated fNgN1 sideband operations (RF_frequency, pi_flat_top_length_ns) on
    every rung being swept — nodes 06 / 06b.
  - Calibrated EF_x180.
  - Calibrated selective_x180 (probe_method='selective_fock').
  - Calibrated readout_GEF and gef_centers (final_qubit_reset=True) — 1Q node 15.
  - Calibrated displacement_alpha_max (test_state='coherent') — node 02.

QuAM state update: saves the per-rung crossing to
  ``pair.transitions["f{n-1}g{n}"].sideband_cooling_time`` [ns].
"""

node = QualibrationNode[Parameters, Quam](
    name="12_cavity_reset_test",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.max_fock_level = 4          # calibrate f0g1 … f3g4
    # node.parameters.reset_duration_end_in_ns = 1_000_000
    # node.parameters.target_P0 = 0.95            # if 0.995 is out of reach
    # node.parameters.measure_passive_reference = True
    # node.parameters.test_state = "coherent"     # end-to-end, needs max_fock_level set
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    n_avg = node.parameters.num_shots
    params = node.parameters

    # Build reset duration array in ns, then convert to clock cycles (÷4).
    # The sweep is played with for_each_, which takes an arbitrary value list, so the
    # spacing is a free choice — nothing downstream assumes a uniform grid.
    t_start = params.reset_duration_start_in_ns
    t_end = params.reset_duration_end_in_ns
    t_step = params.reset_duration_step_in_ns
    if params.reset_duration_spacing == "log":
        # The curve is a saturating exponential whose time constant is not known to
        # better than a decade before the measurement, so geometric spacing buys
        # resolution on the rise and reach into the tail for the same point count.
        if t_start < _MIN_FLAT_TOP_NS:
            raise ValueError(
                f"reset_duration_start_in_ns={t_start} is below the {_MIN_FLAT_TOP_NS} ns "
                f"minimum play duration; a log sweep cannot start at 0."
            )
        raw = np.geomspace(float(t_start), float(t_end), int(params.num_reset_durations))
    else:
        raw = np.arange(t_start, t_end + 1, t_step, dtype=float)
    # Ensure multiples of 4 (QUA clock cycle requirement).  np.unique also sorts and
    # drops the duplicates that rounding creates at the dense end of a log sweep —
    # the buffer size is taken from this array, so the collapse stays consistent.
    reset_durations_ns = np.unique((np.asarray(raw) // 4).astype(int) * 4)
    n_short = int(np.count_nonzero(reset_durations_ns < _MIN_FLAT_TOP_NS))
    if n_short:
        reset_durations_ns = reset_durations_ns[reset_durations_ns >= _MIN_FLAT_TOP_NS]
        node.log(
            f"dropped {n_short} swept duration(s) below the {_MIN_FLAT_TOP_NS} ns minimum "
            f"play duration."
        )
    if reset_durations_ns.size == 0:
        raise ValueError(
            "The reset duration sweep is empty. Check reset_duration_start/end/step_in_ns."
        )
    n_requested = len(np.atleast_1d(raw))
    if reset_durations_ns.size < n_requested:
        node.log(
            f"reset duration sweep: {n_requested} requested → {reset_durations_ns.size} "
            f"distinct points after rounding to 4 ns "
            f"({reset_durations_ns[0]} … {reset_durations_ns[-1]} ns, "
            f"{params.reset_duration_spacing} spacing)."
        )
    # delay_repeats emits each hold as N back-to-back square segments, so the swept
    # value stays the PER-SEGMENT duration (small constants, short play durations)
    # while the physical hold is N x that.  Everything downstream -- the sweep axis,
    # the fit, and the sideband_cooling_time written to the state -- must see the
    # TOTAL, so scale reset_durations_ns here and leave _clk per-segment.
    delay_repeats = max(int(params.delay_repeats), 1)
    reset_durations_clk = reset_durations_ns // 4  # clock cycles, PER SEGMENT
    reset_durations_ns = (reset_durations_ns * delay_repeats).astype(int)  # TOTAL hold
    if delay_repeats > 1:
        node.log(
            f"delay_repeats={delay_repeats}: each hold is {delay_repeats} x "
            f"{reset_durations_clk[0] * 4} … {reset_durations_clk[-1] * 4} ns per segment, "
            f"so the sweep spans {reset_durations_ns[0]} … {reset_durations_ns[-1]} ns total."
        )
    node.namespace["delay_repeats"] = delay_repeats
    node.namespace["reset_durations_ns"] = reset_durations_ns
    node.namespace["reset_durations_clk"] = reset_durations_clk

    cavity_mode = _get_cavity_mode(node)
    pair = _get_pair(node)

    sideband_drive = None
    chi_hz = 0.0
    if pair is not None:
        sideband_drive = getattr(pair, "sideband_drive", None)
        chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0
    if sideband_drive is None:
        raise ValueError(
            "No sideband_drive found in the CavityTransmonPair. "
            "Run the fNgN1 sideband calibration nodes (06 / 06b) first."
        )
    node.namespace["sideband_drive"] = sideband_drive

    # ---- Sweep geometry -------------------------------------------------------
    if params.max_fock_level < 1:
        raise ValueError(f"max_fock_level must be >= 1; got {params.max_fock_level}")

    fock_levels = resolve_fock_levels(params)
    n_rungs = resolve_n_rungs(params)
    is_ladder = params.test_state == "coherent"
    # Rungs the reset drive touches, top-down, as in the reference protocol.
    ladder_rungs = (
        list(range(params.max_fock_level - 1, -1, -1)) if is_ladder else None
    )
    node.namespace["fock_levels"] = fock_levels
    node.namespace["n_rungs_per_shot"] = n_rungs

    # ---- Prerequisite checks --------------------------------------------------
    # Every rung that gets prepared, driven or probed needs its sideband calibration;
    # failing here with the rung named beats a confusing QUA build error later.
    required_rungs = sorted(
        set(ladder_rungs) if is_ladder else {lvl - 1 for lvl in fock_levels}
    )
    missing = []
    for k in required_rungs:
        tr = pair.transitions.get(f"f{k}g{k+1}")
        if tr is None or tr.RF_frequency is None or not tr.pi_flat_top_length_ns:
            missing.append(f"f{k}g{k+1}")
    if missing:
        raise ValueError(
            f"Sideband rungs {', '.join(missing)} lack a calibrated RF_frequency or "
            f"pi_flat_top_length_ns, which this node needs to prepare, drive and probe "
            f"them. Run nodes 06 / 06b for those rungs, or lower max_fock_level."
        )

    probe_method = params.probe_method
    if is_ladder and probe_method != "selective_fock":
        # The probed level is vacuum; the inverse sideband cannot address it.
        node.log(
            "test_state='coherent' probes the vacuum population, which the inverse "
            "sideband cannot address — forcing probe_method='selective_fock'."
        )
        probe_method = "selective_fock"
    node.namespace["probe_method"] = probe_method

    for qubit in qubits:
        if probe_method == "selective_fock" and "selective_x180" not in qubit.xy.operations:
            raise ValueError(
                f"{qubit.name}: probe_method='selective_fock' needs a calibrated "
                "'selective_x180' operation on qubit.xy. Calibrate it, or set "
                "probe_method='inverse_sideband'."
            )
        if params.final_qubit_reset and not getattr(qubit.resonator, "gef_centers", None):
            node.log(
                f"WARNING {qubit.name}: final_qubit_reset=True but "
                "qubit.resonator.gef_centers is unset — run 1Q node 15 (GEF IQ blobs), "
                "or set final_qubit_reset=False."
            )

    # Selectivity sanity check: the selective pulse must resolve the chi spacing.
    if probe_method == "selective_fock" and chi_hz:
        sel_len_ns = float(qubits[0].xy.operations["selective_x180"].length)
        sel_sigma_ns = float(
            getattr(qubits[0].xy.operations["selective_x180"], "sigma", sel_len_ns / 5.0)
        )
        # Gaussian FWHM in frequency: 2*sqrt(2 ln2) / (2 pi sigma_t).
        fwhm_hz = 2.0 * np.sqrt(2.0 * np.log(2.0)) / (2.0 * np.pi * sel_sigma_ns * 1e-9)
        node.log(
            f"Selective probe: selective_x180 sigma={sel_sigma_ns:.0f} ns "
            f"→ FWHM≈{fwhm_hz * 1e-3:.0f} kHz vs |chi|={abs(chi_hz) * 1e-3:.0f} kHz "
            f"(ratio {abs(chi_hz) / fwhm_hz:.1f})"
        )
        if abs(chi_hz) < 2.0 * fwhm_hz:
            node.log(
                "WARNING the selective pulse bandwidth is not small compared with chi; "
                "the probe will pick up neighbouring photon-number peaks and P(0) will "
                "read low. Lengthen selective_x180 or use "
                "probe_method='inverse_sideband'."
            )

    # Statistical reach of the requested target.
    needed = required_shots(params.target_P0)
    if n_avg < needed:
        node.log(
            f"WARNING num_shots={n_avg} cannot resolve target_P0={params.target_P0:g}: "
            f"the binomial 1-sigma on P(0) is "
            f"{np.sqrt(params.target_P0 * (1 - params.target_P0) / n_avg):.4f} versus a "
            f"residual of {1 - params.target_P0:.4f}. Use num_shots >= {needed}, or "
            f"relax target_P0."
        )

    # ---- Readout threshold ----------------------------------------------------
    displaced_threshold = None
    if params.use_state_discrimination and params.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None) if pair is not None else None
        if _t is not None:
            displaced_threshold = float(_t)

    # ---- Coherent test state --------------------------------------------------
    amplitude_scale = None
    if is_ladder:
        alpha_max = getattr(pair, "displacement_alpha_max", None)
        if alpha_max is None:
            raise ValueError(
                "test_state='coherent' needs pair.displacement_alpha_max. "
                "Run node 02 (displacement calibration) first."
            )
        amplitude_scale = params.displacement_alpha / float(alpha_max)
        if abs(amplitude_scale) > _AMP_MAX:
            raise ValueError(
                f"displacement_alpha={params.displacement_alpha} / "
                f"alpha_max={alpha_max} = {amplitude_scale:.4f} exceeds the QUA "
                f"hardware limit ±{_AMP_MAX:.6f}. Reduce displacement_alpha."
            )
        node.log(
            f"Coherent test state: alpha={params.displacement_alpha} "
            f"(nbar={params.displacement_alpha ** 2:.1f}), "
            f"amplitude_scale={amplitude_scale:.4f}, ladder depth={n_rungs} rungs"
        )
    node.namespace["amplitude_scale"] = amplitude_scale

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "fock_level": xr.DataArray(
            np.array(fock_levels, dtype=int),
            attrs={"long_name": "Fock level drained"},
        ),
        "reset_duration": xr.DataArray(
            reset_durations_ns,
            attrs={"long_name": "reset flat-top duration", "units": "ns"},
        ),
    }

    # ---- Barrier elements -----------------------------------------------------
    # Every element this node actually drives, and nothing else.  A bare align()
    # synchronises *every* element in the config — here 19, of which 13 are the
    # alice_n* / alice_sb_n* SNAP elements this node never plays on.  The reset
    # drive's flat top is a QUA variable, so the compiler cannot resolve the
    # alignment at build time and has to emit it across all of them at runtime;
    # that is what pushed a 5 kB program past the 60 s add_to_queue deadline.
    # Naming the four real elements keeps the barrier semantics the stages below
    # depend on — in particular the cavity's thermalization wait, which lands on
    # cavity_mode_drive alone — at a fraction of the compile cost.
    sync_elements = [
        *(q.xy.name for q in qubits),
        *(q.resonator.name for q in qubits),
        sideband_drive.name,
        cavity_mode.cavity_mode_drive.name,
    ]
    node.namespace["sync_elements"] = sync_elements

    # ---- QUA sequence helpers -------------------------------------------------
    # Each emits QUA statements for one stage; they are plain Python closures so the
    # driven and passive arms share exactly one definition of the sequence.
    def _target_if(k: int) -> int:
        """Sideband drive IF for rung f{k}g{k+1}."""
        sb_rf = pair.get_transition_rf(k)
        return int(sideband_drive.intermediate_frequency) + int(
            sb_rf - float(sideband_drive.RF_frequency)
        )

    def _pi_clk(k: int):
        """Calibrated π flat-top [clock cycles] for rung f{k}g{k+1}."""
        return pair.resolve_flat_top_clk(k, override_ns=params.sideband_pulse_duration_ns)

    def _pre_reset(qubit):
        kwargs = dict(
            sideband_drive=sideband_drive,
            qubit_thermalization_time=qubit.thermalization_time,
            fock_n=params.cavity_active_cooling_fock_n,
            sideband_pulse_duration_ns=params.sideband_pulse_duration_ns,
            chi_hz=chi_hz,
            pair=pair,
            qubit=qubit,
            max_attempts=params.cavity_active_cooling_n_repeats,
        )
        if params.cavity_pre_reset_type in ("sideband_cooling_gef", "active_sideband_v2"):
            kwargs.update(n_repeats=params.cavity_active_cooling_n_repeats)
        cavity_mode.reset(
            params.cavity_pre_reset_type,
            params.simulate,
            log_callable=node.log,
            **kwargs,
        )
        qubit.xy.wait(qubit.thermalization_time // 4)
        # Full barrier over every element this node drives.  A thermal cavity reset
        # queues its wait on the CAVITY's own channels, which the partial aligns
        # further down do not name — so without this the sequence proceeds after the
        # qubit's 0.85 ms and the cavity never gets its ~100 ms.  Any photon that
        # survived the previous shot is then still ~92% there when the next test
        # state is prepared.  sync_elements includes cavity_mode_drive for exactly
        # that reason; it must never be narrowed to the qubit/sideband trio.
        align(*sync_elements)

    def _prepare_test_state(qubit, level: int):
        align(qubit.xy.name, sideband_drive.name, qubit.resonator.name)
        if is_ladder:
            align(*sync_elements)
            cavity_mode.cavity_mode_drive.play(
                "displacement", amplitude_scale=amplitude_scale
            )
            align(*sync_elements)
        else:
            # ge π → ef π → f{j}g{j+1} π for j = 0 … level-1, leaving the qubit in |g⟩.
            pair.fock_prep_qua(level, qubit)
        align(qubit.xy.name, sideband_drive.name, qubit.resonator.name)

    def _drive_reset(level: int, t, amp):
        """Hold the sideband drive for flat-top duration delay_repeats x t.

        ``t`` is a QUA variable carrying the PER-SEGMENT duration; the repeat is a
        Python-level unroll inside one strict_timing block, so the ramps are played
        once and the hold stays a single continuous envelope.
        """
        rungs = ladder_rungs if is_ladder else [level - 1]
        for k in rungs:
            sideband_drive.update_frequency(_target_if(k))
            pair.play_sideband_flattop(
                flat_top_duration_clk=t,
                amplitude_scale=amp,
                flat_top_repeats=delay_repeats,
            )

    def _reset_qubit_before_probe(qubit):
        els = (qubit.xy.name, qubit.resonator.name, sideband_drive.name)
        align(*els)
        if params.final_qubit_reset:
            # The f→e→g cascade that carries the reset, plus drive-induced heating,
            # leaves the transmon excited; the probe needs it in |g⟩.
            qubit.reset_qubit_active_gef()
        else:
            qubit.xy.wait(qubit.thermalization_time // 4)
        align(*els)

    def _probe(qubit, level: int):
        qubit_IF = int(qubit.xy.intermediate_frequency)
        if probe_method == "selective_fock":
            # Narrow-band π at the photon-number-resolved frequency of the probed
            # level: |e⟩ iff that level is still occupied (vacuum, for a ladder run).
            probe_level = 0 if is_ladder else level
            qubit.xy.update_frequency(pair.ge_if_at_fock(qubit, probe_level))
            qubit.xy.play("selective_x180")
            qubit.xy.update_frequency(qubit_IF)
        else:
            # Inverse sideband: |g,n⟩ → |f,n−1⟩ → |e,n−1⟩ if the photon survived.
            k = level - 1
            sideband_drive.update_frequency(_target_if(k))
            pair.play_sideband_flattop(flat_top_duration_clk=_pi_clk(k))
            align(sideband_drive.name, qubit.xy.name)
            qubit.xy.update_frequency(pair.ef_if_at_fock(qubit, k))
            qubit.xy.play("EF_x180")
            qubit.xy.update_frequency(qubit_IF)
        align(qubit.xy.name, qubit.resonator.name)

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        t = declare(int)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        use_state = params.use_state_discrimination
        if use_state:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        passive = params.measure_passive_reference
        if passive:
            Ip = [declare(fixed) for _ in range(num_qubits)]
            Qp = [declare(fixed) for _ in range(num_qubits)]
            Ip_st = [declare_stream() for _ in range(num_qubits)]
            Qp_st = [declare_stream() for _ in range(num_qubits)]
            if use_state:
                statep = [declare(int) for _ in range(num_qubits)]
                statep_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                # Fock level is a Python loop: the Fock-prep ladder and the rung
                # frequencies are resolved at build time.  Saves therefore run
                # level-major / duration-minor, which is what the buffering below
                # assumes.
                for level in fock_levels:
                    with for_each_(t, reset_durations_clk.tolist()):
                        # --- Driven arm ---------------------------------------
                        for i, qubit in multiplexed_qubits.items():
                            _pre_reset(qubit)
                            _prepare_test_state(qubit, level)
                            _drive_reset(level, t, params.reset_amplitude_scale)
                            _reset_qubit_before_probe(qubit)
                            _probe(qubit, level)
                            qubit.readout_state(
                                state[i] if use_state else None,
                                I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                                state_st=state_st[i] if use_state else None,
                                threshold=displaced_threshold,
                            )
                        align(*sync_elements)

                        # --- Passive reference arm ----------------------------
                        # Identical instruction stream and duration, drive amplitude
                        # scaled to zero: the difference is the driven dissipation.
                        if passive:
                            for i, qubit in multiplexed_qubits.items():
                                _pre_reset(qubit)
                                _prepare_test_state(qubit, level)
                                _drive_reset(level, t, 0.0)
                                _reset_qubit_before_probe(qubit)
                                _probe(qubit, level)
                                qubit.readout_state(
                                    statep[i] if use_state else None,
                                    I=Ip[i], Q=Qp[i], I_st=Ip_st[i], Q_st=Qp_st[i],
                                    state_st=statep_st[i] if use_state else None,
                                    threshold=displaced_threshold,
                                )
                            align(*sync_elements)

                        # Leave the sideband drive on its nominal IF between points.
                        sideband_drive.update_frequency(
                            int(sideband_drive.intermediate_frequency)
                        )

        with stream_processing():
            n_st.save("n")
            n_dur = len(reset_durations_ns)
            n_lev = len(fock_levels)
            for i in range(num_qubits):
                # buffer(inner).buffer(outer) → shape (fock_level, reset_duration)
                I_st[i].buffer(n_dur).buffer(n_lev).average().save(f"I{i + 1}")
                Q_st[i].buffer(n_dur).buffer(n_lev).average().save(f"Q{i + 1}")
                if use_state:
                    state_st[i].buffer(n_dur).buffer(n_lev).average().save(f"state{i + 1}")
                if passive:
                    # Named Ip/Qp/statep so XarrayDataFetcher groups them into the
                    # dataset variables 'Ip', 'Qp', 'statep'.
                    Ip_st[i].buffer(n_dur).buffer(n_lev).average().save(f"Ip{i + 1}")
                    Qp_st[i].buffer(n_dur).buffer(n_lev).average().save(f"Qp{i + 1}")
                    if use_state:
                        statep_st[i].buffer(n_dur).buffer(n_lev).average().save(
                            f"statep{i + 1}"
                        )


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher["n"],
                node.parameters.num_shots,
                start_time=data_fetcher.t_start,
            )
        node.log(job.execution_report())
    node.results["ds_raw"] = dataset


# %% {Load_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    # The confusion-matrix correction is applied inside process_raw_dataset; applying
    # it here as well would invert the matrix twice and overshoot the correction.
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_raw"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        q_name: ("successful" if res["success"] else "failed")
        for q_name, res in node.results["fit_results"].items()
    }


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    pair = _get_pair(node)
    if pair is None:
        node.log("No CavityTransmonPair found for this mode; skipping QuAM update.")
        return

    is_ladder = node.parameters.test_state == "coherent"

    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            for key in sorted(res["levels"], key=lambda s: int(s)):
                lvl = res["levels"][key]
                t_ns = lvl["t_target_ns"]
                if not np.isfinite(t_ns):
                    node.log(
                        f"[{q_name}] level {lvl['fock_level']} never reached "
                        f"P(0) >= {res['target_P0']:g} "
                        f"(best {lvl['P0_max']:.4f}); leaving its "
                        "sideband_cooling_time untouched."
                    )
                    continue

                # Round to nearest 4 ns (QUA clock cycle requirement)
                cooling_time_ns = int(round(t_ns / 4)) * 4

                # A ladder run shares one duration across every rung it drove, so
                # that is the calibrated operating point for all of them.  A per-rung
                # run writes only the rung it isolated.
                if is_ladder:
                    rung_keys = [
                        f"f{k}g{k+1}" for k in range(int(lvl["fock_level"]))
                    ]
                else:
                    rung_keys = [lvl["transition"]]

                for rung in rung_keys:
                    if rung not in pair.transitions:
                        pair.transitions[rung] = SidebandTransition()
                    pair.transitions[rung].sideband_cooling_time = cooling_time_ns

                node.log(
                    f"[{q_name}] sideband_cooling_time set to {cooling_time_ns} ns "
                    f"({cooling_time_ns * 1e-3:.1f} µs) on "
                    f"{', '.join(rung_keys)}"
                )


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_raw_data_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        fit_results=node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        target_P0=node.parameters.target_P0,
        log_x=node.parameters.reset_duration_spacing == "log",
    )
    plt.show()
    node.results["figures"] = {"cavity_reset_test": fig}


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
