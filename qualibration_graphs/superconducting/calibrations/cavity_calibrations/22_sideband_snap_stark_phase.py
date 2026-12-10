# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
import matplotlib.pyplot as plt
from dataclasses import asdict

import numpy as np
import xarray as xr

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_config import Quam
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.sideband_snap_stark_phase import (
    Parameters,
    VARIANTS,
    fit_raw_data,
    log_fitted_results,
    plot_fringes_with_fit,
    process_raw_dataset,
    resolve_configs,
    theta_for,
)
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    SidebandTransition,
)
from calibration_utils.shared import _get_pair_components, resolve_qubit_reset_type

# %% {Node initialisation}
description = """
        SIDEBAND SNAP PARASITIC STARK PHASE

Measures the phases a sideband SNAP layer leaves on the Fock levels it does not
address, so that a later sequence-compile step can correct for them.

A sideband SNAP layer on transition f{k}g{k+1} is two back-to-back pi-pulses on
that rung, the second one's drive phase advanced by (pi - theta).  The closed
loop |g,k+1> -> |f,k> -> |g,k+1> writes exp(i theta) on Fock |k+1> and returns
the transmon to |g>; |0> has no sideband partner and is the phase reference.

The rungs are only the rung spacing apart (f1g2 - f0g1 = -0.882 MHz on this
sample), so the tone on one rung also drives its neighbour off-resonantly and
AC-Stark-shifts it.  The result is a parasitic phase on the untargeted level:

    s12 - phase left on |2> by an f0g1 layer
    s21 - phase left on |1> by an f1g2 layer

These are properties of the pulse (rung, length, amplitude, shape), not of the
sequence they sit in, and they scale roughly as 1 / (pulse length), so they must
be re-measured whenever the sideband pulse changes.  The node therefore records
the pulse settings alongside the phase.

Sequence (per shot, per configuration, per variant, per swept phase):
  1. [Prepare] (|0> + |m>)/sqrt(2) with the transmon back in |g>:
       m = 1:  ge pi/2 -> ef pi -> f0g1 pi
       m = 2:  the above, then selective ge pi on n=1 -> ef pi -> f1g2 pi
     The selective pulse is played on the SNAP element for n=1, whose IF already
     tracks chi and delta_f_focka through live QuAM references.
  2. [Middle] two variants, interleaved point by point:
       test      - the SNAP layer under test, repeated n_rep times
       reference - the identical layer at amplitude_scale = 0, i.e. exactly the
                   same duration with nothing driven
  3. [Decode] the preparation in reverse order, with the phase of the first
     sideband pi-pulse swept over a full turn via a frame rotation that is reset
     immediately afterwards (every rung shares one physical element, so the knob
     would otherwise leak into the later sideband pulses of the m=2 decode).
  4. Read out the transmon with the existing state discrimination.

Each variant gives a fringe in the swept phase, fit to a + (V/2) cos(phi - psi).
The per-layer phase is (psi_test - psi_ref) / n_rep, wrapped to (-pi, pi].

Why the equal timing matters: the sideband tones run at different frequencies, so
the fringe also rotates with elapsed time at a deterministic rate, and the cavity
self-Kerr contributes its own time-dependent phase.  With identical timing both
are common to the two variants and cancel, leaving the AC-Stark phase alone --
which is the quantity that belongs in the state.  The self-Kerr is deliberately
*not* folded into these fields.

Configurations (see calibration_utils/sideband_snap_stark_phase/analysis.py):

  | cfg | prepare   | layer under test        | measures            |
  |-----|-----------|-------------------------|---------------------|
  |  C  | |0>+|1>   | f0g1, theta = theta_rad | must return +theta  |
  |  A  | |0>+|2>   | f0g1, theta = pi        | s12                 |
  |  B  | |0>+|1>   | f1g2, theta = pi        | s21                 |

Configuration C is the validity check and always runs first: it fixes the overall
sign (swept-phase direction and fit convention) and reveals any offset in the
layer's phase knob.  If C does not return +theta the node says so and refuses to
write A and B to the state -- set fit_phase_sign = -1 and re-run.

Which sideband pulse the layer is built from is chosen by `pulse_variant`:

  flattop  (default) - the composed sin^2-ramp + square envelope that also plays
                       the ladder pi, at each rung's calibrated flat-top duration.
  gaussian           - the dedicated fixed-length SNAP tone, at each rung's
                       calibrated amplitude and on its own Stark-pulled line.
                       Requires nodes 23-25 for every rung involved.

The two are different pulses and have different parasitic phases, so a run measures
one of them; `stark_pulse_record` records which, and a record stamped with one never
validates a layer built from the other.

Prerequisites:
  - Calibrated sideband frequencies and pi-pulse lengths for every rung involved
    (nodes 06 / 06b / 06c), chi (node 04 / 06e / 06f), delta_f_focka and
    ef_delta_f_focka for the Fock levels involved (nodes 06e-06h).
  - Initialised SNAP gate elements (the notebook's "Initialise SNAP gate
    elements" cell) when a configuration prepares |2>.
  - Calibrated selective_x180 and EF_x180 on the transmon.

This node only reads existing pulse calibrations.  It never changes a pulse
amplitude, length or frequency.

QuAM state update, on success:
  - parasitic (A, B): pair.transitions[tr].stark_phases[str(level)]
  - addressed  (C):   pair.transitions[tr].snap_theta_offset  (measured - theta)
  - both:             pair.transitions[tr].stark_pulse_record
"""

node = QualibrationNode[Parameters, Quam](
    name="22_sideband_snap_stark_phase",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
    # node.parameters.configurations = ["C"]
    # node.parameters.theta_rad = np.pi / 2
    # node.parameters.n_rep = 1
    # node.parameters.mode_name = "alice"
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)

    # Transmon reset between shots, resolved from reset_type (the deprecated
    # use_active_gef_qubit_reset still wins when explicitly set, and says so).
    _qubit_reset_type = resolve_qubit_reset_type(node)
    num_qubits = len(qubits)

    p = node.parameters
    n_avg = p.num_shots
    configs = resolve_configs(p.configurations)
    node.namespace["configs"] = configs

    pair, pair_qubit, sideband_drive, cav_mode = _get_pair_components(node)
    if sideband_drive is None:
        raise ValueError(
            "No sideband_drive found in the CavityTransmonPair. "
            "Run the f0g1 sideband calibration nodes (06 / 06b) first."
        )

    # -- Rungs and Fock levels this run touches ------------------------------
    max_prep_fock = max(cfg.prep_fock for cfg in configs)
    rungs = sorted({k for cfg in configs for k in range(cfg.prep_fock)} | {cfg.layer_k for cfg in configs})

    # Sideband IF per rung, and the calibrated pi flat-top per rung (prepare/decode
    # always use each rung's own calibrated pi length).
    target_if = {}
    pi_flat_top_clk = {}
    for k in rungs:
        if_offset = int(pair.get_transition_rf(k) - sideband_drive.RF_frequency)
        target_if[k] = int(sideband_drive.intermediate_frequency) + if_offset
        pi_flat_top_clk[k] = pair.resolve_flat_top_clk(k)

    # The layer under test may use an explicit flat top instead of the calibrated one.
    # A gaussian layer has no flat top at all: its length lives on the tone.
    if p.pulse_variant == "gaussian":
        layer_flat_top_clk = {cfg.layer_k: None for cfg in configs}
        for cfg in configs:
            if pair.snap_amplitude_source(cfg.layer_k) != "measured":
                node.log(
                    f"f{cfg.layer_k}g{cfg.layer_k + 1}: the gaussian SNAP tone is still "
                    f"an equal-area SEED, not a measured pi. Run node 24 first -- the "
                    f"phase measured here is provisional."
                )
    else:
        layer_flat_top_clk = {
            cfg.layer_k: pair.resolve_flat_top_clk(cfg.layer_k, p.sideband_flat_top_length_ns)
            for cfg in configs
        }
    layer_total_ns = {
        cfg.layer_k: pair.snap_layer_total_length_ns(
            cfg.layer_k,
            n_rep=p.n_rep,
            override_ns=p.sideband_flat_top_length_ns,
            waveform=p.pulse_variant,
        )
        for cfg in configs
    }
    node.namespace["layer_total_ns"] = layer_total_ns

    # Transmon ge/ef IFs per Fock level, including chi and the stored Kerr offsets.
    ge_if = {n: pair.ge_if_at_fock(pair_qubit, n) for n in range(max_prep_fock + 1)}
    ef_if = {n: pair.ef_if_at_fock(pair_qubit, n) for n in range(max_prep_fock + 1)}

    # Selective ge pi on n=j is played on the SNAP element for that Fock level, whose
    # IF already carries chi + delta_f_focka via live QuAM references.
    snap_elements = {}
    if max_prep_fock > 1:
        snap_gate = getattr(cav_mode, "snap_gate", None)
        if snap_gate is None or not snap_gate.snap_elements:
            raise ValueError(
                "Preparing |2> needs the SNAP gate elements, but snap_gate.snap_elements "
                "is empty. Run the 'Initialise SNAP gate elements' notebook cell first, "
                "or restrict configurations to those preparing |1> (B and C)."
            )
        by_level = {int(el.fock_level): el for el in snap_gate.snap_elements.values()}
        for j in range(1, max_prep_fock):
            if j not in by_level:
                raise ValueError(f"No SNAP element for Fock level {j} in snap_gate.snap_elements.")
            snap_elements[j] = by_level[j]

    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0

    displaced_threshold = None
    if p.use_state_discrimination and p.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    # Swept decode phase: exactly one full turn.  frame_rotation_2pi takes turns;
    # the dataset coordinate is in radians.
    phase_turns = np.linspace(0, 1, p.num_phase_points, endpoint=False)
    phases_rad = 2 * np.pi * phase_turns

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "config": xr.DataArray(
            [cfg.name for cfg in configs],
            attrs={"long_name": "measurement configuration"},
        ),
        "phase_rad": xr.DataArray(
            phases_rad,
            attrs={"long_name": "swept decode phase", "units": "rad"},
        ),
        "variant": xr.DataArray(
            list(VARIANTS),
            attrs={"long_name": "layer played / timing-matched reference"},
        ),
    }

    # ---------------------------------------------------------------------
    # QUA sub-sequences
    # ---------------------------------------------------------------------

    def play_sideband_pi(qubit, k):
        """One calibrated pi-pulse on rung k, at frame 0."""
        align(qubit.xy.name, sideband_drive.name)
        sideband_drive.update_frequency(target_if[k])
        pair.play_sideband_flattop(flat_top_duration_clk=pi_flat_top_clk[k])

    def prepare_superposition(qubit, m):
        """Prepare (|0> + |m>)/sqrt(2) with the transmon back in |g>."""
        qubit.xy.update_frequency(ge_if[0])
        qubit.xy.play("x90")
        qubit.xy.update_frequency(ef_if[0])
        qubit.xy.play("EF_x180")
        play_sideband_pi(qubit, 0)

        for j in range(1, m):
            # Selective ge pi on n=j leaves the |0> component alone.
            align(sideband_drive.name, snap_elements[j].name)
            snap_elements[j].play("selective_x180")
            align(snap_elements[j].name, qubit.xy.name)
            qubit.xy.update_frequency(ef_if[j])
            qubit.xy.play("EF_x180")
            play_sideband_pi(qubit, j)

    def decode_superposition(qubit, m, phase_var):
        """Undo prepare_superposition, sweeping the first sideband pi-pulse's phase."""
        k_first = m - 1
        align(qubit.xy.name, sideband_drive.name)
        sideband_drive.update_frequency(target_if[k_first])
        frame_rotation_2pi(phase_var, sideband_drive.name)
        pair.play_sideband_flattop(flat_top_duration_clk=pi_flat_top_clk[k_first])
        # Reset at once: the swept knob must not reach the later sideband pulses,
        # which share this element.
        reset_frame(sideband_drive.name)

        for j in range(m - 1, 0, -1):
            align(sideband_drive.name, qubit.xy.name)
            qubit.xy.update_frequency(ef_if[j])
            qubit.xy.play("EF_x180")
            align(qubit.xy.name, snap_elements[j].name)
            snap_elements[j].play("selective_x180")
            align(snap_elements[j].name, sideband_drive.name)
            sideband_drive.update_frequency(target_if[j - 1])
            pair.play_sideband_flattop(flat_top_duration_clk=pi_flat_top_clk[j - 1])

        align(sideband_drive.name, qubit.xy.name)
        qubit.xy.update_frequency(ef_if[0])
        qubit.xy.play("EF_x180")
        qubit.xy.update_frequency(ge_if[0])
        qubit.xy.play("x90")

    def play_middle(qubit, cfg, variant):
        """The layer under test, or a timing-matched branch with nothing driven."""
        align(qubit.xy.name, sideband_drive.name)
        if variant == "reference" and p.reference_mode == "wait":
            sideband_drive.wait(layer_total_ns[cfg.layer_k] // 4)
            return
        pair.play_sideband_snap_layer_qua(
            k=cfg.layer_k,
            theta=theta_for(cfg, p.theta_rad),
            n_rep=p.n_rep,
            flat_top_duration_clk=layer_flat_top_clk[cfg.layer_k],
            # amplitude_scale=0.0 keeps the pulses, lengths and frame rotations
            # identical while driving nothing: timing matches by construction.
            amplitude_scale=None if variant == "test" else 0.0,
            dphi_sign=int(p.layer_phase_sign),
            strict_timing=p.strict_timing_layer,
            waveform=p.pulse_variant,
            snap_length_ns=p.sideband_flat_top_length_ns,
        )

    # ---------------------------------------------------------------------
    # QUA program
    # ---------------------------------------------------------------------

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        phase = declare(fixed)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        if p.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                # config is a Python loop: the preparation differs structurally
                # between configurations, so it has to unroll at compile time.
                for cfg in configs:
                    with for_each_(phase, phase_turns.tolist()):
                        # variant likewise unrolls, so the test branch plays the
                        # calibrated amplitude verbatim rather than through amp().
                        for variant in VARIANTS:
                            for i, qubit in multiplexed_qubits.items():
                                reset_frame(sideband_drive.name)

                                prepare_superposition(qubit, cfg.prep_fock)
                                play_middle(qubit, cfg, variant)
                                decode_superposition(qubit, cfg.prep_fock, phase)

                                # -- Readout ------------------------------------
                                align(qubit.xy.name, qubit.resonator.name)
                                qubit.readout_state(
                                    state[i] if p.use_state_discrimination else None,
                                    I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                                    state_st=state_st[i] if p.use_state_discrimination else None,
                                    threshold=displaced_threshold,
                                )

                                # -- Reset cavity and qubit ---------------------
                                cav_mode.reset(
                                    p.cavity_reset_type,
                                    p.simulate,
                                    log_callable=node.log,
                                    sideband_drive=sideband_drive,
                                    qubit_thermalization_time=qubit.thermalization_time,
                                    fock_n=p.cavity_active_cooling_fock_n,
                                    sideband_pulse_duration_ns=p.sideband_pulse_duration_ns,
                                    chi_hz=chi_hz,
                                    pair=pair,
                                    qubit=qubit,
                                    max_attempts=node.parameters.cavity_active_cooling_n_repeats,
                                )
                                if _qubit_reset_type == "thermal":
                                    qubit.xy.wait(2 * qubit.thermalization_time // 4)
                                else:
                                    qubit.reset(_qubit_reset_type, node.parameters.simulate, log_callable=node.log)
                            align()

        with stream_processing():
            n_st.save("n")
            # Buffers go innermost-first: variant, then phase, then config.
            for i in range(num_qubits):
                I_st[i].buffer(len(VARIANTS)).buffer(len(phase_turns)).buffer(len(configs)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(VARIANTS)).buffer(len(phase_turns)).buffer(len(configs)).average().save(f"Q{i + 1}")
                if p.use_state_discrimination:
                    state_st[i].buffer(len(VARIANTS)).buffer(len(phase_turns)).buffer(len(configs)).average().save(
                        f"state{i + 1}"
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
    node.namespace["configs"] = resolve_configs(node.parameters.configurations)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {
        q_name: {cfg_name: asdict(res) for cfg_name, res in per_config.items()}
        for q_name, per_config in fit_results.items()
    }

    log_fitted_results(fit_results, log_callable=node.log)
    node.outcomes = {
        q_name: (
            "successful"
            if all(res["success"] for res in per_config.values())
            else "failed"
        )
        for q_name, per_config in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_fringes_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        node.results["fit_results"],
        mode_name=node.parameters.mode_name,
    )
    plt.show()
    node.results["figures"] = {"sideband_snap_stark_phase": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    p = node.parameters
    pair, _, _, _ = _get_pair_components(node)

    with node.record_state_updates():
        for q_name, per_config in node.results["fit_results"].items():
            for cfg_name, res in per_config.items():
                if not res["success"]:
                    node.log(
                        f"[{q_name}] configuration {cfg_name}: not written to state "
                        f"({res['failure_reason']})"
                    )
                    continue

                tr_key = res["transition_key"]
                if tr_key not in pair.transitions:
                    pair.transitions[tr_key] = SidebandTransition()
                transition = pair.transitions[tr_key]

                # Stamp what the phase was measured with, so a later compile step
                # can tell the stored value went stale when the pulse changed.
                transition.stark_pulse_record = pair.current_stark_pulse_record(
                    int(res["layer_k"]),
                    override_ns=p.sideband_flat_top_length_ns,
                    n_rep=p.n_rep,
                    waveform=p.pulse_variant,
                )

                if res["addressed"]:
                    # Configuration C: the offset of the addressed level's phase knob.
                    offset = float(res["phase_rad"]) - float(res["theta_programmed"])
                    transition.snap_theta_offset = offset
                    node.log(
                        f"[{q_name}] {tr_key}.snap_theta_offset set to "
                        f"{offset:+.4f} rad ({np.degrees(offset):+.2f} deg)"
                    )
                else:
                    level = str(int(res["receiving_level"]))
                    transition.stark_phases[level] = float(res["phase_rad"])
                    node.log(
                        f"[{q_name}] {tr_key}.stark_phases[{level!r}] set to "
                        f"{res['phase_rad']:+.4f} rad "
                        f"({np.degrees(res['phase_rad']):+.2f} deg) "
                        f"+/- {np.degrees(res['phase_error_rad']):.2f} deg"
                    )
            break  # single sideband drive per mode


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
