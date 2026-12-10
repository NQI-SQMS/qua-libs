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
from qualang_tools.loops import from_array

from qualibrate import QualibrationNode
from quam_config import Quam
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.sideband_snap_spectroscopy import even_integer_sweep
from calibration_utils.sideband_snap_line_echo import (
    Parameters,
    expected_hwhm_hz,
    fit_raw_data,
    log_fitted_results,
    plot_echo_with_fit,
    process_raw_dataset,
)
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    DEFAULT_SNAP_LENGTH_NS,
)
from calibration_utils.shared import _get_pair_components, fock_prep_kwargs, make_reset_fns, resolve_qubit_reset_type

# %% {Node initialisation}
description = """
        SIDEBAND SNAP LINE ECHO

Measures the gaussian SNAP tone's line by rotary echo, and refines
``transitions[f{k}g{k+1}].snap_detuning_hz`` with it.

A theta = 0 SNAP layer is pi, flip the drive phase, pi.  On resonance that is
exactly the identity -- AT ANY AMPLITUDE -- so the prepared |f,k> survives.
Detuned, the two rotations stop cancelling and population leaks away.  Scanning
the layer detuning therefore gives a survival PEAK at the line, and the lobe
narrows as 1/N with the number of layers.

Why this is the line to trust
-----------------------------
Node 23 measures a line with a single saturating tone, and a single tone pulls
its own transition in proportion to its power -- so that answer moves whenever
the amplitude does.  The echo's answer does not: the cancellation on resonance
is amplitude-independent.  Node 23 gets the line into range cheaply; this node
says where it actually is, and it is the number a SNAP sequence should be
played at.

Sequence (per shot, per swept detuning d):
  1. [Prepare] |f,k>:
       fock_prep_qua(k)  ->  ge x180 at the Fock-k shifted frequency
                         ->  EF_x180 at the Fock-k shifted frequency
  2. [Echo]    n_layers theta = 0 gaussian SNAP layers, the sideband drive
               pre-tuned to (stored SNAP line + d).  Each layer is two tones
               exactly half a turn apart -- the BARE rotary echo: the rung's
               measured ``snap_theta_offset`` is deliberately NOT applied, since
               inside an echo it tilts the pair and at N = 4 flattens the lobe
               across the whole scan.
  3. [Decode]  EF_x180, mapping surviving |f,k> back to |e>.
  4. [Readout] the transmon with the existing state discrimination.

Two traps, both real, both gated:
  * Side lobes.  More layers sharpen the central lobe but raise side lobes.  An
    N = 4 scan over a span meant for N = 2 has returned a centre 220 kHz out.
    Start WIDE at n_layers = 2, then narrow at 4.  The default span follows
    n_layers automatically.
  * Flat traces.  A trace with no lobe still fits a confident centre.  The
    width gate (HWHM within a factor of 226 kHz / N, scaled by tone length) is
    what refuses it.

The write
---------
The fitted centre is a CORRECTION, so the node writes
``snap_detuning_hz += centre``.  Re-run afterwards with frequency_center_hz = 0:
a correct centre must come back near ZERO, while an alias comes back at minus
what it moved.  A significance gate (>= write_min_sigma sigma AND >=
write_floor_hz) stops an insignificant correction random-walking the line.

Prerequisites:
  - Node 23 (SNAP spectroscopy) and node 24 (SNAP amplitude) for this rung.  The
    echo only cancels when each tone is close to a pi, so a wrong amplitude
    gives a shallow lobe or none.
  - Calibrated sideband frequency and pi flat top (nodes 06, 06b).
  - The gaussian SNAP operation on the sideband drive (``add_sideband_pulses``).

Order of operations:
    23 -> 24 -> 23 -> 25 (N = 2) -> 25 (N = 4) -> 25 again, expecting ~0

QuAM state update, on success:
  - pair.transitions[f{k}g{k+1}].snap_detuning_hz += fitted correction
"""

node = QualibrationNode[Parameters, Quam](
    name="25_sideband_snap_line_echo",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
    # node.parameters.rung = 1
    # node.parameters.n_layers = 4
    # node.parameters.num_shots = 30
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)

    # Transmon reset between shots, resolved from reset_type (the deprecated
    # use_active_gef_qubit_reset still wins when explicitly set, and says so).
    _qubit_reset_type = resolve_qubit_reset_type(node)
    num_qubits = len(qubits)

    p = node.parameters
    n_avg = p.num_shots
    k = int(p.rung)
    n_layers = int(p.n_layers)
    transition_key = f"f{k}g{k + 1}"
    node.namespace["transition_key"] = transition_key

    pair, pair_qubit, sideband_drive, cav_mode = _get_pair_components(node)

    # Fock-prep filters. All off by default -> the emitted QUA is unchanged; switch one
    # on and a rejected shot is reset and prepared again (up to max_prep_attempts)
    # instead of being discarded, so the dataset shape and analysis are untouched.
    _prep_kwargs = fock_prep_kwargs(node)
    if any(_prep_kwargs[_k] for _k in ("use_vacuum_filter", "use_ff_filter", "use_parity_filter")):
        _cav_reset_fn, _qubit_reset_fn = make_reset_fns(node, pair, pair_qubit, cav_mode, sideband_drive)

        def _prep_reset_fn():
            _cav_reset_fn()
            _qubit_reset_fn()

    else:
        _prep_reset_fn = None
    if sideband_drive is None:
        raise ValueError(
            "No sideband_drive found in the CavityTransmonPair. "
            "Run the f0g1 sideband calibration nodes (06 / 06b) first."
        )
    if transition_key not in pair.transitions:
        raise ValueError(
            f"No {transition_key} transition on this pair; available: "
            f"{sorted(pair.transitions)}. Run node 06 for this rung first."
        )
    transition = pair.transitions[transition_key]

    snap_op = f"{transition_key}_snap"
    if snap_op not in sideband_drive.operations:
        raise ValueError(
            f"No gaussian SNAP operation {snap_op!r} on the sideband drive. Run "
            f"quam_builder.builder.superconducting.pulses.add_sideband_pulses(pair) "
            f"to create it."
        )
    if transition.snap_detuning_hz is None:
        raise ValueError(
            f"{transition_key}.snap_detuning_hz is unset, so the scan would be "
            f"centred on the LADDER line and the lobe is unlikely to be inside it. "
            f"Run node 23 (SNAP spectroscopy) first."
        )
    if pair.snap_amplitude_source(k) != "measured":
        node.log(
            f"{transition_key}: the tone amplitude is still an equal-area SEED. The "
            f"echo only cancels cleanly when each tone is close to a pi, so the lobe "
            f"may be shallow. Run node 24 first if this pass refuses."
        )

    tone_length_ns = pair.snap_length_ns_for(k)
    stored_hz = float(transition.snap_detuning_hz)
    node.namespace["stored_detuning_hz"] = stored_hz

    # The lobe narrows as 1/N and as 1/length, so both the span and the expected
    # width follow them.  Keeping the default span tied to n_layers is what stops
    # an N = 4 scan being run over an N = 2 span and landing on a side lobe.
    length_scale = (DEFAULT_SNAP_LENGTH_NS / tone_length_ns) if p.scale_span_with_length else 1.0
    if p.frequency_span_hz is not None:
        span_hz = float(p.frequency_span_hz) * length_scale
    else:
        span_hz = (800e3 if n_layers <= 2 else 300e3) * length_scale

    centre_hz = float(p.frequency_center_hz)
    num_points = max(int(p.num_points), 5)

    detunings = even_integer_sweep(centre_hz, span_hz, num_points)
    step_hz = int(detunings[1] - detunings[0])

    hwhm_expected = expected_hwhm_hz(n_layers, tone_length_ns, DEFAULT_SNAP_LENGTH_NS)
    node.namespace["expected_hwhm_hz"] = hwhm_expected
    points_across = 2 * hwhm_expected / step_hz

    node.log(
        f"{transition_key}: {n_layers} identity layers "
        f"({2 * n_layers} tones, {2 * n_layers * tone_length_ns / 1e3:.1f} us), "
        f"scan {detunings[0] / 1e3:+.0f}..{detunings[-1] / 1e3:+.0f} kHz around the "
        f"stored line {pair.snap_transition_rf(k) / 1e9:.6f} GHz "
        f"(pull {stored_hz / 1e3:+.1f} kHz)"
    )
    node.log(
        f"expected lobe HWHM ~{hwhm_expected / 1e3:.0f} kHz -> {step_hz / 1e3:.0f} kHz "
        f"steps give ~{points_across:.0f} points across it "
        f"(need >= {p.min_points_across_lobe:g})"
    )
    if points_across < p.min_points_across_lobe:
        node.log(
            "WARNING: too few points across the expected lobe. Narrow the span, "
            "raise num_points, or lower n_layers -- otherwise the fit will be refused."
        )

    # The layer plays on a pre-loaded IF (set_frequency=False below), so the scan
    # variable is added to the stored SNAP line here, once per point.
    base_snap_if = pair.snap_target_if(k)
    ge_if_k = pair.ge_if_at_fock(pair_qubit, k)
    ef_if_k = pair.ef_if_at_fock(pair_qubit, k)
    ge_if_0 = pair.ge_if_at_fock(pair_qubit, 0)

    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0
    cooling_fock_n = (
        int(p.cavity_active_cooling_fock_n)
        if p.cavity_active_cooling_fock_n is not None
        else k + 1
    )

    displaced_threshold = None
    if p.use_state_discrimination and p.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "detuning_hz": xr.DataArray(
            detunings,
            attrs={"long_name": "layer detuning from the stored SNAP line", "units": "Hz"},
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        df = declare(int)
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

                with for_(*from_array(df, detunings)):
                    for i, qubit in multiplexed_qubits.items():
                        # -- Prepare |f,k> ----------------------------------
                        pair.fock_prep_qua_filtered(
                            k,
                            qubit,
                            mode="retry",
                            reset_fn=_prep_reset_fn,
                            **_prep_kwargs,
                        )

                        qubit.xy.update_frequency(ge_if_k)
                        qubit.xy.play("x180")
                        qubit.xy.update_frequency(ef_if_k)
                        qubit.xy.play("EF_x180")

                        # -- N identity layers at the detuned line ----------
                        # theta = 0 gives dphi = pi: the two tones exactly half a
                        # turn apart, i.e. the BARE rotary echo.  apply_theta_offset
                        # stays False on purpose -- inside an echo the knob tilts
                        # the pair rather than correcting it.
                        align(qubit.xy.name, sideband_drive.name)
                        sideband_drive.update_frequency(base_snap_if + df)
                        pair.play_sideband_snap_layer_qua(
                            k=k,
                            theta=0.0,
                            n_rep=n_layers,
                            waveform="gaussian",
                            set_frequency=False,
                            apply_theta_offset=False,
                            strict_timing=p.strict_timing_layer,
                        )

                        # -- Map back ---------------------------------------
                        align(sideband_drive.name, qubit.xy.name)
                        qubit.xy.update_frequency(ef_if_k)
                        qubit.xy.play("EF_x180")

                        # -- Readout ----------------------------------------
                        align(qubit.xy.name, qubit.resonator.name)
                        qubit.readout_state(
                            state[i] if p.use_state_discrimination else None,
                            I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                            state_st=state_st[i] if p.use_state_discrimination else None,
                            threshold=displaced_threshold,
                        )

                        # -- Reset cavity and qubit -------------------------
                        qubit.xy.update_frequency(ge_if_0)
                        cav_mode.reset(
                            p.cavity_reset_type,
                            p.simulate,
                            log_callable=node.log,
                            sideband_drive=sideband_drive,
                            qubit_thermalization_time=qubit.thermalization_time,
                            fock_n=cooling_fock_n,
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
            for i in range(num_qubits):
                I_st[i].buffer(len(detunings)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(detunings)).average().save(f"Q{i + 1}")
                if p.use_state_discrimination:
                    state_st[i].buffer(len(detunings)).average().save(f"state{i + 1}")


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
    k = int(node.parameters.rung)
    node.namespace["transition_key"] = f"f{k}g{k + 1}"
    pair, _, _, _ = _get_pair_components(node)
    transition = pair.transitions[f"f{k}g{k + 1}"]
    node.namespace["stored_detuning_hz"] = float(transition.snap_detuning_hz or 0.0)
    node.namespace["expected_hwhm_hz"] = expected_hwhm_hz(
        int(node.parameters.n_layers), pair.snap_length_ns_for(k), DEFAULT_SNAP_LENGTH_NS
    )


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {
        q_name: asdict(res) for q_name, res in fit_results.items()
    }

    log_fitted_results(fit_results, log_callable=node.log)
    node.outcomes = {
        q_name: ("successful" if res["success"] else "failed")
        for q_name, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_echo_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        transition_key=node.namespace.get("transition_key", ""),
    )
    plt.show()
    node.results["figures"] = {"sideband_snap_line_echo": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    pair, _, _, _ = _get_pair_components(node)

    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            if not res["success"]:
                node.log(f"[{q_name}] not written to state ({res['failure_reason']})")
                break
            if not res["write_allowed"]:
                node.log(
                    f"[{q_name}] fit accepted but NOT written: {res['write_reason']}. "
                    f"The stored line stands. Use force_write to override."
                )
                break

            transition = pair.transitions[res["transition_key"]]
            transition.snap_detuning_hz = float(res["new_detuning_hz"])
            node.log(
                f"[{q_name}] {res['transition_key']}.snap_detuning_hz set to "
                f"{res['new_detuning_hz']:+.0f} Hz "
                f"({res['new_detuning_hz'] / 1e3:+.1f} kHz): the stored "
                f"{res['stored_detuning_hz'] / 1e3:+.1f} kHz plus a correction of "
                f"{res['correction_hz'] / 1e3:+.2f} kHz"
            )
            node.log(
                "Re-run this node with frequency_center_hz = 0: a correct centre "
                "comes back near ZERO, while an alias comes back at minus what it "
                "just moved."
            )
            break  # single sideband drive per mode


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
