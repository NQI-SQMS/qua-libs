# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import fetching_tool, progress_counter

from qualibrate import QualibrationNode
from quam_config import Quam
from qualibration_libs.parameters import get_qubits, get_idle_times_in_clock_cycles
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher
from calibration_utils.readout_clear_pulse_calibration import (
    Parameters,
    ClearSegments,
    resolve_clear_segments,
    build_clear_pulse,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    compute_assignment_fidelity,
    analyze_qnd_validation,
    plot_ramsey_with_fit,
    plot_qnd_validation,
)


# %% {Node initialisation}
description = """
        CLEAR READOUT-RESET PULSE CALIBRATION

Calibrates a CLEAR-style (McClure et al., PRApplied 5, 011001(R) (2016); see
also Huang et al., PRX 16, 011058 (2026), App. H) readout-and-reset pulse:
five piecewise-constant segments (two ring-up, one steady-state readout, two
ring-down/reset) that actively drive the resonator field back to vacuum for
both qubit states, instead of relying on passive decay. This shortens the
effective depletion time and reduces residual-photon (AC-Stark) dephasing of
any measurement that follows — e.g. the parity Ramsey in Wigner tomography
(node 13_wigner_tomography_2d, via its readout_pulse_name parameter).

Calibration recipe (adapted from the two references above; neither gives a
complete recipe, so this is expected to need hardware-specific tuning):
  1-2. Characterise the resonator/readout baseline (nodes 02a/02b/07/08f).
  3.   compute_linear_model_guess: rough starting segments from the
       resonator's calibrated kappa (qubit.resonator.kappa_Hz) and the
       qubit-resonator dispersive shift (qubit.chi).
  4-5. create_qua_program / execute / analyse_data / plot_data: play the
       CLEAR pulse (readout+reset) then immediately run a Ramsey (x90 ->
       wait(tau) -> x90) for the qubit prepared in |g> and |e>; the residual
       photon population Stark-shifts and dephases this Ramsey. Fit the
       decay via qualibration_libs.analysis.fit_oscillation_decay_exp; the
       cost = decay_g + decay_e should be minimised.
  6.   Refine empirically: this repo has no hardware-in-the-loop optimizer,
       so refine by RE-RUNNING this node with the segment fields
       (ring_up*/ring_down* amplitude/length) explicitly overridden to
       values near the previous run's best cost (coordinate-descent-by-rerun).
  7.   verify_readout_fidelity / validate_qnd: re-check g/e assignment
       fidelity with the tuned pulse, then verify it still acts as a clean
       projective (QND-like) measurement via a first-readout/Ramsey/
       second-readout sequence with fringes conditioned on the first outcome.

State update:
    qubit.resonator.operations["readout_clear"]  (new ClearReadoutPulse)
"""

node = QualibrationNode[Parameters, Quam](
    name="08g_readout_clear_pulse_calibration",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.qubits = ["q1"]
    # node.parameters.residual_wait_ns = 2000       # Huang-style extra wait
    # node.parameters.ring_down1_amplitude = -0.15   # refine from a previous run's log
    # node.parameters.ring_down2_amplitude = -0.05
    pass


node.machine = Quam.load()


# %% {Resolve and register the CLEAR pulse}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def resolve_and_register_clear_pulse(node: QualibrationNode[Parameters, Quam]):
    """Resolve the 5 CLEAR segments (overrides or linear-model guess) and attach
    them as a new 'readout_clear' operation on the resonator, so the QUA program
    built next can play it by name."""
    node.namespace["qubits"] = qubits = get_qubits(node)
    qubit_list = list(qubits)
    if len(qubit_list) != 1:
        raise ValueError(
            f"08g_readout_clear_pulse_calibration expects exactly one qubit, got {len(qubit_list)}."
        )
    qubit = qubit_list[0]
    node.namespace["qubit"] = qubit

    segments = resolve_clear_segments(node, qubit)
    node.namespace["clear_segments"] = segments
    qubit.resonator.operations["readout_clear"] = build_clear_pulse(segments)

    node.results["clear_segments"] = asdict(segments)
    node.log(f"CLEAR segments resolved: {asdict(segments)}")


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Build the two Ramsey-after-CLEAR-pulse programs (qubit prepared in |g> and |e>)."""
    qubit = node.namespace["qubit"]
    n_avg = node.parameters.num_shots
    idle_times = get_idle_times_in_clock_cycles(node.parameters)  # clock cycles (4 ns)
    residual_wait_clk = max(node.parameters.residual_wait_ns // 4, 0)

    node.namespace["sweep_axes"] = {
        "idle_time": xr.DataArray(
            4 * idle_times, attrs={"long_name": "Ramsey delay after CLEAR pulse", "units": "ns"}
        ),
    }

    def _build_program(prep_state: str):
        with program() as prog:
            n = declare(int)
            n_st = declare_stream()
            t = declare(int)
            I = declare(fixed)
            Q = declare(fixed)
            I_discard = declare(fixed)
            Q_discard = declare(fixed)
            state = declare(int)
            state_st = declare_stream()

            node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)
                with for_each_(t, idle_times):
                    # --- Reset + prepare state ---
                    qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                    if prep_state == "e":
                        qubit.xy.play("x180")
                    align()

                    # --- CLEAR pulse (readout + active reset), result discarded ---
                    qubit.resonator.measure("readout_clear", qua_vars=(I_discard, Q_discard))
                    if residual_wait_clk >= 4:
                        qubit.resonator.wait(residual_wait_clk)
                    align()

                    # --- Ramsey: sensitive to residual-photon Stark-shift dephasing ---
                    # t (from get_idle_times_in_clock_cycles) is a QUA variable already
                    # guaranteed >= 4 clock cycles, so no Python-side guard is needed
                    # here (t can't be compared in a Python `if` at program-build time).
                    qubit.xy.play("x90")
                    qubit.xy.wait(t)
                    qubit.xy.play("x90")
                    align()

                    # --- Readout (plain, unmodified pulse) ---
                    qubit.readout_state(
                        state, I=I, Q=Q, state_st=state_st, pulse_name="readout",
                    )

            with stream_processing():
                n_st.save("n")
                state_st.buffer(len(idle_times)).average().save("state")

        return prog

    node.namespace["qua_program_g"] = _build_program("g")
    node.namespace["qua_program_e"] = _build_program("e")
    node.log(f"QUA programs built — {len(idle_times)} delay points, residual_wait={node.parameters.residual_wait_ns} ns")


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(
        qmm, config, node.namespace["qua_program_g"], node.parameters
    )
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report.to_dict()}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_programs(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    n_avg = node.parameters.num_shots

    def _run(prog, label: str) -> xr.Dataset:
        node.log(f"Executing Ramsey-after-CLEAR-pulse (prepared |{label}>) …")
        with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
            job = qm.execute(prog)
            data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
            dataset = None
            for dataset in data_fetcher:
                progress_counter(data_fetcher.get("n", 0), n_avg, start_time=data_fetcher.t_start)
            node.log(job.execution_report())
        return dataset

    node.results["ds_raw_g"] = _run(node.namespace["qua_program_g"], "g")
    node.results["ds_raw_e"] = _run(node.namespace["qua_program_e"], "e")


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)
    qubit = list(node.namespace["qubits"])[0]
    node.namespace["qubit"] = qubit

    # Restore the segments (and re-attach the pulse if needed) so update_state
    # can still run against re-analysed historical data.
    segments_dict = node.results.get("clear_segments")
    if segments_dict is not None:
        segments = ClearSegments(**segments_dict)
        node.namespace["clear_segments"] = segments
        if "readout_clear" not in qubit.resonator.operations:
            qubit.resonator.operations["readout_clear"] = build_clear_pulse(segments)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    ds_g = process_raw_dataset(node.results["ds_raw_g"], node)
    ds_e = process_raw_dataset(node.results["ds_raw_e"], node)
    node.results["ds_raw_g"] = ds_g
    node.results["ds_raw_e"] = ds_e

    ds_fit, fit_results, cost = fit_raw_data(ds_g, ds_e, node)
    node.namespace["ds_fit"] = ds_fit
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}
    node.results["cost"] = cost
    log_fitted_results(fit_results, cost, log_callable=node.log)

    node.outcomes = {
        node.namespace["qubit"].name: (
            "successful" if (fit_results["g"].success and fit_results["e"].success) else "failed"
        )
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    from calibration_utils.readout_clear_pulse_calibration.analysis import FitParameters

    fit_results = {k: FitParameters(**v) for k, v in node.results["fit_results"].items()}
    fig = plot_ramsey_with_fit(
        node.namespace["ds_fit"], fit_results, signal="state",
        title=f"CLEAR pulse tuning — {node.namespace['qubit'].name} (cost={node.results['cost']:.3e}/ns)",
    )
    plt.show()
    node.results["figures"] = {"ramsey_after_clear": fig}


# %% {Verify readout fidelity}
@node.run_action(skip_if=node.parameters.simulate or not node.parameters.verify_readout_fidelity)
def verify_readout_fidelity(node: QualibrationNode[Parameters, Quam]):
    """Step 7: re-check g/e assignment fidelity with the tuned readout_clear pulse."""
    qubit = node.namespace["qubit"]
    n_shots = node.parameters.num_shots

    with program() as prog:
        n = declare(int)
        n_st = declare_stream()
        I = declare(fixed)
        Q = declare(fixed)
        state_g = declare(int)
        state_e = declare(int)
        state_g_st = declare_stream()
        state_e_st = declare_stream()

        node.machine.initialize_qpu(target=qubit)

        with for_(n, 0, n < n_shots, n + 1):
            save(n, n_st)
            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
            align()
            qubit.readout_state(state_g, I=I, Q=Q, state_st=state_g_st, pulse_name="readout_clear")

            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
            qubit.xy.play("x180")
            align()
            qubit.readout_state(state_e, I=I, Q=Q, state_st=state_e_st, pulse_name="readout_clear")

        with stream_processing():
            n_st.save("n")
            state_g_st.average().save("state_g")
            state_e_st.average().save("state_e")

    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(prog)
        results_obj = fetching_tool(job, data_list=["n", "state_g", "state_e"], mode="live")
        fetched = None
        while results_obj.is_processing():
            fetched = results_obj.fetch_all()
            progress_counter(fetched[0], n_shots, start_time=results_obj.get_start_time())
        fetched = results_obj.fetch_all()
        node.log(job.execution_report())

    p_e_given_g = float(fetched[1])
    p_g_given_e = 1.0 - float(fetched[2])
    fidelity_clear = compute_assignment_fidelity(p_e_given_g, p_g_given_e)
    node.results["clear_assignment_fidelity"] = fidelity_clear

    cm = getattr(qubit.resonator, "confusion_matrix", None)
    baseline_str = "n/a (no confusion_matrix calibrated — run node 07_iq_blobs)"
    if cm is not None:
        cm = np.array(cm)
        fidelity_baseline = 0.5 * (cm[0, 0] + cm[1, 1])
        node.results["baseline_assignment_fidelity"] = float(fidelity_baseline)
        baseline_str = f"{fidelity_baseline * 100:.2f}%"
        if fidelity_clear < fidelity_baseline - 0.02:
            node.log(
                f"WARNING: readout_clear assignment fidelity ({fidelity_clear * 100:.2f}%) is "
                f">2% worse than the baseline 'readout' pulse ({baseline_str}). "
                "Consider re-tuning the steady-state segment amplitude/length."
            )
    node.log(f"readout_clear assignment fidelity = {fidelity_clear * 100:.2f}%  (baseline: {baseline_str})")


# %% {Validate QND behaviour}
@node.run_action(skip_if=node.parameters.simulate or not node.parameters.validate_qnd)
def validate_qnd(node: QualibrationNode[Parameters, Quam]):
    """Step 7 (final test): x90 -> readout_clear (1st outcome) -> Ramsey(phase) ->
    2nd readout. Condition the 2nd-measurement fringe on the 1st outcome."""
    qubit = node.namespace["qubit"]
    n_shots = node.parameters.num_shots_qnd
    n_phase = node.parameters.ramsey_phase_num_points
    phases = np.linspace(0, 1, n_phase, endpoint=False)  # turns (frame_rotation_2pi units)

    with program() as prog:
        n = declare(int)
        n_st = declare_stream()
        pidx = declare(int)
        phase_arr = declare(fixed, value=phases.tolist())
        phase_q = declare(fixed)
        I = declare(fixed)
        Q = declare(fixed)
        first_state = declare(int)
        second_state = declare(int)
        first_st = declare_stream()
        second_st = declare_stream()

        node.machine.initialize_qpu(target=qubit)

        with for_(n, 0, n < n_shots, n + 1):
            save(n, n_st)
            with for_(pidx, 0, pidx < n_phase, pidx + 1):
                assign(phase_q, phase_arr[pidx])

                qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                align()
                qubit.xy.play("x90")
                align()
                qubit.readout_state(first_state, I=I, Q=Q, pulse_name="readout_clear")
                save(first_state, first_st)

                align()
                frame_rotation_2pi(phase_q, qubit.xy.name)
                qubit.xy.play("x90")
                reset_frame(qubit.xy.name)
                align()
                qubit.readout_state(second_state, I=I, Q=Q, pulse_name="readout")
                save(second_state, second_st)

        with stream_processing():
            n_st.save("n")
            first_st.buffer(n_phase).save_all("first_outcome")
            second_st.buffer(n_phase).save_all("second_state")

    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(prog)
        data_list = ["n", "first_outcome", "second_state"]
        results_obj = fetching_tool(job, data_list=data_list, mode="live")
        fetched = None
        while results_obj.is_processing():
            fetched = results_obj.fetch_all()
            progress_counter(fetched[0], n_shots, start_time=results_obj.get_start_time())
        fetched = results_obj.fetch_all()
        node.log(job.execution_report())

    result = dict(zip(data_list, fetched))
    qnd_result = analyze_qnd_validation(
        np.asarray(result["first_outcome"]), np.asarray(result["second_state"]), phases * 2 * np.pi,
    )
    node.results["qnd_validation"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in qnd_result.items()}
    node.log(
        f"QND validation: first-outcome fractions g={qnd_result['fraction_g'] * 100:.1f}%, "
        f"e={qnd_result['fraction_e'] * 100:.1f}%"
    )

    fig = plot_qnd_validation(qnd_result, title=f"QND validation — {qubit.name}")
    plt.show()
    node.results.setdefault("figures", {})["qnd_validation"] = fig


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    if node.outcomes.get(node.namespace["qubit"].name) == "failed":
        node.log("Fit failed — not writing readout_clear to state. Inspect the plots and re-run with overrides.")
        return

    qubit = node.namespace["qubit"]
    segments = node.namespace["clear_segments"]
    with node.record_state_updates():
        clear_op = qubit.resonator.operations["readout_clear"]
        clear_op.readout_amplitude = segments.readout_amplitude
        clear_op.readout_length = segments.readout_length_ns
        clear_op.ring_up1_amplitude = segments.ring_up1_amplitude
        clear_op.ring_up1_length = segments.ring_up1_length_ns
        clear_op.ring_up2_amplitude = segments.ring_up2_amplitude
        clear_op.ring_up2_length = segments.ring_up2_length_ns
        clear_op.ring_down1_amplitude = segments.ring_down1_amplitude
        clear_op.ring_down1_length = segments.ring_down1_length_ns
        clear_op.ring_down2_amplitude = segments.ring_down2_amplitude
        clear_op.ring_down2_length = segments.ring_down2_length_ns
        qubit.extras["clear_residual_wait_ns"] = node.parameters.residual_wait_ns


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
