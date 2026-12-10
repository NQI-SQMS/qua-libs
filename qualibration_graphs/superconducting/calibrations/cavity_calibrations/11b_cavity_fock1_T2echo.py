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
from calibration_utils.shared import (
    apply_confusion_matrix_correction,
    _get_cavity_mode,
    _get_pair,
)
from qualibration_libs.parameters import (
    get_qubits,
    get_idle_times_in_clock_cycles,
)
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam
from calibration_utils.cavity_fock1_T2echo import (
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
)
from calibration_utils.cavity_fock1_T2echo.parameters import Parameters

# %% {Node initialisation}
description = """
        CAVITY FOCK |1> T2 ECHO (HAHN)

Companion to node 11 (cavity_fock1_T2).  Node 11 measures T2ramsey, a free-induction
T2* whose filter function reaches down to DC, so it absorbs any slow drift of the
cavity frequency over the acquisition along with genuine dephasing.  This node
refocuses that slow component and measures what is left.

Why it is worth running here:
  The dominant predicted dephasing channel is transmon thermal shot noise, which is
  Poissonian with a correlation time ~T1ge (hundreds of us) against a cavity T2 of
  tens of ms.  Echo cannot refocus that -- many uncorrelated jumps per sequence --
  so if shot noise is the whole story this node returns T2echo ~ T2ramsey.  Any
  substantial improvement is therefore direct evidence of a quasi-static component
  that the Ramsey number was silently charging to Tphi.
  Run BOTH modes: whichever mode already matches the shot-noise prediction acts as
  the control and should show little improvement.  If both modes improve a lot,
  suspect the sequence or a common drift rather than mode-specific physics.

Sequence (per shot, per half delay tau):
  1. Reset cavity and qubit.
  2. Create (|0>+|1>)/sqrt(2) in the cavity:
       ge pi/2  ->  ef pi  ->  f0g1 pi            [|g,0> + |g,1>]
  3. First arm: wait tau.
  4. Swap the photon back out and refocus in the transmon manifold:
       f0g1 pi  ->  ef pi -> ge pi -> ef pi       [exchanges the |g,0> and |f,0>
                                                   amplitudes: this is the echo pi]
     The cavity is in vacuum in BOTH branches here, so every transmon pulse in this
     block uses the Fock-0 frequencies -- which is exactly why the refocusing is
     done in the transmon manifold rather than on the cavity.
  5. Swap back in and run the second arm:
       f0g1 pi  ->  wait tau
  6. Close: f0g1 pi -> ef pi -> ge pi/2
  7. Measure qubit.

  Total echo time = 2 * tau.  Following the upstream 06b_echo convention,
  min/max_wait_time_in_ns are the HALF delay; the recorded x axis and the fit both
  use the total 2 * tau.

No artificial detuning, deliberately:
  An echo refocuses static detuning, so a frame rotation would only add a fringe --
  and Taeyoon's run6 notebook (3_13b_alice_Fock_T2e_sideband.ipynb) shows the trap:
  it left ramsey_frequency at 50 kHz against 500 us steps, which aliases at ~25
  cycles per point, then fit the result with a plain exponential anyway.  Here the
  signal is a pure contrast decay and the fit model matches the sequence.

Prerequisites:
  - Calibrated f0g1 sideband (nodes 26 / 26b) and EF_x180, x180, x90.
  - Node 10 (cavity_fock1_T1) and node 11 (cavity_fock1_T2) for the comparison.

Interpreting the result:
  Echo does not refocus photon loss, so T2echo is bounded above by 2 * T1.  With the
  cavity T1 in the 15-20 ms range that ceiling is 30-40 ms, and the useful signal is
  the ratio T2echo / T2ramsey, which the plot annotates.

State update:
  - cavity_mode.extras["T2echo"]  (seconds)
    CavityMode has no first-class T2echo field (unlike Transmon.T2echo); adding one
    means touching quam-builder, so this writes to extras instead.
"""


node = QualibrationNode[Parameters, Quam](
    name="11b_cavity_fock1_T2echo",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "bob"
    # node.parameters.max_wait_time_in_ns = 22_500_000   # -> 45 ms total echo time
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    n_avg = node.parameters.num_shots
    idle_times = get_idle_times_in_clock_cycles(node.parameters)  # HALF delay, clock cycles

    cavity_mode = _get_cavity_mode(node)
    pair = _get_pair(node)

    sideband_drive = getattr(pair, "sideband_drive", None) if pair is not None else None
    chi_hz = float(pair.chi) if (pair is not None and getattr(pair, "chi", None) is not None) else 0.0
    if sideband_drive is None:
        raise ValueError(
            "No sideband_drive found in the CavityTransmonPair. "
            "Run the f0g1 sideband calibration nodes (26 / 26b) first."
        )
    node.namespace["sideband_drive"] = sideband_drive

    displaced_threshold = None
    if node.parameters.use_state_discrimination and node.parameters.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None) if pair is not None else None
        if _t is not None:
            displaced_threshold = float(_t)

    node.log(
        f"Fock|1> T2 echo on '{node.parameters.mode_name}': "
        f"total echo time {2 * 4 * int(idle_times[0])} ns ... "
        f"{2 * 4 * int(idle_times[-1]) * 1e-6:.1f} ms, {len(idle_times)} points"
    )

    # x axis is the TOTAL echo time: 4 ns per clock cycle, two arms.
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "idle_time": xr.DataArray(2 * 4 * idle_times, attrs={"long_name": "total echo time", "units": "ns"}),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        t = declare(int)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        if node.parameters.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                with for_each_(t, idle_times):
                    for i, qubit in multiplexed_qubits.items():
                        qubit_IF = int(qubit.xy.intermediate_frequency)

                        # Cavity is in vacuum for every transmon pulse in this
                        # sequence (the photon only exists during the two arms),
                        # so all frequencies are the Fock-0 ones.
                        ef_if_0 = pair.ef_if_at_fock(qubit, 0)
                        sb_rf_0 = pair.get_transition_rf(0)
                        target_if_0 = int(sideband_drive.intermediate_frequency) + int(
                            sb_rf_0 - sideband_drive.RF_frequency
                        )
                        tr_0 = pair.transitions.get("f0g1")
                        flat_top_clk_0 = (
                            (tr_0.pi_flat_top_length_ns // 4) if (tr_0 and tr_0.pi_flat_top_length_ns) else None
                        )

                        # -- 1. Reset cavity and qubit ------------------------
                        _cavity_reset_kwargs = dict(
                            sideband_drive=sideband_drive,
                            qubit_thermalization_time=qubit.thermalization_time,
                            fock_n=node.parameters.cavity_active_cooling_fock_n,
                            sideband_pulse_duration_ns=node.parameters.sideband_pulse_duration_ns,
                            chi_hz=chi_hz,
                            pair=pair,
                        )
                        if node.parameters.cavity_reset_type == "active_sideband_v2":
                            _cavity_reset_kwargs.update(
                                qubit=qubit,
                                n_repeats=node.parameters.cavity_active_cooling_n_repeats,
                            )
                        cavity_mode.reset(
                            node.parameters.cavity_reset_type,
                            node.parameters.simulate,
                            log_callable=node.log,
                            **_cavity_reset_kwargs,
                        )
                        qubit.xy.wait(qubit.thermalization_time // 4)
                        align()

                        # -- 2. Create cavity superposition (|0>+|1>)/sqrt(2) --
                        qubit.xy.update_frequency(qubit_IF)
                        qubit.xy.play("x90")  # ge pi/2  -> (|g> + |e>)/sqrt(2)
                        align()

                        qubit.xy.update_frequency(ef_if_0)
                        qubit.xy.play("EF_x180")  # ef pi -> (|g,0> + |f,0>)/sqrt(2)
                        align()

                        sideband_drive.update_frequency(target_if_0)
                        align()

                        pair.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_0)
                        align()  # -> (|g,0> + |g,1>)/sqrt(2)

                        # -- 3. First arm -------------------------------------
                        sideband_drive.wait(t)
                        align()

                        # -- 4. Swap out and refocus in the transmon manifold --
                        pair.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_0)
                        align()  # -> (|g,0> + |f,0>)/sqrt(2)

                        # ef pi -> ge pi -> ef pi exchanges the |g,0> and |f,0>
                        # amplitudes, which is the echo pi on this qubit.
                        qubit.xy.update_frequency(ef_if_0)
                        qubit.xy.play("EF_x180")  # |f,0> -> |e,0>
                        align()

                        qubit.xy.update_frequency(qubit_IF)
                        qubit.xy.play("x180")  # |g,0> <-> |e,0>
                        align()

                        qubit.xy.update_frequency(ef_if_0)
                        qubit.xy.play("EF_x180")  # |e,0> -> |f,0>
                        align()

                        # -- 5. Swap back in and run the second arm -----------
                        pair.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_0)
                        align()  # -> (|g,0> + |g,1>)/sqrt(2), amplitudes exchanged

                        sideband_drive.wait(t)
                        align()

                        # -- 6. Close the echo --------------------------------
                        pair.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_0)
                        align()  # -> (|g,0> + |f,0>)/sqrt(2)

                        qubit.xy.update_frequency(ef_if_0)
                        qubit.xy.play("EF_x180")  # |f,0> -> |e,0>
                        align()

                        qubit.xy.update_frequency(qubit_IF)
                        qubit.xy.play("x90")  # ge pi/2 closes the echo
                        align()

                        reset_frame(sideband_drive.name)

                        # -- 7. Measure ---------------------------------------
                        qubit.readout_state(
                            state[i] if node.parameters.use_state_discrimination else None,
                            I=I[i],
                            Q=Q[i],
                            I_st=I_st[i],
                            Q_st=Q_st[i],
                            state_st=state_st[i] if node.parameters.use_state_discrimination else None,
                            threshold=displaced_threshold,
                        )

                    align()

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                I_st[i].buffer(len(idle_times)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(idle_times)).average().save(f"Q{i + 1}")
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(len(idle_times)).average().save(f"state{i + 1}")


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
    if node.parameters.use_state_discrimination and node.parameters.use_confusion_matrix_correction:
        node.results["ds_raw"] = apply_confusion_matrix_correction(node.results["ds_raw"], node.namespace["qubits"])
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    log_fitted_results(node.results["fit_results"], log_callable=node.log)

    # The number this node exists to produce: echo against the Ramsey it is testing.
    cavity_mode = _get_cavity_mode(node)
    T2ramsey_s = getattr(cavity_mode, "T2ramsey", None)
    if T2ramsey_s:
        for q_name, res in node.results["fit_results"].items():
            if res["success"] and np.isfinite(res["T2echo_ns"]):
                ratio = (res["T2echo_ns"] * 1e-9) / float(T2ramsey_s)
                node.log(
                    f"{q_name}: T2echo / T2ramsey = {ratio:.2f} "
                    f"(T2ramsey = {float(T2ramsey_s) * 1e3:.1f} ms from node 11)"
                )
    else:
        node.log("cavity_mode.T2ramsey is not set -- run node 11 to get the comparison.")

    node.outcomes = {
        q_name: ("successful" if res["success"] else "failed") for q_name, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    cavity_mode = _get_cavity_mode(node)
    T2ramsey_s = getattr(cavity_mode, "T2ramsey", None)
    fig = plot_raw_data_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        fit_results=node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        T2ramsey_ns=(float(T2ramsey_s) * 1e9 if T2ramsey_s else None),
    )
    plt.show()
    node.results["figures"] = {"cavity_fock1_T2echo": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    cavity_mode = _get_cavity_mode(node)
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if node.outcomes[q.name] == "failed":
                continue
            T2echo_ns = node.results["fit_results"][q.name]["T2echo_ns"]
            if not np.isfinite(T2echo_ns):
                continue
            cavity_mode.extras["T2echo"] = float(T2echo_ns) * 1e-9
            break


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()


# %%
