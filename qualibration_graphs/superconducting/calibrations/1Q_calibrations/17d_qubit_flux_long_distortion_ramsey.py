# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Ramsey-based qubit flux long distortion characterization and filter design."""


# %%

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from calibration_utils.qubit_flux_long_distortion_qubitspec import _to_python
from calibration_utils.qubit_flux_long_distortion_ramsey import (
    Parameters,
    annotate_branch_risk,
    fit_raw_data,
    log_fitted_results,
    plot_fit,
    process_raw_dataset,
)
from qm.qua import *
from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualibrate import QualibrationNode
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam


# %%
description = """
Long qubit flux distortion characterization using Ramsey interferometry.

This protocol measures the effective qubit flux-line step response by playing a long
qubit flux pulse and probing the qubit frequency at variable delay times using a
Ramsey sequence with frame rotation.  A reference Ramsey measurement (without the long
flux pulse) is acquired for baseline subtraction.

Workflow:
For each qubit, sweep the frame rotation and the delay time after the onset of the
qubit flux pulse.  At each delay a Ramsey sequence (x90 – wait – frame_rotation – x90)
is played while a short flux probe pulse with amplitude `ramsey_flux_amplitude` is applied
during the Ramsey wait window.
Analysis: fit the frame-rotation oscillation to extract the Ramsey phase at each time,
subtract the reference phase, convert to detuning, map to flux via the dispersion curve,
and fit a sum of decaying exponentials.
State update (optional): write the fitted exponential filter to the qubit's
z.opx_output.exponential_filter.

Prerequisites
- A valid rotation angle and threshold if using state discrimination.
- Calibrated XYZ delay.
- Calibrated x90 pulse.
- Qubit spectroscopy vs flux (node 09) with freq_vs_flux_01_quad_term stored for each
  measured qubit.

Outputs and state updates
- Results: processed dataset (including intermediate phase, detuning, flux), fit results,
  and figures are saved under `node.results`.
- If `update_state=True` and fits succeed, the script updates the qubit at
  `z.opx_output.exponential_filter` with the cascade coefficients `(A_c, tau_c)`.
REMINDER: Adding digital filters will add a global delay — need to recalibrate IQ blobs
(rotation_angle & ge_threshold) and XYZ delay.

Ref: https://arxiv.org/abs/2111.13504
"""

node = QualibrationNode[Parameters, Quam](
    name="19b_qubit_flux_long_distortion_ramsey",
    description=description,
    parameters=Parameters(),
    machine = Quam.load()
)


# %% {Custom_param}
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Allow the user to locally set the node parameters."""
    # node.parameters.update_state = True
    # node.parameters.load_data_id = 10954
    pass


# Instantiate machine
stored_machine = Quam.load()

# Store fit configuration set from GUI so it survives load_from_id round-trips.
loaded_n_exponentials = node.parameters.n_exponentials
stored_gui_update_flag = node.parameters.update_state_from_GUI


# %% {Create_qua_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the sweep axes and generate the QUA program for Ramsey vs qubit flux measurement."""
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    # Time sweep — linear or log scale
    if node.parameters.time_axis == "linear":
        times = np.arange(
            node.parameters.min_wait_time_in_ns // 4,
            node.parameters.duration_in_ns // 4,
            max(node.parameters.time_step_in_ns, 4) // 4,
            dtype=np.int32,
        )
    else:
        times = np.logspace(
            np.log10(max(node.parameters.min_wait_time_in_ns // 4, 1)),
            np.log10(max(node.parameters.duration_in_ns // 4, 2)),
            max(node.parameters.time_step_num, 3),
            dtype=np.int32,
        )
        times = np.unique(times)

    qubit_flux_amp = node.parameters.qubit_flux_amplitude_in_v
    frames = np.arange(0, 1, 1 / node.parameters.num_frame_rotations)
    ref_amplitudes = node.parameters.ramsey_flux_amplitude_in_v + np.linspace(
        -node.parameters.ramsey_flux_sweep_range_in_v,
        node.parameters.ramsey_flux_sweep_range_in_v,
        node.parameters.num_ramsey_flux_points,
    )
    node.namespace["ref_amplitudes"] = ref_amplitudes

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "frame": xr.DataArray(frames, attrs={"long_name": "frame rotation", "units": "2π"}),
        "time": xr.DataArray(4 * times, attrs={"long_name": "Ramsey sequence time", "units": "ns"}),
    }

    with program() as qua_prog:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        I_ref, I_st_ref, Q_ref, Q_st_ref, _, _ = node.machine.declare_qua_variables()
        if node.parameters.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]
            state_st_ref = [declare_stream() for _ in range(num_qubits)]

        frame = declare(fixed)
        t_delay = declare(int)
        a = declare(fixed)

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            with for_(n, 0, n < node.parameters.num_shots, n + 1):
                save(n, n_st)
                # Reference Ramsey (no long qubit flux pulse)
                with for_(*from_array(a, ref_amplitudes)):
                    with for_(*from_array(frame, frames)):
                        for ii, qubit in multiplexed_qubits.items():
                            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                        align()

                        for ii, qubit in multiplexed_qubits.items():
                            qubit.xy.play("x90")
                            qubit.z.wait(8)
                            qubit.z.align(qubit.xy.name)
                            qubit.z.play(
                                "const",
                                amplitude_scale=a / qubit.z.operations["const"].amplitude,
                                duration=node.parameters.ramsey_wait_time_in_ns // 4,
                            )
                            qubit.z.wait(8)
                            qubit.z.align(qubit.xy.name)
                            qubit.xy.frame_rotation_2pi(frame)
                            qubit.xy.play("x90")
                            align()

                        for ii, qubit in multiplexed_qubits.items():
                            if node.parameters.use_state_discrimination:
                                qubit.readout_state(state[ii])
                                save(state[ii], state_st_ref[ii])
                            else:
                                qubit.resonator.measure("readout", qua_vars=(I_ref[ii], Q_ref[ii]))
                                save(I_ref[ii], I_st_ref[ii])
                                save(Q_ref[ii], Q_st_ref[ii])
                    align()

                # Signal Ramsey (with long qubit flux pulse + variable delay)
                with for_(*from_array(frame, frames)):
                    with for_each_(t_delay, times):
                        for ii, qubit in multiplexed_qubits.items():
                            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                            qubit.wait(times.max())
                        align()

                        for ii, qubit in multiplexed_qubits.items():
                            qubit.z.play(
                                "const",
                                amplitude_scale=qubit_flux_amp / qubit.z.operations["const"].amplitude,
                                duration=node.parameters.flux_settle_time_in_ns // 4,
                            )
                            qubit.xy.wait(node.parameters.flux_settle_time_in_ns // 4 + t_delay)
                            qubit.xy.play("x90")
                            qubit.z.align(qubit.xy.name)
                            qubit.z.wait(8)
                            qubit.z.play(
                                "const",
                                amplitude_scale=node.parameters.ramsey_flux_amplitude_in_v
                                / qubit.z.operations["const"].amplitude,
                                duration=node.parameters.ramsey_wait_time_in_ns // 4,
                            )
                            qubit.z.wait(8)
                            qubit.z.align(qubit.xy.name)
                            qubit.xy.frame_rotation_2pi(frame)
                            qubit.xy.play("x90")
                            align()

                        for ii, qubit in multiplexed_qubits.items():
                            if node.parameters.use_state_discrimination:
                                qubit.readout_state(state[ii])
                                save(state[ii], state_st[ii])
                            else:
                                qubit.resonator.measure("readout", qua_vars=(I[ii], Q[ii]))
                                save(I[ii], I_st[ii])
                                save(Q[ii], Q_st[ii])
                        align()

            if not node.parameters.multiplexed:
                align()

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(len(times)).buffer(node.parameters.num_frame_rotations).average().save(
                        f"state{i + 1}"
                    )
                    state_st_ref[i].buffer(node.parameters.num_frame_rotations).buffer(
                        len(ref_amplitudes)
                    ).average().save(f"state_ref{i + 1}")
                else:
                    I_st[i].buffer(len(times)).buffer(node.parameters.num_frame_rotations).average().save(f"I{i + 1}")
                    Q_st[i].buffer(len(times)).buffer(node.parameters.num_frame_rotations).average().save(f"Q{i + 1}")
                    I_st_ref[i].buffer(node.parameters.num_frame_rotations).buffer(len(ref_amplitudes)).average().save(
                        f"I_ref{i + 1}"
                    )
                    Q_st_ref[i].buffer(node.parameters.num_frame_rotations).buffer(len(ref_amplitudes)).average().save(
                        f"Q_ref{i + 1}"
                    )

    node.namespace["qua_program"] = qua_prog


# %% {Simulate_qua_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    debug = False
    if debug:
        from pathlib import Path
        from qm import generate_qua_script
        file_name = Path(__file__).stem
        with open(Path(__file__).parent.parent / f"{file_name}_debug.py", 'w') as sourceFile:
            print(generate_qua_script(node.namespace["qua_program"], config), file=sourceFile)
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}
    plt.show()


# %% {Execute_qua_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP, execute the QUA program and fetch the raw data."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()

    num_q = len(node.namespace["sweep_axes"]["qubit"])
    qubit_names = [q.name for q in node.namespace["qubits"]]
    ref_handle_names = [f"{prefix}{i + 1}" for i in range(num_q) for prefix in ("state_ref", "I_ref", "Q_ref")]
    frame_coords = node.namespace["sweep_axes"]["frame"].values
    ref_amplitudes = node.namespace["ref_amplitudes"]

    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])

        # The XarrayDataFetcher snapshots `ignore_handles` in its __init__
        # (it builds `self.reduce_results_keys` and the underlying
        # `fetching_tool` once). So we must extend the CLASS attribute BEFORE
        # instantiation and restore it afterwards. The reference handles must
        # be excluded here, otherwise their differently-shaped data would
        # cause a shape-mismatch crash inside `update_dataset`.
        original_ignore_handles = list(XarrayDataFetcher.ignore_handles)
        XarrayDataFetcher.ignore_handles = original_ignore_handles + ref_handle_names
        try:
            data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        finally:
            XarrayDataFetcher.ignore_handles = original_ignore_handles
        # Belt-and-suspenders: also set the instance attribute so older
        # `qualibration_libs` versions that check `self.ignore_handles`
        # at iteration time (instead of snapshotting in __init__) also
        # skip the reference handles.
        data_fetcher.ignore_handles = original_ignore_handles + ref_handle_names

        for dataset in data_fetcher:
            progress_counter(data_fetcher.get("n", 0), node.parameters.num_shots, start_time=data_fetcher.t_start)
        node.log(job.execution_report())

        # On IQCC cloud (CloudResultHandles), `handle.fetch_all()` only
        # returns data for streams that were registered with `fetching_tool`.
        # Because XarrayDataFetcher excluded the ref handles above, we open a
        # separate `fetching_tool` subscription here, with `wait_for_all`
        # mode so it blocks until the server has all values.
        from qualang_tools.results import fetching_tool as _fetching_tool
        _existing_keys = list(job.result_handles.keys())
        _present_ref_keys = [n for n in ref_handle_names if n in _existing_keys]
        _ref_data_map = {}
        if _present_ref_keys:
            try:
                _ref_fetcher = _fetching_tool(job, _present_ref_keys, mode="wait_for_all")
                _ref_results = _ref_fetcher.fetch_all()
                _ref_data_map = dict(zip(_present_ref_keys, _ref_results))
            except Exception as _rf_e:
                node.log(f"ref fetching_tool failed: {_rf_e}")

        for prefix in ("state_ref", "I_ref", "Q_ref"):
            arrays = []
            for i in range(num_q):
                _val = _ref_data_map.get(f"{prefix}{i + 1}")
                if _val is not None:
                    arrays.append(np.asarray(_val))
            if arrays:
                dataset[prefix] = xr.DataArray(
                    np.stack(arrays, axis=0),
                    dims=["qubit", "a", "frame"],
                    coords={"qubit": qubit_names, "a": ref_amplitudes, "frame": frame_coords},
                )

    node.results["ds_raw"] = dataset


# %% {Load_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id

    node.namespace["qubits"] = get_qubits(node)

    node.parameters.n_exponentials = loaded_n_exponentials
    node.parameters.update_state_from_GUI = stored_gui_update_flag
    if node.parameters.update_state_from_GUI:
        node.machine = stored_machine
        node.parameters.update_state = True
        print("State update from GUI is enabled")


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Process raw dataset, extract Ramsey phase, compute flux response, and fit exponentials."""
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    ds_fit, fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["ds_fit"] = ds_fit
    node.results["fit_results"] = {k: _to_python(v) for k, v in fit_results.items()}
    log_fitted_results(fit_results, log_callable=node.log)


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the flux response data with fitted exponential curves."""
    if "ds_fit" not in node.results:
        return
    ds = node.results["ds_fit"]
    qubits = node.namespace["qubits"]
    ds_raw = node.results["ds_raw"]
    signal_key = "state" if "state" in ds_raw.data_vars else "I"
    ref_key = "state_ref" if "state_ref" in ds_raw.data_vars else "I_ref"

    fig_raw_ln = plt.figure()
    ds_raw[signal_key].plot(xscale="linear", ax=fig_raw_ln.gca())
    fig_raw_log = plt.figure()
    ds_raw[signal_key].plot(xscale="log", ax=fig_raw_log.gca())

    fig_proc_ln = plt.figure()
    ds.flux_response.plot(xscale="linear", ax=fig_proc_ln.gca())
    fig_proc_log = plt.figure()
    ds.flux_response.plot(xscale="log", ax=fig_proc_log.gca())

    # If fit_raw_data flagged branch-aliasing risk (phase swing approaching one
    # 2pi window), stamp a visible warning on the flux-response figures — the
    # terminal warning is easy to miss.
    annotate_branch_risk(fig_proc_ln, ds)
    annotate_branch_risk(fig_proc_log, ds)

    figures = {
        "fitted_data": plot_fit(ds, qubits, node.results["fit_results"]),
        "raw_data_linear": fig_raw_ln,
        "raw_data_log": fig_raw_log,
        "flux_response_linear": fig_proc_ln,
        "flux_response_log": fig_proc_log,
    }
    if ref_key in ds_raw.data_vars:
        fig_ref = plt.figure()
        ds_raw[ref_key].plot(x="a", ax=fig_ref.gca())
        figures["ref_data"] = fig_ref

    node.results["figures"] = figures
    plt.show()


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Update IIR filter tabs on qubit z-line if fitting was successful."""
    if not node.parameters.update_state:
        return

    qubits = node.namespace["qubits"]

    for q in qubits:
        z_out = node.machine.qubits[q.name].z.opx_output
        if z_out.exponential_filter is None:
            z_out.exponential_filter = []

    with node.record_state_updates():
        for q in qubits:
            res = node.results["fit_results"].get(q.name)
            if res is None:
                continue
            fit_success = res["fit_successful"]
            if not fit_success:
                continue

            best_a_dc = res["a_dc"]
            components = res["a_tau_tuple"]
            A_list = [amp / best_a_dc for amp, _ in components]
            tau_list = [tau for _, tau in components]
            node.machine.qubits[q.name].z.opx_output.exponential_filter.extend(list(zip(A_list, tau_list)))
            print(f"Updated {q.name} filter to: {node.machine.qubits[q.name].z.opx_output.exponential_filter}")


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    """Save all node results and persist state."""
    node.save()
