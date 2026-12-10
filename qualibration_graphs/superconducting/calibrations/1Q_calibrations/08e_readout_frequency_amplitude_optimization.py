# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
import time
import xarray as xr
from dataclasses import asdict

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import fetching_tool, progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_config import Quam
from calibration_utils.readout_frequency_amplitude_optimization import (
    Parameters,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_fidelity_map,
)
from calibration_utils.iq_blobs.plotting import plot_iq_blobs, plot_confusion_matrices, plot_historams
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher


# %% {Description}
description = """
        READOUT OPTIMISATION: FREQUENCY x AMPLITUDE
The sequence consists in measuring the state of the resonator after thermalization (qubit in |g>) and after
playing a pi pulse to the qubit (qubit in |e>) successively while jointly sweeping the readout frequency and
the readout amplitude. The 'I' & 'Q' quadratures when the qubit is in |g> and |e> are extracted at every
frequency/amplitude point to derive the readout fidelity. The optimal readout frequency and amplitude are
jointly chosen as to maximize the readout fidelity.

Prerequisites:
    - Having calibrated the readout parameters (nodes 02a, 02b and/or 02c).
    - Having calibrated the qubit x180 pulse parameters (nodes 03a_qubit_spectroscopy.py and 04b_power_rabi.py).

State update:
    - The readout frequency: qubit.resonator.f_01 & qubit.resonator.RF_frequency
    - The readout amplitude: qubit.resonator.operations["readout"].amplitude
    - The integration weight angle: qubit.resonator.operations["readout"].integration_weights_angle
    - the ge discrimination threshold: qubit.resonator.operations["readout"].threshold
    - the Repeat Until Success threshold: qubit.resonator.operations["readout"].rus_exit_threshold
    - The confusion matrix: qubit.resonator.confusion_matrix
"""


node = QualibrationNode[Parameters, Quam](
    name="08e_readout_frequency_amplitude_optimization",
    description=description,
    parameters=Parameters(),
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # You can get type hinting in your IDE by typing node.parameters.
    # node.parameters.qubits = ["q1", "q2"]
    pass


# Instantiate the QUAM class from the state file
node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the sweep axes and generate the QUA program from the pulse sequence and the node parameters."""
    # Class containing tools to help handle units and conversions.
    u = unit(coerce_to_integer=True)
    # Get the active qubits from the node and organize them by batches
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    n_runs = node.parameters.num_shots  # Number of runs
    # The frequency sweep around the resonator resonance frequency
    span = node.parameters.frequency_span_in_mhz * u.MHz
    dfs = np.round(np.linspace(-span / 2, +span / 2, node.parameters.frequency_num_points)).astype(int)
    # The readout amplitude sweep, as a log-spaced prefactor of the nominal readout amplitude
    amps = np.logspace(
        np.log10(node.parameters.min_amp_factor),
        np.log10(node.parameters.max_amp_factor),
        node.parameters.num_amps,
    )
    # Register the sweep axes to be added to the dataset when fetching data
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "n_runs": xr.DataArray(np.linspace(1, n_runs, n_runs), attrs={"long_name": "number of shots"}),
        "detuning": xr.DataArray(dfs, attrs={"long_name": "readout frequency", "units": "Hz"}),
        "amp_prefactor": xr.DataArray(amps, attrs={"long_name": "readout amplitude", "units": ""}),
    }
    with program() as node.namespace["qua_program"]:
        Ig, Ig_st, Qg, Qg_st, n, n_st = node.machine.declare_qua_variables()
        Ie, Ie_st, Qe, Qe_st, _, _ = node.machine.declare_qua_variables()
        df = declare(int)
        a = declare(fixed)

        for multiplexed_qubits in qubits.batch():
            # Initialize the QPU in terms of flux points (flux tunable transmons and/or tunable couplers)
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            with for_(n, 0, n < n_runs, n + 1):
                save(n, n_st)
                with for_each_(df, dfs):
                    # --- Frequency detuning ---
                    for i, qubit in multiplexed_qubits.items():
                        # Update the resonator frequencies for all resonators
                        update_frequency(qubit.resonator.name, df + qubit.resonator.intermediate_frequency)

                    with for_(*from_array(a, amps)):
                        # --- Reset ---
                        for i, qubit in multiplexed_qubits.items():
                            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                        align()

                        # --- Readout (|g> state) ---
                        for i, qubit in multiplexed_qubits.items():
                            # Measure the state of the resonators
                            qubit.resonator.measure("readout", qua_vars=(Ig[i], Qg[i]), amplitude_scale=a)
                            # save data to their respective streams
                            save(Ig[i], Ig_st[i])
                            save(Qg[i], Qg_st[i])
                        align()

                        # --- Qubit drive ---
                        for i, qubit in multiplexed_qubits.items():
                            # Play the x180 gate to put the qubits in the excited state
                            qubit.xy.play("x180")
                            # Align the elements to measure after playing the qubit pulses.
                            qubit.align()

                        # --- Readout (|e> state) ---
                        for i, qubit in multiplexed_qubits.items():
                            # Measure the state of the resonators
                            qubit.resonator.measure("readout", qua_vars=(Ie[i], Qe[i]), amplitude_scale=a)
                            # save data to their respective streams
                            save(Ie[i], Ie_st[i])
                            save(Qe[i], Qe_st[i])
                        align()

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                Ig_st[i].buffer(len(amps)).buffer(len(dfs)).buffer(n_runs).save(f"Ig{i + 1}")
                Qg_st[i].buffer(len(amps)).buffer(len(dfs)).buffer(n_runs).save(f"Qg{i + 1}")
                Ie_st[i].buffer(len(amps)).buffer(len(dfs)).buffer(n_runs).save(f"Ie{i + 1}")
                Qe_st[i].buffer(len(amps)).buffer(len(dfs)).buffer(n_runs).save(f"Qe{i + 1}")


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program"""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Simulate the QUA program, generate the waveform report and plot the simulated samples
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    # Store the figure, waveform report and simulated samples
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP, execute the QUA program and fetch the raw data and store it in a xarray dataset called "ds_raw"."""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Execute the QUA program only if the quantum machine is available (this is to avoid interrupting running jobs).
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # The job is stored in the node namespace to be reused in the fetching_data run_action
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])

        # Display the progress bar, driven by the shot counter alone.
        #
        # This node keeps every single shot (the IQ blobs and the fidelity map need
        # them un-averaged), so Ig/Qg/Ie/Qe are buffered over the *whole* sweep and
        # emit their one and only value when the program ends.  Handing those handles
        # to XarrayDataFetcher first would stall the progress bar completely:
        # fetching_tool(mode="live") waits for one value on *every* handle in its
        # constructor, so it blocks for the entire acquisition and then prints a
        # single 100% line. Polling "n" on its own keeps the bar live; the dataset
        # itself still arrives in one piece at the end, which is inherent to
        # retaining single shots.
        counter = fetching_tool(job, ["n"], mode="live")
        while counter.is_processing():
            n = counter.fetch_all()[0]
            if n is not None:
                # "n" comes back as a scalar or a 1-element array depending on the QOP
                # version; progress_counter needs a plain int to format.
                progress_counter(
                    int(np.atleast_1d(n)[-1]),
                    node.parameters.num_shots,
                    start_time=counter.get_start_time(),
                )
            time.sleep(0.5)

        # The job is done, so the fetcher no longer blocks and a single pass collects
        # the fully buffered dataset.
        job.result_handles.wait_for_all_values()
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        data_fetcher.retrieve_latest_data()
        dataset = data_fetcher.update_dataset()
        # Display the execution report to expose possible runtime errors
        node.log(job.execution_report())
    # Register the raw dataset
    node.results["ds_raw"] = dataset


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    # Load the specified dataset
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    # Get the active qubits from the loaded node parameters
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Analyse the raw data and store the fitted data in another xarray dataset "ds_fit" and the fitted results in the "fit_results" dictionary."""
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], node.results["ds_iq_blobs"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    # Log the relevant information extracted from the data analysis
    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        qubit_name: ("successful" if fit_result["success"] else "failed")
        for qubit_name, fit_result in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the raw and fitted data in specific figures whose shape is given by qubit.grid_location."""
    fig_fidelity_map = plot_fidelity_map(node.results["ds_fit"], node.namespace["qubits"])
    fig_iq = plot_iq_blobs(node.results["ds_raw"], node.namespace["qubits"], node.results["ds_iq_blobs"])
    fig_confusion = plot_confusion_matrices(
        node.results["ds_raw"], node.namespace["qubits"], node.results["ds_iq_blobs"]
    )
    fig_histogram = plot_historams(node.results["ds_raw"], node.namespace["qubits"], node.results["ds_iq_blobs"])
    plt.show()
    # Store the generated figures
    node.results["figures"] = {
        "fidelity_map": fig_fidelity_map,
        "iq_blobs": fig_iq,
        "confusion_matrix": fig_confusion,
        "histograms": fig_histogram,
    }


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Update the relevant parameters if the qubit data analysis was successful."""
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if node.outcomes[q.name] == "failed":
                continue

            fit_results = node.results["fit_results"][q.name]
            # Readout frequency
            q.resonator.f_01 = fit_results["optimal_frequency"]
            q.resonator.RF_frequency = fit_results["optimal_frequency"]
            # Readout amplitude and discrimination parameters
            operation = q.resonator.operations["readout"]
            operation.amplitude = fit_results["optimal_amplitude"]
            operation.integration_weights_angle -= float(fit_results["iw_angle"])
            operation.threshold = float(fit_results["ge_threshold"]) * operation.length / 2**12
            operation.rus_exit_threshold = float(fit_results["rus_threshold"]) * operation.length / 2**12
            q.resonator.confusion_matrix = fit_results["confusion_matrix"]


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
