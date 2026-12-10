# %% {Imports}
import matplotlib.pyplot as plt
import xarray as xr
from dataclasses import asdict

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_config import Quam
from calibration_utils.ramsey import (
    Parameters,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
)
from qualibration_libs.parameters import get_qubits, get_idle_times_in_clock_cycles
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher
from calibration_utils.shared import propagate_qubit_shift_to_sidebands

# %% {Description}
description = """
        RAMSEY WITH VIRTUAL Z ROTATIONS
The program consists in playing a Ramsey sequence (x90 - idle_time - x90/y90 - measurement) for different idle times.
Instead of detuning the qubit gates, the frame of the second x90 pulse is rotated (de-phased) to mimic an accumulated
phase acquired for a given detuning after the idle time.
This method has the advantage of playing gates on resonance as opposed to the detuned Ramsey.

From the results, one can fit the Ramsey oscillations and precisely measure the qubit resonance frequency and T2*.

Prerequisites:
    - Having calibrated the mixer or the Octave (nodes 01a or 01b).
    - Having calibrated the readout parameters (nodes 02a, 02b and/or 02c).
    - Having calibrated the qubit x180 pulse parameters (nodes 03a_qubit_spectroscopy.py and 04b_power_rabi.py).
    - (optional) Having optimized the readout parameters (nodes 08a, 08b and 08c).
    - Having specified the desired flux point if relevant (qubit.z.flux_point).

State update:
    - The qubit 0->1 frequency: qubit.f_01 & qubit.xy.RF_frequency
    - T2*: qubit.T2ramsey.
"""

node = QualibrationNode[Parameters, Quam](
    name="06a_ramsey", description=description, parameters=Parameters(), machine=Quam.load()
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # You can get type hinting in your IDE by typing node.parameters.
    # node.parameters.qubits = ["q1", "q2"]
    pass


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the sweep axes and generate the QUA program from the pulse sequence and the node parameters."""
    # Class containing tools to help handle units and conversions.
    u = unit(coerce_to_integer=True)
    # Get the active qubits from the node and organize them by batches
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    n_avg = node.parameters.num_shots
    x180_op = node.parameters.x180_operation

    idle_times = get_idle_times_in_clock_cycles(node.parameters)
    detuning = node.parameters.frequency_detuning_in_mhz * u.MHz

    detuning_signs = [-1, 1]
    # Register the sweep axes to be added to the dataset when fetching data
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "idle_time": xr.DataArray(4 * idle_times, attrs={"long_name": "idle times", "units": "ns"}),
        "detuning_signs": xr.DataArray(detuning_signs, attrs={"long_name": "detuning signs"}),
    }

    # Per-qubit IF correction derived from the chosen pulse's detuning field (compile-time)
    corrections = {}  # qubit_name -> int Hz
    if node.parameters.correct_with_pulse_detuning:
        for qubit in qubits:
            pulse = qubit.xy.operations.get(x180_op)
            corrections[qubit.name] = int(getattr(pulse, "detuning", 0)) if pulse is not None else 0
    else:
        for qubit in qubits:
            corrections[qubit.name] = 0

    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        idle_time = declare(int)
        detuning_sign = declare(int)
        virtual_detuning_phases = [declare(fixed) for _ in range(num_qubits)]

        if node.parameters.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            # Initialize the QPU in terms of flux points (flux tunable transmons and/or tunable couplers)
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            # Apply element IF correction once before all averages (compile-time constant)
            for qubit in multiplexed_qubits.values():
                if corrections[qubit.name] != 0:
                    update_frequency(
                        qubit.xy.name,
                        int(qubit.xy.intermediate_frequency) + corrections[qubit.name],
                    )

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                with for_each_(idle_time, idle_times):
                    with for_(*from_array(detuning_sign, detuning_signs)):
                        # --- State initialization ---
                        for i, qubit in multiplexed_qubits.items():
                            reset_frame(qubit.xy.name)

                        # --- Reset ---
                        for i, qubit in multiplexed_qubits.items():
                            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                        align()

                        # --- Qubit drive ---
                        for i, qubit in multiplexed_qubits.items():
                            with if_(detuning_sign == 1):
                                assign(
                                    virtual_detuning_phases[i],
                                    Cast.mul_fixed_by_int(detuning * 1e-9, 4 * idle_time),
                                )
                            with else_():
                                assign(
                                    virtual_detuning_phases[i],
                                    Cast.mul_fixed_by_int(-detuning * 1e-9, 4 * idle_time),
                                )

                            # x90 derived from x180_op at half amplitude
                            # Note: strict_timing_() is not used here because the amp() scaling
                            # on play() introduces a fixed 2-cycle pipeline latency before wait(),
                            # which QOP flags as a timing violation. The overhead is deterministic
                            # (same for every idle_time point) and does not affect the extracted
                            # Ramsey frequency or T2*.
                            qubit.xy.play(x180_op, amplitude_scale=0.5)
                            qubit.xy.wait(idle_time)
                            qubit.xy.frame_rotation_2pi(virtual_detuning_phases[i])
                            qubit.xy.play(x180_op, amplitude_scale=0.5)

                        align()

                        # --- Readout ---
                        for i, qubit in multiplexed_qubits.items():
                            qubit.readout_state(
                                state[i] if node.parameters.use_state_discrimination else None,
                                I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                                state_st=state_st[i] if node.parameters.use_state_discrimination else None,
                            )
                        align()

            # Restore element IF to nominal value after all averages
            for qubit in multiplexed_qubits.values():
                if corrections[qubit.name] != 0:
                    update_frequency(qubit.xy.name, int(qubit.xy.intermediate_frequency))

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                I_st[i].buffer(len(detuning_signs)).buffer(len(idle_times)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(detuning_signs)).buffer(len(idle_times)).average().save(f"Q{i + 1}")
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(len(detuning_signs)).buffer(len(idle_times)).average().save(f"state{i + 1}")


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
        # Display the progress bar
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_shots,
                start_time=data_fetcher.t_start,
            )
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
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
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
    fig_raw_fit = plot_raw_data_with_fit(node.results["ds_raw"], node.namespace["qubits"], node.results["ds_fit"])
    plt.show()
    # Store the generated figures
    node.results["figures"] = {
        "amplitude": fig_raw_fit,
    }


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Update the relevant parameters if the qubit data analysis was successful."""
    x180_op = node.parameters.x180_operation
    use_selective_update = node.parameters.selective_state_update and x180_op != "x180"
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if not node.results["fit_results"][q.name]["success"]:
                continue
            freq_offset = float(node.results["fit_results"][q.name]["freq_offset"])
            if use_selective_update:
                # Store correction in pulse.detuning; do NOT touch f_01 / T2ramsey
                pulse = q.xy.operations.get(x180_op)
                if pulse is not None and hasattr(pulse, "detuning"):
                    pulse.detuning -= freq_offset
            else:
                q.f_01 -= freq_offset
                q.xy.RF_frequency -= freq_offset
                q.T2ramsey = float(node.results["fit_results"][q.name]["decay"])
                # The sideband sits at f_ge + f_ef - f_cav, and ef is derived from ge,
                # so ge enters twice: the sideband lines move by -2 x freq_offset.
                propagate_qubit_shift_to_sidebands(
                    node.machine, q.name, delta_ge_hz=-freq_offset, log_callable=node.log
                )


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
