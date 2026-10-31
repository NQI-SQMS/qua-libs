# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
import matplotlib.pyplot as plt
from dataclasses import asdict
import xarray as xr

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.units import unit
from qualang_tools.results import progress_counter

from qualibrate import QualibrationNode
from quam_config import Quam
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits, get_idle_times_in_clock_cycles
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.common_utils import ensure_gef_readout_pulse, reset_for_gef
from calibration_utils.T1_ef import (
    Parameters,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
    readout_mode,
)


# %% {Node initialisation}
description = """
        T1_ef MEASUREMENT
The sequence prepares the qubit in |f⟩ via two consecutive pi pulses (ge x180 then EF_x180) and
waits a variable idle time.  There are two readout modes.

use_gef_readout = False  (default)
    A final ge x180 maps |e⟩ → |g⟩ before a two-level readout, so the measured quadrature (or the
    ge threshold) decays from the f-state level at short t to the e-state level at long t, where
    |f⟩ → |e⟩ relaxation has run to completion.  A single exponential gives T1_ef.

use_gef_readout = True
    Three-level g/e/f readout: readout_GEF at the GEF-detuned resonator IF, classified by nearest
    centre against resonator.gef_centers.  No mapping pulse is played, because the readout
    resolves |e⟩ and |f⟩ directly.  All three populations p_g, p_e and p_f are recorded against
    idle time and the full |f⟩ → |e⟩ → |g⟩ cascade is fitted, yielding BOTH T1_ef (f→e) and
    T1_ge (e→g) from one dataset.  The fit also absorbs imperfect |f⟩ preparation (p_f0, p_e0)
    and a single depolarizing readout-error floor.  The model neglects direct |f⟩ → |g⟩ decay and
    thermal re-excitation, so the cascade T1_ge is a cross-check, not a replacement for the ge T1
    calibration.

Prerequisites:
    - Having calibrated the ge x180 pulse (nodes 03a, 04b/04c).
    - Having calibrated the EF_x180 pulse (node 13_power_rabi_ef).
    - use_gef_readout only: GEF readout optimized and resonator.gef_centers populated
      (nodes 14a/14b/14c/14e, then 15_iq_blobs_gef).  The node fails early if it is unset.

State update:
    - qubit.extras["T1_ef"]             the |f⟩ relaxation time [s]
    - qubit.extras["T1_ge_from_T1_ef"]  GEF mode only: the cascade e→g time [s].  Deliberately
      not written to qubit.T1, which stays owned by the ge T1 nodes.
"""

node = QualibrationNode[Parameters, Quam](
    name="05b_T1_ef",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.qubits = ["q1"]
    # node.parameters.ef_x180_operation = "EF_x180"
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the T1_ef sweep axes and QUA program."""
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    node.namespace["readout_mode"] = mode = readout_mode(node)
    gef = mode == "gef"

    if gef:
        # readout_GEF has to exist before generate_config() runs in the simulate/execute actions.
        ensure_gef_readout_pulse(qubits, log_callable=node.log)
        # readout_state_gef() subscripts resonator.gef_centers while the program is being built,
        # so a missing classifier would surface as an opaque TypeError deep inside quam-builder.
        # Fail here instead, before the QOP is ever contacted.
        missing = [q.name for q in qubits if getattr(q.resonator, "gef_centers", None) is None]
        if missing:
            raise RuntimeError(
                f"use_gef_readout=True but resonator.gef_centers is not set for {missing}. "
                "Run 15_iq_blobs_gef, which writes gef_centers in raw ADC units, before this node."
            )

    n_avg = node.parameters.num_shots
    idle_times = get_idle_times_in_clock_cycles(node.parameters)
    ef_x180_op = node.parameters.ef_x180_operation
    gef_op = node.parameters.gef_readout_operation

    # The populations are averaged in the QOP and stay 1-D along idle_time, so the sweep axes are
    # the same in both modes and XarrayDataFetcher needs no change.
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "idle_time": xr.DataArray(4 * idle_times, attrs={"long_name": "idle time", "units": "ns"}),
    }

    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        t = declare(int)
        if gef:
            state = [declare(int) for _ in range(num_qubits)]
            # One indicator variable and stream per level. Averaging the 0/1/2 state integer
            # would give p_e + 2*p_f, a single number that cannot separate the two rates, and
            # save_all per-shot streams are 2-D and incompatible with XarrayDataFetcher (see
            # 08d_readout_length_optimization.py).
            pop = [[declare(int) for _ in range(3)] for _ in range(num_qubits)]
            pop_st = [[declare_stream() for _ in range(3)] for _ in range(num_qubits)]
        elif node.parameters.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)
                with for_each_(t, idle_times):
                    # Wait twice the thermalization time for proper |f> state reset
                    for i, qubit in multiplexed_qubits.items():
                        if gef:
                            # Goes through reset_for_gef so reset_type="active_gef" also works
                            # and the GEF-detuned resonator IF is restored afterwards. Its
                            # thermal path waits twice the thermalization time on every channel.
                            reset_for_gef(qubit, node.parameters.reset_type, node.parameters.simulate, u)
                        else:
                            qubit.xy.wait(2 * qubit.thermalization_time // 4)

                    # Prepare |f⟩: ge x180 then EF x180
                    for i, qubit in multiplexed_qubits.items():
                        qubit.align()
                        # Step 1: ge pi pulse → |e⟩
                        qubit.xy.update_frequency(qubit.xy.intermediate_frequency)
                        qubit.xy.play("x180")
                        # Step 2: EF pi pulse → |f⟩ (anharmonicity is stored with its physical sign)
                        qubit.xy.update_frequency(qubit.xy.intermediate_frequency + qubit.anharmonicity)
                        qubit.xy.play(ef_x180_op)
                        # Reset to ge frequency
                        qubit.xy.update_frequency(qubit.xy.intermediate_frequency)
                        qubit.align()
                        # Wait idle_time (|f⟩ decays) on every channel of the qubit, not just the
                        # resonator: in the two-level mode a mapping x180 follows on xy, and an
                        # xy timeline that was not delayed would execute it at the start of the
                        # idle window instead of at its end.
                        qubit.wait(t)

                    if not gef:
                        # Apply ge pi pulse before readout for improved readout fidelity.
                        # GEF readout resolves |e⟩ and |f⟩ directly, so it needs no mapping pulse.
                        for i, qubit in multiplexed_qubits.items():
                            qubit.xy.play("x180")
                    align()

                    # Readout
                    for i, qubit in multiplexed_qubits.items():
                        if gef:
                            qubit.readout_state_gef(state[i], pulse_name=gef_op)
                            for level in range(3):
                                assign(pop[i][level], Cast.to_int(state[i] == level))
                                save(pop[i][level], pop_st[i][level])
                        else:
                            qubit.readout_state(
                                state[i] if node.parameters.use_state_discrimination else None,
                                I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                                state_st=state_st[i] if node.parameters.use_state_discrimination else None,
                            )

                    align()
        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                if gef:
                    for level, label in enumerate(("g", "e", "f")):
                        pop_st[i][level].buffer(len(idle_times)).average().save(f"pop_{label}{i + 1}")
                else:
                    I_st[i].buffer(len(idle_times)).average().save(f"I{i + 1}")
                    Q_st[i].buffer(len(idle_times)).average().save(f"Q{i + 1}")
                    if node.parameters.use_state_discrimination:
                        state_st[i].buffer(len(idle_times)).average().save(f"state{i + 1}")


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report.to_dict()}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Execute the QUA program and fetch the raw dataset."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_shots,
                start_time=data_fetcher.t_start,
            )
        node.log(job.execution_report())
    node.results["ds_raw"] = dataset


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Fit exponential decay to extract T1_ef."""
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    log_fitted_results(node.results["ds_fit"], log_callable=node.log)
    node.outcomes = {
        qubit_name: ("successful" if fit_result["success"] else "failed")
        for qubit_name, fit_result in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the T1_ef decay with fitted curve."""
    fig = plot_raw_data_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
    )
    plt.show()
    node.results["figures"] = {"raw_fit": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Store T1_ef, and in GEF mode the by-product T1_ge, if the fit was successful."""
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if node.outcomes[q.name] == "failed":
                continue
            fit_q = node.results["ds_fit"].sel(qubit=q.name)
            q.extras["T1_ef"] = float(fit_q.tau.values) * 1e-9
            if "tau_ge" in fit_q.coords and bool(fit_q.success_ge.values):
                t1_ge_s = float(fit_q.tau_ge.values) * 1e-9
                # Deliberately not q.T1: that is a primary calibrated quantity owned by the ge T1
                # nodes and read downstream, and the cascade T_e is biased because the model
                # neglects direct f->g decay and thermal re-excitation. Log the ratio instead so
                # the cross-check is one glance.
                q.extras["T1_ge_from_T1_ef"] = t1_ge_s
                if q.T1 is not None:
                    node.log(
                        f"{q.name}: cascade T1_ge = {t1_ge_s * 1e6:.2f} us vs calibrated "
                        f"q.T1 = {q.T1 * 1e6:.2f} us (ratio {t1_ge_s / q.T1:.2f}); q.T1 left untouched."
                    )


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
