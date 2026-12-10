# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
# %% {Imports}
import matplotlib.pyplot as plt
from dataclasses import asdict

import numpy as np
import xarray as xr

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    QSwitchReset,
)
from calibration_utils.shared import _get_cavity_mode, _get_pair
from calibration_utils.cavity_q_switch_common import (
    make_sequence_helpers,
    resolve_q_switch_context,
)
from qualibration_libs.parameters import get_qubits
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam
from calibration_utils.cavity_q_switch_spectroscopy import (
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
    process_raw_dataset,
)
from calibration_utils.cavity_q_switch_spectroscopy.parameters import Parameters

# %% {Node initialisation}
description = """
        Q-SWITCH PUMP SPECTROSCOPY
Finds the pump frequency that switches the storage cavity's Q, i.e. the frequency at
which the pump parametrically converts cavity photons into the lossy readout resonator.

The mechanism.  The pump turns on a beam-splitter coupling g_bs (a-dag b + a b-dag)
between the storage mode a and the readout resonator b, whose linewidth kappa is some
four orders of magnitude larger.  In the overdamped limit g_bs << kappa the storage mode
adiabatically inherits the resonator's loss at the engineered rate

    Gamma_qs = 4 g_bs^2 / kappa,

so the cavity's quality factor is *switched* down for as long as the pump is on, and the
photons leave through the resonator's output line.  This is a different mechanism from
the sideband cooling of node 12: nothing is routed through the transmon's |f> state, the
rate is a property of the mode rather than of a ladder rung, and one pulse drains an
arbitrary photon distribution.

Sequence (per pump frequency, per shot):
  1. Pre-reset the cavity (``cavity_pre_reset_type``) and thermalize the transmon.
  2. Prepare the test state - Fock |n> via ``pair.fock_prep_qua``, or D(alpha).
  3. Hold the pump at the swept frequency for ``q_switch_duration_ns``.
  4. Wait ``resonator_settle_time_ns`` for the resonator to ring down.  NOT optional:
     the pump dumps the photons *into* the resonator, and reading out too early measures
     the dump instead of the cavity.
  5. Optionally reset the transmon (``final_qubit_reset``, off by default here).
  6. Probe the residual population (``probe_method``) and measure the qubit ge.

P(0), the probability that the probed level is empty, shows a peak at the conversion
frequency.  A Lorentzian is fitted by default - the width is set by Gamma_qs - with a
Gaussian available for the case where slow pump-frequency jitter dominates instead.

Choosing ``q_switch_duration_ns`` is the main thing that shapes the result.  Too short
and nothing drains even on resonance, so there is no feature.  Too long and the drain
saturates across the whole span: P(0) pins near 1 and the peak flattens into a plateau
whose centre means little.  Aim for roughly one 1/e time; once node 30 has measured
``rate_hz``, the right value is 1e9 / rate_hz.

Run this node TWICE, side by side with node 29.  Gamma_qs is quadratic in the pump
amplitude and the pump Stark-shifts its own conversion resonance, so the line measured at
a seed amplitude is not the line at the operating amplitude.  The bring-up graph (node 32)
does this automatically: 28 -> 29 -> 28 -> 30.

Prerequisites:
  - A 'q_switch' wiring line on the CavityTransmonPair, and the Q-switch pulses from
    ``quam_builder.builder.superconducting.pulses.add_q_switch_pulses``.
  - A starting guess for the pump frequency on ``q_switch_drive.RF_frequency``: the
    cavity-to-resonator detuning is the place to start.
  - Calibrated fNgN1 sideband operations on rungs 0 .. fock_level-1 (nodes 06 / 06b),
    for the Fock test state.
  - Calibrated EF_x180, and selective_x180 for probe_method='selective_fock'.
  - Calibrated displacement_alpha_max (test_state='coherent') - node 02.

QuAM state update:
  ``pair.q_switch.RF_frequency``       <- fitted conversion frequency [Hz]
  ``pair.q_switch_drive.RF_frequency`` <- the same, so the channel's inferred IF follows
"""

node = QualibrationNode[Parameters, Quam](
    name="28_cavity_q_switch_spectroscopy",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.frequency_span_in_mhz = 4.0       # narrow, once the line is known
    # node.parameters.q_switch_duration_ns = 5_000      # ~ one 1/e time from node 30
    # node.parameters.q_switch_amplitude_scale = 0.8    # seed before node 29 has run
    # node.parameters.use_gaussian_fit = True
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    params = node.parameters
    n_avg = params.num_shots

    cavity_mode = _get_cavity_mode(node)
    pair = _get_pair(node)
    ctx = resolve_q_switch_context(node, pair, cavity_mode, qubits)
    node.namespace["ctx"] = ctx

    # The frequency the sweep is centred on, recorded so the analysis reports detunings
    # against the frequency the data was taken at even after update_state has moved it.
    node.namespace["q_switch_rf_frequency"] = float(
        pair.q_switch.RF_frequency
        if (pair.q_switch is not None and pair.q_switch.RF_frequency is not None)
        else pair.q_switch_drive.RF_frequency
    )

    # ---- Sweep geometry -------------------------------------------------------
    span = params.frequency_span_in_mhz * u.MHz
    step = params.frequency_step_in_mhz * u.MHz
    dfs = np.arange(-span / 2, +span / 2, step, dtype=np.int32)
    node.namespace["dfs"] = dfs
    node.log(
        f"Sweeping the pump over {params.frequency_span_in_mhz:g} MHz in "
        f"{len(dfs)} steps of {params.frequency_step_in_mhz:g} MHz, around "
        f"{node.namespace['q_switch_rf_frequency'] * 1e-9:.6f} GHz"
    )

    duration_ns = (params.q_switch_duration_ns // 4) * 4
    if duration_ns != params.q_switch_duration_ns:
        node.log(
            f"q_switch_duration_ns rounded down to the 4 ns clock: "
            f"{params.q_switch_duration_ns} -> {duration_ns} ns"
        )
    duration_clk = max(duration_ns // 4, 4)

    amp = params.q_switch_amplitude_scale
    if amp is not None and abs(amp) > ctx["max_amplitude_scale"]:
        raise ValueError(
            f"q_switch_amplitude_scale={amp} exceeds what this channel can play "
            f"({ctx['max_amplitude_scale']:.4f}, from the QUA limit and the converter "
            f"ceiling divided by the stored q_switch_square amplitude). A clipped pump "
            f"broadens and distorts the conversion line."
        )
    node.log(
        f"Pump: {duration_ns} ns flat-top at amplitude_scale="
        f"{amp if amp is not None else 'calibrated/stored'}"
    )

    seq = make_sequence_helpers(node, ctx)

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "detuning": xr.DataArray(
            dfs, attrs={"long_name": "Q-switch pump detuning", "units": "Hz"}
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        f = declare(int)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        use_state = params.use_state_discrimination
        if use_state:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                with for_(*from_array(f, dfs)):
                    for i, qubit in multiplexed_qubits.items():
                        seq["pre_reset"](qubit)
                        seq["prepare_test_state"](qubit)
                        seq["drive_q_switch"](
                            detuning=f, duration_clk=duration_clk, amp=amp
                        )
                        seq["settle"](qubit)
                        seq["reset_qubit_before_probe"](qubit)
                        seq["probe"](qubit)
                        qubit.readout_state(
                            state[i] if use_state else None,
                            I=I[i],
                            Q=Q[i],
                            I_st=I_st[i],
                            Q_st=Q_st[i],
                            state_st=state_st[i] if use_state else None,
                            threshold=ctx["displaced_threshold"],
                        )
                    align()

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                I_st[i].buffer(len(dfs)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(dfs)).average().save(f"Q{i + 1}")
                if use_state:
                    state_st[i].buffer(len(dfs)).average().save(f"state{i + 1}")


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
                data_fetcher.get("n", 0),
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
    if pair is None or pair.q_switch_drive is None:
        node.log("No Q-switch pump found for this mode; skipping QuAM update.")
        return

    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            if not res["success"]:
                node.log(
                    f"[{q_name}] no conversion peak found; leaving the stored pump "
                    "frequency untouched."
                )
                continue

            if pair.q_switch is None:
                # Normally created by add_q_switch_pulses; a load_data_id re-analysis can
                # reach here against a state where that has not run.
                pair.q_switch = QSwitchReset()

            freq_hz = float(res["frequency_hz"])
            pair.q_switch.RF_frequency = freq_hz
            # The channel's intermediate_frequency is a reference to
            # inferred_intermediate_frequency, so writing RF_frequency here is what makes
            # every later play() land on the calibrated line without an update_frequency.
            pair.q_switch_drive.RF_frequency = freq_hz
            node.log(
                f"[{q_name}] q_switch.RF_frequency set to {freq_hz * 1e-9:.6f} GHz "
                f"(moved {res['center_detuning_hz'] * 1e-6:+.3f} MHz), "
                f"FWHM {res['fwhm_hz'] * 1e-6:.3f} MHz"
            )


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_raw_data_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        fit_results=node.results["fit_results"],
        mode_name=node.parameters.mode_name,
    )
    plt.show()
    node.results["figures"] = {"cavity_q_switch_spectroscopy": fig}


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
