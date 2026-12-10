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
from calibration_utils.cavity_q_switch_amplitude import (
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
    process_raw_dataset,
)
from calibration_utils.cavity_q_switch_amplitude.parameters import Parameters

# %% {Node initialisation}
description = """
        Q-SWITCH PUMP AMPLITUDE SWEEP
Chooses the operating pump amplitude for the Q-switch cavity reset, and measures the
pump's coupling efficiency.

The physics.  The pump turns on a beam-splitter coupling g_bs between the storage mode and
the readout resonator, and g_bs is linear in the pump amplitude, so the engineered decay
rate is quadratic:

    Gamma_qs(A) = k A^2,    k = Gamma_qs at amplitude_scale = 1

and at a fixed pump duration t the drained probability follows

    P0(A) = P0_inf (1 - exp(-k A^2 t)).

That is the model fitted here.  ``k`` is the number to compare across cooldowns or
between modes; ``P0_inf`` is the readout and thermal floor, not a property of the pump.

Sequence (per pump amplitude, per shot): identical to node 28 except that the pump
frequency is held at the calibrated line and the amplitude is swept.
  1. Pre-reset the cavity and thermalize the transmon.
  2. Prepare the test state - Fock |n>, or D(alpha).
  3. Hold the pump at the swept amplitude for ``q_switch_duration_ns``.
  4. Wait for the readout resonator to ring down.
  5. Optionally reset the transmon (``final_qubit_reset``, off by default).
  6. Probe the residual population and measure the qubit ge.

Choosing the operating point.  NOT the maximum available amplitude: past the knee of this
curve, extra pump power buys no measurable rate and costs Stark shift on both the qubit
and the cavity, transmon heating, and spurious conversion to other modes.  The node picks
the smallest amplitude that reaches ``target_P0`` and stays there, applies
``amplitude_margin`` so that drift does not drop the reset below target, and clamps the
result to the largest amplitude actually swept.

The failure this node exists to catch.  If P(0) TURNS OVER - rises, peaks, then falls -
the pump is doing something other than draining the cavity.  Two causes, and they are
distinguishable:
  * the waveform is clipping at the converter ceiling.  The node refuses an
    ``amplitude_scale_max`` above what the channel can play, so this should not happen,
    but a pulse amplitude raised by hand since can reintroduce it;
  * the pump is heating the transmon.  Re-run with ``final_qubit_reset=True``: if the
    turnover disappears, that was it.
Either way the operating point is taken at the peak rather than beyond it, and the
turnover is reported in the log and on the figure.

Run node 28 again after this one.  The pump Stark-shifts its own conversion resonance in
proportion to its power, so the line found at a seed amplitude is not the line at the
operating amplitude.  The bring-up graph (node 32) sequences this: 28 -> 29 -> 28 -> 30.

Prerequisites:
  - Node 28, for the pump frequency.
  - The same sideband / selective / GEF prerequisites as node 28.

QuAM state update:
  ``pair.q_switch.amplitude_scale`` <- chosen operating amplitude_scale
"""

node = QualibrationNode[Parameters, Quam](
    name="29_cavity_q_switch_amplitude",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.amplitude_scale_max = 1.0
    # node.parameters.q_switch_duration_ns = 5_000     # ~ 1e9 / rate_hz from node 30
    # node.parameters.target_P0 = 0.95                 # if 0.99 is out of reach
    # node.parameters.final_qubit_reset = True         # to test a suspected turnover
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    params = node.parameters
    n_avg = params.num_shots

    cavity_mode = _get_cavity_mode(node)
    pair = _get_pair(node)
    ctx = resolve_q_switch_context(node, pair, cavity_mode, qubits)
    node.namespace["ctx"] = ctx

    if pair.q_switch is None or pair.q_switch.RF_frequency is None:
        node.log(
            "WARNING no calibrated q_switch.RF_frequency - the pump will sit at the "
            "channel's nominal frequency. Run node 28 first, or this sweep measures the "
            "amplitude dependence of an off-resonant pump (a flat trace)."
        )

    # ---- Sweep geometry -------------------------------------------------------
    a_min = params.amplitude_scale_min
    a_max = params.amplitude_scale_max
    a_step = params.amplitude_scale_step
    if not (0 < a_step):
        raise ValueError(f"amplitude_scale_step must be > 0; got {a_step}")
    if not (a_min < a_max):
        raise ValueError(
            f"amplitude_scale_min ({a_min}) must be below amplitude_scale_max ({a_max})"
        )
    # A clipped waveform flattens the curve exactly like genuine saturation, which is the
    # one thing this node is meant to distinguish - so refuse rather than clip.
    if a_max > ctx["max_amplitude_scale"]:
        raise ValueError(
            f"amplitude_scale_max={a_max} exceeds what this channel can play "
            f"({ctx['max_amplitude_scale']:.4f}, from the QUA amplitude_scale limit and "
            f"the converter ceiling divided by the stored q_switch_square amplitude of "
            f"{float(pair.q_switch_drive.operations['q_switch_square'].amplitude):.4f}). "
            f"Lower amplitude_scale_max, or lower the stored pulse amplitude and re-run."
        )

    amps = np.arange(a_min, a_max + a_step / 2, a_step, dtype=float)
    node.namespace["amps"] = amps
    node.log(
        f"Sweeping amplitude_scale {amps[0]:.3f} -> {amps[-1]:.3f} in {len(amps)} steps "
        f"(channel ceiling {ctx['max_amplitude_scale']:.3f})"
    )

    duration_ns = (params.q_switch_duration_ns // 4) * 4
    if duration_ns != params.q_switch_duration_ns:
        node.log(
            f"q_switch_duration_ns rounded down to the 4 ns clock: "
            f"{params.q_switch_duration_ns} -> {duration_ns} ns"
        )
    duration_clk = max(duration_ns // 4, 4)
    # The analysis converts the fitted dimensionless exponent into a rate with this, so
    # the value that was actually played has to be the one it sees.
    node.parameters.q_switch_duration_ns = duration_ns
    node.log(f"Pump flat-top held at {duration_ns} ns for every amplitude point")

    seq = make_sequence_helpers(node, ctx)

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "amplitude_scale": xr.DataArray(
            amps, attrs={"long_name": "Q-switch pump amplitude_scale", "units": ""}
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        a = declare(fixed)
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

                with for_(*from_array(a, amps)):
                    for i, qubit in multiplexed_qubits.items():
                        seq["pre_reset"](qubit)
                        seq["prepare_test_state"](qubit)
                        seq["drive_q_switch"](duration_clk=duration_clk, amp=a)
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
                I_st[i].buffer(len(amps)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(amps)).average().save(f"Q{i + 1}")
                if use_state:
                    state_st[i].buffer(len(amps)).average().save(f"state{i + 1}")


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
                    f"[{q_name}] no usable amplitude dependence; leaving the stored "
                    "amplitude_scale untouched."
                )
                continue

            if pair.q_switch is None:
                pair.q_switch = QSwitchReset()

            amp = float(res["amplitude_scale"])
            pair.q_switch.amplitude_scale = amp
            node.log(
                f"[{q_name}] q_switch.amplitude_scale set to {amp:.4f}"
                + (
                    f" (expected Gamma_qs = {res['rate_at_operating_hz'] * 1e-3:.2f} kHz, "
                    f"1/e = {1e6 / max(res['rate_at_operating_hz'], 1e-12):.1f} us)"
                    if res["fit_ok"]
                    else " (no rate: the quadratic-exponential fit did not converge)"
                )
            )
            if res["turnover"]:
                node.log(
                    f"[{q_name}] the chosen amplitude sits at the P(0) peak because the "
                    "curve turns over beyond it. Resolve the clipping or heating before "
                    "treating this as the operating point."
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
        q_switch_duration_ns=node.parameters.q_switch_duration_ns,
    )
    plt.show()
    node.results["figures"] = {"cavity_q_switch_amplitude": fig}


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
