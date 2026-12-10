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
from calibration_utils.cavity_q_switch_reset_test import (
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
    process_raw_dataset,
)
from calibration_utils.cavity_q_switch_reset_test.parameters import Parameters

# %% {Node initialisation}
description = """
        Q-SWITCH CAVITY RESET TEST
Measures how fast the Q-switch drains the cavity, and how long the pump has to be held to
reach a target fidelity.  This is the node that produces the duration the reset is
actually run at.

At the pump frequency from node 28 and the amplitude from node 29, the pump duration is
swept and the residual cavity population probed.  Because the Q-switch is linear
single-mode loss - the pump makes the storage mode decay at Gamma_qs = 4 g_bs^2 / kappa -
the surviving population is a plain exponential, so BOTH of these are reported and they
answer different questions:

  * ``rate_hz`` and the 1/e time - the physics.  Compare against node 29's
    ``rate_at_operating_hz``; the two agreeing is the end-to-end check that the quadratic
    amplitude model and this exponential describe the same mechanism.
  * ``t_target_ns`` - the engineering.  The shortest duration at which P(0) reaches
    ``target_P0`` *and stays there* (a single noisy point on the rising edge is rejected).
    Taken from the data rather than from the fit, so a floor the exponential does not
    describe cannot inflate it.  This is what is written to the QuAM state.

Contrast with node 12 (sideband active reset), which deliberately fits nothing: that
mechanism is a cascade whose approach to the floor is set by the transmon |f> lifetime
and by thermal offsets, with no clean single-rate form.  This one has one.

Sequence (per pump duration, per shot):
  1. Pre-reset the cavity (``cavity_pre_reset_type``) and thermalize the transmon.
  2. Prepare the test state - Fock |n> via ``pair.fock_prep_qua``, or D(alpha).
  3. Hold the pump for the swept flat-top duration t.
  4. Wait ``resonator_settle_time_ns`` for the resonator to ring down.  Held constant
     across the sweep: the pump dumps the photons into the resonator, and a settle that
     varied with t would bias the fitted rate.
  5. Optionally reset the transmon (``final_qubit_reset``, off by default - nothing is
     routed through |f>).
  6. Probe the residual population and measure the qubit ge.

The baseline point.  ``reset_duration_start_in_ns = 0`` measures the preparation and the
probe with no pump at all, which is the only direct read of the sequence's own infidelity.
``P0_baseline`` reports it, and the node warns when it is large: in that case the photon
was never prepared and every rate fitted on top of it is suspect.

Set ``measure_passive_reference`` to also acquire a timing-matched arm with the pump
amplitude scaled to zero.  The instruction stream and duration are identical, so the
difference separates the engineered decay from the cavity's own, and the ratio is the
speed-up - the figure of merit for the protocol.  For a high-Q SRF cavity the passive arm
will barely decay over this sweep, which is exactly the point.  Doubles the runtime.

Also worth doing once by hand: run with ``fock_level`` = 1, 2, 3.  The Q-switch rate is a
property of the mode and should be essentially level-independent; a rate that falls with
level points at the cavity's self-Kerr detuning the conversion out of resonance, which is
fixed by re-running node 28 at that level.

Runtime scales as num_shots x n_durations x (2 if passive reference) x shot time, and shot
time is dominated by t itself, so trimming ``reset_duration_end_in_ns`` once the rate is
known is the cheapest saving.

Prerequisites:
  - Node 28 (pump frequency) and node 29 (pump amplitude).
  - Calibrated fNgN1 sideband operations on rungs 0 .. fock_level-1 (nodes 06 / 06b).
  - Calibrated EF_x180, and selective_x180 for probe_method='selective_fock'.
  - Calibrated displacement_alpha_max (test_state='coherent') - node 02.

QuAM state update:
  ``pair.q_switch.reset_time``      <- t_target_ns, rounded to 4 ns
  ``pair.q_switch.rate_hz``         <- fitted Gamma_qs
  ``pair.q_switch.passive_rate_hz`` <- same from the passive reference arm
  ``pair.q_switch.speedup``         <- rate_hz / passive_rate_hz
  ``pair.q_switch.P0_max``, ``.target_P0``

Once this has run, ``cavity_mode.reset("q_switch", pair=pair, qubit=qubit)`` is a usable
pre-reset anywhere in the library, including as ``cavity_pre_reset_type='q_switch'`` in
these nodes.
"""

node = QualibrationNode[Parameters, Quam](
    name="30_cavity_q_switch_reset_test",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.reset_duration_end_in_ns = 50_000   # ~ 5 / rate_hz
    # node.parameters.reset_duration_step_in_ns = 500
    # node.parameters.measure_passive_reference = True     # for the speed-up factor
    # node.parameters.target_P0 = 0.995
    # node.parameters.test_state = "coherent"              # end-to-end verification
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
            "WARNING no calibrated q_switch.RF_frequency - run node 28 first, or this "
            "sweep measures an off-resonant pump and will find no drain at all."
        )
    if pair.q_switch is not None and pair.q_switch.amplitude_scale is None:
        node.log(
            "No calibrated q_switch.amplitude_scale (node 29); the pump plays at its "
            "stored pulse amplitude."
        )

    # ---- Sweep geometry -------------------------------------------------------
    t_start = params.reset_duration_start_in_ns
    t_end = params.reset_duration_end_in_ns
    t_step = params.reset_duration_step_in_ns
    if t_step <= 0:
        raise ValueError(f"reset_duration_step_in_ns must be > 0; got {t_step}")
    if t_end < t_start:
        raise ValueError(
            f"reset_duration_end_in_ns ({t_end}) must be >= "
            f"reset_duration_start_in_ns ({t_start})"
        )
    durations_ns = np.arange(t_start, t_end + 1, t_step, dtype=int)
    # QUA plays in 4 ns clock cycles.
    durations_ns = (durations_ns // 4) * 4
    durations_clk = durations_ns // 4
    node.namespace["durations_ns"] = durations_ns

    # A 0 ns flat-top would still play the two sin^2 ramps, so the "no pump" point is not
    # strictly pump-free; it is the shortest pump this pulse shape can deliver, and the
    # ramps are short compared with every other duration in the sweep. Clamp to the 4 ns
    # minimum QUA accepts for a played duration.
    durations_clk = np.maximum(durations_clk, 1)

    node.log(
        f"Sweeping the pump flat-top {durations_ns[0]} -> {durations_ns[-1]} ns in "
        f"{len(durations_ns)} steps of {t_step} ns"
    )
    amp = params.q_switch_amplitude_scale
    if amp is not None and abs(amp) > ctx["max_amplitude_scale"]:
        raise ValueError(
            f"q_switch_amplitude_scale={amp} exceeds what this channel can play "
            f"({ctx['max_amplitude_scale']:.4f}). A clipped pump invalidates the fitted "
            f"rate."
        )

    seq = make_sequence_helpers(node, ctx)
    passive = params.measure_passive_reference

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "reset_duration": xr.DataArray(
            durations_ns,
            attrs={"long_name": "Q-switch pump duration", "units": "ns"},
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        t = declare(int)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        use_state = params.use_state_discrimination
        if use_state:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        if passive:
            Ip = [declare(fixed) for _ in range(num_qubits)]
            Qp = [declare(fixed) for _ in range(num_qubits)]
            Ip_st = [declare_stream() for _ in range(num_qubits)]
            Qp_st = [declare_stream() for _ in range(num_qubits)]
            if use_state:
                statep = [declare(int) for _ in range(num_qubits)]
                statep_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                with for_each_(t, durations_clk.tolist()):
                    # --- Driven arm -------------------------------------------
                    for i, qubit in multiplexed_qubits.items():
                        seq["pre_reset"](qubit)
                        seq["prepare_test_state"](qubit)
                        seq["drive_q_switch"](duration_clk=t, amp=amp)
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

                    # --- Passive reference arm --------------------------------
                    # Identical instruction stream and duration, pump amplitude scaled to
                    # zero: the difference between the arms is the driven dissipation.
                    if passive:
                        for i, qubit in multiplexed_qubits.items():
                            seq["pre_reset"](qubit)
                            seq["prepare_test_state"](qubit)
                            seq["drive_q_switch"](duration_clk=t, amp=0.0)
                            seq["settle"](qubit)
                            seq["reset_qubit_before_probe"](qubit)
                            seq["probe"](qubit)
                            qubit.readout_state(
                                statep[i] if use_state else None,
                                I=Ip[i],
                                Q=Qp[i],
                                I_st=Ip_st[i],
                                Q_st=Qp_st[i],
                                state_st=statep_st[i] if use_state else None,
                                threshold=ctx["displaced_threshold"],
                            )
                        align()

        with stream_processing():
            n_st.save("n")
            n_dur = len(durations_ns)
            for i in range(num_qubits):
                I_st[i].buffer(n_dur).average().save(f"I{i + 1}")
                Q_st[i].buffer(n_dur).average().save(f"Q{i + 1}")
                if use_state:
                    state_st[i].buffer(n_dur).average().save(f"state{i + 1}")
                if passive:
                    # Named Ip/Qp/statep so XarrayDataFetcher groups them into the dataset
                    # variables 'Ip', 'Qp', 'statep'.
                    Ip_st[i].buffer(n_dur).average().save(f"Ip{i + 1}")
                    Qp_st[i].buffer(n_dur).average().save(f"Qp{i + 1}")
                    if use_state:
                        statep_st[i].buffer(n_dur).average().save(f"statep{i + 1}")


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
            if pair.q_switch is None:
                pair.q_switch = QSwitchReset()

            # The rate is worth storing even when the duration target was missed: it is
            # what tells you how much longer the sweep needed to be.
            if res["fit_ok"]:
                pair.q_switch.rate_hz = float(res["rate_hz"])
            if np.isfinite(res["passive_rate_hz"]):
                pair.q_switch.passive_rate_hz = float(res["passive_rate_hz"])
            if np.isfinite(res["speedup"]):
                pair.q_switch.speedup = float(res["speedup"])
            pair.q_switch.P0_max = float(res["P0_max"])
            pair.q_switch.target_P0 = float(res["target_P0"])

            t_ns = res["t_target_ns"]
            if not np.isfinite(t_ns):
                node.log(
                    f"[{q_name}] P(0) never reached {res['target_P0']:g} "
                    f"(best {res['P0_max']:.4f}); leaving q_switch.reset_time untouched. "
                    + (
                        f"At the fitted rate, {res['tau_ns'] * 1e-3:.1f} us per 1/e, "
                        f"reaching the target needs about "
                        f"{res['tau_ns'] * np.log(1 / max(1 - res['target_P0'], 1e-9)) * 1e-3:.1f} us "
                        "- extend reset_duration_end_in_ns past that."
                        if res["fit_ok"]
                        else "No rate was fitted either; check the pump frequency "
                        "(node 28) and amplitude (node 29)."
                    )
                )
                continue

            reset_time_ns = int(round(t_ns / 4)) * 4
            pair.q_switch.reset_time = reset_time_ns
            node.log(
                f"[{q_name}] q_switch.reset_time set to {reset_time_ns} ns "
                f"({reset_time_ns * 1e-3:.2f} us) for P(0) >= {res['target_P0']:g}"
                + (
                    f"; Gamma_qs = {res['rate_hz'] * 1e-3:.2f} kHz "
                    f"(1/e = {res['tau_ns'] * 1e-3:.2f} us)"
                    if res["fit_ok"]
                    else ""
                )
                + (
                    f"; speed-up x{res['speedup']:.0f} over the passive arm"
                    if np.isfinite(res["speedup"])
                    else ""
                )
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
    )
    plt.show()
    node.results["figures"] = {"cavity_q_switch_reset_test": fig}


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
