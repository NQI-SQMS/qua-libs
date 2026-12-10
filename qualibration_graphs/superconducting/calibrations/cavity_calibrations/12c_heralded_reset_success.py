# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ./LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate import QualibrationNode
from calibration_utils.shared import _get_cavity_mode, _get_pair
from qualibration_libs.parameters import get_qubits
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam
from calibration_utils.heralded_reset_success import (
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
)
from calibration_utils.heralded_reset_success.parameters import Parameters

# %% {Node initialisation}
description = """
        HERALDED CAVITY RESET — SUCCESS RATE

Measures how often the heralded sideband reset ('sideband_feedforward') actually works,
and — the point of the node — whether its own herald can be believed.

Per shot, for each retry budget in max_attempts_sweep:
  1. Pre-reset the cavity (thermal by default; using the heralded reset to condition a
     measurement of the heralded reset would be circular) and reset the transmon.
  2. Prepare Fock |fock_level> up the sideband ladder.
  3. Run the heralded reset, saving its two per-rung streams:
       success  - did the herald report the photon removed on that rung?
       attempts - how many sideband pi + GEF readout cycles that took.
  4. Independently measure P(vacuum) with a photon-number-selective qubit pi at n = 0.
  5. Optionally repeat with no state preparation, giving the readout ceiling that
     P(vacuum) is normalised against.

The headline number is the OVERCLAIM: herald success rate minus measured P(vacuum).
The herald reports whether the transmon ended in |f>, which is a proxy for the photon
having left the cavity. Step 4 measures the cavity itself. A reset that is merely slow
shows up as a low success rate; a reset whose herald is CONFIDENTLY WRONG shows up only
in the gap between the two, and that is the dangerous failure — it silently corrupts
every experiment downstream that trusts the reset.

Expect the overclaim to be ~0 at fock_level = 1, where the herald always fires with the
cavity already empty, and to grow with fock_level, where the upper-rung heralds read the
transmon out with photons still in the cavity and vacuum-calibrated GEF centres
misclassify. Quantifying that growth is what this node is for.

Prerequisites:
  - Calibrated per-rung sideband frequencies and pi lengths for every rung driven.
  - GEF discrimination (gef_centers, GEF_frequency_shift, readout_GEF).
  - A narrow-band selective ge pi pulse, if verify_with_selective_pi is set.

Writes nothing to the QuAM state: this is a characterisation node.
"""

node = QualibrationNode[Parameters, Quam](
    name="12c_heralded_reset_success",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.fock_level = 2
    # node.parameters.max_attempts_sweep = [1, 2, 3, 5, 8]
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    p = node.parameters
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    cavity_mode = _get_cavity_mode(node)
    pair = _get_pair(node)
    if pair is None or getattr(pair, "sideband_drive", None) is None:
        raise ValueError(
            f"No CavityTransmonPair with a sideband_drive for mode_name={p.mode_name!r}."
        )
    sideband_drive = pair.sideband_drive
    node.namespace["cavity_mode"] = cavity_mode
    node.namespace["pair"] = pair
    node.namespace["sideband_drive"] = sideband_drive

    fock_level = max(1, int(p.fock_level))
    budgets = [int(b) for b in p.max_attempts_sweep]
    if not budgets:
        raise ValueError("max_attempts_sweep is empty.")
    # The reset walks rungs top-down, n = fock_level … 1, so its per-rung streams
    # arrive in that order; k = n-1 is the transition index.
    rungs = list(range(fock_level - 1, -1, -1))
    node.namespace["n_rungs"] = len(rungs)
    node.namespace["budgets"] = budgets

    for k in rungs:
        tr = pair.transitions.get(f"f{k}g{k+1}")
        if tr is None or not tr.pi_flat_top_length_ns:
            node.log(
                f"WARNING: rung f{k}g{k+1} has no calibrated pi_flat_top_length_ns. "
                "The heralded reset needs a real pi on every rung it walks; this run "
                "will measure the consequences of not having one."
            )

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "max_attempts": xr.DataArray(
            budgets, attrs={"long_name": "retry budget", "units": ""}
        ),
        "rung": xr.DataArray(rungs, attrs={"long_name": "transition index k", "units": ""}),
    }

    def _pre_reset(qubit):
        cavity_mode.reset(
            p.cavity_pre_reset_type,
            p.simulate,
            log_callable=node.log,
            sideband_drive=sideband_drive,
            qubit=qubit,
            pair=pair,
            qubit_thermalization_time=qubit.thermalization_time,
            fock_n=fock_level,
            chi_hz=float(pair.chi) if pair.chi is not None else None,
            max_attempts=p.cavity_active_cooling_n_repeats,
        )
        qubit.reset(p.reset_type, p.simulate, log_callable=node.log)
        align()

    def _probe_vacuum(qubit, i, I, Q, I_st, Q_st, state, state_st):
        """Independent check: selective pi at n = 0 flips the qubit iff the cavity is
        empty, so a flipped qubit means the reset really worked."""
        align()
        qubit.reset_qubit_active_gef()
        align()
        qubit.xy.update_frequency(pair.ge_if_at_fock(qubit, 0))
        qubit.xy.play(p.selective_pulse_name)
        qubit.xy.update_frequency(int(qubit.xy.intermediate_frequency))
        align(qubit.xy.name, qubit.resonator.name)
        qubit.readout_state(
            state[i] if p.use_state_discrimination else None,
            I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
            state_st=state_st[i] if p.use_state_discrimination else None,
        )

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        I_ref = [declare(fixed) for _ in range(num_qubits)]
        Q_ref = [declare(fixed) for _ in range(num_qubits)]
        I_ref_st = [declare_stream() for _ in range(num_qubits)]
        Q_ref_st = [declare_stream() for _ in range(num_qubits)]
        att_st = [declare_stream() for _ in range(num_qubits)]
        suc_st = [declare_stream() for _ in range(num_qubits)]
        if p.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]
            state_ref = [declare(int) for _ in range(num_qubits)]
            state_ref_st = [declare_stream() for _ in range(num_qubits)]
        else:
            state = state_st = state_ref = state_ref_st = [None] * num_qubits

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < p.num_shots, n + 1):
                save(n, n_st)

                for budget in budgets:  # Python: the budget is a loop bound, not a QUA var
                    for i, qubit in multiplexed_qubits.items():
                        # ---- the run under test -------------------------------
                        _pre_reset(qubit)
                        pair.fock_prep_qua(fock_level, qubit)
                        align()
                        cavity_mode.reset(
                            "sideband_feedforward",
                            p.simulate,
                            log_callable=node.log,
                            sideband_drive=sideband_drive,
                            qubit=qubit,
                            pair=pair,
                            fock_n=fock_level,
                            max_attempts=budget,
                            save_attempts=att_st[i],
                            save_success=suc_st[i],
                        )
                        if p.verify_with_selective_pi:
                            _probe_vacuum(
                                qubit, i, I, Q, I_st, Q_st, state, state_st
                            )

                        # ---- reference trace, no state preparation ------------
                        if p.verify_with_selective_pi and p.measure_reference:
                            _pre_reset(qubit)
                            align()
                            _probe_vacuum(
                                qubit, i, I_ref, Q_ref, I_ref_st, Q_ref_st,
                                state_ref, state_ref_st,
                            )

                    align()

        with stream_processing():
            n_st.save("n")
            n_b, n_r = len(budgets), len(rungs)
            for i in range(num_qubits):
                # the reset saves once per rung, innermost, then once per budget
                att_st[i].buffer(n_r).buffer(n_b).average().save(f"attempts{i + 1}")
                suc_st[i].buffer(n_r).buffer(n_b).average().save(f"success{i + 1}")
                if p.verify_with_selective_pi:
                    I_st[i].buffer(n_b).average().save(f"I{i + 1}")
                    Q_st[i].buffer(n_b).average().save(f"Q{i + 1}")
                    if p.use_state_discrimination:
                        state_st[i].buffer(n_b).average().save(f"state{i + 1}")
                    if p.measure_reference:
                        I_ref_st[i].buffer(n_b).average().save(f"I_ref{i + 1}")
                        Q_ref_st[i].buffer(n_b).average().save(f"Q_ref{i + 1}")
                        if p.use_state_discrimination:
                            state_ref_st[i].buffer(n_b).average().save(
                                f"state_ref{i + 1}"
                            )


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(
        qmm, config, node.namespace["qua_program"], node.parameters
    )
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
                data_fetcher["n"], node.parameters.num_shots, start_time=data_fetcher.t_start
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
    for r in node.results["fit_results"].values():
        r["target_success_rate"] = node.parameters.target_success_rate

    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        q: ("successful" if r["success"] else "failed")
        for q, r in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_raw_data_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        fit_results=node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        fock_level=node.parameters.fock_level,
    )
    plt.show()
    node.results["figures"] = {"heralded_reset_success": fig}


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
