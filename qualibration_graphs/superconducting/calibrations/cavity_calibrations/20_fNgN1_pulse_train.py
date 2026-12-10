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
from quam_config import Quam
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.fNgN1_pulse_train import (
    Parameters,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_raw_data_with_fit,
)
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import SidebandTransition
from calibration_utils.shared import _get_pair_components, fock_prep_kwargs, make_reset_fns, resolve_qubit_reset_type

# %% {Node initialisation}
description = """
        fNgN1 SIDEBAND PULSE-TRAIN FIDELITY CALIBRATION

Implements the "pulse train calibration" protocol of Appendix F in
Fast Sideband Control of a Weakly Coupled Multimode Bosonic Memory
(arXiv:2503.10623, Sec. S6.1).

The qubit is prepared in |f,k⟩ and the calibrated f{k}g{k+1} sideband π-pulse
is applied N times in a row, where N is swept over even values only (so that
the ideal, noiseless outcome is |f,k⟩ again after every N — each pair of
pulses is an identity operation on the |f,k⟩↔|g,k+1⟩ manifold).  The qubit
population that survived in |f,k⟩ is then read out and plotted vs. N; pulse
errors, T1, and dephasing all show up as an exponential decay of this
population with N, and the decay time constant (converted to nanoseconds via
the calibrated per-pulse duration) is stored as the SWAP operation's ``decay``.

Sequence (per shot, per N):
  0. Reset cavity (thermal or active-sideband) and qubit.
  1. [Fock prep] For j = 0 … fock_level-1:
       π_ge → π_ef → sideband_pi(f{j}g{j+1}) → cavity in |j+1⟩, qubit in |g⟩.
  2. π_ge → |e⟩ ; π_ef → |f⟩  (qubit now in |f,k⟩ if fock_level = k).
  3. Apply the calibrated f{k}g{k+1} sideband π-pulse N times.
  4. π_ef (back-swap: maps a surviving |f,k⟩ → |e,k⟩ for readout, exactly as
     in node 06_fNgN1_spectroscopy).
  5. Measure qubit state.  P(|e⟩) after the back-swap ≈ P(|f,k⟩) before it.

Prerequisites:
  - Calibrated f{k}g{k+1} sideband frequency (node 06) and π-pulse length
    (node 06b, ``pi_flat_top_length_ns``).
  - Calibrated EF_x180 pulse.

Parameters:
  - mode_name:      'alice' or 'bob'
  - fock_level:     k in f{k}g{k+1} (0 = f0g1)
  - min/max/step_pulses: even-integer sweep of the pulse-train length N

QuAM state update: on success, saves the decay time constant [ns] to
  ``pair.transitions["f{k}g{k+1}"].decay``.
"""

node = QualibrationNode[Parameters, Quam](
    name="20_fNgN1_pulse_train",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.fock_level = 0
    # node.parameters.mode_name = "alice"
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)

    # Transmon reset between shots, resolved from reset_type (the deprecated
    # use_active_gef_qubit_reset still wins when explicitly set, and says so).
    _qubit_reset_type = resolve_qubit_reset_type(node)
    num_qubits = len(qubits)

    n_avg = node.parameters.num_shots
    k = node.parameters.fock_level

    # Even-only pulse-count sweep: N=0 is the noiseless P_f≈1 anchor point.
    min_p = (node.parameters.min_pulses // 2) * 2
    max_p = (node.parameters.max_pulses // 2) * 2
    step_p = max(2, (node.parameters.step_pulses // 2) * 2)
    n_pulses_array = np.arange(min_p, max_p + 1, step_p, dtype=int)
    node.namespace["n_pulses_array"] = n_pulses_array

    pair, pair_qubit, sideband_drive, cav_mode = _get_pair_components(node)

    # Fock-prep filters. All off by default -> the emitted QUA is unchanged; switch one
    # on and a rejected shot is reset and prepared again (up to max_prep_attempts)
    # instead of being discarded, so the dataset shape and analysis are untouched.
    _prep_kwargs = fock_prep_kwargs(node)
    if any(_prep_kwargs[_k] for _k in ("use_vacuum_filter", "use_ff_filter", "use_parity_filter")):
        _cav_reset_fn, _qubit_reset_fn = make_reset_fns(node, pair, pair_qubit, cav_mode, sideband_drive)

        def _prep_reset_fn():
            _cav_reset_fn()
            _qubit_reset_fn()

    else:
        _prep_reset_fn = None
    if sideband_drive is None:
        raise ValueError(
            "No sideband_drive found in the CavityTransmonPair. "
            "Run the f0g1 sideband calibration nodes (06 / 06b) first."
        )

    centre_rf = pair.get_transition_rf(k)
    if_offset = int(centre_rf - sideband_drive.RF_frequency)
    target_if = int(sideband_drive.intermediate_frequency) + if_offset

    tr_k = pair.transitions.get(f"f{k}g{k+1}")
    override_ns = node.parameters.sideband_pulse_duration_ns
    if override_ns is not None:
        flat_top_clk = override_ns // 4
    elif tr_k is not None and tr_k.pi_flat_top_length_ns:
        flat_top_clk = tr_k.pi_flat_top_length_ns // 4
    else:
        raise ValueError(
            f"No calibrated pi_flat_top_length_ns for transition f{k}g{k+1}. "
            "Run node 06b first, or set sideband_pulse_duration_ns."
        )

    chi_hz = float(pair.chi) if (pair is not None and getattr(pair, "chi", None) is not None) else 0.0

    displaced_threshold = None
    if node.parameters.use_state_discrimination and node.parameters.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "n_pulses": xr.DataArray(
            n_pulses_array,
            attrs={"long_name": f"number of f{k}g{k+1} sideband pulses", "units": ""},
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        n_pulses = declare(int)
        i = declare(int)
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

                with for_each_(n_pulses, n_pulses_array.tolist()):
                    for idx, qubit in multiplexed_qubits.items():
                        ge_if_k = pair.ge_if_at_fock(qubit, k)
                        ef_if_k = pair.ef_if_at_fock(qubit, k)

                        # -- Fock state preparation --------------------------
                        pair.fock_prep_qua_filtered(
                            k,
                            qubit,
                            mode="retry",
                            reset_fn=_prep_reset_fn,
                            **_prep_kwargs,
                        )

                        # -- Prepare qubit in |f,k⟩ --------------------------
                        qubit.xy.update_frequency(ge_if_k)
                        qubit.xy.play("x180")
                        qubit.xy.update_frequency(ef_if_k)
                        qubit.xy.play("EF_x180")

                        # -- Pulse train: N calibrated f{k}g{k+1} π-pulses ---
                        align(qubit.xy.name, sideband_drive.name)
                        sideband_drive.update_frequency(target_if)
                        with for_(i, 0, i < n_pulses, i + 1):
                            pair.play_sideband_flattop(flat_top_duration_clk=flat_top_clk)

                        # -- Back-swap: EF_x180 maps surviving |f⟩ → |e⟩ -----
                        align(sideband_drive.name, qubit.xy.name)
                        qubit.xy.update_frequency(ef_if_k)
                        qubit.xy.play("EF_x180")
                        qubit.xy.update_frequency(ge_if_k)

                        # -- Readout ------------------------------------------
                        align(qubit.xy.name, qubit.resonator.name)
                        qubit.readout_state(
                            state[idx] if node.parameters.use_state_discrimination else None,
                            I=I[idx], Q=Q[idx], I_st=I_st[idx], Q_st=Q_st[idx],
                            state_st=state_st[idx] if node.parameters.use_state_discrimination else None,
                            threshold=displaced_threshold,
                        )

                        # -- Reset cavity and qubit ---------------------------
                        cav_mode.reset(
                            node.parameters.cavity_reset_type,
                            node.parameters.simulate,
                            log_callable=node.log,
                            sideband_drive=sideband_drive,
                            qubit_thermalization_time=qubit.thermalization_time,
                            fock_n=node.parameters.cavity_active_cooling_fock_n,
                            sideband_pulse_duration_ns=node.parameters.sideband_pulse_duration_ns,
                            chi_hz=chi_hz,
                            pair=pair,
                            qubit=qubit,
                            max_attempts=node.parameters.cavity_active_cooling_n_repeats,
                        )
                        if _qubit_reset_type == "thermal":
                            qubit.xy.wait(2 * qubit.thermalization_time // 4)
                        else:
                            qubit.reset(_qubit_reset_type, node.parameters.simulate, log_callable=node.log)
                    align()

        with stream_processing():
            n_st.save("n")
            for idx in range(num_qubits):
                I_st[idx].buffer(len(n_pulses_array)).average().save(f"I{idx + 1}")
                Q_st[idx].buffer(len(n_pulses_array)).average().save(f"Q{idx + 1}")
                if node.parameters.use_state_discrimination:
                    state_st[idx].buffer(len(n_pulses_array)).average().save(f"state{idx + 1}")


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
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {q: asdict(v) for q, v in fit_results.items()}

    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        q_name: ("successful" if res["success"] else "failed")
        for q_name, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    k = node.parameters.fock_level
    fig = plot_raw_data_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        k=k,
        mode_name=node.parameters.mode_name,
    )
    plt.show()
    node.results["figures"] = {f"f{k}g{k+1}_pulse_train": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    k = node.parameters.fock_level
    tr_key = f"f{k}g{k+1}"
    pair, _, _, _ = _get_pair_components(node)

    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            if not res["success"]:
                continue
            if tr_key not in pair.transitions:
                pair.transitions[tr_key] = SidebandTransition()
            pair.transitions[tr_key].decay = res["decay_ns"]
            node.log(
                f"[{q_name}] {tr_key} decay set to {res['decay_ns'] * 1e-3:.2f} µs "
                f"({res['tau_pulses']:.1f} pulses)"
            )
            break  # single sideband drive per mode


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
