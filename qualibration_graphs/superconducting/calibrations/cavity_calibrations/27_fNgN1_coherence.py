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
from quam_config import Quam
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.fNgN1_coherence import (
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
        fNgN1 SIDEBAND COHERENCE (driven vacuum-Rabi) CALIBRATION

Drives the f{k}g{k+1} sideband *continuously* for a swept duration with the qubit
prepared in |f,k>, and reads out g/e/f at the end.  The |f,k> population oscillates
into |g,k+1> and back at 2g while two different envelopes eat into it, and a single
fit separates all three:

    P_f(t) = amp/2 * exp(-kappa1 t) * [1 + exp(-kappa_phi t) * cos(2 g t + phase)]

  - g          from the fringe frequency (tight: precision scales with window length,
               not with shot count),
  - kappa1     from the decay of the oscillation midline -- population leaving the
               {|f,k>, |g,k+1>} manifold entirely (f->e->g relaxation + cavity loss),
  - kappa_phi  from the faster decay of the fringe contrast -- pure dephasing.

The SWAP fidelity then follows in closed form, F = 1 - (pi/4)(kappa1 + kappa_phi/2)/g.

This is the measurement behind Taeyoon's 'alice f0g1 coherence' plots; the model and
the fit seeding are ported from his FitSuite.fit_beamsplitter.

Distinct from its two neighbours, and complementary to both:
  - node 06c (fNgN1 Ramsey)      -> T2ramsey, the *undriven* sideband coherence;
  - node 20  (fNgN1 pulse train) -> decay, one lumped constant from a train of discrete
    calibrated pi-pulses, which also absorbs per-pulse coherent calibration error.
  Node 20 remains the honest end-to-end check of the pulse you actually play; this node
  says what the transition itself can support, and why it falls short.

Sequence (per shot, per duration t):
  0. Reset cavity (thermal or active-sideband) and qubit.
  1. [Fock prep] For j = 0 ... fock_level-1:
       pi_ge -> pi_ef -> sideband_pi(f{j}g{j+1}) -> cavity in |j+1>, qubit in |g>.
  2. pi_ge -> |e> ; pi_ef -> |f>   (qubit now in |f,k>).
  3. Play the f{k}g{k+1} sideband flat-top for duration t.  NO back-swap: the point is
     to watch |f,k> <-> |g,k+1> directly.
  4. gef readout -> P_g, P_e, P_f.

Prerequisites:
  - Calibrated f{k}g{k+1} sideband frequency (node 06).
  - Calibrated EF_x180 pulse.
  - Calibrated gef readout (node 14 / 15_iq_blobs_gef): this node needs the three-state
    discrimination, since P_e is what separates "left the manifold" from "dephased".

Caveat: the model carries no detuning parameter.  Off resonance the fringe runs at
sqrt(4g^2 + Delta^2), so a residual sideband detuning inflates the fitted g -- and with
it the reported fidelity -- without making the fit look any worse.  Run 06 (and 06c for
the refined line) first, and treat g from this node as valid only on resonance.

Parameters:
  - mode_name:   'alice' or 'bob'
  - fock_level:  k in f{k}g{k+1} (0 = f0g1)
  - min/max/duration_step_ns: the flat-top duration sweep.  It must run long enough to
    see the envelopes bend (>~ 1/kappa1) and be sampled finely enough to resolve the
    fringe (>= 8 points per pi/g swap period).

QuAM state update: on success, saves to pair.transitions["f{k}g{k+1}"]:
  ``driven_T1`` [ns], ``driven_Tphi`` [ns], ``swap_fidelity``.
"""

node = QualibrationNode[Parameters, Quam](
    name="27_fNgN1_coherence",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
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

    # Durations are coerced here rather than validated on Parameters: pydantic validators
    # do not fire when a notebook mutates node.parameters after construction.
    min_ns = max(16, (node.parameters.min_duration_ns // 4) * 4)
    max_ns = (node.parameters.max_duration_ns // 4) * 4
    step_ns = max(4, (node.parameters.duration_step_ns // 4) * 4)
    if max_ns <= min_ns:
        raise ValueError(f"max_duration_ns ({max_ns} ns) must exceed min_duration_ns ({min_ns} ns).")
    durations_ns = np.arange(min_ns, max_ns + 1, step_ns, dtype=int)
    durations_cc = (durations_ns // 4).astype(int)
    node.namespace["durations_ns"] = durations_ns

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

    # Warn early rather than let the fit alias: the swap period is pi/g, and g is only
    # known here if 06b has already run.
    tr_k = pair.transitions.get(f"f{k}g{k+1}")
    if tr_k is not None and tr_k.rabi_rate_hz:
        swap_period_ns = 1e9 / (2.0 * float(tr_k.rabi_rate_hz))
        if step_ns > swap_period_ns / 8:
            node.log(
                f"duration_step_ns={step_ns} ns gives only {swap_period_ns / step_ns:.1f} points per "
                f"{swap_period_ns:.0f} ns swap period; the fringe will be undersampled."
            )

    centre_rf = pair.get_transition_rf(k)
    if_offset = int(centre_rf - sideband_drive.RF_frequency)
    target_if = int(sideband_drive.intermediate_frequency) + if_offset

    ge_if_k = pair.ge_if_at_fock(pair_qubit, k)
    ef_if_k = pair.ef_if_at_fock(pair_qubit, k)

    chi_hz = float(pair.chi) if (pair is not None and getattr(pair, "chi", None) is not None) else 0.0

    if node.parameters.cavity_thermalization_time_ns is not None:
        cavity_therm_clk = int(min(max(node.parameters.cavity_thermalization_time_ns // 4, 4), 2_500_000_000))
    else:
        cavity_therm_clk = None

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "duration_ns": xr.DataArray(
            durations_ns,
            attrs={"long_name": f"f{k}g{k+1} drive duration", "units": "ns"},
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        t = declare(int)
        n_st = declare_stream()

        state = [declare(int) for _ in range(num_qubits)]
        p_g = [declare(int) for _ in range(num_qubits)]
        p_e = [declare(int) for _ in range(num_qubits)]
        p_f = [declare(int) for _ in range(num_qubits)]
        p_g_st = [declare_stream() for _ in range(num_qubits)]
        p_e_st = [declare_stream() for _ in range(num_qubits)]
        p_f_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                with for_(*from_array(t, durations_cc)):
                    for i, qubit in multiplexed_qubits.items():
                        # -- Fock state preparation --------------------------
                        pair.fock_prep_qua_filtered(
                            k,
                            qubit,
                            mode="retry",
                            reset_fn=_prep_reset_fn,
                            **_prep_kwargs,
                        )

                        # -- Prepare qubit in |f,k> --------------------------
                        qubit.xy.update_frequency(ge_if_k)
                        qubit.xy.play("x180")
                        qubit.xy.update_frequency(ef_if_k)
                        qubit.xy.play("EF_x180")

                        # -- Continuous sideband drive of swept duration -----
                        sideband_drive.update_frequency(target_if)
                        align(qubit.xy.name, sideband_drive.name)
                        pair.play_sideband_flattop(flat_top_duration_clk=t)

                        # -- gef readout (no back-swap) ----------------------
                        # Reading g/e/f directly is the whole point: P_f carries the
                        # fringe, and P_e is what makes kappa1 and kappa_phi separable.
                        align(sideband_drive.name, qubit.xy.name, qubit.resonator.name)
                        qubit.xy.update_frequency(ge_if_k)
                        qubit.readout_state_gef(state[i])
                        assign(p_g[i], Cast.to_int(state[i] == 0))
                        assign(p_e[i], Cast.to_int(state[i] == 1))
                        assign(p_f[i], Cast.to_int(state[i] == 2))
                        save(p_g[i], p_g_st[i])
                        save(p_e[i], p_e_st[i])
                        save(p_f[i], p_f_st[i])

                        # -- Reset cavity and qubit --------------------------
                        if cavity_therm_clk is not None and node.parameters.cavity_reset_type == "thermal":
                            if not node.parameters.simulate:
                                cav_mode.wait(cavity_therm_clk)
                        else:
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
            for i in range(num_qubits):
                p_g_st[i].buffer(len(durations_cc)).average().save(f"state_g{i + 1}")
                p_e_st[i].buffer(len(durations_cc)).average().save(f"state_e{i + 1}")
                p_f_st[i].buffer(len(durations_cc)).average().save(f"state_f{i + 1}")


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
    node.results["figures"] = {f"f{k}g{k+1}_coherence": fig}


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
            pair.transitions[tr_key].driven_T1 = res["driven_T1_ns"]
            pair.transitions[tr_key].driven_Tphi = res["driven_Tphi_ns"]
            pair.transitions[tr_key].swap_fidelity = res["swap_fidelity"]
            node.log(
                f"[{q_name}] {tr_key}: 1/kappa1 = {res['driven_T1_ns'] * 1e-3:.1f} us, "
                f"1/kappa_phi = {res['driven_Tphi_ns'] * 1e-3:.1f} us, "
                f"g/2pi = {res['g_hz'] * 1e-6:.5f} MHz, "
                f"SWAP fidelity = {res['swap_fidelity']:.4f}"
            )
            break  # single sideband drive per mode


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
