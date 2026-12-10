# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate import QualibrationNode
from calibration_utils.shared import _get_pair_components, run_until_converged, resolve_qubit_reset_type
from calibration_utils.fock_prep_parity_diagnostic import (
    Parameters,
    process_results,
    log_results,
    plot_population_vs_fock_level,
)
from calibration_utils.fock_prep_parity_diagnostic.analysis import running_mean_estimator
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam

# %% {Node initialisation}
description = """
        FOCK-STATE PREPARATION / PER-STEP PARITY CORRECTION DIAGNOSTIC (21)

Sweeps a list of target Fock levels and reports a cheap population proxy for
each: prepare |N>, then run one extra parity Ramsey check
(CavityTransmonPair.parity_filter_qua) against the parity expected at |N>.
The fraction of shots whose measured parity matches expectation is the
reported "population". This is not full state tomography (see node
13_wigner_tomography_2d for that) -- it is a fast diagnostic meant to compare
Fock-state preparation strategies against each other (and, when
use_convergence_detection is on, to avoid over-averaging).

Preparation strategies (orthogonal choices, same as node 13):
  fock_prep_protocol='sfo' (default)      -- plain sideband ladder, no correction.
  fock_prep_protocol='sfp'                -- per-step transmon-state feedforward retry.
  use_per_step_parity_correction=True     -- per-step cavity-parity check + correction
                                              (CavityTransmonPair.fock_prep_qua_pc).
                                              Mutually exclusive with 'sfp'.

All target Fock levels are prepared once per shot (straight-line QUA, since
each level's sideband ladder has a different, compile-time-fixed length) and
streamed to per-level results.

Convergence detection (opt-in, default off): if enabled, polls the per-shot
outcome at the highest requested Fock level and halts the job early once its
running mean has stabilized (see calibration_utils.shared.run_until_converged),
instead of always collecting the full num_shots.

Prerequisites:
  - Calibrated sideband ladder up to max(fock_levels) (nodes 06-06h).
  - Node 28 (or equivalent): pair.parity_time (or pair.chi) for the parity
    Ramsey wait time used by parity_filter_qua.
"""

node = QualibrationNode[Parameters, Quam](
    name="21_fock_prep_parity_diagnostic",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.fock_levels = [1, 2, 4, 8]
    # node.parameters.use_per_step_parity_correction = True
    pass


node.machine = Quam.load()


# %% {Create QUA program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)

    # Transmon reset between shots, resolved from reset_type (the deprecated
    # use_active_gef_qubit_reset still wins when explicitly set, and says so).
    _qubit_reset_type = resolve_qubit_reset_type(node)
    qubit_list = list(qubits)
    if len(qubit_list) != 1:
        raise ValueError(
            f"21_fock_prep_parity_diagnostic expects exactly one qubit, got {len(qubit_list)}."
        )
    qubit = qubit_list[0]
    node.namespace["qubit"] = qubit

    pair, _, sb_drive, cavity_mode = _get_pair_components(node)
    node.namespace["pair"] = pair
    node.namespace["cavity_mode"] = cavity_mode

    fock_levels = list(node.parameters.fock_levels)
    if not fock_levels:
        raise ValueError("fock_levels must be a non-empty list.")
    node.namespace["fock_levels"] = fock_levels

    use_per_step_pc = node.parameters.use_per_step_parity_correction
    protocol = node.parameters.fock_prep_protocol
    if use_per_step_pc and protocol == "sfp":
        raise ValueError(
            "use_per_step_parity_correction=True is incompatible with "
            "fock_prep_protocol='sfp' (two correction strategies at the same "
            "step granularity) — choose one."
        )
    node.namespace["use_per_step_pc"] = use_per_step_pc
    ff_repeat = node.parameters.sfp_ff_repeat
    sfp_max_retries = node.parameters.sfp_max_retries

    t1_s = getattr(cavity_mode, "T1", 100e-6)
    factor = getattr(cavity_mode, "thermalization_time_factor", 5.0)
    therm_clk = int(np.clip(t1_s * factor * 1e9 / 4, 4, 2_500_000_000))
    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0

    n_avg = node.parameters.num_shots

    def _do_cavity_reset():
        if node.parameters.cavity_reset_type in ("sideband_cooling", "active_sideband"):
            cavity_mode.reset(
                "sideband_cooling", node.parameters.simulate, log_callable=node.log,
                sideband_drive=sb_drive, qubit=qubit,
                qubit_thermalization_time=qubit.thermalization_time,
                fock_n=node.parameters.cavity_active_cooling_fock_n,
                sideband_pulse_duration_ns=node.parameters.sideband_pulse_duration_ns,
                chi_hz=chi_hz, pair=pair,
            )
        elif node.parameters.cavity_reset_type in ("sideband_cooling_gef", "active_sideband_v2"):
            cavity_mode.reset(
                "sideband_cooling_gef", node.parameters.simulate, log_callable=node.log,
                sideband_drive=sb_drive, qubit=qubit,
                qubit_thermalization_time=qubit.thermalization_time,
                fock_n=node.parameters.cavity_active_cooling_fock_n,
                sideband_pulse_duration_ns=node.parameters.sideband_pulse_duration_ns,
                chi_hz=chi_hz, pair=pair,
                n_repeats=node.parameters.cavity_active_cooling_n_repeats,
            )
        elif node.parameters.cavity_reset_type == "sideband_feedforward":
            cavity_mode.reset(
                "sideband_feedforward", node.parameters.simulate, log_callable=node.log,
                sideband_drive=sb_drive, qubit=qubit, pair=pair,
                fock_n=node.parameters.cavity_active_cooling_fock_n,
                max_attempts=node.parameters.cavity_active_cooling_n_repeats,
            )
        else:
            cavity_mode.cavity_mode_drive.wait(therm_clk)

    def _do_qubit_reset():
        qubit.reset(_qubit_reset_type, node.parameters.simulate, log_callable=node.log)

    with program() as prog:
        n = declare(int)
        n_st = declare_stream()
        I_pf = declare(fixed)
        pf_accepted = declare(bool)
        accepted_st = [declare_stream() for _ in fock_levels]
        if use_per_step_pc:
            n_corrections = declare(int)
            n_corr_st = [declare_stream() for _ in fock_levels]

        node.machine.initialize_qpu(target=qubit)

        with for_(n, 0, n < n_avg, n + 1):
            save(n, n_st)
            for i, level in enumerate(fock_levels):
                _do_cavity_reset()
                _do_qubit_reset()
                align()

                if use_per_step_pc:
                    assign(n_corrections, 0)
                if level > 0:
                    if use_per_step_pc:
                        pair.fock_prep_qua_pc(level, qubit, n_corrections=n_corrections)
                    elif protocol == "sfp":
                        pair.fock_prep_qua_sfp(level, qubit, ff_repeat, sfp_max_retries)
                    else:  # sfo
                        pair.fock_prep_qua(level, qubit)
                align()

                expected_parity_level = "odd" if (level % 2 == 1) else "even"
                qubit.xy.update_frequency(pair.ge_if_at_fock(qubit, level))
                pair.parity_filter_qua(qubit, expected_parity_level, I_pf, pf_accepted)
                save(pf_accepted, accepted_st[i])
                if use_per_step_pc:
                    save(n_corrections, n_corr_st[i])
                align()

        with stream_processing():
            n_st.save("n")
            for i, level in enumerate(fock_levels):
                accepted_st[i].boolean_to_int().average().save(f"accepted_level_{level}")
                accepted_st[i].boolean_to_int().save_all(f"accepted_level_{level}_raw")
                if use_per_step_pc:
                    n_corr_st[i].average().save(f"n_corrections_level_{level}")

    node.namespace["qua_program"] = prog
    node.log(
        f"QUA program built — fock_levels={fock_levels}, protocol='{protocol}', "
        f"per_step_parity_correction={'on' if use_per_step_pc else 'off'}, "
        f"convergence_detection={'on' if node.parameters.use_convergence_detection else 'off'}"
    )


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report.to_dict()}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    n_avg = node.parameters.num_shots
    fock_levels = node.namespace["fock_levels"]
    use_per_step_pc = node.namespace["use_per_step_pc"]

    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(node.namespace["qua_program"])

        if node.parameters.use_convergence_detection:
            highest_level = max(fock_levels)
            convergence = run_until_converged(
                job,
                handle_name=f"accepted_level_{highest_level}_raw",
                estimator_fn=running_mean_estimator,
                n_max=n_avg,
                chunk_size=node.parameters.convergence_chunk_size,
                rel_tol=node.parameters.convergence_rel_tol,
                n_consecutive=node.parameters.convergence_n_consecutive,
                log_callable=node.log,
            )
            node.results["convergence"] = convergence
        else:
            result_handles = job.result_handles
            n_handle = result_handles.get("n")
            while result_handles.is_processing():
                n_fetched = n_handle.fetch_all()
                count = int(np.atleast_1d(n_fetched)[-1]) if n_fetched is not None else 0
                progress_counter(count, n_avg)
            result_handles.wait_for_all_values()

        node.log(job.execution_report())

        # Order-matched lists (not dicts keyed by level) so this round-trips
        # cleanly through JSON serialization on save/reload.
        accepted_fraction = []
        n_corrections = [] if use_per_step_pc else None
        for level in fock_levels:
            accepted_fraction.append(
                float(job.result_handles.get(f"accepted_level_{level}").fetch_all())
            )
            if use_per_step_pc:
                n_corrections.append(
                    float(job.result_handles.get(f"n_corrections_level_{level}").fetch_all())
                )

    # Store under node.results (not just node.namespace) so these survive a
    # later load_data_id reload, matching the convention in 13_wigner_tomography_2d.
    node.results["fock_levels"] = fock_levels
    node.results["accepted_fraction"] = accepted_fraction
    node.results["n_corrections"] = n_corrections


# %% {Load historical data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["fock_levels"] = node.results["fock_levels"]


# %% {Analyse data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    fock_levels = node.namespace["fock_levels"]
    results = process_results(
        fock_levels,
        node.results["accepted_fraction"],
        node.results.get("n_corrections"),
    )
    node.results["fock_prep_diagnostic"] = results
    log_results(results, node.parameters.use_per_step_parity_correction, log_callable=node.log)
    node.outcomes = {"diagnostic": "successful"}


# %% {Plot data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    results = node.results["fock_prep_diagnostic"]
    title = (
        f"mode={node.parameters.mode_name}, protocol={node.parameters.fock_prep_protocol}"
        + ("+pc" if node.parameters.use_per_step_parity_correction else "")
    )
    fig = plot_population_vs_fock_level(results, title=title)
    plt.show()
    node.results["figures"] = {"population_vs_fock_level": fig}


# %% {Update state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Record a lightweight provenance breadcrumb -- not a calibrated quantity,
    just enough to see from the QuAM state which strategy/result a given pair
    was last diagnosed with. Does not affect any other node's behaviour."""
    pair, _, _, _ = _get_pair_components(node)
    results = node.results["fock_prep_diagnostic"]
    with node.record_state_updates():
        pair.extras["fock_prep_parity_diagnostic"] = {
            "fock_levels": results["fock_levels"],
            "population": results["population"],
            "use_per_step_parity_correction": node.parameters.use_per_step_parity_correction,
            "fock_prep_protocol": node.parameters.fock_prep_protocol,
            "mean_corrections_per_shot": results.get("mean_corrections_per_shot"),
        }


# %% {Save results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
