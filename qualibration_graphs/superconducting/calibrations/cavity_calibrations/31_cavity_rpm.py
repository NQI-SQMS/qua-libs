# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ./LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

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
from calibration_utils.shared import (
    apply_confusion_matrix_correction,
    _get_pair_components,
    resolve_qubit_reset_type,
)
from calibration_utils.cavity_rpm import (
    Parameters,
    CavityRPMFit,
    process_raw_datasets,
    fit_raw_data,
    log_fitted_results,
    plot_cavity_rpm,
)

# %% {Node initialisation}
description = """
        CAVITY RABI POPULATION MEASUREMENT (RPM)  -  mode thermal population

Measures the thermal photon population n_th of a cavity mode.  Alice and Bob are
the same measurement on different modes: set `mode_name` and run it twice.

A direct readout of P(n=1) cannot reach the sub-percent regime, because it is
limited by readout contrast and discrimination fidelity.  RPM sidesteps both by
measuring a RATIO of two Rabi amplitudes taken with the same pulse and the same
readout:

  reference arm -- drive the transition from a deterministically prepared state.
                   Amplitude A_ref = full contrast, standing for P(n=0) ~ 1.
  signal arm    -- the identical drive applied to the undisturbed thermal state.
                   Amplitude A_sig stands for P(n=1).

      P_th = A_sig / (A_sig + A_ref)        n_bar = P_th / (1 - P_th)

Everything common to the two arms divides out.

Three sequences are available (`rpm_method`); they differ only in which axis is
swept and how the cavity photon reaches the transmon, and all three feed the same
estimator:

  'sideband_duration' (default) -- sweep the f{k}g{k+1} sideband duration.
        reference:  pi_ge -> pi_ef -> sideband(t) -> pi_ef  -> readout
        signal:                       sideband(t) -> pi_ef  -> readout
      The closing pi_ef back-swaps |f,k> to |e,k> so plain ge discrimination sees
      full contrast (same trick as node 06b).  Shortest sequence, so the fewest
      ways for a transmon error to masquerade as a photon.  Needs only a
      calibrated sideband FREQUENCY -- the pi length is what is being swept.

  'sideband_ef_amp'  -- map the photon onto |e> with one sideband pi, then run the
      standard transmon EF-amplitude RPM (identical to node 24's sequence):
        prefix:     sideband_pi -> pi_ef          (|g,k+1> -> |f,k> -> |e,k>)
        reference:  pi_ge -> ef(a) -> ef_pi -> pi_ge -> readout
        signal:              ef(a) ->          pi_ge -> readout
      Needs a calibrated sideband pi length (node 06b).

  'selective_ge_amp' -- no sideband.  Sweep the amplitude of a photon-number-
      selective ge pulse at the n=k dressed frequency (reference) and at the
      n=k+1 dressed frequency (signal).  Needs |chi| comfortably above the
      selective pulse bandwidth and a calibrated chi (node 04).  Slowest.

What the result means
---------------------
With `cavity_reset_type='thermal'` (default) this is the EQUILIBRIUM thermal
population.  With an active reset it is instead the residual photon left by that
reset -- a useful number, but not n_th.  The node logs which one it measured and
only writes to QuAM in the thermal case.

When the signal arm shows no oscillation above its own noise, the analysis
reports an UPPER BOUND rather than a value.  That is the honest form of the
published "n_th < 0.1 %" figures, and it is the expected outcome for a good SRF
mode at a few thousand shots.

Systematics to be aware of (they all inflate the answer, never deflate it):
  - residual transmon |e>/|f> population is indistinguishable from a cavity photon
    in the signal arm -> keep `use_active_gef_qubit_reset=True`;
  - sideband pi infidelity and off-resonant driving add to A_sig;
  - so the number this node returns is an upper bound on n_th even when the fit
    resolves an oscillation.

Prerequisites:
    - Calibrated ge and ef transitions (nodes 04b, 13).
    - 'sideband_*': calibrated sideband frequency for rung k (node 06);
      'sideband_ef_amp' additionally needs the pi length (node 06b).
    - 'selective_ge_amp': calibrated chi (node 04) and selective_x180 pulse.
    - Active GEF reset working (node 15) when use_active_gef_qubit_reset=True.

State update (only when cavity_reset_type='thermal'):
    - cavity_mode.extras['thermal_population']
    - cavity_mode.extras['thermal_population_is_upper_bound']
    - cavity_mode.extras['mean_photon_number']
    - cavity_mode.extras['effective_temperature_mK']
    - cavity_mode.extras['thermal_population_method']
"""

node = QualibrationNode[Parameters, Quam](
    name="31_cavity_rpm",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
    # node.parameters.mode_name = "bob"
    # node.parameters.rpm_method = "sideband_ef_amp"
    pass


node.machine = Quam.load()


# %% {QUA program builder}
def _make_rpm_program(node, ctx, is_reference: bool):
    """Build one arm of the RPM.

    The two arms share every element of the sequence except the state preparation
    that gives the reference arm its full contrast -- that is the point, and it is
    why the arms are generated by one function rather than two.
    """
    qubits = ctx["qubits"]
    num_qubits = len(qubits)
    p = node.parameters
    method = ctx["method"]
    k = ctx["rung"]
    pair = ctx["pair"]
    sideband_drive = ctx["sideband_drive"]
    cav_mode = ctx["cav_mode"]
    sweep_vals = ctx["sweep_qua_values"]

    with program() as prog:
        n = declare(int)
        t = declare(int)
        a = declare(fixed)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        if p.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        def emit_point(multiplexed_qubits):
            """Emit the statements for one sweep point, for every multiplexed qubit."""
            for i, qubit in multiplexed_qubits.items():
                qubit_if = int(qubit.xy.intermediate_frequency)

                # -- 1. Reset cavity and transmon -------------------------
                if ctx["cavity_therm_clk"] is not None:
                    if not p.simulate:
                        cav_mode.wait(ctx["cavity_therm_clk"])
                else:
                    cav_mode.reset(
                        p.cavity_reset_type,
                        p.simulate,
                        log_callable=node.log,
                        **ctx["cavity_reset_kwargs"],
                        qubit=qubit,
                        max_attempts=node.parameters.cavity_active_cooling_n_repeats,
                    )
                if _qubit_reset_type == "thermal":
                    qubit.xy.wait(2 * qubit.thermalization_time // 4)
                else:
                    qubit.reset(_qubit_reset_type, node.parameters.simulate, log_callable=node.log)

                # Gate the reset against every element this arm uses.  The
                # cavity's own wait is element-scoped, so without the cavity
                # drive in this list the sequence would start before the mode
                # had thermalised.
                align(qubit.xy.name, qubit.resonator.name, *ctx["extra_align_elements"])

                # -- 2. The arm -------------------------------------------
                if method == "sideband_duration":
                    if is_reference:
                        # Climb to |g,k> (no-op for k=0), then |g,k> -> |f,k>
                        pair.fock_prep_qua(k, qubit)
                        qubit.xy.update_frequency(ctx["ge_if_k"])
                        qubit.xy.play("x180")
                        qubit.xy.update_frequency(ctx["ef_if_k"])
                        qubit.xy.play("EF_x180")

                    align(qubit.xy.name, sideband_drive.name)
                    sideband_drive.update_frequency(ctx["sideband_if"])
                    pair.play_sideband_flattop(flat_top_duration_clk=t)

                    # Back-swap |f,k> -> |e,k> so ge discrimination works
                    align(sideband_drive.name, qubit.xy.name)
                    qubit.xy.update_frequency(ctx["ef_if_k"])
                    qubit.xy.play("EF_x180")
                    qubit.xy.update_frequency(qubit_if)

                elif method == "sideband_ef_amp":
                    # Prefix: move any |g,k+1> photon onto the transmon |e>
                    align(qubit.xy.name, sideband_drive.name)
                    sideband_drive.update_frequency(ctx["sideband_if"])
                    pair.play_sideband_flattop(flat_top_duration_clk=ctx["sideband_pi_clk"])
                    align(sideband_drive.name, qubit.xy.name)
                    qubit.xy.update_frequency(ctx["ef_if_k"])
                    qubit.xy.play(p.ef_operation)

                    # Standard EF RPM on top (node 24's sequence)
                    if is_reference:
                        qubit.xy.update_frequency(ctx["ge_if_k"])
                        qubit.xy.play("x180")
                    qubit.xy.update_frequency(ctx["ef_if_k"])
                    qubit.xy.play(p.ef_operation, amplitude_scale=a)
                    if is_reference:
                        qubit.xy.play(p.ef_operation)  # back-swap
                    qubit.xy.update_frequency(ctx["ge_if_k"])
                    qubit.xy.play("x180")
                    qubit.xy.update_frequency(qubit_if)

                else:  # selective_ge_amp
                    qubit.xy.update_frequency(
                        ctx["ge_if_k"] if is_reference else ctx["ge_if_k1"]
                    )
                    qubit.xy.play(p.selective_operation, amplitude_scale=a)
                    qubit.xy.update_frequency(qubit_if)

                # -- 3. Readout -------------------------------------------
                align(qubit.xy.name, qubit.resonator.name)
                qubit.readout_state(
                    state[i] if p.use_state_discrimination else None,
                    I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                    state_st=state_st[i] if p.use_state_discrimination else None,
                    threshold=ctx["displaced_threshold"],
                )

            align()

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < p.num_shots, n + 1):
                save(n, n_st)
                # The sweep variable differs per method, so the loop is opened in
                # two places rather than stashing a context manager in a variable:
                # a QUA scope has to be entered where it is created.
                if method == "sideband_duration":
                    with for_each_(t, sweep_vals):
                        emit_point(multiplexed_qubits)
                else:
                    with for_(*from_array(a, sweep_vals)):
                        emit_point(multiplexed_qubits)

        with stream_processing():
            n_st.save("n")
            n_points = len(sweep_vals)
            for i in range(num_qubits):
                I_st[i].buffer(n_points).average().save(f"I{i + 1}")
                Q_st[i].buffer(n_points).average().save(f"Q{i + 1}")
                if p.use_state_discrimination:
                    state_st[i].buffer(n_points).average().save(f"state{i + 1}")

    return prog


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    p = node.parameters
    node.namespace["qubits"] = qubits = get_qubits(node)

    # Transmon reset between shots, resolved from reset_type (the deprecated
    # use_active_gef_qubit_reset still wins when explicitly set, and says so).
    _qubit_reset_type = resolve_qubit_reset_type(node)

    # Derived, not validated: node parameters are mutated freely from notebooks and
    # pydantic validators never fire on assignment, so every check lives here.
    if p.probe_fock_level < 1:
        raise ValueError(f"probe_fock_level must be >= 1, got {p.probe_fock_level}.")
    k = p.probe_fock_level - 1  # sideband rung f{k}g{k+1}

    pair, pair_qubit, sideband_drive, cav_mode = _get_pair_components(node)
    if cav_mode is None:
        raise ValueError(f"No cavity mode '{p.mode_name}' found on machine.cavities.")
    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0

    method = p.rpm_method
    needs_sideband = method in ("sideband_duration", "sideband_ef_amp")
    if needs_sideband and sideband_drive is None:
        raise ValueError(
            f"rpm_method='{method}' needs a calibrated sideband drive on the pair. "
            "Run the f0g1 sideband nodes (06, 06b) first, or use "
            "rpm_method='selective_ge_amp'."
        )

    # -- frequencies ---------------------------------------------------------------
    sideband_if = None
    if sideband_drive is not None:
        sb_rf = pair.get_transition_rf(k)
        sideband_if = int(sideband_drive.intermediate_frequency) + int(
            sb_rf - sideband_drive.RF_frequency
        )
    ge_if_k = pair.ge_if_at_fock(pair_qubit, k)
    ef_if_k = pair.ef_if_at_fock(pair_qubit, k)
    ge_if_k1 = pair.ge_if_at_fock(pair_qubit, k + 1)

    if method == "selective_ge_amp" and ge_if_k1 == ge_if_k:
        raise ValueError(
            "The n=k and n=k+1 dressed ge frequencies are identical, so the two arms "
            "would be the same measurement. Calibrate chi (node 04) before using "
            "rpm_method='selective_ge_amp'."
        )

    # -- sideband pi length (needed by 'sideband_ef_amp', and to size the duration
    #    sweep of 'sideband_duration') ----------------------------------------------
    sideband_pi_clk = None
    if needs_sideband:
        try:
            sideband_pi_clk = pair.resolve_flat_top_clk(k, override_ns=p.sideband_pulse_duration_ns)
        except ValueError:
            if method == "sideband_ef_amp" or p.max_duration_ns is None:
                raise
            node.log(
                f"No calibrated pi length for f{k}g{k+1}; using the explicit "
                f"max_duration_ns={p.max_duration_ns} ns for the sweep."
            )

    # -- sweep axis ----------------------------------------------------------------
    if method == "sideband_duration":
        if p.max_duration_ns is not None:
            max_ns = int(p.max_duration_ns)
        else:
            max_ns = int(round(p.n_rabi_periods * 2 * sideband_pi_clk * 4))
        min_ns = max(int(p.min_duration_ns), 4)
        if max_ns <= min_ns:
            raise ValueError(f"max_duration_ns ({max_ns}) must exceed min_duration_ns ({min_ns}).")
        raw_ns = np.linspace(min_ns, max_ns, int(p.duration_num_points))
        sweep_ns = np.unique((np.round(raw_ns / 4) * 4).astype(int))
        sweep_ns = sweep_ns[sweep_ns >= 4]
        sweep_qua_values = (sweep_ns // 4).astype(int).tolist()
        sweep_axis = xr.DataArray(
            sweep_ns.astype(float),
            attrs={"long_name": f"f{k}g{k+1} sideband duration", "units": "ns"},
        )
    else:
        amp_factors = np.arange(p.min_amp_factor, p.max_amp_factor, p.amp_factor_step)
        if len(amp_factors) < 5:
            raise ValueError(
                "The amplitude sweep has fewer than 5 points; widen the range or "
                "reduce amp_factor_step."
            )
        sweep_qua_values = amp_factors
        long_name = (
            "EF amplitude factor" if method == "sideband_ef_amp"
            else "selective ge amplitude factor"
        )
        sweep_axis = xr.DataArray(amp_factors, attrs={"long_name": long_name, "units": ""})

    # -- readout threshold ---------------------------------------------------------
    displaced_threshold = None
    if p.use_state_discrimination and p.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    # -- cavity reset --------------------------------------------------------------
    cavity_therm_clk = None
    if p.cavity_reset_type == "thermal" and p.cavity_thermalization_time_ns is not None:
        cavity_therm_clk = int(min(max(p.cavity_thermalization_time_ns // 4, 4), 2_500_000_000))
    cavity_reset_kwargs = dict(
        sideband_drive=sideband_drive,
        qubit_thermalization_time=pair_qubit.thermalization_time,
        fock_n=p.cavity_active_cooling_fock_n,
        sideband_pulse_duration_ns=p.sideband_pulse_duration_ns,
        chi_hz=chi_hz,
        pair=pair,
    )
    if p.cavity_reset_type in ("sideband_cooling_gef", "active_sideband_v2"):
        cavity_reset_kwargs.update(qubit=pair_qubit, n_repeats=p.cavity_active_cooling_n_repeats)

    measures_equilibrium = p.cavity_reset_type == "thermal"
    node.namespace["measures_equilibrium"] = measures_equilibrium
    node.log(
        f"Cavity RPM on '{p.mode_name}', method='{method}', rung f{k}g{k+1}, "
        f"probing P(n={p.probe_fock_level}) with {len(sweep_qua_values)} sweep points "
        f"x {p.num_shots} shots x 2 arms."
    )
    node.log(
        "Measuring the EQUILIBRIUM thermal population (thermal cavity reset)."
        if measures_equilibrium
        else f"cavity_reset_type='{p.cavity_reset_type}': this measures the RESIDUAL "
             "photon left by the active reset, NOT the equilibrium thermal population. "
             "QuAM will not be updated."
    )
    if not p.use_active_gef_qubit_reset:
        node.log(
            "use_active_gef_qubit_reset=False: residual transmon excitation adds "
            "directly to the signal arm and will inflate the reported population."
        )

    # Elements that the post-reset align must cover, beyond xy and the resonator.
    extra_align_elements = [cav_mode.cavity_mode_drive.name]
    if needs_sideband:
        extra_align_elements.append(sideband_drive.name)

    ctx = dict(
        qubits=qubits,
        method=method,
        rung=k,
        pair=pair,
        sideband_drive=sideband_drive,
        cav_mode=cav_mode,
        sideband_if=sideband_if,
        sideband_pi_clk=sideband_pi_clk,
        ge_if_k=ge_if_k,
        ge_if_k1=ge_if_k1,
        ef_if_k=ef_if_k,
        sweep_qua_values=sweep_qua_values,
        displaced_threshold=displaced_threshold,
        cavity_therm_clk=cavity_therm_clk,
        cavity_reset_kwargs=cavity_reset_kwargs,
        extra_align_elements=extra_align_elements,
    )
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "sweep": sweep_axis,
    }
    node.namespace["qua_program_ref"] = _make_rpm_program(node, ctx, is_reference=True)
    node.namespace["qua_program_sig"] = _make_rpm_program(node, ctx, is_reference=False)


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    # Only the reference arm: it is the longer of the two and contains every pulse.
    samples, fig, wf_report = simulate_and_plot(
        qmm, config, node.namespace["qua_program_ref"], node.parameters
    )
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()

    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.log("Running the reference arm (prepared state, full contrast)...")
        job_ref = qm.execute(node.namespace["qua_program_ref"])
        fetcher_ref = XarrayDataFetcher(job_ref, node.namespace["sweep_axes"])
        for ds_ref in fetcher_ref:
            progress_counter(
                fetcher_ref["n"], node.parameters.num_shots, start_time=fetcher_ref.t_start
            )

        node.log("Running the signal arm (undisturbed thermal state)...")
        job_sig = qm.execute(node.namespace["qua_program_sig"])
        fetcher_sig = XarrayDataFetcher(job_sig, node.namespace["sweep_axes"])
        for ds_sig in fetcher_sig:
            progress_counter(
                fetcher_sig["n"], node.parameters.num_shots, start_time=fetcher_sig.t_start
            )
        node.log(job_sig.execution_report())

    node.results["ds_raw_ref"] = ds_ref
    node.results["ds_raw_sig"] = ds_sig


# %% {Load_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    ds_ref, ds_sig = node.results["ds_raw_ref"], node.results["ds_raw_sig"]
    if node.parameters.use_state_discrimination and node.parameters.use_confusion_matrix_correction:
        ds_ref = apply_confusion_matrix_correction(ds_ref, node.namespace["qubits"])
        ds_sig = apply_confusion_matrix_correction(ds_sig, node.namespace["qubits"])
    ds_ref, ds_sig = process_raw_datasets(ds_ref, ds_sig, node)
    node.results["ds_raw_ref"], node.results["ds_raw_sig"] = ds_ref, ds_sig

    fit_results = fit_raw_data(ds_ref, ds_sig, node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    # Diagnostic node: success means the reference oscillation was resolved.  A flat
    # signal arm is the expected outcome for a cold mode, not a failure.
    node.outcomes = {
        q: ("successful" if res["success"] else "failed")
        for q, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_cavity_rpm(
        node.results["ds_raw_ref"],
        node.results["ds_raw_sig"],
        node.namespace["qubits"],
        fit_results=node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        rpm_method=node.parameters.rpm_method,
        probe_fock_level=node.parameters.probe_fock_level,
    )
    plt.show()
    node.results["figures"] = {"cavity_rpm": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    if node.parameters.probe_fock_level != 1:
        node.log(
            f"probe_fock_level={node.parameters.probe_fock_level}: not a thermal "
            "population, so nothing is written to QuAM."
        )
        return
    if not node.namespace.get("measures_equilibrium", True):
        node.log("Active cavity reset was used, so no thermal population is written to QuAM.")
        return

    _, _, _, cav_mode = _get_pair_components(node)
    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            if not res["success"]:
                continue
            cav_mode.extras["thermal_population"] = float(res["thermal_population"])
            cav_mode.extras["thermal_population_is_upper_bound"] = bool(res["is_upper_bound"])
            cav_mode.extras["mean_photon_number"] = float(res["mean_photon_number"])
            cav_mode.extras["effective_temperature_mK"] = float(res["effective_temperature_mk"])
            cav_mode.extras["thermal_population_method"] = node.parameters.rpm_method
            break  # one cavity mode per node run


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
