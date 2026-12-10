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
from qualang_tools.loops import from_array

from qualibrate import QualibrationNode
from quam_config import Quam
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.sideband_snap_spectroscopy import (
    HWHM_PER_SIGMA,
    Parameters,
    even_integer_sweep,
    fit_raw_data,
    log_fitted_results,
    plot_spectroscopy_with_fit,
    process_raw_dataset,
)
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    DEFAULT_SNAP_LENGTH_NS,
)
from calibration_utils.shared import _get_pair_components, fock_prep_kwargs, make_reset_fns, resolve_qubit_reset_type

# %% {Node initialisation}
description = """
        SIDEBAND SNAP TONE SPECTROSCOPY

Finds where a rung's sideband line sits WHEN DRIVEN BY THE GAUSSIAN SNAP TONE,
which is not where the ladder pi sits.

A sideband transition carries two pulses in this library.  The regular sideband
is a long flat-top (sin^2 ramps + square) and plays the ladder: Fock
preparation, back-swaps, cooling.  The sideband SNAP tone is a short
fixed-length gaussian, and a SNAP layer is two of them back to back.  Because
the two envelopes deliver the same pulse area in different times, the SNAP tone
drives harder and AC-Stark-shifts its own transition by of order a hundred kHz.
A SNAP layer played at the ladder line therefore sits most of a linewidth off
resonance: it neither transfers fully nor writes the phase it was asked for.

This node measures that offset and writes it to
``transitions[f{k}g{k+1}].snap_detuning_hz``.

Sequence (per shot, per amplitude scale, per swept detuning):
  1. [Prepare] |f,k>:
       fock_prep_qua(k)  ->  ge x180 at the Fock-k shifted frequency
                         ->  EF_x180 at the Fock-k shifted frequency
  2. [Drive]   ONE gaussian SNAP tone at (ladder RF + detuning), amplitude
               scaled by amplitude_scale.
  3. [Decode]  EF_x180 again.  On resonance the tone has already moved the
               population to |g,k+1>, so this finds nothing and the readout sees
               |g>; off resonance it maps the surviving |f,k> back to |e>.
  4. [Readout] the transmon with the existing state discrimination.

The trace is therefore a DIP to ~0 on a baseline of ~1, and the dip centre is
the line.  Expect a NEGATIVE pull -- the shift is a level repulsion -- scaling
as the square of the tone amplitude.

`amplitude_scales` with more than one entry maps that square law directly: the
node fits the dip at each scale and reports the slope in amplitude^2.  Only the
1.0 row is ever written to the state.

Prerequisites:
  - Calibrated sideband frequency and pi flat top for this rung (nodes 06, 06b):
    the gaussian tone's amplitude is seeded from the flat-top pi's area.
  - The gaussian SNAP operation on the sideband drive.  Run
    ``quam_builder.builder.superconducting.pulses.add_sideband_pulses`` (or
    ``build_quam``) if it is missing; the node says so explicitly.
  - chi and delta_f_focka / ef_delta_f_focka for Fock level k (nodes 04, 06e-06h).

Order of operations:
    23 -> 24 -> 23 -> 25
The pull depends on the tone amplitude, and node 24 changes that amplitude, so
the first pass here is only good enough to let node 24 find a pi.  Re-run this
node afterwards -- the new pull should scale from the old one as the square of
the amplitude change, which is the cheapest end-to-end check that the line and
the amplitude agree through the physics rather than merely being
self-consistent.  Node 25 (line echo) then gives the line that does NOT move
with amplitude, and is the one to trust.

This node reads the sideband pulse calibrations and writes only
``snap_detuning_hz``.  It never changes a pulse amplitude or length.

QuAM state update, on success:
  - pair.transitions[f{k}g{k+1}].snap_detuning_hz   (from the amplitude x1.0 row)
"""

node = QualibrationNode[Parameters, Quam](
    name="23_sideband_snap_spectroscopy",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
    # node.parameters.rung = 1
    # node.parameters.amplitude_scales = [0.7, 1.0, 1.3]
    # node.parameters.num_shots = 30
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)

    # Transmon reset between shots, resolved from reset_type (the deprecated
    # use_active_gef_qubit_reset still wins when explicitly set, and says so).
    _qubit_reset_type = resolve_qubit_reset_type(node)
    num_qubits = len(qubits)

    p = node.parameters
    n_avg = p.num_shots
    k = int(p.rung)
    transition_key = f"f{k}g{k + 1}"
    node.namespace["transition_key"] = transition_key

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
    if transition_key not in pair.transitions:
        raise ValueError(
            f"No {transition_key} transition on this pair; available: "
            f"{sorted(pair.transitions)}. Run node 06 for this rung first."
        )

    # The gaussian tone has to exist before it can be swept.
    snap_op = f"{transition_key}_snap"
    if snap_op not in sideband_drive.operations:
        raise ValueError(
            f"No gaussian SNAP operation {snap_op!r} on the sideband drive. Run "
            f"quam_builder.builder.superconducting.pulses.add_sideband_pulses(pair) "
            f"to create it (it seeds the amplitude from this rung's flat-top pi)."
        )

    tone_length_ns = pair.snap_length_ns_for(k)
    amplitude_source = pair.snap_amplitude_source(k)
    node.namespace["amplitude_is_seed"] = amplitude_source != "measured"
    node.log(
        f"{transition_key}: gaussian SNAP tone {tone_length_ns} ns at "
        f"{pair.snap_amplitude_v(k):.6f} V [{amplitude_source}]; "
        f"ladder line {pair.get_transition_rf(k) / 1e9:.6f} GHz, stored pull "
        f"{(pair.snap_transition_rf(k) - pair.get_transition_rf(k)) / 1e3:+.1f} kHz"
    )
    if node.namespace["amplitude_is_seed"]:
        node.log(
            "The tone amplitude is still the equal-area SEED, so the pull measured "
            "here is PROVISIONAL (good to ~10-20 %). It is written anyway so node 24 "
            "has a line to sit on; re-run this node after 24."
        )

    # A saturating pi's spectral width goes as 1 / (pulse length).  The scan is
    # therefore specified in units of that width, so it scales with the tone
    # automatically -- unlike the dip's *position*, which follows drive power and
    # cannot be predicted, which is why the scan is centred on the ladder line.
    hwhm_hz = 0.5e9 / tone_length_ns
    node.namespace["expected_hwhm_hz"] = hwhm_hz

    num_points = max(int(p.num_points), 5)
    span_hz = (
        float(p.frequency_span_hz)
        if p.frequency_span_hz is not None
        else float(p.span_in_linewidths) * hwhm_hz
    )
    centre_hz = float(p.frequency_center_hz)

    detunings = even_integer_sweep(centre_hz, span_hz, num_points)
    step_hz = int(detunings[1] - detunings[0])

    amplitude_scales = [float(a) for a in p.amplitude_scales]
    if any(a >= 2.0 or a < 0.0 for a in amplitude_scales):
        raise ValueError(
            f"amplitude_scales must lie in [0, 2) -- the QUA amp() limit -- got "
            f"{amplitude_scales}."
        )
    peak = pair.snap_amplitude_v(k) * max(amplitude_scales)
    if peak > 0.5:
        node.log(
            f"WARNING: amplitude_scale {max(amplitude_scales):g} puts the tone peak at "
            f"{peak:.3f} V, above the 0.5 V converter ceiling -- it will clip."
        )

    node.log(
        f"sweep {detunings[0] / 1e3:+.1f} .. {detunings[-1] / 1e3:+.1f} kHz in "
        f"{step_hz / 1e3:.2f} kHz steps, {len(detunings)} points x "
        f"{len(amplitude_scales)} amplitude(s); expected dip HWHM "
        f"~{hwhm_hz / 1e3:.1f} kHz, so ~{2 * hwhm_hz / step_hz:.0f} points across "
        f"the FWHM and +/-{0.5 * span_hz / hwhm_hz:.0f} linewidths of reach"
    )

    # Frequencies the shot needs.  The sweep is referenced to the LADDER line, not
    # to the stored SNAP line, so that a re-run reports the pull itself rather than
    # a correction to it -- the pull is what the state stores.
    ladder_rf = pair.get_transition_rf(k)
    base_if = int(sideband_drive.intermediate_frequency) + int(
        ladder_rf - sideband_drive.RF_frequency
    )
    # The transmon IFs carry chi and the stored Kerr offsets at Fock level k.
    ge_if_k = pair.ge_if_at_fock(pair_qubit, k)
    ef_if_k = pair.ef_if_at_fock(pair_qubit, k)
    ge_if_0 = pair.ge_if_at_fock(pair_qubit, 0)

    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0
    cooling_fock_n = (
        int(p.cavity_active_cooling_fock_n)
        if p.cavity_active_cooling_fock_n is not None
        else k + 1
    )

    displaced_threshold = None
    if p.use_state_discrimination and p.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "amplitude_scale": xr.DataArray(
            amplitude_scales,
            attrs={"long_name": "tone amplitude / stored SNAP amplitude"},
        ),
        "detuning_hz": xr.DataArray(
            detunings,
            attrs={"long_name": "tone detuning from the ladder line", "units": "Hz"},
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        df = declare(int)
        amp_scale = declare(fixed)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        if p.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                with for_each_(amp_scale, amplitude_scales):
                    with for_(*from_array(df, detunings)):
                        for i, qubit in multiplexed_qubits.items():
                            # -- Prepare |f,k> ------------------------------
                            pair.fock_prep_qua_filtered(
                                k,
                                qubit,
                                mode="retry",
                                reset_fn=_prep_reset_fn,
                                **_prep_kwargs,
                            )

                            qubit.xy.update_frequency(ge_if_k)
                            qubit.xy.play("x180")
                            qubit.xy.update_frequency(ef_if_k)
                            qubit.xy.play("EF_x180")

                            # -- One gaussian SNAP tone, detuned by df ------
                            # The Python base carries the stored line; the QUA
                            # sweep variable rides on top of it.
                            align(qubit.xy.name, sideband_drive.name)
                            sideband_drive.update_frequency(base_if + df)
                            pair.play_sideband_snap_gaussian(k, amplitude_scale=amp_scale)

                            # -- Map back -----------------------------------
                            align(sideband_drive.name, qubit.xy.name)
                            qubit.xy.update_frequency(ef_if_k)
                            qubit.xy.play("EF_x180")

                            # -- Readout ------------------------------------
                            align(qubit.xy.name, qubit.resonator.name)
                            qubit.readout_state(
                                state[i] if p.use_state_discrimination else None,
                                I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                                state_st=state_st[i] if p.use_state_discrimination else None,
                                threshold=displaced_threshold,
                            )

                            # -- Reset cavity and qubit ---------------------
                            qubit.xy.update_frequency(ge_if_0)
                            cav_mode.reset(
                                p.cavity_reset_type,
                                p.simulate,
                                log_callable=node.log,
                                sideband_drive=sideband_drive,
                                qubit_thermalization_time=qubit.thermalization_time,
                                fock_n=cooling_fock_n,
                                sideband_pulse_duration_ns=p.sideband_pulse_duration_ns,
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
            # Buffers go innermost-first: detuning, then amplitude scale.
            for i in range(num_qubits):
                I_st[i].buffer(len(detunings)).buffer(len(amplitude_scales)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(detunings)).buffer(len(amplitude_scales)).average().save(f"Q{i + 1}")
                if p.use_state_discrimination:
                    state_st[i].buffer(len(detunings)).buffer(len(amplitude_scales)).average().save(
                        f"state{i + 1}"
                    )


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
    k = int(node.parameters.rung)
    node.namespace["transition_key"] = f"f{k}g{k + 1}"
    # The fit seeds its width from the tone length and flags a seeded amplitude,
    # so a re-analysis of saved data needs both from the live state.
    pair, _, _, _ = _get_pair_components(node)
    node.namespace["expected_hwhm_hz"] = 0.5e9 / pair.snap_length_ns_for(k)
    node.namespace["amplitude_is_seed"] = pair.snap_amplitude_source(k) != "measured"


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {
        q_name: {key: asdict(res) for key, res in per_scale.items()}
        for q_name, per_scale in fit_results.items()
    }

    log_fitted_results(fit_results, log_callable=node.log)
    # Only the amplitude x1.0 row is written, so only it decides the outcome.
    node.outcomes = {
        q_name: ("successful" if per_scale.get("1.0", {}).get("success") else "failed")
        for q_name, per_scale in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_spectroscopy_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        transition_key=node.namespace.get("transition_key", ""),
    )
    plt.show()
    node.results["figures"] = {"sideband_snap_spectroscopy": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    pair, _, _, _ = _get_pair_components(node)

    with node.record_state_updates():
        for q_name, per_scale in node.results["fit_results"].items():
            # The stored pull describes the tone at its own amplitude, so only the
            # unscaled row is a measurement of it. The other scales map the walk.
            res = per_scale.get("1.0")
            if res is None:
                node.log(
                    f"[{q_name}] no amplitude x1.0 row in this run, so nothing is "
                    f"written: the stored pull must describe the tone as it is played."
                )
                break
            if not res["success"]:
                node.log(
                    f"[{q_name}] not written to state ({res['failure_reason']})"
                )
                break

            transition = pair.transitions[res["transition_key"]]
            transition.snap_detuning_hz = float(res["detuning_hz"])
            node.log(
                f"[{q_name}] {res['transition_key']}.snap_detuning_hz set to "
                f"{res['detuning_hz']:+.0f} Hz "
                f"({res['detuning_hz'] / 1e3:+.1f} kHz) "
                f"+/- {res['detuning_error_hz'] / 1e3:.1f} kHz"
            )
            if res["detuning_hz"] > 0:
                node.log(
                    "NOTE: the pull came out POSITIVE. The tone's own Stark shift is a "
                    "level repulsion and should be negative -- check that the scan is "
                    "centred on the right rung."
                )
            if res["provisional"]:
                node.log(
                    "This pull is PROVISIONAL: the tone amplitude was a seed. "
                    "Run node 24, then re-run this node."
                )
            break  # single sideband drive per mode


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
