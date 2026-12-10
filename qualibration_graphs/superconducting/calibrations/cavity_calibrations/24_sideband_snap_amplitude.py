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
from calibration_utils.sideband_snap_amplitude import (
    Parameters,
    fit_raw_data,
    fit_window_for,
    log_fitted_results,
    plot_amplitude_rabi_with_fit,
    process_raw_dataset,
)
from calibration_utils.shared import _get_pair_components, fock_prep_kwargs, make_reset_fns, resolve_qubit_reset_type

# %% {Node initialisation}
description = """
        SIDEBAND SNAP TONE AMPLITUDE

Measures the pi amplitude of the gaussian sideband SNAP tone on one rung, and
writes it to ``transitions[f{k}g{k+1}].snap_amplitude``.

The two sideband waveforms are parameterised in opposite ways.  The regular
sideband (flat-top) keeps a fixed amplitude and reaches each rung's pi by
varying the flat-top DURATION, which node 06b calibrates.  The gaussian SNAP
tone keeps a fixed LENGTH -- so that layers on different rungs compose and can
be played in parallel -- and reaches each rung's pi by varying the AMPLITUDE,
which is what this node calibrates.

Until this node runs, ``snap_amplitude`` holds an equal-area seed derived from
the rung's flat-top pi: the same pulse area in a gaussian envelope.  That is
good to roughly 10-20 %, because the two envelopes are driven differently hard
and their self-Stark detunings differ.

Sequence (per shot, per swept amplitude):
  1. [Prepare] |f,k>:
       fock_prep_qua(k)  ->  ge x180 at the Fock-k shifted frequency
                         ->  EF_x180 at the Fock-k shifted frequency
  2. [Drive]   n_pi gaussian SNAP tones back to back at the rung's STORED SNAP
               line (ladder RF + snap_detuning_hz), amplitude scaled.
  3. [Decode]  EF_x180 again, mapping any surviving |f,k> back to |e>.
  4. [Readout] the transmon with the existing state discrimination.

Transfer out of |f,k> is ``baseline - P(e)``, with the baseline taken at the
lowest amplitude.  It is fit to

    offset + A sin^2(n_pi * pi/2 * a / a_pi)

pinned to zero transfer at zero amplitude, so the fit has no free phase and no
free frequency -- unbiased where a parabola across a saturated dip is not.

`n_pi`:
  1  to find the pi from scratch.
  3  to refine it once you are close; the residual error is amplified threefold.
     Keep it odd, and note that only the lobe around a_pi is then fitted.

Prerequisites:
  - Node 23 (SNAP spectroscopy) for this rung.  Without it the tone sits on the
    ladder line, hundreds of kHz off its own, and the trace comes back flat.
    The node refuses to run when ``snap_detuning_hz`` is unset.
  - Calibrated sideband frequency and pi flat top (nodes 06, 06b).
  - The gaussian SNAP operation on the sideband drive (``add_sideband_pulses``).

Order of operations:
    23 -> 24 -> 23 -> 25
Re-run node 23 after this one if a_pi moved by more than a few percent: the
tone's line follows its own power, so a new amplitude means a new line.

QuAM state update, on success:
  - pair.transitions[f{k}g{k+1}].snap_amplitude             = stored x a_pi
  - pair.transitions[f{k}g{k+1}].snap_amplitude_calibrated  = True
"""

#: Largest tone peak [V] this hardware will pass without clipping.
#:
#: The expert's original OPX+ configuration asserted 0.49 V, and that number was
#: carried over here.  It is wrong for the MW-FEM on this sample: ``sideband_square``
#: has been running at 0.9 V on the same element and the same physical port to
#: produce the calibrated flat-top pi, so 0.9 is demonstrably passed.  Keeping the
#: old 0.5 made the ceiling gate refuse every rung whose pi needs more than half a
#: volt, which on a weakly coupled sideband is all of them.
AMPLITUDE_CEILING_V = 0.9

node = QualibrationNode[Parameters, Quam](
    name="24_sideband_snap_amplitude",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
    # node.parameters.rung = 1
    # node.parameters.n_pi = 3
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
    n_pi = int(p.n_pi)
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
    transition = pair.transitions[transition_key]

    snap_op = f"{transition_key}_snap"
    if snap_op not in sideband_drive.operations:
        raise ValueError(
            f"No gaussian SNAP operation {snap_op!r} on the sideband drive. Run "
            f"quam_builder.builder.superconducting.pulses.add_sideband_pulses(pair) "
            f"to create it."
        )
    # The tone must sit on its own line, not the ladder's, or the trace is flat
    # for reasons that have nothing to do with the amplitude.
    if transition.snap_detuning_hz is None:
        raise ValueError(
            f"{transition_key}.snap_detuning_hz is unset, so the tone would play on "
            f"the LADDER line -- hundreds of kHz off its own, and the amplitude Rabi "
            f"would come back flat. Run node 23 (SNAP spectroscopy) first."
        )

    stored_v = float(pair.snap_amplitude_v(k))
    node.namespace["stored_amplitude_v"] = stored_v
    node.namespace["amplitude_source"] = pair.snap_amplitude_source(k)
    node.namespace["amplitude_ceiling_v"] = AMPLITUDE_CEILING_V
    node.namespace["n_shots_done"] = n_avg

    if n_pi % 2 == 0:
        node.log(
            f"WARNING: n_pi = {n_pi} is even, so the transfer returns to zero at a_pi "
            f"and the fit window's endpoint is a minimum rather than a maximum. "
            f"An odd n_pi (1 or 3) is what this fit expects."
        )

    amplitudes = np.linspace(
        float(p.amplitude_scale_min),
        float(p.amplitude_scale_max),
        int(p.num_amplitude_points),
    )
    # Exactly 2.0 is a per-point runtime error in QUA, not just out of range.
    amplitudes = amplitudes[amplitudes < 2.0 - 1e-4]
    if amplitudes.size < 8:
        raise ValueError(
            f"Only {amplitudes.size} amplitude points survive the amp() < 2.0 limit; "
            f"lower amplitude_scale_max."
        )

    window = fit_window_for(n_pi)
    peak_v = stored_v * float(amplitudes[-1])
    node.log(
        f"{transition_key}: {n_pi} tone(s) of {pair.snap_length_ns_for(k)} ns at "
        f"{stored_v:.6f} V [{node.namespace['amplitude_source']}], line "
        f"{pair.snap_transition_rf(k) / 1e9:.6f} GHz "
        f"(pull {transition.snap_detuning_hz / 1e3:+.1f} kHz); "
        f"amp x{amplitudes[0]:.2f}..{amplitudes[-1]:.2f} ({amplitudes.size} points), "
        f"fit window {window[0]:.3f}..{min(window[1], amplitudes[-1]):.3f}"
    )
    if peak_v > AMPLITUDE_CEILING_V:
        node.log(
            f"WARNING: the top of the sweep puts the tone peak at {peak_v:.3f} V, "
            f"above the {AMPLITUDE_CEILING_V:.3f} V converter ceiling -- those points "
            f"will clip. Lower amplitude_scale_max, or lengthen the tone and re-run "
            f"node 23."
        )

    target_if = pair.snap_target_if(k)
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
            amplitudes,
            attrs={"long_name": "tone amplitude / stored SNAP amplitude"},
        ),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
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

                with for_(*from_array(amp_scale, amplitudes)):
                    for i, qubit in multiplexed_qubits.items():
                        # -- Prepare |f,k> ----------------------------------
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

                        # -- n_pi gaussian SNAP tones on the SNAP line ------
                        align(qubit.xy.name, sideband_drive.name)
                        sideband_drive.update_frequency(target_if)
                        for _ in range(n_pi):
                            pair.play_sideband_snap_gaussian(k, amplitude_scale=amp_scale)

                        # -- Map back ---------------------------------------
                        align(sideband_drive.name, qubit.xy.name)
                        qubit.xy.update_frequency(ef_if_k)
                        qubit.xy.play("EF_x180")

                        # -- Readout ----------------------------------------
                        align(qubit.xy.name, qubit.resonator.name)
                        qubit.readout_state(
                            state[i] if p.use_state_discrimination else None,
                            I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                            state_st=state_st[i] if p.use_state_discrimination else None,
                            threshold=displaced_threshold,
                        )

                        # -- Reset cavity and qubit -------------------------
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
            for i in range(num_qubits):
                I_st[i].buffer(len(amplitudes)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(amplitudes)).average().save(f"Q{i + 1}")
                if p.use_state_discrimination:
                    state_st[i].buffer(len(amplitudes)).average().save(f"state{i + 1}")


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
        node.namespace["n_shots_done"] = int(data_fetcher["n"]) + 1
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
    pair, _, _, _ = _get_pair_components(node)
    node.namespace["stored_amplitude_v"] = float(pair.snap_amplitude_v(k))
    node.namespace["amplitude_source"] = pair.snap_amplitude_source(k)
    node.namespace["amplitude_ceiling_v"] = AMPLITUDE_CEILING_V


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {
        q_name: asdict(res) for q_name, res in fit_results.items()
    }

    log_fitted_results(fit_results, log_callable=node.log)
    node.outcomes = {
        q_name: ("successful" if res["success"] else "failed")
        for q_name, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_amplitude_rabi_with_fit(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        transition_key=node.namespace.get("transition_key", ""),
    )
    plt.show()
    node.results["figures"] = {"sideband_snap_amplitude": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    p = node.parameters
    pair, _, _, _ = _get_pair_components(node)

    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            if not res["success"]:
                node.log(f"[{q_name}] not written to state ({res['failure_reason']})")
                break

            transition = pair.transitions[res["transition_key"]]
            transition.snap_amplitude = float(res["new_amplitude_v"])
            transition.snap_amplitude_calibrated = True
            node.log(
                f"[{q_name}] {res['transition_key']}.snap_amplitude set to "
                f"{res['new_amplitude_v']:.6f} V (a_pi = {res['a_pi']:.4f} +/- "
                f"{res['a_pi_error']:.4f} of the stored "
                f"{res['stored_amplitude_v']:.6f} V)"
            )

            if abs(res["a_pi"] - 1.0) > p.max_relative_change:
                node.log(
                    f"The amplitude moved by {100 * abs(res['a_pi'] - 1):.0f} %. The "
                    f"tone Stark-shifts its own line in proportion to its power, so "
                    f"the stored snap_detuning_hz is now stale: RE-RUN NODE 23. The "
                    f"new pull should be the old one scaled by "
                    f"{res['a_pi'] ** 2:.3f} (the amplitude ratio squared), which is "
                    f"the end-to-end check that line and amplitude agree."
                )
            break  # single sideband drive per mode


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
