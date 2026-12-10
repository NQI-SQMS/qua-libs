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
from calibration_utils.cavity_self_kerr import (
    Parameters,
    fit_raw_data,
    log_fitted_results,
    plot_self_kerr,
    process_raw_dataset,
)
from calibration_utils.shared import (
    _get_pair_components,
    make_reset_fns,
    resolve_qubit_reset_type,
)

_AMP_MAX = 2.0 - 2**-16  # QUA hardware limit for amplitude_scale

# %% {Node initialisation}
description = """
        CAVITY SELF-KERR

Measures the self-Kerr K of a cavity mode from the photon-number dependence of its
own rotation rate.

With a self-Kerr the mode Hamiltonian is H/h = f_c n + (K/2) n(n-1), so the cavity
transition frequency drops by K for every photon already present.  A coherent state
therefore rotates at a rate that depends on how big it is:

    <a>(tau) = alpha exp(-2 pi i delta tau) exp(|alpha|^2 (exp(-2 pi i K tau) - 1))

whose phase advances at (delta + K |alpha|^2), where delta is the detuning between
the cavity drive element and the true cavity frequency.  So **K is the slope of the
rotation rate against |alpha|^2 and delta is the intercept** -- which is what makes
the measurement insensitive to the cavity frequency being set exactly right.

Sequence (per shot, per alpha, per tau, per swept phase):
  1. Reset the cavity to vacuum and the transmon to |g>.
  2. Displace:  D(alpha), real alpha.
  3. Wait tau.  The transmon stays in |g>; the element's oscillator keeps running,
     so the phase that accumulates is 2 pi delta tau against the real cavity.
  4. Displace back along a swept direction: D(-alpha e^{i phi}), the phase applied
     as a frame rotation on the cavity element and reset immediately afterwards.
  5. Selective pi on the n = 0 line, then read out the transmon.

P(e) is then P(n = 0) up to readout and pi-pulse fidelity, and against phi it is a
peak at phi*(tau, alpha) -- not a sinusoid, but a profile of concentration
2 |alpha|^2, so it narrows as alpha grows.

Analysis (see calibration_utils/cavity_self_kerr/analysis.py):
  - fit each phi-scan for its peak position and contrast;
  - unwrap phi* along tau per alpha and fit a line over the points that still have
    contrast -> f(alpha);
  - fit f(alpha) = delta + K |alpha|^2 -> K and delta.  This is the value stored.
  - cross-check by fitting every phase point at once to the exact displaced-overlap
    expression, with K, delta, an alpha scale and an overall contrast free.  The two
    estimates of K must agree within agreement_n_sigma.

Sign convention: K < 0 means the 1->2 transition sits below 0->1.  Whether the
hardware's frame rotation advances or retards the drive phase cannot be settled from
the code, so `phase_sign` absorbs it and a run with a programmed `detuning_hz` at
small alpha settles it: the fitted delta must come back with that sign and size.  A
sign mismatch is reported and K is *not* written.

What to expect on this sample (models, not measurements): chi = -495 kHz and
anharmonicity = -146 MHz give K = -chi^2/(4|anharmonicity|) ~ -420 Hz.  That is a
rotation of -0.4 kHz at alpha = 1 and -2.6 kHz at alpha = 2.5, i.e. about 120 deg of
extra rotation after 200 us at alpha = 2, with the contrast collapsing on
1/(2 pi |K| |alpha|) ~ 380 us at alpha = 1 and ~150 us at alpha = 2.5.

Cost warning: alice's T1 is 9.6 ms, so a *thermal* cavity reset is 48 ms per shot
and the default sweep takes around two hours.  Active sideband cooling brings that to
minutes; set `cavity_active_cooling_fock_n` high enough to clear the Poissonian tail
of the largest alpha (~alpha^2 + 3 alpha), or the leftover photons flatten the fringe.

Prerequisites:
  - Calibrated displacement amplitude: `pair.displacement_alpha_max` (node 02).
  - Calibrated `selective_x180` on the transmon, narrow against |chi| (node 05).
  - `chi` (node 04), used only to size the active cooling.
  - A cavity coherent-state coherence long enough to reach the wait times used; if
    node 07's T2 says otherwise, fix that first.

This node only reads existing pulse calibrations.  It never changes a pulse
amplitude, length or frequency.  The one optional exception is `detuning_hz`, which
offsets the cavity drive element for the duration of the run only.

QuAM state update, on success:
  - cavity_mode.self_kerr_hz  [Hz]
"""

node = QualibrationNode[Parameters, Quam](
    name="34_cavity_self_kerr",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Debugging / local overrides."""
    # node.parameters.mode_name = "alice"
    # node.parameters.alphas = [1.0, 1.5, 2.0, 2.5]
    # node.parameters.detuning_hz = 2000.0   # sign-check run
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    p = node.parameters
    n_avg = p.num_shots

    pair, pair_qubit, sideband_drive, cav_mode = _get_pair_components(node)
    if cav_mode is None:
        raise ValueError(f"No cavity mode '{p.mode_name}' found on any Cavity in the machine.")
    node.namespace["cavity_mode"] = cav_mode
    node.namespace["pair"] = pair

    # Transmon reset, resolved from the two knobs that used to fight.
    qubit_reset_type = resolve_qubit_reset_type(node)

    # -- The alpha axis, from the displacement calibration -------------------
    # K is a slope against |alpha|^2, so a 5% error here is a 10% error in K.
    # Record which calibration the run relied on, in the saved results.
    alpha_max = getattr(pair, "displacement_alpha_max", None)
    if alpha_max is None:
        raise ValueError(
            "pair.displacement_alpha_max is not calibrated, so |alpha| cannot be set. "
            "Run node 02 (displacement calibration) first."
        )
    alpha_max = float(alpha_max)
    node.namespace["displacement_alpha_max"] = alpha_max
    node.namespace["displacement_k"] = (
        float(pair.displacement_k) if getattr(pair, "displacement_k", None) is not None else None
    )
    node.namespace["cavity_t1_s"] = float(cav_mode.T1) if cav_mode.T1 is not None else None

    alphas = [float(a) for a in p.alphas]
    if len(alphas) < 2:
        raise ValueError(f"Need at least two alphas to fit a slope against |alpha|^2, got {alphas}.")
    amplitude_scales = []
    for alpha in alphas:
        scale = alpha / alpha_max
        if abs(scale) > _AMP_MAX:
            raise ValueError(
                f"alpha={alpha} / displacement_alpha_max={alpha_max} = {scale:.4f} exceeds the "
                f"QUA hardware limit +/-{_AMP_MAX:.6f}.  Reduce the alphas."
            )
        amplitude_scales.append(scale)
    node.namespace["amplitude_scales"] = amplitude_scales
    node.log(
        f"alpha axis: {alphas} -> amplitude_scale "
        f"{[round(s, 4) for s in amplitude_scales]} (displacement_alpha_max={alpha_max:.4f})"
    )

    # The cavity reset has to clear the Poissonian tail of the largest alpha, not
    # just its mean: leftovers simply join the next shot and flatten the fringe.
    max_alpha = max(alphas)
    recommended_fock_n = int(np.ceil(max_alpha**2 + 3 * max_alpha))
    if p.cavity_reset_type != "thermal" and p.cavity_active_cooling_fock_n < recommended_fock_n:
        node.log(
            f"cavity_active_cooling_fock_n={p.cavity_active_cooling_fock_n} is below the "
            f"{recommended_fock_n} recommended for alpha={max_alpha:g} (alpha^2 + 3 alpha). "
            f"Photons left behind will lower the fringe contrast at every tau."
        )

    # -- The tau axis --------------------------------------------------------
    wait_times_ns = [int(t) for t in p.wait_times_ns]
    bad = [t for t in wait_times_ns if t < 16 or t % 4]
    if bad:
        raise ValueError(f"wait_times_ns must be multiples of 4 ns and >= 16 ns; got {bad}.")
    wait_clk = [t // 4 for t in wait_times_ns]
    node.namespace["wait_times_ns"] = wait_times_ns

    # -- The phase axis ------------------------------------------------------
    # frame_rotation_2pi takes turns; the dataset coordinate is in radians.
    phase_turns = np.linspace(0, 1, p.num_phase_points, endpoint=False)
    phases_rad = 2 * np.pi * phase_turns

    # Report the sampling against the narrowest peak this run will produce, since a
    # peak only 2 points wide fits badly and does so quietly.
    fwhm_deg = np.degrees(2 * np.sqrt(2 * np.log(2) / (2 * max_alpha**2)))
    node.log(
        f"phase sweep: {p.num_phase_points} points over a turn "
        f"({360 / p.num_phase_points:.1f} deg apart) against a {fwhm_deg:.0f} deg FWHM peak "
        f"at alpha={max_alpha:g}"
    )

    n_points = len(alphas) * len(wait_clk) * len(phases_rad)
    node.log(
        f"{n_points} sweep points x {n_avg} shots = {n_points * n_avg} shots. "
        f"Cavity reset '{p.cavity_reset_type}'"
        + (
            f" is a passive {cav_mode.thermalization_time_for_fock(p.cavity_active_cooling_fock_n) / 1e6:.0f} ms "
            f"wait per shot, so expect roughly "
            f"{n_points * n_avg * cav_mode.thermalization_time_for_fock(p.cavity_active_cooling_fock_n) / 1e9 / 3600:.1f} h."
            if p.cavity_reset_type == "thermal"
            else "."
        )
    )

    # -- Frequencies ---------------------------------------------------------
    cavity_if = int(cav_mode.cavity_mode_drive.intermediate_frequency)
    detuned_if = int(round(cavity_if + p.detuning_hz))
    if p.detuning_hz:
        node.log(
            f"cavity drive parked at IF {detuned_if} Hz = calibrated {cavity_if} "
            f"{p.detuning_hz:+.0f} Hz for this run only (sign reference for phase_sign)"
        )
    # Selective pi sits on the n=0 line, which is the vacuum ge IF by construction.
    ge_if_0 = pair.ge_if_at_fock(pair_qubit, 0)

    displaced_threshold = None
    if p.use_state_discrimination and p.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is None:
            node.log(
                "use_displaced_threshold=True but pair.ge_iq_threshold_displaced is not "
                "calibrated (node 06j); falling back to the vacuum readout threshold."
            )
        else:
            displaced_threshold = float(_t)

    # Reset closures are built once, outside the program, and called where the QUA
    # has to be emitted -- the shared helper is the only form that reaches
    # ``n_repeats`` for 'sideband_cooling_gef'.
    cavity_reset_fn, qubit_reset_fn = make_reset_fns(node, pair, pair_qubit, cav_mode, sideband_drive)

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "alpha": xr.DataArray(alphas, attrs={"long_name": "coherent state amplitude", "units": "photons^1/2"}),
        "wait_time": xr.DataArray(wait_times_ns, attrs={"long_name": "free evolution time", "units": "ns"}),
        "phase_rad": xr.DataArray(phases_rad, attrs={"long_name": "return displacement phase", "units": "rad"}),
    }

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        t = declare(int)
        phase = declare(fixed)
        n_st = declare_stream()

        I, I_st, Q, Q_st, _, _ = node.machine.declare_qua_variables()
        if p.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            # Park the drive once, not per shot: the intentional detuning is a
            # property of the run, and re-issuing update_frequency inside the loop
            # would reset the oscillator phase every point.
            if p.detuning_hz:
                cav_mode.cavity_mode_drive.update_frequency(detuned_if)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                # alpha unrolls at compile time: amplitude_scale is a Python float,
                # so the calibrated amplitude is played verbatim rather than through
                # a QUA amp() product.  This is also the outermost stream buffer.
                for amplitude_scale in amplitude_scales:
                    with for_each_(t, wait_clk):
                        with for_each_(phase, phase_turns.tolist()):
                            for i, qubit in multiplexed_qubits.items():
                                cavity_reset_fn()
                                if qubit_reset_type == "thermal":
                                    qubit.xy.wait(qubit.thermalization_time // 4)
                                else:
                                    qubit_reset_fn()

                                # -- Displace -----------------------------------
                                # align() with no args includes cavity_mode_drive,
                                # which qubit.align() does not cover.
                                align()
                                reset_frame(cav_mode.cavity_mode_drive.name)
                                cav_mode.cavity_mode_drive.play(
                                    "displacement", amplitude_scale=amplitude_scale
                                )

                                # -- Wait tau, then set the return phase --------
                                # strict_timing_ keeps the gap between the wait and
                                # the frame rotation deterministic, as in node 07.
                                # Any constant overhead only shifts phi0, not the
                                # slope that K comes from, so strict_timing_wait
                                # can be turned off if the compiler objects to a
                                # variable-duration wait inside the block.
                                if p.strict_timing_wait:
                                    with strict_timing_():
                                        cav_mode.cavity_mode_drive.wait(t)
                                        frame_rotation_2pi(phase, cav_mode.cavity_mode_drive.name)
                                else:
                                    cav_mode.cavity_mode_drive.wait(t)
                                    frame_rotation_2pi(phase, cav_mode.cavity_mode_drive.name)

                                # -- Displace back along the swept direction ----
                                cav_mode.cavity_mode_drive.play(
                                    "displacement", amplitude_scale=-amplitude_scale
                                )
                                # Reset at once: the swept knob must not survive
                                # into the next point on this shared element.
                                reset_frame(cav_mode.cavity_mode_drive.name)

                                # -- Read P(n=0) --------------------------------
                                align(cav_mode.cavity_mode_drive.name, qubit.xy.name)
                                qubit.xy.update_frequency(ge_if_0)
                                qubit.xy.play(p.probe_pulse)

                                align(qubit.xy.name, qubit.resonator.name)
                                qubit.readout_state(
                                    state[i] if p.use_state_discrimination else None,
                                    I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                                    state_st=state_st[i] if p.use_state_discrimination else None,
                                    threshold=displaced_threshold,
                                )
                            align()

        with stream_processing():
            n_st.save("n")
            # Buffers go innermost-first: phase, then tau, then alpha.
            for i in range(num_qubits):
                I_st[i].buffer(len(phases_rad)).buffer(len(wait_clk)).buffer(
                    len(amplitude_scales)
                ).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(phases_rad)).buffer(len(wait_clk)).buffer(
                    len(amplitude_scales)
                ).average().save(f"Q{i + 1}")
                if p.use_state_discrimination:
                    state_st[i].buffer(len(phases_rad)).buffer(len(wait_clk)).buffer(
                        len(amplitude_scales)
                    ).average().save(f"state{i + 1}")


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
    pair, _, _, cav_mode = _get_pair_components(node)
    node.namespace["pair"] = pair
    node.namespace["cavity_mode"] = cav_mode
    node.namespace["displacement_alpha_max"] = (
        float(pair.displacement_alpha_max) if pair.displacement_alpha_max is not None else None
    )
    node.namespace["displacement_k"] = (
        float(pair.displacement_k) if pair.displacement_k is not None else None
    )
    node.namespace["cavity_t1_s"] = float(cav_mode.T1) if cav_mode.T1 is not None else None


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    log_fitted_results(fit_results, log_callable=node.log)
    node.outcomes = {
        q_name: ("successful" if res["success"] else "failed")
        for q_name, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    fig = plot_self_kerr(
        node.results["ds_raw"],
        node.namespace["qubits"],
        node.results["ds_fit"],
        node.results["fit_results"],
        mode_name=node.parameters.mode_name,
    )
    plt.show()
    node.results["figures"] = {"cavity_self_kerr": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    cav_mode = node.namespace["cavity_mode"]

    with node.record_state_updates():
        for q_name, res in node.results["fit_results"].items():
            if not res["success"]:
                node.log(f"[{q_name}] self_kerr_hz not written to state ({res['failure_reason']})")
                continue

            cav_mode.self_kerr_hz = float(res["self_kerr_hz"])
            node.log(
                f"[{q_name}] {node.parameters.mode_name}.self_kerr_hz set to "
                f"{res['self_kerr_hz']:+.1f} +/- {res['self_kerr_error_hz']:.1f} Hz "
                f"(global cross-check {res['self_kerr_hz_global']:+.1f} Hz, "
                f"alpha scale {res['alpha_scale']:.3f})"
            )
            break  # one cavity mode per run


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

# %%
