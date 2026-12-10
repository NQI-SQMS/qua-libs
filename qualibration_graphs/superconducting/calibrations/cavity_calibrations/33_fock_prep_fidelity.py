# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

# %% {Imports}
import time

import matplotlib.pyplot as plt
import numpy as np
from dataclasses import asdict

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_config import Quam
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import SidebandTransition
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from calibration_utils.shared import (
    _get_pair_components,
    fock_prep_kwargs,
    make_reset_fns,
    unwrap_save_all,
)
from calibration_utils.fock_prep_fidelity import (
    Parameters,
    log_fitted_results,
    plot_filtered_spectroscopy,
    plot_prep_summary,
    process_level,
)

# %% {Node initialisation}
description = """
        FOCK-LADDER PREPARATION FIDELITY (33)

How good is |N>, really? Climb the sideband ladder to each requested Fock level, then
measure a NARROW photon-number-resolved qubit spectroscopy around the ge frequency
expected at that level. The height of that peak is the preparation fidelity proxy, and
its centre is a measurement of the level's dispersive shift.

Three per-shot filters are measured alongside, and post-selected OFFLINE so the chain
can be re-cut without re-running hardware:

  vacuum  -- before the ladder: was the starting state really |g,0>?
  FF      -- during the ladder: did every rung's photon actually land?
  parity  -- after the ladder: does the cavity parity match |N>?

Four cumulative traces come out (total / vacuum / vacuum+FF / vacuum+FF+parity) plus
their pass rates. Read them together: a filter that lifts the peak while passing 1% of
shots has not improved the preparation, it has selected the rare shots where it worked.
The per-rung FF accept rate says WHICH rung is leaking, which a cumulative rate cannot.

Level 0 is always measured as the baseline -- it shares the readout and the probe pulse
but climbs no rungs, so it separates "the ladder is bad" from "the probe is bad".

Why a narrow sweep: unlike node 04, which scans wide to FIND the photon-number peaks,
we already know which peak we want. The span defaults to the probe pulse's own
bandwidth (~4/T), clamped to |chi| so it never reaches the neighbouring Fock peak.
That is what keeps this affordable at many shots per point.

Prerequisites:
  - Calibrated sideband ladder up to max(fock_levels) (nodes 06, 06b).
  - pair.chi (node 04) and, for the parity filter, pair.parity_time (node 08).
  - A number-selective ge pi (probe_pulse), narrow compared to |chi|.
  - For the FF filter / 'sfp': calibrated gef_centers (node 15).

Cost: shots x frequency points x levels, with per-shot raw data saved for all four
arrays. This is the same data-volume regime as node 13 -- keep num_shots and the point
count honest.

State update:
  - pair.transitions["f{N-1}g{N}"].delta_f_focka  [Hz]  for each fitted level N > 0
  - pair.chi for level 0 (the reference, by the same convention as node 06e)
"""

node = QualibrationNode[Parameters, Quam](
    name="33_fock_prep_fidelity",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.fock_levels = [1, 2]
    # node.parameters.use_vacuum_filter = True
    pass


node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    qubit_list = list(qubits)
    if len(qubit_list) != 1:
        raise ValueError(f"33_fock_prep_fidelity expects exactly one qubit, got {len(qubit_list)}.")
    if not node.parameters.use_state_discrimination:
        # Post-selection is per shot, so there has to be a per-shot discriminated
        # outcome to mask. An averaged I quadrature cannot be filtered after the fact.
        raise ValueError("33_fock_prep_fidelity requires use_state_discrimination=True.")

    pair, qubit, sideband_drive, cav_mode = _get_pair_components(node)
    node.namespace["pair"] = pair
    node.namespace["qubit"] = qubit

    # Level 0 is the baseline and always goes first; the rest keep the user's order.
    levels = [int(n) for n in node.parameters.fock_levels if int(n) != 0]
    fock_levels = [0] + sorted(set(levels))
    node.namespace["fock_levels"] = fock_levels
    max_level = max(fock_levels)

    # Every rung up to max_level must exist, or the ladder silently falls back to the
    # bare sideband_drive.RF_frequency and prepares something that is not |N>.
    missing = [f"f{j}g{j+1}" for j in range(max_level) if f"f{j}g{j+1}" not in pair.transitions]
    if missing:
        raise ValueError(
            f"Sideband ladder not calibrated up to |{max_level}>: missing {missing}. "
            "Run nodes 06 / 06b for those rungs first."
        )

    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0
    if chi_hz == 0.0:
        raise ValueError("pair.chi is not calibrated — run node 04 first; the sweep centre depends on it.")

    # --- Sweep span: derived from the probe pulse bandwidth unless overridden. -----
    # Derived here and not in a validator: the notebook mutates node.parameters after
    # construction, and pydantic validators never fire on those assignments.
    probe_pulse = node.parameters.probe_pulse
    span_mhz = node.parameters.frequency_span_in_mhz

    # Is the probe actually number-selective at this chi? A gaussian of width sigma has
    # spectral FWHM 2.355/(2*pi*sigma); a square pulse of length T has 0.886/T. Photon
    # number resolution needs that well inside |chi|, or neighbouring Fock peaks merge
    # and a "preparation fidelity" read off the peak height is contaminated by its
    # neighbours. Warn rather than refuse -- it is still a valid diagnostic run.
    _op = qubit.xy.operations[probe_pulse]
    _sigma_ns = float(getattr(_op, "sigma", 0) or 0)
    _len_ns = float(_op.length)
    # Use the pulse LENGTH, not sigma: for a pi pulse the profile width is set by the
    # Rabi frequency (~1/2T), not by the envelope's Fourier width. The sigma formula
    # over-estimates it by ~2x -- it reported 375 kHz for a probe measured at ~180 kHz.
    probe_fwhm_hz = 0.886 / (_len_ns * 1e-9)
    node.log(
        f"probe '{probe_pulse}': length {_len_ns:.0f} ns"
        + (f", sigma {_sigma_ns:.0f} ns" if _sigma_ns else "")
        + f" -> expected linewidth ~{probe_fwhm_hz * 1e-3:.0f} kHz "
        f"({probe_fwhm_hz / abs(chi_hz):.2f} x |chi|)"
    )
    if probe_fwhm_hz > abs(chi_hz) / 3:
        node.log(
            f"WARNING: the probe is only marginally number-selective "
            f"({probe_fwhm_hz * 1e-3:.0f} kHz vs |chi| = {abs(chi_hz) * 1e-3:.0f} kHz). "
            "Adjacent Fock peaks overlap, the sweep cannot show a flat baseline, and the "
            "fitted peak height will understate the real population. Lengthen the probe "
            "(sigma ~ 2.355/(2*pi*|chi|/4)) before trusting these numbers."
        )
    if span_mhz is None:
        pulse_len_ns = float(qubit.xy.operations[probe_pulse].length)
        # ~4/T: a few times the pulse's own ~1/T linewidth, so the peak sits inside the
        # window with baseline either side. Clamped to |chi| so the sweep cannot reach
        # the neighbouring Fock peak and give the fit a second thing to latch onto.
        span_hz = min(4e9 / pulse_len_ns, abs(chi_hz))
        span_mhz = span_hz / 1e6
        node.log(
            f"Derived frequency_span_in_mhz={span_mhz:.4f} from {probe_pulse} "
            f"(length {pulse_len_ns:.0f} ns, |chi|={abs(chi_hz) * 1e-6:.3f} MHz)"
        )
    node.namespace["span_mhz"] = span_mhz

    span = span_mhz * u.MHz
    step = node.parameters.frequency_step_in_mhz * u.MHz
    dfs = np.arange(-span // 2, +span // 2, step, dtype=np.int64)
    if len(dfs) < 5:
        raise ValueError(
            f"Only {len(dfs)} sweep points (span {span_mhz:.4f} MHz / step "
            f"{node.parameters.frequency_step_in_mhz} MHz) — reduce frequency_step_in_mhz."
        )
    node.namespace["dfs"] = dfs

    centre_if = {n: int(pair.ge_if_at_fock(qubit, n)) for n in fock_levels}
    node.namespace["centre_if"] = centre_if
    node.namespace["ge_base_if"] = ge_base_if = int(qubit.xy.intermediate_frequency)

    displaced_threshold = None
    if node.parameters.use_state_discrimination and node.parameters.use_displaced_threshold:
        _t = getattr(pair, "ge_iq_threshold_displaced", None)
        if _t is not None:
            displaced_threshold = float(_t)

    cavity_reset_fn, qubit_reset_fn = make_reset_fns(node, pair, qubit, cav_mode, sideband_drive)
    prep_kwargs = fock_prep_kwargs(node)
    use_vac = prep_kwargs["use_vacuum_filter"]
    use_ff = prep_kwargs["use_ff_filter"]
    use_par = prep_kwargs["use_parity_filter"]
    node.namespace["filters_on"] = {"vacuum": use_vac, "ff": use_ff, "parity": use_par}

    n_avg = node.parameters.num_shots
    n_freq = len(dfs)

    with program() as prog:
        n = declare(int)
        f = declare(int)
        n_st = declare_stream()
        acc = declare(bool)

        I = declare(fixed)
        Q = declare(fixed)
        state = declare(int)

        state_st = [declare_stream() for _ in fock_levels]
        vac_st = [declare_stream() for _ in fock_levels] if use_vac else None
        ff_st = [declare_stream() for _ in fock_levels] if use_ff else None
        par_st = [declare_stream() for _ in fock_levels] if use_par else None
        # One stream per (level, rung): where in the ladder the feedforward is bleeding.
        ff_rung_st = [[declare_stream() for _ in range(lvl)] for lvl in fock_levels] if use_ff else None

        node.machine.initialize_qpu(target=qubit)

        with for_(n, 0, n < n_avg, n + 1):
            save(n, n_st)
            with for_(*from_array(f, dfs)):
                # The Fock level cannot be a QUA sweep: each ladder is a different,
                # compile-time-fixed length, so the levels are unrolled straight-line.
                for i, level in enumerate(fock_levels):
                    cavity_reset_fn()
                    qubit_reset_fn()
                    align()

                    # 'postselect': emit the chain once and stream the flags. Retrying
                    # here would defeat the point of the node, which is to see the yield.
                    pair.fock_prep_qua_filtered(
                        level,
                        qubit,
                        mode="postselect",
                        accepted=acc,
                        save_vacuum=vac_st[i] if use_vac else None,
                        save_ff=ff_st[i] if use_ff else None,
                        save_parity=par_st[i] if use_par else None,
                        save_ff_per_rung=ff_rung_st[i] if (use_ff and level > 0) else None,
                        **prep_kwargs,
                    )
                    align()

                    # PNRS probe at the ge frequency expected with `level` photons.
                    qubit.xy.update_frequency(centre_if[level] + f)
                    qubit.xy.play(probe_pulse)
                    qubit.xy.update_frequency(ge_base_if)

                    align(qubit.xy.name, qubit.resonator.name)
                    qubit.readout_state(
                        state,
                        I=I,
                        Q=Q,
                        threshold=displaced_threshold,
                    )
                    save(state, state_st[i])
                    align()

        with stream_processing():
            n_st.save("n")
            for i, level in enumerate(fock_levels):
                # Per-shot raw data: post-selection has to happen offline, and saving it
                # means the filter chain can be re-cut without going back to the fridge.
                state_st[i].buffer(n_freq).save_all(f"state_raw_{level}")
                if use_vac:
                    vac_st[i].boolean_to_int().buffer(n_freq).save_all(f"vac_raw_{level}")
                if use_ff:
                    ff_st[i].boolean_to_int().buffer(n_freq).save_all(f"ff_raw_{level}")
                    for j in range(level):
                        ff_rung_st[i][j].boolean_to_int().average().save(f"ff_rung_{level}_{j}")
                if use_par:
                    par_st[i].boolean_to_int().buffer(n_freq).save_all(f"par_raw_{level}")

    node.namespace["qua_program"] = prog
    node.log(
        f"QUA program built — levels={fock_levels}, {n_freq} points over "
        f"{span_mhz:.4f} MHz, protocol='{prep_kwargs['protocol']}', filters: "
        f"vacuum={'on' if use_vac else 'off'}, ff={'on' if use_ff else 'off'}, "
        f"parity={'on' if use_par else 'off'}"
    )


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    n_avg = node.parameters.num_shots
    fock_levels = node.namespace["fock_levels"]
    filters = node.namespace["filters_on"]

    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(node.namespace["qua_program"])

        handles = job.result_handles
        n_handle = handles.get("n")
        # Poll only "n": the save_all streams grow every shot, so re-fetching them on
        # each tick would re-transfer an ever-larger array (same reasoning as node 13).
        while handles.is_processing():
            fetched = n_handle.fetch_all()
            count = int(np.atleast_1d(fetched)[-1]) if fetched is not None else 0
            progress_counter(count, n_avg)
            time.sleep(0.1)
        handles.wait_for_all_values()
        node.log(job.execution_report())

        def _fetch(name, save_all=True):
            handle = handles.get(name)
            if handle is None:
                return None
            raw = handle.fetch_all()
            # save_all handles hand back a structured dtype with the payload in 'value';
            # without unwrapping, np.asarray keeps the records and every per-shot average
            # collapses the wrong axis. Same quirk nodes 13 and 08d work around.
            arr = np.asarray(unwrap_save_all(raw) if save_all else raw)
            node.log(f"fetched {name}: shape={arr.shape} dtype={arr.dtype}")
            return arr

        def _as_list(arr):
            """node.save() serialises node.results as JSON, which cannot take an
            ndarray -- store plain lists, as nodes 13 and 21 do."""
            return None if arr is None else np.asarray(arr).tolist()

        # Order-matched lists (not dicts keyed by level) so this round-trips cleanly
        # through JSON on save/reload, matching nodes 13 and 21.
        raw = {"state": [], "vacuum": [], "ff": [], "parity": [], "ff_rung": []}
        for level in fock_levels:
            raw["state"].append(_as_list(_fetch(f"state_raw_{level}")))
            raw["vacuum"].append(_as_list(_fetch(f"vac_raw_{level}")) if filters["vacuum"] else None)
            raw["ff"].append(_as_list(_fetch(f"ff_raw_{level}")) if filters["ff"] else None)
            raw["parity"].append(_as_list(_fetch(f"par_raw_{level}")) if filters["parity"] else None)
            if filters["ff"] and level > 0:
                # .average() handles, not save_all -- no 'value' field to unwrap.
                raw["ff_rung"].append(
                    [float(_fetch(f"ff_rung_{level}_{j}", save_all=False)) for j in range(level)]
                )
            else:
                raw["ff_rung"].append([])

    node.results["fock_levels"] = fock_levels
    node.results["detuning"] = node.namespace["dfs"].tolist()
    node.results["raw"] = raw
    node.results["centre_if"] = {str(k): v for k, v in node.namespace["centre_if"].items()}
    node.results["ge_base_if"] = node.namespace["ge_base_if"]
    node.results["span_mhz"] = node.namespace["span_mhz"]


# %% {Load_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)
    node.namespace["fock_levels"] = node.results["fock_levels"]
    node.namespace["dfs"] = np.asarray(node.results["detuning"])
    node.namespace["span_mhz"] = node.results["span_mhz"]
    node.namespace["ge_base_if"] = node.results["ge_base_if"]
    node.namespace["centre_if"] = {int(k): v for k, v in node.results["centre_if"].items()}
    pair, qubit, _, _ = _get_pair_components(node)
    node.namespace["pair"] = pair
    node.namespace["qubit"] = qubit


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    pair = node.namespace["pair"]
    fock_levels = node.namespace["fock_levels"]
    dfs = np.asarray(node.namespace["dfs"], dtype=float)
    centre_if = node.namespace["centre_if"]
    ge_base_if = node.namespace["ge_base_if"]
    span_hz = node.namespace["span_mhz"] * 1e6
    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0
    raw = node.results["raw"]

    traces_by_level = {}
    fits = {}
    for i, level in enumerate(fock_levels):
        traces, fit = process_level(
            fock_level=level,
            detuning_hz=dfs,
            state_raw=raw["state"][i],
            vac_raw=raw["vacuum"][i],
            ff_raw=raw["ff"][i],
            par_raw=raw["parity"][i],
            ff_rung_rates=raw["ff_rung"][i],
            chi_hz=chi_hz,
            # What the sweep was actually centred on, which is N*chi plus whatever
            # delta_f_focka was already stored for this rung.
            chi_k_estimate=centre_if[level] - ge_base_if,
            span_hz=span_hz,
            fit_on_filter=node.parameters.fit_on_filter,
            min_accepted_shots=node.parameters.min_accepted_shots,
            min_peak_height=node.parameters.min_peak_height,
            max_fwhm_fraction=node.parameters.max_fwhm_fraction,
            max_centre_offset_in_chi=node.parameters.max_centre_offset_in_chi,
            lineshape=node.parameters.lineshape,
        )
        traces_by_level[level] = {k: np.asarray(v).tolist() for k, v in traces.items()}
        fits[level] = fit

    node.namespace["fits"] = fits
    node.namespace["traces"] = traces_by_level
    node.results["traces"] = traces_by_level
    node.results["fit_results"] = {str(lvl): asdict(f) for lvl, f in fits.items()}

    log_fitted_results(fits, log_callable=node.log)
    node.outcomes = {f"fock_{lvl}": ("successful" if f.success else "failed") for lvl, f in fits.items()}


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    qubit = node.namespace["qubit"]
    fits = node.namespace["fits"]
    traces = node.namespace["traces"]
    dfs = np.asarray(node.namespace["dfs"], dtype=float)
    centre_if = node.namespace["centre_if"]
    ge_base_if = node.namespace["ge_base_if"]

    figures = {}
    for level, fit in fits.items():
        rf_center_hz = qubit.xy.RF_frequency - ge_base_if + centre_if[level]
        figures[f"fock_{level}_filtered"] = plot_filtered_spectroscopy(
            detuning_hz=dfs,
            traces={k: np.asarray(v) for k, v in traces[level].items()},
            fit=fit,
            rf_center_hz=rf_center_hz,
            mode_name=node.parameters.mode_name,
            num_shots=node.parameters.num_shots,
        )

    figures["summary"] = plot_prep_summary(fits, mode_name=node.parameters.mode_name)
    plt.show()
    node.results["figures"] = figures


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Write back the measured ge frequency of each Fock level.

    Index care: this node's N is a PHOTON NUMBER, and ge_if_at_fock(q, N) reads the
    correction off rung N-1, so level N writes transitions["f{N-1}g{N}"]. (Node 06e's
    fock_level is a RUNG k and writes f{k}g{k+1} — same field, different indexing.)
    """
    pair = node.namespace["pair"]
    fits = node.namespace["fits"]
    chi = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0

    with node.record_state_updates():
        for level in sorted(fits):
            fit = fits[level]
            if not fit.success:
                node.log(f"Fock |{level}>: no state update ({fit.reason})")
                continue

            if level == 0:
                # Nothing to write: level 0 has no rung, and it is the reference the
                # other levels' detunings are quoted against.
                continue

            tr_key = f"f{level - 1}g{level}"
            if tr_key not in pair.transitions:
                pair.transitions[tr_key] = SidebandTransition()

            if level == 1:
                # f0g1 is where chi itself is DEFINED, so its delta_f_focka is 0 by
                # convention (node 06e, k=0) and the measured deviation is absorbed
                # into chi. Writing delta_f_focka here instead would double-count:
                # ge_if_at_fock(1) = base + chi + f0g1.delta_f_focka, so a value of
                # ~+|chi| silently moves the n=1 line onto the n=0 line.
                pair.chi = chi + float(fit.delta_f_focka_hz)
                pair.transitions[tr_key].delta_f_focka = 0.0
                node.log(
                    f"chi -> {pair.chi * 1e-3:+.1f} kHz "
                    f"(was {chi * 1e-3:+.1f}); {tr_key}.delta_f_focka -> 0 by convention"
                )
            else:
                pair.transitions[tr_key].delta_f_focka = float(fit.delta_f_focka_hz)
                node.log(f"{tr_key}.delta_f_focka -> {fit.delta_f_focka_hz * 1e-3:+.1f} kHz")


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
