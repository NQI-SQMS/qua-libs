# %% {Imports}
import logging
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from dataclasses import asdict

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit

from qualibrate import QualibrationNode
from quam_config import Quam
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher
from calibration_utils.shared import apply_confusion_matrix_correction, _get_cavity_mode
from calibration_utils.displacement_calibration_vacuum import (
    Parameters,
    FitParameters,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_vacuum_calibration,
)

logger = logging.getLogger(__name__)

# Shortest pulse the OPX can play, and the granularity of every pulse length.
_MIN_PULSE_LENGTH_NS = 16
_PULSE_LENGTH_GRANULARITY_NS = 4
# OPX+ DAC ceiling [V], and the largest amplitude_scale that is safe to request
# (QUA itself allows |amplitude_scale| < 2).
_MAX_VOLTAGE = 0.5
_AMP_SCALE_LIMIT = 1.9
# Time-like envelope attributes in the quam pulse library.  Scaling these by the
# same factor as `length` keeps the pulse shape (and hence the photon number per
# volt-nanosecond) unchanged when the gate length is retargeted.
_PULSE_SHAPE_TIME_ATTRS = ("sigma", "flat_length")


def _raw_attr(component, attr):
    """Stored value of `attr`, before QUAM resolves any "#..." reference.

    Plain attribute access returns the *resolved* value, which hides whether the
    attribute is a link to somewhere else in the QUAM tree.  Assigning to such an
    attribute would silently break that link, so callers need the raw value to
    tell the two cases apart.
    """
    getter = getattr(component, "get_raw_value", None) or getattr(component, "get_unreferenced_value", None)
    if getter is None:
        return getattr(component, attr, None)
    try:
        return getter(attr)
    except Exception:  # noqa: BLE001 - raw access is best-effort; fall back to resolved
        return getattr(component, attr, None)


def _validate_pulse_length(name: str, value: int) -> int:
    """Check a requested pulse length against the OPX granularity and minimum."""
    value = int(value)
    if value < _MIN_PULSE_LENGTH_NS or value % _PULSE_LENGTH_GRANULARITY_NS != 0:
        raise ValueError(
            f"{name}={value} is invalid: it must be a multiple of "
            f"{_PULSE_LENGTH_GRANULARITY_NS} ns and at least {_MIN_PULSE_LENGTH_NS} ns."
        )
    return value


def _retarget_pulse_length(pulse, target_len_ns: int, log_callable=None):
    """Set `pulse.length` to `target_len_ns`, preserving its envelope shape.

    Every time-like envelope attribute is scaled by the same factor as the
    length, so the pulse area — and hence the photon number at fixed
    amplitude_scale — scales linearly with the duration.

    Returns the ``(original, updated)`` attribute dicts, or ``(None, None)`` when
    the pulse is already at the target length.
    """
    if isinstance(_raw_attr(pulse, "length"), str):
        raise ValueError(
            f"The displacement pulse length is a QUAM reference "
            f"({_raw_attr(pulse, 'length')!r}), so it cannot be retargeted here without "
            f"breaking that link. Change the length at the referenced location instead, "
            f"or replace the reference with a literal value in the QUAM state."
        )

    old_len = int(pulse.length)
    target_len_ns = int(target_len_ns)
    if target_len_ns == old_len:
        return None, None

    ratio = target_len_ns / old_len
    original = {"length": old_len}
    updated = {"length": target_len_ns}

    for attr in _PULSE_SHAPE_TIME_ATTRS:
        val = getattr(pulse, attr, None)
        if val is None:
            continue
        if isinstance(_raw_attr(pulse, attr), str):
            # A reference already tracks whatever it points at; leave the link alone.
            if log_callable is not None:
                log_callable(f"Displacement pulse '{attr}' is a QUAM reference — left untouched.")
            continue
        original[attr] = val
        if attr == "flat_length":
            # FlatTopGaussianPulse requires (length - flat_length) to be even.
            new_val = int(round(val * ratio))
            if (target_len_ns - new_val) % 2 != 0:
                new_val += 1
            updated[attr] = new_val
        else:
            updated[attr] = float(val) * ratio

    for attr, val in updated.items():
        setattr(pulse, attr, val)

    return original, updated


# %% {Node initialisation}
description = """
        DISPLACEMENT VACUUM-POPULATION CALIBRATION (35) — dual-sequence with baseline

Calibrates the unit displacement amplitude by sweeping the cavity displacement
amplitude and measuring the vacuum-state population with a selective qubit π-pulse.

Because of cross-Kerr coupling between the cavity mode and the readout resonator, the
resonator IQ response shifts as a function of displacement amplitude even when the qubit
is untouched.  To remove this spurious baseline, each averaging iteration now runs TWO
sub-sequences for every amplitude point:

  PART 1 — Baseline (no qubit π-pulse):
    1a. Reset cavity + qubit.
    1b. Displace cavity to |α = a · A_unit⟩.
    1c. Measure readout IQ  →  I_base, Q_base  (cross-Kerr offset only).
  PART 2 — Signal (full protocol):
    2a. Reset cavity + qubit (independent reset, same conditions as Part 1).
    2b. Displace cavity identically.
    2c. Apply selective_x180 (or x180) on qubit — flips qubit only when cavity is in |0⟩.
    2d. Measure readout IQ  →  I, Q  (cross-Kerr offset + vacuum-population signal).

Post-processing (in analysis.py, before state discrimination):
    I_corr(a) = I(a) - I_base(a)    ≈  P_vacuum(a) · (I_e - I_g)
    Q_corr(a) = Q(a) - Q_base(a)

This subtraction is performed in the IQ (Volt) domain, BEFORE any threshold or
state-discrimination logic is applied, so that the cross-Kerr offset does not bias
the vacuum-population estimate.

The measured signal after subtraction:
    I_corr(a) = amplitude · exp(-(a / A_1ph)²) + offset

where A_1ph = sigma is the amplitude_scale that produces exactly 1 photon on average.

Parameters:
  - mode_name:       Cavity mode to calibrate ('alice' or 'bob').
  - qubit_pulse:     'selective_x180' (spectrally selective, recommended) or 'x180'.
  - amp_min/max:     Amplitude sweep range (amp_min=0 for half-Gaussian).
  - displacement_pulse_length_ns:
                     Desired gate length. Redefines the stored QUAM pulse (length
                     and all time-like envelope attributes, so the shape is kept)
                     before the config is generated, and persists it as a state
                     update. The amplitude stays pinned at the DAC ceiling, so
                     alpha_max rescales instead — roughly alpha_max ∝ length.

State updates:
  - cavity_mode.cavity_mode_drive.operations["displacement"].amplitude
    (set to base_amp × sigma, so amplitude_scale=1 → 1 photon)
  - cavity_mode.cavity_mode_drive.operations["displacement"].length (+ sigma /
    flat_length) when displacement_pulse_length_ns is set
  - pair.displacement_alpha_max, pair.displacement_k
"""

node = QualibrationNode[Parameters, Quam](
    name="02_displacement_calibration_vacuum",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.qubit_pulse = "selective_x180"  # or "x180"
    # node.parameters.amp_min = 0.0
    # node.parameters.amp_max = 2.0
    # node.parameters.amp_points = 51
    # node.parameters.num_shots = 1000
    pass


node.machine = Quam.load()


# %% {Set_displacement_gate_length}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def set_displacement_gate_length(node: QualibrationNode[Parameters, Quam]):
    """Retarget the displacement gate length in QUAM before the config is built.

    This runs before `create_qua_program` (and therefore before
    `machine.generate_config()`), so the waveform is regenerated at the new
    length and this run really plays the requested gate.  Because the pulse
    *definition* is changed — rather than a play-time `duration=` override —
    every downstream node that plays "displacement" through
    `cavity_mode.displacement()` (which passes no `length`) inherits it, and
    `update_state` records it as a QUAM state update so it survives the run.

    All time-like envelope attributes are scaled by the same factor as the
    length, so the pulse keeps its shape: for the DragGaussianPulse used here
    sigma/length stays constant, which makes the pulse area — and hence the
    photon number at fixed amplitude_scale — scale linearly with the length.
    The amplitude is deliberately left alone: `update_state` always parks it at
    MAX_VOLTAGE / AMP_SCALE_LIMIT, so the length change shows up as a rescaled
    alpha_max (alpha_max ∝ length) rather than as a rescaled voltage.
    """
    target_len = node.parameters.displacement_pulse_length_ns
    dur_override = node.parameters.displacement_pulse_duration_ns

    if target_len is not None and dur_override is not None:
        raise ValueError(
            "displacement_pulse_length_ns and displacement_pulse_duration_ns are "
            "mutually exclusive. The former redefines the stored pulse (persisted, "
            "inherited by downstream nodes); the latter is a play-time override that "
            "is NOT persisted. Setting both would calibrate alpha_max for one "
            "duration while downstream nodes play another. Keep "
            "displacement_pulse_duration_ns=None when choosing a gate length."
        )

    if dur_override is not None and node.parameters.use_adaptive:
        raise ValueError(
            "use_adaptive=True escalates the *stored* displacement pulse length, which a "
            "play-time displacement_pulse_duration_ns override would then mask: the run "
            "would keep playing the override while the stored pulse grew underneath it. "
            "Use displacement_pulse_length_ns (persisted) together with use_adaptive, or "
            "set use_adaptive=False to keep the manual override."
        )

    if target_len is None:
        return

    target_len = _validate_pulse_length("displacement_pulse_length_ns", target_len)

    cavity_mode = _get_cavity_mode(node)
    pulse = cavity_mode.cavity_mode_drive.operations["displacement"]
    old_len = int(pulse.length)

    if node.parameters.use_adaptive and target_len < old_len:
        # Under adaptive escalation the parameter is a *starting* length, not an exact
        # one: the escalation only ever grows the stored pulse, and shrinking it back
        # here would undo the previous iteration's escalation on every graph loop pass,
        # so the loop could never converge.
        node.log(
            f"use_adaptive=True and the stored displacement gate ({old_len} ns) is already "
            f"longer than displacement_pulse_length_ns={target_len} ns, which indicates an "
            f"earlier escalation. Keeping {old_len} ns. Set use_adaptive=False to force "
            f"the gate down to {target_len} ns."
        )
        return

    original, updated = _retarget_pulse_length(pulse, target_len, log_callable=node.log)
    if original is None:
        node.log(f"Displacement gate length already {old_len} ns — nothing to retarget.")
        return

    ratio = target_len / old_len

    # Stashed so update_state can replay the change inside
    # record_state_updates(), which only sees changes made within its own scope.
    node.namespace["displacement_length_update"] = {"original": original, "updated": updated}

    # The sweep is specified in photon units and converted to amplitude_scale with
    # the *stored* alpha_max (see create_qua_program).  That stored value belongs to
    # the old length, so without this the swept photon span would silently shrink
    # (shorter gate) or stretch (longer gate) by `ratio`.  Pre-scale it with the
    # same first-order law the fit is expected to confirm -- alpha_max ∝ length --
    # purely to aim this run's sweep; update_state reverts it and lets the fitted
    # value be the one that is recorded.
    for _pk, _pv in getattr(node.machine, "cavity_transmon_pairs", {}).items():
        if _pk.endswith(f"_{node.parameters.mode_name}") and getattr(_pv, "displacement_alpha_max", None) is not None:
            node.namespace["displacement_alpha_max_prescale"] = {
                "pair": _pv,
                "original": float(_pv.displacement_alpha_max),
            }
            _pv.displacement_alpha_max = float(_pv.displacement_alpha_max) * ratio
            break

    scaled = ", ".join(f"{k}: {original[k]} -> {updated[k]}" for k in updated if k != "length")
    node.log(
        f"Displacement gate length: {old_len} ns -> {target_len} ns (x{ratio:.4f})"
        + (f"; envelope rescaled ({scaled})" if scaled else "")
        + f". At fixed amplitude this rescales alpha_max by ~x{ratio:.4f}."
    )


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Build the QUA program for the vacuum-population displacement calibration."""
    u = unit(coerce_to_integer=True)
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)
    n_avg = node.parameters.num_shots

    cavity_mode = _get_cavity_mode(node)
    node.namespace["cavity_mode"] = cavity_mode

    # Resolve sideband_drive for active cavity cooling (used if cavity_reset_type='active_sideband')
    mode_name = node.parameters.mode_name
    sideband_drive = None
    pairs = getattr(node.machine, "cavity_transmon_pairs", {})
    for pair_key, pair in pairs.items():
        if pair_key.endswith(f"_{mode_name}") and getattr(pair, "sideband_drive", None) is not None:
            sideband_drive = pair.sideband_drive
            break
    node.namespace["sideband_drive"] = sideband_drive

    displaced_threshold = None
    if node.parameters.use_state_discrimination and node.parameters.use_displaced_threshold:
        for _pk, _pv in pairs.items():
            if _pk.endswith(f"_{mode_name}"):
                _t = getattr(_pv, "ge_iq_threshold_displaced", None)
                if _t is not None:
                    displaced_threshold = float(_t)
                break

    # amp_min/amp_max are in photon units (alpha). Convert to amplitude_scale using the
    # current alpha_max so the sweep always covers the same physical range on re-runs.
    # On first run alpha_max defaults to 1.0 (amplitude_scale == photon number).
    current_alpha_max = 1.0
    alpha_max_calibrated = False
    for _pk, _pv in pairs.items():
        if _pk.endswith(f"_{mode_name}") and getattr(_pv, "displacement_alpha_max", None) is not None:
            current_alpha_max = float(_pv.displacement_alpha_max)
            alpha_max_calibrated = True
            break
    node.namespace["current_alpha_max"] = current_alpha_max

    amp_array = np.linspace(
        node.parameters.amp_min / current_alpha_max,
        node.parameters.amp_max / current_alpha_max,
        node.parameters.amp_points,
    )

    # Fail loudly rather than letting QUA clip or reject the sweep: amplitude_scale
    # must stay below 2, and the conversion above depends on a calibration that may
    # not exist yet.  Without this the mistake surfaces as an opaque QUA error.
    max_abs_scale = float(np.max(np.abs(amp_array)))
    if max_abs_scale > _AMP_SCALE_LIMIT:
        if alpha_max_calibrated:
            hint = (
                f"displacement_alpha_max={current_alpha_max:g} photons, so keep "
                f"|amp_min|/|amp_max| at or below "
                f"{_AMP_SCALE_LIMIT * current_alpha_max:g} photons."
            )
        else:
            hint = (
                "displacement_alpha_max is not calibrated yet, so the node falls back to "
                "1.0 and amp_min/amp_max act as raw amplitude_scale rather than photons. "
                f"On a first run keep them within +/-{_AMP_SCALE_LIMIT}, then re-run with "
                "the photon-unit range you actually want."
            )
        raise ValueError(
            f"The requested sweep needs amplitude_scale up to {max_abs_scale:.3f}, beyond the "
            f"safe limit of {_AMP_SCALE_LIMIT} (QUA requires |amplitude_scale| < 2). " + hint
        )

    node.namespace["amp_array"] = amp_array

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "amp": xr.DataArray(
            amp_array,
            attrs={"long_name": "displacement amplitude scale", "units": "a.u."},
        ),
    }

    # Whether to run the dual-sequence baseline protocol is decided here at
    # program-build time (Python if, not a QUA conditional) so that the compiled
    # QUA program contains only the instructions that will actually be executed.
    subtract_baseline = node.parameters.subtract_baseline
    dur_ns = node.parameters.displacement_pulse_duration_ns

    with program() as node.namespace["qua_program"]:
        # --- QUA variable declarations ---
        # I/Q: signal sequence (with qubit π-pulse) — always present.
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()

        # I_base/Q_base: baseline sequence (no π-pulse).
        # Declared only when subtract_baseline=True; the compiled program will not
        # contain any reference to these variables when the flag is False.
        if subtract_baseline:
            I_base = [declare(fixed) for _ in range(num_qubits)]   # baseline in-phase
            Q_base = [declare(fixed) for _ in range(num_qubits)]   # baseline quadrature
            I_base_st = [declare_stream() for _ in range(num_qubits)]
            Q_base_st = [declare_stream() for _ in range(num_qubits)]
            # When subtracting the baseline, state discrimination cannot be computed
            # per-shot inside QUA: the threshold would have to be applied to
            # (I_signal - I_baseline), but those come from separate shots and are
            # only both available after averaging.  State discrimination is therefore
            # deferred to Python (process_raw_dataset).

        if not subtract_baseline and node.parameters.use_state_discrimination:
            # Original single-sequence mode: compute the binary state per-shot inside
            # QUA so that averaging gives a proper probability (not a thresholded mean).
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]

        a = declare(fixed)      # current displacement amplitude scale

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)
                with for_(*from_array(a, amp_array)):

                    # ============================================================
                    # PART 1 — BASELINE measurement (only when subtract_baseline=True)
                    # ============================================================
                    # Purpose: capture the bare readout-resonator IQ response at each
                    # displacement amplitude WITHOUT any qubit drive.  The cavity-
                    # resonator cross-Kerr coupling shifts the resonator frequency
                    # (and hence its IQ response) as a function of photon number, so
                    # this baseline is amplitude-dependent and must be measured
                    # independently rather than assumed to be a fixed offset.
                    if subtract_baseline:
                        # Reset the cavity to vacuum and the qubit to |g⟩ before the
                        # baseline pulse sequence.
                        sideband_drive = node.namespace["sideband_drive"]
                        for i, qubit in multiplexed_qubits.items():
                            _cavity_reset_kwargs = dict(
                                sideband_drive=sideband_drive,
                                qubit_thermalization_time=qubit.thermalization_time,
                                fock_n=node.parameters.cavity_active_cooling_fock_n,
                                sideband_pulse_duration_ns=node.parameters.sideband_pulse_duration_ns,
                            )
                            if node.parameters.cavity_reset_type in ("sideband_cooling_gef", "active_sideband_v2"):
                                _cavity_reset_kwargs.update(
                                    qubit=qubit,
                                    n_repeats=node.parameters.cavity_active_cooling_n_repeats,
                                )
                            if node.parameters.cavity_reset_type == "sideband_feedforward":
                                _cavity_reset_kwargs.update(
                                    qubit=qubit,
                                    pair=pair,
                                    max_attempts=node.parameters.cavity_active_cooling_n_repeats,
                                )
                            cavity_mode.reset(
                                node.parameters.cavity_reset_type,
                                node.parameters.simulate,
                                log_callable=node.log,
                                **_cavity_reset_kwargs,
                            )
                            qubit.reset(
                                node.parameters.reset_type,
                                node.parameters.simulate,
                                log_callable=node.log,
                            )

                        # Displace the cavity to the coherent state |α = a · A_unit⟩.
                        # align() with no args synchronises ALL QUA elements (including
                        # cavity_mode_drive, which is on a separate channel from xy/resonator).
                        align()
                        if dur_ns is not None:
                            cavity_mode.cavity_mode_drive.play(
                                "displacement", duration=dur_ns // 4, amplitude_scale=a
                            )
                        else:
                            cavity_mode.cavity_mode_drive.play("displacement", amplitude_scale=a)

                        # NO qubit π-pulse here — the qubit stays in |g⟩.
                        # The readout captures only the cross-Kerr-induced IQ shift
                        # from the displaced cavity, with no vacuum-population signal.

                        # Measure the readout IQ for each qubit (baseline).
                        # Align to the cavity drive channel first to ensure the
                        # displacement pulse has finished before readout begins.
                        for i, qubit in multiplexed_qubits.items():
                            align(cavity_mode.cavity_mode_drive.name, qubit.resonator.name)
                            qubit.readout_state(None, I=I_base[i], Q=Q_base[i], I_st=I_base_st[i], Q_st=Q_base_st[i])

                    # ============================================================
                    # PART 2 — SIGNAL measurement (full protocol, WITH π-pulse)
                    # ============================================================
                    # This block is always executed regardless of subtract_baseline.
                    # When subtract_baseline=True it is preceded by Part 1 (above),
                    # so it constitutes the second sub-sequence of the dual protocol.
                    # When subtract_baseline=False it is the only sequence (original
                    # single-sequence behaviour).

                    # Reset the cavity and qubit.  When subtract_baseline=True this is
                    # the second independent reset, ensuring the cross-Kerr environment
                    # is the same as in the baseline sub-sequence.
                    sideband_drive = node.namespace["sideband_drive"]
                    for i, qubit in multiplexed_qubits.items():
                        _cavity_reset_kwargs = dict(
                            sideband_drive=sideband_drive,
                            qubit_thermalization_time=qubit.thermalization_time,
                            fock_n=node.parameters.cavity_active_cooling_fock_n,
                            sideband_pulse_duration_ns=node.parameters.sideband_pulse_duration_ns,
                        )
                        if node.parameters.cavity_reset_type in ("sideband_cooling_gef", "active_sideband_v2"):
                            _cavity_reset_kwargs.update(
                                qubit=qubit,
                                n_repeats=node.parameters.cavity_active_cooling_n_repeats,
                            )
                        cavity_mode.reset(
                            node.parameters.cavity_reset_type,
                            node.parameters.simulate,
                            log_callable=node.log,
                            **_cavity_reset_kwargs,
                        )
                        qubit.reset(
                            node.parameters.reset_type,
                            node.parameters.simulate,
                            log_callable=node.log,
                        )

                    # Displace the cavity (identical to Part 1 when subtract_baseline=True,
                    # so the cross-Kerr offset seen by the resonator is the same in both
                    # sub-sequences and cancels exactly upon subtraction).
                    align()
                    if dur_ns is not None:
                        cavity_mode.cavity_mode_drive.play(
                            "displacement", duration=dur_ns // 4, amplitude_scale=a
                        )
                    else:
                        cavity_mode.cavity_mode_drive.play("displacement", amplitude_scale=a)

                    # Apply the qubit π-pulse AFTER the displacement.
                    # selective_x180: spectrally narrow, flips the qubit only when the
                    #   cavity is in |0⟩ (n=0 Fock state).
                    # x180: broadband π-pulse, flips unconditionally (use for comparison
                    #   or when selective_x180 is not yet calibrated).
                    for i, qubit in multiplexed_qubits.items():
                        align(cavity_mode.cavity_mode_drive.name, qubit.xy.name)
                        qubit.xy.play(node.parameters.qubit_pulse)

                    # Measure the readout IQ for each qubit (signal).
                    for i, qubit in multiplexed_qubits.items():
                        align(qubit.xy.name, qubit.resonator.name)
                        _thresh = displaced_threshold if displaced_threshold is not None else None
                        qubit.readout_state(
                            state[i] if (not subtract_baseline and node.parameters.use_state_discrimination) else None,
                            I=I[i], Q=Q[i], I_st=I_st[i], Q_st=Q_st[i],
                            state_st=state_st[i] if (not subtract_baseline and node.parameters.use_state_discrimination) else None,
                            threshold=_thresh,
                        )

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                # Signal I/Q: always saved.
                # Shape after buffering: (num_shots, num_amp_points) → average over
                # shots → final shape (num_amp_points,).
                I_st[i].buffer(len(amp_array)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(amp_array)).average().save(f"Q{i + 1}")

                if subtract_baseline:
                    # Baseline I/Q: saved only in dual-sequence mode.
                    # Named Ib{i+1} / Qb{i+1} so that XarrayDataFetcher groups them
                    # into dataset variables 'Ib' and 'Qb' (via the base-name regex),
                    # stacked along the qubit axis exactly like 'I' and 'Q'.
                    # process_raw_dataset subtracts these from I/Q in Volt space,
                    # BEFORE any state-discrimination threshold is applied.
                    I_base_st[i].buffer(len(amp_array)).average().save(f"Ib{i + 1}")
                    Q_base_st[i].buffer(len(amp_array)).average().save(f"Qb{i + 1}")

                elif node.parameters.use_state_discrimination:
                    # Original single-sequence mode with per-shot state computation.
                    # Averaging binary (0/1) outcomes gives a proper probability,
                    # which is more accurate than thresholding the averaged I signal.
                    state_st[i].buffer(len(amp_array)).average().save(f"state{i + 1}")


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


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)
    node.namespace["cavity_mode"] = _get_cavity_mode(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    if node.parameters.use_state_discrimination and node.parameters.use_confusion_matrix_correction:
        node.results["ds_raw"] = apply_confusion_matrix_correction(node.results["ds_raw"], node.namespace["qubits"])
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}
    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        q: ("successful" if res["success"] else "failed")
        for q, res in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    cavity_mode = node.namespace["cavity_mode"]
    base_amp = float(cavity_mode.cavity_mode_drive.operations["displacement"].amplitude)
    fig = plot_vacuum_calibration(
        node.results["ds_raw"],
        node.results["fit_results"],
        mode_name=node.parameters.mode_name,
        qubit_pulse=node.parameters.qubit_pulse,
        normalize_plot=node.parameters.normalize_plot,
        base_amplitude=base_amp,
        current_alpha_max=node.namespace.get("current_alpha_max", 1.0),
    )
    plt.show()
    node.results["figures"] = {"vacuum_calibration": fig}


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Calibrate alpha_max from the fitted sigma, or -- when use_adaptive is True
    and the swept range didn't capture target_n_sigma * sigma -- escalate the
    displacement amplitude (gain-locked) or, once amplitude headroom is
    exhausted, the stored gate length, and force a graph-level retry.

    Both escalation legs write QUAM rather than node parameters, so they survive a
    graph loop iteration: the orchestrator re-dumps the graph's own parameter object
    each pass and node.run() lets it overwrite the node's, which discards any
    mutation of node.parameters.

    Also records the gate length chosen via displacement_pulse_length_ns, which
    had to be applied to QUAM earlier (before the config was generated) and so
    needs replaying inside record_state_updates() to be persisted.
    """
    from calibration_utils.error_codes import DisplacementVacuumErrorCode, DisplacementVacuumCorrectiveAction

    cavity_mode = node.namespace["cavity_mode"]
    base_amp = float(cavity_mode.cavity_mode_drive.operations["displacement"].amplitude)

    MAX_VOLTAGE = _MAX_VOLTAGE          # OPX+ DAC ceiling [V]
    AMP_SCALE_LIMIT = _AMP_SCALE_LIMIT  # firmware headroom (max safe amplitude_scale < 2.0)
    target_n_sigma = node.parameters.target_n_sigma

    # The gate-length retarget had to happen before the program was built, which
    # is outside the diff window of record_state_updates() (it snapshots the
    # machine on entry and compares on exit).  Roll it back here and replay it
    # inside the context so it is recorded, and hence persisted, like every other
    # state update.
    length_update = node.namespace.get("displacement_length_update")
    if length_update is not None:
        _pulse = cavity_mode.cavity_mode_drive.operations["displacement"]
        for attr, val in length_update["original"].items():
            setattr(_pulse, attr, val)

    # The alpha_max pre-scale was only an aiming aid for this run's sweep: drop it
    # so the recorded update reads old (stored) -> new (fitted), and so a failed
    # fit leaves the stored value untouched rather than persisting an estimate.
    _prescale = node.namespace.get("displacement_alpha_max_prescale")
    if _prescale is not None:
        _prescale["pair"].displacement_alpha_max = _prescale["original"]

    with node.record_state_updates():
        if length_update is not None:
            _pulse = cavity_mode.cavity_mode_drive.operations["displacement"]
            for attr, val in length_update["updated"].items():
                setattr(_pulse, attr, val)

        for qubit in node.namespace["qubits"]:
            res = node.results["fit_results"].get(qubit.name)
            if res is None:
                continue

            error_code = DisplacementVacuumErrorCode(
                res.get("error_code", int(DisplacementVacuumErrorCode.SUCCESS))
            )

            # -- Adaptive: shrink span when the sweep is far too wide ------------
            if node.parameters.use_adaptive and error_code == DisplacementVacuumErrorCode.SPAN_TOO_LARGE:
                sigma_hint = res.get("sigma_hint", float("nan"))
                if np.isfinite(sigma_hint) and sigma_hint > 0:
                    new_amp_max = sigma_hint * target_n_sigma * 1.5 * node.namespace.get("current_alpha_max", 1.0)
                else:
                    new_amp_max = node.parameters.amp_max / 5.0
                node.parameters.amp_max = new_amp_max
                node.parameters.amp_min = -new_amp_max
                node.log(
                    f"[Adaptive] {qubit.name}: SPAN_TOO_LARGE "
                    f"(only {res.get('sigma_hint', float('nan')):.3f} amp_scale units of signal visible). "
                    f"Shrinking sweep: amp_max {node.parameters.amp_max:.2f} -> {new_amp_max:.2f} photons."
                )
                res["corrective_action"] = int(DisplacementVacuumCorrectiveAction.SHRINK_AMPLITUDE_SPAN)
                res["action_magnitude"] = float(new_amp_max)
                node.outcomes[qubit.name] = "failed"  # force graph-level retry
                continue

            if not res["success"]:
                continue

            sigma = res["sigma"]
            mode_name = node.parameters.mode_name
            pair_key = f"{qubit.name}_{mode_name}"
            pairs = getattr(node.machine, "cavity_transmon_pairs", None)

            # -- Adaptive: escalate amplitude (gain-locked) or duration ----------
            if node.parameters.use_adaptive and error_code == DisplacementVacuumErrorCode.INSUFFICIENT_RANGE_COVERAGE:
                # Required base-amplitude scale factor so that, at the current
                # AMP_SCALE_LIMIT, the sweep would cover target_n_sigma * sigma:
                # sigma scales as 1/base_amp for fixed photon number, so raising
                # base_amp by this factor shrinks sigma (in amplitude_scale units)
                # by the same factor.
                required_scale_factor = (target_n_sigma * sigma) / AMP_SCALE_LIMIT
                desired_base_amp = base_amp * required_scale_factor

                escalated_amplitude = False
                if desired_base_amp <= MAX_VOLTAGE:
                    try:
                        current_power_dbm = cavity_mode.cavity_mode_drive.get_output_power("displacement")
                        desired_power_dbm = current_power_dbm + 20 * np.log10(desired_base_amp / base_amp)
                        # Gain-locked: only the operation's amplitude (Volts) changes,
                        # never Octave gain / full_scale_power_dbm.
                        cavity_mode.cavity_mode_drive.set_locked_output_power(
                            power_in_dbm=desired_power_dbm,
                            operation="displacement",
                        )
                        new_base_amp = float(cavity_mode.cavity_mode_drive.operations["displacement"].amplitude)
                        node.log(
                            f"[Adaptive] {qubit.name}: INSUFFICIENT_RANGE_COVERAGE "
                            f"(coverage={res['coverage_ratio']:.2f}σ < {target_n_sigma}σ). "
                            f"Raising displacement base amplitude (gain-locked): "
                            f"{base_amp:.4f} V -> {new_base_amp:.4f} V."
                        )
                        res["corrective_action"] = int(DisplacementVacuumCorrectiveAction.INCREASE_AMPLITUDE_HEADROOM)
                        res["action_magnitude"] = new_base_amp
                        escalated_amplitude = True
                    except ValueError:
                        escalated_amplitude = False

                if not escalated_amplitude:
                    # Stage 2: amplitude headroom exhausted -- lengthen the gate.
                    #
                    # This writes the *stored* QUAM pulse rather than a node parameter,
                    # for two reasons.  (1) Persistence across a graph loop: the
                    # orchestrator re-dumps the graph's own parameter object on every
                    # iteration and node.run() lets those values overwrite the node's,
                    # so a mutated node.parameters is discarded -- whereas a QUAM change
                    # is saved to the state and picked up by the next iteration's
                    # Quam.load().  (2) Coherence: a play-time duration override would
                    # calibrate alpha_max for a length that downstream nodes never play.
                    pulse = cavity_mode.cavity_mode_drive.operations["displacement"]
                    current_len_ns = float(pulse.length)
                    growth_factor = max(target_n_sigma / max(res["coverage_ratio"], 1e-6), 1.0)
                    # Pulse area (and thus photon number for fixed amplitude_scale) grows
                    # linearly with duration, both for a flat-top pulse and for a Gaussian
                    # whose sigma is scaled with its length (as _retarget_pulse_length
                    # does) -- the cavity-displacement analogue of the rotation-angle
                    # argument used for duration escalation in 04b_power_rabi.py.
                    new_len_ns = int(round(current_len_ns * growth_factor / 4) * 4)
                    new_len_ns = max(new_len_ns, _MIN_PULSE_LENGTH_NS)
                    _retarget_pulse_length(pulse, new_len_ns, log_callable=node.log)
                    # Keep the parameter in step when the user chose the length, so the
                    # next run's retarget is a no-op instead of undoing the escalation.
                    if node.parameters.displacement_pulse_length_ns is not None:
                        node.parameters.displacement_pulse_length_ns = new_len_ns
                    node.log(
                        f"[Adaptive] {qubit.name}: INSUFFICIENT_RANGE_COVERAGE, amplitude headroom "
                        f"exhausted. Increasing the stored displacement gate length: "
                        f"{current_len_ns:.0f} ns -> {new_len_ns} ns."
                    )
                    res["corrective_action"] = int(DisplacementVacuumCorrectiveAction.INCREASE_DURATION)
                    res["action_magnitude"] = float(new_len_ns)

                node.outcomes[qubit.name] = "failed"  # force graph-level retry
                continue

            # -- Full coverage achieved (or use_adaptive=False): calibrate alpha_max --
            # Auto-compute alpha_max: fill DAC to MAX_VOLTAGE / AMP_SCALE_LIMIT ≈ 0.263 V.
            # amplitude_scale=1 → alpha_max photons; firmware limit AMP_SCALE_LIMIT gives
            # max accessible alpha = alpha_max * AMP_SCALE_LIMIT.
            alpha_max = MAX_VOLTAGE / (base_amp * sigma * AMP_SCALE_LIMIT)
            cal_amplitude = base_amp * sigma * alpha_max  # = MAX_VOLTAGE / AMP_SCALE_LIMIT

            cavity_mode.cavity_mode_drive.operations["displacement"].amplitude = float(cal_amplitude)

            if pairs is not None and pair_key in pairs:
                if hasattr(pairs[pair_key], "displacement_alpha_max"):
                    pairs[pair_key].displacement_alpha_max = float(alpha_max)
                k_fit = 1.0 / (sigma ** 2)
                if hasattr(pairs[pair_key], "displacement_k"):
                    pairs[pair_key].displacement_k = float(k_fit)

            if node.parameters.use_adaptive:
                # Nothing to reset: escalation now grows the stored QUAM pulse, and the
                # length that finally worked is the one alpha_max was just calibrated for.
                res["corrective_action"] = int(DisplacementVacuumCorrectiveAction.NONE)

            gate_len_ns = int(cavity_mode.cavity_mode_drive.operations["displacement"].length)
            node.log(
                f"Displacement calibration: sigma={sigma:.4f}, alpha_max={alpha_max:.3f}, "
                f"stored amplitude={cal_amplitude:.6f} V, gate length={gate_len_ns} ns  "
                f"(amplitude_scale=1 -> {alpha_max:.2f} photons, "
                f"max safe alpha={alpha_max * AMP_SCALE_LIMIT:.2f}, "
                f"coverage={res['coverage_ratio']:.2f}σ)"
            )

            break  # one cavity mode shared across all qubits in this run


# %% {Revert_gate_length_on_simulation}
@node.run_action(skip_if=not node.parameters.simulate)
def revert_simulated_gate_length(node: QualibrationNode[Parameters, Quam]):
    """Undo the gate-length retarget on a simulate-only run.

    A simulated run produces no fit, so `update_state` is skipped and nothing
    recalibrates alpha_max for the new length — but `save_results` still writes
    node.machine to the active QUAM state.  Persisting a new gate length next to
    a stale alpha_max would silently rescale every downstream displacement, so
    roll it back here.  The simulated program itself already used the requested
    length, which is the point of the dry run.
    """
    length_update = node.namespace.get("displacement_length_update")
    if length_update is None:
        return

    pulse = _get_cavity_mode(node).cavity_mode_drive.operations["displacement"]
    for attr, val in length_update["original"].items():
        setattr(pulse, attr, val)

    prescale = node.namespace.get("displacement_alpha_max_prescale")
    if prescale is not None:
        prescale["pair"].displacement_alpha_max = prescale["original"]

    node.log(
        f"Simulation run: reverted the stored displacement pulse to "
        f"{length_update['original']['length']} ns so QUAM is not left with an "
        f"uncalibrated gate length. Re-run with simulate=False to calibrate and keep it."
    )


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
