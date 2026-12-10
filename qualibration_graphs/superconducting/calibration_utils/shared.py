# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Shared helper functions for superconducting calibration nodes."""

import time
from typing import Callable, Optional

import numpy as np
import xarray as xr


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def apply_confusion_matrix_correction(ds: xr.Dataset, qubits) -> xr.Dataset:
    """Correct averaged state probabilities for ge readout errors using stored confusion matrices."""
    if "state" not in ds.data_vars:
        return ds
    cm_inv_map = {}
    for qubit in qubits:
        cm = getattr(qubit.resonator, "confusion_matrix", None)
        if cm is not None:
            cm_inv_map[qubit.name] = np.linalg.inv(np.array(cm))
    if not cm_inv_map:
        return ds
    corrected = ds.state.copy(deep=True)
    for q_name, cm_inv in cm_inv_map.items():
        s = ds.state.sel(qubit=q_name).values.astype(float)
        p_meas = np.stack([1.0 - s, s], axis=-1)
        p_true = np.einsum("jk,...k->...j", cm_inv, p_meas)
        corrected.loc[dict(qubit=q_name)] = p_true[..., 1]
    return ds.assign(state=corrected)


# ---------------------------------------------------------------------------
# Node-level lookup helpers (take Qualibrate node — cannot live in quam-builder)
# ---------------------------------------------------------------------------

def _get_cavity_mode(node):
    """Return the cavity mode object matching node.parameters.mode_name."""
    mode_name = node.parameters.mode_name
    for cav in node.machine.cavities.values():
        mode = getattr(cav, mode_name, None)
        if mode is not None:
            return mode
    raise KeyError(f"Cavity mode '{mode_name}' not found in machine.cavities")


def _get_pair(node):
    """Return the CavityTransmonPair for the current mode, or None if not found."""
    mode_name = node.parameters.mode_name
    for pair in node.machine.cavity_transmon_pairs.values():
        if pair.cavity_mode_name == mode_name:
            return pair
    return None


def run_until_converged(
    job,
    handle_name: str,
    estimator_fn: Callable[[np.ndarray], float],
    n_max: int,
    chunk_size: int = 50,
    rel_tol: float = 0.02,
    n_consecutive: int = 3,
    log_callable: Optional[Callable[[str], None]] = None,
    poll_interval_s: float = 0.1,
) -> dict:
    """Poll a growing QUA result stream and halt the job once an estimator stabilizes.

    Fetches ``handle_name`` from ``job.result_handles`` every ``chunk_size`` new
    shots, computes ``estimator_fn(partial_array)`` (e.g. a running mean of a
    per-shot population/parity outcome), and halts the job via ``job.halt()``
    once the relative change between successive estimates is below ``rel_tol``
    for ``n_consecutive`` consecutive checks, or ``n_max`` shots have been
    collected, whichever happens first.

    This generalizes the simple "poll + progress_counter" pattern already used
    when executing these nodes' QUA programs, adding a convergence check and an
    early halt on top. ``job.halt()`` is a standard QM ``RunningQmJob`` API call.

    Args:
        job:            The running QM job (``qm.execute(prog)`` return value).
        handle_name:    Name of the stream to poll for the shot count (e.g. a
                        ``save_all``'d per-shot stream whose first dimension
                        grows by one per shot).
        estimator_fn:   Function mapping the partial array fetched so far to a
                        scalar estimate (e.g. ``lambda a: float(np.mean(a))``).
        n_max:          Upper bound on shots (the fixed size the QUA program was
                        compiled for); used as the hard stopping point.
        chunk_size:     Shots between convergence checks.
        rel_tol:        Relative change in the estimator between successive
                        checks below which a check "passes".
        n_consecutive:  Consecutive passing checks required to declare convergence.
        log_callable:   Optional logger (e.g. ``node.log``) for a one-line
                        message when convergence is reached.
        poll_interval_s: Sleep interval between polls.

    Returns:
        ``{"n_shots_used": int, "converged": bool, "history": List[float]}``.
    """
    result_handles = job.result_handles
    handle = result_handles.get(handle_name)
    history: list = []
    hits = 0
    last_n = 0
    converged = False

    while result_handles.is_processing():
        data = handle.fetch_all()
        n = 0 if data is None else int(np.atleast_1d(data).shape[0])

        if n - last_n >= chunk_size and n > 0:
            last_n = n
            estimate = estimator_fn(np.atleast_1d(data))
            history.append(estimate)
            if len(history) > 1 and history[-2] != 0:
                rel_change = abs(estimate - history[-2]) / abs(history[-2])
                hits = hits + 1 if rel_change < rel_tol else 0
                if hits >= n_consecutive:
                    converged = True
                    job.halt()
                    if log_callable is not None:
                        log_callable(
                            f"run_until_converged: converged after {n} shots "
                            f"(rel_change={rel_change:.4g} < {rel_tol})."
                        )
                    break

        if n >= n_max:
            break

        time.sleep(poll_interval_s)

    result_handles.wait_for_all_values()
    return {"n_shots_used": last_n, "converged": converged, "history": history}


def _get_pair_components(node):
    """Return (pair, qubit, sideband_drive, cav_mode) for the requested mode."""
    mode_name = node.parameters.mode_name
    for pair in node.machine.cavity_transmon_pairs.values():
        if pair.cavity_mode_name == mode_name:
            qubit = node.machine.qubits[pair.qubit_name]
            cav_mode = next(
                (getattr(cav, mode_name, None)
                 for cav in node.machine.cavities.values()
                 if getattr(cav, mode_name, None) is not None),
                None,
            )
            return pair, qubit, pair.sideband_drive, cav_mode
    raise KeyError(f"No cavity_transmon_pair with cavity_mode_name='{mode_name}'")


# ---------------------------------------------------------------------------
# Transmon -> sideband frequency propagation
# ---------------------------------------------------------------------------

def propagate_qubit_shift_to_sidebands(
    machine,
    qubit_name: str,
    delta_ge_hz: float = 0.0,
    delta_anharmonicity_hz: float = 0.0,
    log_callable: Optional[Callable] = None,
) -> float:
    """Move every sideband line of `qubit_name` after a ge/ef recalibration.

    The sideband transition |f,k> <-> |g,k+1> sits at `f_ge + f_ef - f_cavity`,
    and this codebase derives ef from ge, so the ge frequency enters twice:

        delta_f_sideband = 2 * delta_ge + delta_anharmonicity

    `transitions[...].RF_frequency` is a stored literal, not a QuAM reference,
    so without this the sideband lines silently go stale the moment the transmon
    is retuned -- by *twice* the ge drift.

    Call this from inside a node's ``record_state_updates`` block, so the shift
    shows up as a proposed change like every other state update.

    No-ops safely when the machine has no cavity pairs (the usual case for a
    plain transmon setup), so it is harmless to call from a shared 1Q node.

    Args:
        machine:                The QuAM root.
        qubit_name:             Which transmon moved.
        delta_ge_hz:            Change in the ge frequency [Hz] (new - old).
        delta_anharmonicity_hz: Change in the anharmonicity [Hz].
        log_callable:           Where to report (e.g. ``node.log``).

    Returns:
        The shift [Hz] applied, or 0.0 when there was nothing to do.
    """
    pairs = getattr(machine, "cavity_transmon_pairs", None)
    if not pairs:
        return 0.0
    if delta_ge_hz == 0.0 and delta_anharmonicity_hz == 0.0:
        return 0.0

    shift = 0.0
    for pair in pairs.values():
        if getattr(pair, "qubit_name", None) != qubit_name:
            continue
        shift = pair.shift_sideband_frequencies(
            delta_ge_hz=delta_ge_hz,
            delta_anharmonicity_hz=delta_anharmonicity_hz,
            log_callable=log_callable,
        )
    return shift


# ---------------------------------------------------------------------------
# Fock preparation: reset closures and filter kwargs
# ---------------------------------------------------------------------------

def unwrap_save_all(data):
    """Unwrap a ``save_all`` result handle into a plain array.

    ``fetch_all()`` on a ``save_all`` stream returns a structured dtype carrying the
    payload in a ``'value'`` field, so ``np.asarray`` leaves it as a length-n_shots
    array of records rather than the (n_shots, buffer) matrix it looks like. Averaging
    such an array silently collapses the wrong axis instead of failing.

    Private copies of this live in ``13_wigner_tomography_2d`` and
    ``08d_readout_length_optimization``; this is the shared one for new nodes.
    """
    if (
        data is not None
        and getattr(data, "dtype", None) is not None
        and data.dtype.names
        and "value" in data.dtype.names
    ):
        data = data["value"]
    return data


def resolve_qubit_reset_type(node, default: str = "thermal", log_callable=None) -> str:
    """Resolve the transmon reset to one value, from the two knobs that used to fight.

    ``reset_type`` ("thermal" | "active" | "active_gef") and the older boolean
    ``use_active_gef_qubit_reset`` both selected the transmon reset, and the boolean
    silently won: setting ``reset_type`` while it was True did nothing, and in the
    ``fNgN1_*``/SNAP nodes ``reset_type`` did nothing at all, because both arms of
    their branch ignored it. The two are redundant -- ``qubit.reset("active_gef")``
    dispatches to exactly the ``reset_qubit_active_gef()`` the boolean called.

    ``reset_type`` is now the single source of truth. The boolean is deprecated and
    honoured only when explicitly set:

    - ``None`` (the default now): use ``reset_type``.
    - ``True``:  force "active_gef", and say so rather than discarding ``reset_type``.
    - ``False``: force "thermal".

    Derived here and not in a validator, because notebooks assign to
    ``node.parameters`` after construction and pydantic validators never fire on that.

    A node whose sensible reset depends on something it only knows at build time (node
    13 picks it from ``fock_prep_protocol``) declares ``reset_type`` as ``Optional`` with
    default ``None`` and passes that policy as ``default`` -- an explicit ``reset_type``
    from the user still wins.

    Args:
        node:         The QualibrationNode (for ``.parameters`` and ``.log``).
        default:      Used when ``reset_type`` is unset (None). Defaults to "thermal".
        log_callable: Where to report an override; defaults to ``node.log``.

    Returns:
        One of "thermal", "active", "active_gef".
    """
    p = node.parameters
    reset_type = getattr(p, "reset_type", None) or default
    legacy = getattr(p, "use_active_gef_qubit_reset", None)
    if legacy is None:
        return reset_type

    forced = "active_gef" if legacy else "thermal"
    if forced != reset_type:
        if log_callable is None:
            log_callable = getattr(node, "log", None)
        if log_callable is not None:
            log_callable(
                f"use_active_gef_qubit_reset={legacy} overrides reset_type='{reset_type}' "
                f"-> '{forced}'. That parameter is deprecated; set reset_type='{forced}' "
                "instead and leave use_active_gef_qubit_reset unset."
            )
    return forced


def make_reset_fns(node, pair, qubit, cavity_mode, sideband_drive):
    """Return ``(cavity_reset_fn, qubit_reset_fn)`` closures that emit reset QUA.

    Lifted out of ``13_wigner_tomography_2d`` / ``21_fock_prep_parity_diagnostic``, which
    had identical private copies. Two reasons it is shared now:

    - ``CavityTransmonPair.fock_prep_qua_filtered(mode='retry')`` needs a callable it can
      invoke inside its retry loop, and a closure is the only thing that works there —
      the reset has to be re-emitted per attempt, not hoisted.
    - The inline ``cav_mode.reset(..., **every_kwarg)`` form the ``fNgN1_*`` nodes use
      cannot reach ``n_repeats`` for ``sideband_cooling_gef``, so that protocol silently
      ran with its default. Dispatching per type fixes that.

    Unlike those copies this also routes ``"q_switch"``, which ``CavityMode.reset``
    has supported all along while every ``fNgN1_*`` ``cavity_reset_type`` Literal omitted it.

    Reads ``node.parameters``: ``cavity_reset_type`` (or ``cavity_pre_reset_type``),
    ``cavity_active_cooling_fock_n``, ``cavity_active_cooling_n_repeats``,
    ``sideband_pulse_duration_ns``, ``use_active_gef_qubit_reset``, ``reset_type``,
    ``simulate``.

    Args:
        node:           The QualibrationNode (for ``.parameters``, ``.log``).
        pair:           CavityTransmonPair.
        qubit:          QuAM transmon.
        cavity_mode:    CavityMode being reset.
        sideband_drive: The pair's sideband drive channel.

    Returns:
        ``(cavity_reset_fn, qubit_reset_fn)`` — zero-argument callables emitting QUA.
    """
    p = node.parameters
    # Nodes disagree on the name; 12/12c/28-30 call it cavity_pre_reset_type.
    reset_type = getattr(p, "cavity_reset_type", None) or getattr(p, "cavity_pre_reset_type", "thermal")

    chi_hz = float(pair.chi) if getattr(pair, "chi", None) is not None else 0.0

    fock_n = getattr(p, "cavity_active_cooling_fock_n", 1)
    if fock_n is None:
        fock_n = 1
    n_repeats = getattr(p, "cavity_active_cooling_n_repeats", 3)
    sb_duration = getattr(p, "sideband_pulse_duration_ns", None)

    def cavity_reset_fn():
        if reset_type in ("sideband_cooling", "active_sideband"):
            cavity_mode.reset(
                "sideband_cooling",
                p.simulate,
                log_callable=node.log,
                sideband_drive=sideband_drive,
                qubit=qubit,
                qubit_thermalization_time=qubit.thermalization_time,
                fock_n=fock_n,
                sideband_pulse_duration_ns=sb_duration,
                chi_hz=chi_hz,
                pair=pair,
            )
        elif reset_type in ("sideband_cooling_gef", "active_sideband_v2"):
            cavity_mode.reset(
                "sideband_cooling_gef",
                p.simulate,
                log_callable=node.log,
                sideband_drive=sideband_drive,
                qubit=qubit,
                qubit_thermalization_time=qubit.thermalization_time,
                fock_n=fock_n,
                sideband_pulse_duration_ns=sb_duration,
                chi_hz=chi_hz,
                pair=pair,
                n_repeats=n_repeats,
            )
        elif reset_type == "sideband_feedforward":
            cavity_mode.reset(
                "sideband_feedforward",
                p.simulate,
                log_callable=node.log,
                sideband_drive=sideband_drive,
                qubit=qubit,
                pair=pair,
                fock_n=fock_n,
                max_attempts=n_repeats,
            )
        elif reset_type == "q_switch":
            cavity_mode.reset(
                "q_switch",
                p.simulate,
                log_callable=node.log,
                qubit=qubit,
                pair=pair,
            )
        else:
            # Route thermal through reset() rather than waiting `factor * T1` inline, so
            # it honours fock_n: clearing |n> by passive decay needs (factor + ln n) * T1,
            # because what survives the cascade is the last photon, decaying at the bare
            # rate. The inline wait this replaces ignored fock_n and under-waited by
            # ln(n) * T1 for any n > 1 -- which matters most for the nodes that
            # deliberately leave photons in the cavity.
            cavity_mode.reset("thermal", p.simulate, log_callable=node.log, fock_n=fock_n)

    # Sideband operations can strand the transmon in |f>, which a ge-only reset cannot
    # see, let alone clear -- "active_gef" is usually the right choice for these nodes.
    qubit_reset_type = resolve_qubit_reset_type(node)

    def qubit_reset_fn():
        qubit.reset(qubit_reset_type, p.simulate, log_callable=node.log)

    return cavity_reset_fn, qubit_reset_fn


def fock_prep_kwargs(node) -> dict:
    """Map ``node.parameters`` onto ``CavityTransmonPair.fock_prep_qua_filtered`` kwargs.

    Keeps each node's call site to one line and keeps the parameter names in one place.

    Derives rather than validates, because a notebook mutates ``node.parameters`` after
    construction and pydantic validators never fire on those assignments:

    - the legacy ``use_per_step_parity_correction=True`` maps to ``protocol='pc'``;
    - ``use_ff_filter=True`` forces ``protocol='sfp'`` (the builder does this too).
    """
    p = node.parameters
    protocol = getattr(p, "fock_prep_protocol", "sfo")
    if getattr(p, "use_per_step_parity_correction", False) and protocol == "sfo":
        protocol = "pc"
    return {
        "protocol": protocol,
        "ff_repeat": getattr(p, "sfp_ff_repeat", 1),
        "sfp_max_retries": getattr(p, "sfp_max_retries", 20),
        "verify_each_pulse": getattr(p, "sfp_verify_each_pulse", True),
        "use_vacuum_filter": getattr(p, "use_vacuum_filter", False),
        "use_ff_filter": getattr(p, "use_ff_filter", False),
        "use_parity_filter": getattr(p, "use_parity_filter", False),
        "selective_pulse_name": getattr(p, "vacuum_filter_pulse_name", "selective_x180"),
        "max_prep_attempts": getattr(p, "max_prep_attempts", 10),
    }
