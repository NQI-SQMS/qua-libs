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
