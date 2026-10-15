# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""xarray dataset utilities for 2D Wigner tomography raw measurements."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr


def build_raw_dataset(
    probe_disps: np.ndarray,
    state_plus: np.ndarray,
    state_minus: np.ndarray,
    parity: np.ndarray,
    *,
    parity_raw: Optional[np.ndarray] = None,
    state_plus_raw: Optional[np.ndarray] = None,
    state_minus_raw: Optional[np.ndarray] = None,
    herald_plus_raw: Optional[np.ndarray] = None,
    herald_minus_raw: Optional[np.ndarray] = None,
    n_corrections_plus_raw: Optional[np.ndarray] = None,
    n_corrections_minus_raw: Optional[np.ndarray] = None,
    **attrs,
) -> xr.Dataset:
    """Build an xarray Dataset with raw + derived Wigner tomography measurements.

    The dataset is self-contained: probe displacements are stored as data
    variables so it can be loaded and re-analysed without the .npz file.

    "Derived" quantities (shot-averaged, optionally post-selected and/or
    contrast-rescaled) live on the ``probe_idx`` dimension. Per-shot raw
    quantities (always saved for ``state_*_raw``; only present when
    post-selection was enabled for ``herald_*_raw``) live on the
    ``(shot, probe_idx)`` dimensions, so every correction applied to get from
    raw to derived data can be redone/undone in post-processing without
    re-running hardware.

    Parameters
    ----------
    probe_disps      : (N_probe,) complex128 — displacement points in photon units
    state_plus       : (N_probe,) — shot-averaged (and possibly post-selected)
                        P_e for polarity +1
    state_minus      : (N_probe,) — shot-averaged (and possibly post-selected)
                        P_e for polarity -1
    parity           : (N_probe,) — state_plus - state_minus, after post-selection
                        and contrast rescaling (∝ W(α))
    parity_raw       : (N_probe,) — state_plus - state_minus before contrast
                        rescaling (still reflects post-selection if enabled)
    state_plus_raw   : (n_shots, N_probe) — per-shot excitation outcome, polarity +1
    state_minus_raw  : (n_shots, N_probe) — per-shot excitation outcome, polarity -1
    herald_plus_raw  : (n_shots, N_probe) — per-shot herald accept flag (1=accepted,
                        i.e. ancilla found in |g> after Fock-state prep), polarity +1.
                        None when use_post_selection was False.
    herald_minus_raw : (n_shots, N_probe) — same, polarity -1
    n_corrections_plus_raw  : (n_shots, N_probe) — per-shot count of per-step parity
                        corrections applied during Fock-state preparation, polarity +1.
                        None when use_per_step_parity_correction was False.
    n_corrections_minus_raw : (n_shots, N_probe) — same, polarity -1
    **attrs          : stored as dataset attributes (metadata). Should include
                        contrast_used and n_accepted_fraction for provenance.

    Returns
    -------
    xr.Dataset with dimensions ["probe_idx"] and, when raw arrays are provided,
    ["shot", "probe_idx"].
    """
    probe_idx = np.arange(len(probe_disps))

    data_vars = {
        "state_plus": xr.DataArray(
            state_plus, dims=["probe_idx"],
            attrs={"long_name": "Excitation probability (polarity +1)"},
        ),
        "state_minus": xr.DataArray(
            state_minus, dims=["probe_idx"],
            attrs={"long_name": "Excitation probability (polarity -1)"},
        ),
        "parity": xr.DataArray(
            parity, dims=["probe_idx"],
            attrs={"long_name": "Wigner measurement (contrast-rescaled): P_+ − P_-"},
        ),
        "probe_disps_real": xr.DataArray(
            probe_disps.real, dims=["probe_idx"],
            attrs={"units": "photons", "long_name": "Re(displacement)"},
        ),
        "probe_disps_imag": xr.DataArray(
            probe_disps.imag, dims=["probe_idx"],
            attrs={"units": "photons", "long_name": "Im(displacement)"},
        ),
    }

    if parity_raw is not None:
        data_vars["parity_raw"] = xr.DataArray(
            parity_raw, dims=["probe_idx"],
            attrs={"long_name": "Wigner measurement (pre contrast-rescaling): P_+ − P_-"},
        )

    coords = {"probe_idx": probe_idx}

    raw_shot_vars = {
        "state_plus_raw": state_plus_raw,
        "state_minus_raw": state_minus_raw,
        "herald_plus_raw": herald_plus_raw,
        "herald_minus_raw": herald_minus_raw,
        "n_corrections_plus_raw": n_corrections_plus_raw,
        "n_corrections_minus_raw": n_corrections_minus_raw,
    }
    n_shots = None
    for arr in raw_shot_vars.values():
        if arr is not None:
            n_shots = arr.shape[0]
            break

    if n_shots is not None:
        coords["shot"] = np.arange(n_shots)
        _long_names = {
            "state_plus_raw": "Per-shot excitation outcome (polarity +1)",
            "state_minus_raw": "Per-shot excitation outcome (polarity -1)",
            "herald_plus_raw": "Per-shot herald accept flag, 1=ancilla in |g> (polarity +1)",
            "herald_minus_raw": "Per-shot herald accept flag, 1=ancilla in |g> (polarity -1)",
            "n_corrections_plus_raw": "Per-shot count of per-step parity corrections applied (polarity +1)",
            "n_corrections_minus_raw": "Per-shot count of per-step parity corrections applied (polarity -1)",
        }
        for name, arr in raw_shot_vars.items():
            if arr is not None:
                data_vars[name] = xr.DataArray(
                    arr, dims=["shot", "probe_idx"],
                    attrs={"long_name": _long_names[name]},
                )

    return xr.Dataset(data_vars, coords=coords, attrs=attrs)


def dataset_to_arrays(
    ds: xr.Dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract numpy arrays from a raw Wigner dataset.

    Returns
    -------
    probe_disps  : (N_probe,) complex128
    state_plus   : (N_probe,) float64
    state_minus  : (N_probe,) float64
    parity       : (N_probe,) float64
    """
    probe_disps = (
        ds["probe_disps_real"].values + 1j * ds["probe_disps_imag"].values
    )
    return (
        probe_disps,
        ds["state_plus"].values,
        ds["state_minus"].values,
        ds["parity"].values,
    )


def load_dataset(path: str | Path) -> xr.Dataset:
    """Load a raw Wigner tomography dataset from a NetCDF file."""
    return xr.open_dataset(path)
