# Cavity Calibrations

This folder contains calibration nodes for **SRF transmon-cavity systems** (e.g. NQI-SQMS TE62FNAL cryostat). These nodes are built on top of the standard QUA-Libs calibration framework and target experiments specific to bosonic quantum error correction (QEC): dispersive coupling characterization, cavity coherence measurements, Wigner tomography, and parity-time calibration.

The qubit-cavity system targeted by these nodes consists of a superconducting transmon qubit dispersively coupled to a high-Q storage cavity (SRF or 3D microwave). The dispersive interaction χ shifts the qubit frequency by χ per photon in the cavity, enabling photon-number-resolved readout and Fock-state control.

**License:** this folder is entirely authored by Fermilab (Leonardo Bove, Taeyoon Kim, Joey Yaker) under DOE/SQMS contract 89243024CSC000002 — see [`LICENSE`](./LICENSE).

---

## Calibration node reference

| Node | File | Purpose |
|------|------|---------|
| 01 | `01_cavity_mode_spectroscopy.py` | Find the bare cavity resonance frequency via dispersive detection |
| 02 | `02_displacement_calibration_vacuum.py` | Calibrate the displacement drive amplitude for the vacuum state |
| 03 | `03_cavity_coherent_T1.py` | Measure T₁ of a coherent cavity state (Gumbel decay) |
| 04 | `04_photon_number_resolved_spectroscopy.py` | Map χ per Fock level via photon-number-resolved qubit spectroscopy |
| 06 | `06_fNgN1_spectroscopy.py` | Spectroscopy of the |f,N⟩ ↔ |g,N+1⟩ sideband (f0g1, f1g2, …) |
| 06b | `06b_fNgN1_time_rabi.py` | Time-domain Rabi on the |f,N⟩ ↔ |g,N+1⟩ sideband |
| 06c | `06c_fNgN1_ramsey.py` | Ramsey experiment conditioned on cavity photon number |
| 06d | `06d_fNgN1_ge_iq_blobs.py` | IQ blobs for GE discriminator conditioned on Fock state N |
| 06e | `06e_fNgN1_qubit_ge_spectroscopy.py` | Qubit GE spectroscopy conditioned on cavity Fock state N |
| 06f | `06f_fNgN1_ge_ramsey.py` | GE Ramsey conditioned on cavity Fock state N |
| 06g | `06g_fNgN1_qubit_ef_spectroscopy.py` | Qubit EF spectroscopy conditioned on cavity Fock state N |
| 06h | `06h_fNgN1_ef_ramsey.py` | EF Ramsey conditioned on cavity Fock state N |
| 06i | `06i_fNgN1_resonator_spectroscopy.py` | Readout resonator spectroscopy conditioned on cavity Fock state N |
| 06j | `06j_coherent_ge_iq_blobs.py` | IQ blobs for GE discriminator in presence of a coherent cavity state |
| 07 | `07_cavity_coherent_T2.py` | Measure T₂ of a coherent cavity state (Ramsey-style) |
| 08 | `08_parity_time_measurement.py` | Calibrate the parity-time t_parity (and parity_contrast, used by 13's contrast rescaling) for Wigner tomography |
| 10 | `10_cavity_fock1_T1.py` | Measure T₁ of the |1⟩ Fock state (prepared via sideband π) |
| 11 | `11_cavity_fock1_T2.py` | Measure T₂ of the |1⟩ Fock state (Ramsey-style) |
| 12 | `12_cavity_reset_test.py` | Verify cavity active reset fidelity |
| 13 | `13_wigner_tomography_2d.py` | Full 2D Wigner function tomography with MLE reconstruction; contrast rescaling (default on) and opt-in post-selection per arXiv:2503.10623 |
| 14 | `14_qubit_gef_thresholds.py` | Calibrate GEF readout thresholds via LDA on IQ data |
| 15 | `15_active_gef_reset_test.py` | Verify active GEF reset fidelity |
| 16 | `16_cavity_bringup_graph.py` | Orchestrated bring-up graph for a new cavity mode |
| 17 | `17_sideband_bringup_graph.py` | Orchestrated bring-up graph for the f0g1 sideband transition |
| 18 | `18_sideband_retuning_graph.py` | Adaptive retuning graph for the sideband transition |
| 19 | `19_cavity_retuning_graph.py` | Full cavity retuning orchestration graph |
| 20 | `20_fNgN1_pulse_train.py` | Sideband pulse-train fidelity calibration (Appendix F of arXiv:2503.10623) |
| 22 | `22_sideband_snap_stark_phase.py` | Parasitic AC-Stark phases a sideband SNAP layer leaves on the Fock levels it does not address (s12, s21) |

Note: the qubit-side dispersive shift nodes (`07a_dispersive_shift.py`, `07b_dispersive_shift_gef.py`) live in `1Q_calibrations/`, not here — they characterize the GE/GEF qubit transitions themselves rather than a specific cavity mode. The same is true of `1Q_calibrations/08g_readout_clear_pulse_calibration.py`, which calibrates a CLEAR-style readout+active-reset pulse (`qubit.resonator.operations["readout_clear"]`) — an optional prerequisite for `13` (set `readout_pulse_name="readout_clear"`) that shortens effective depletion time and reduces residual-photon dephasing of the parity measurement.

### Bring-up order

For a fresh qubit-cavity system:

```
01 → (1Q: 07a, 07b) → 02 → 04 → 06 → 06b_time_rabi
     ↓
   03, 07          ← coherence characterization
     ↓
   08 → (1Q: 08g, optional) → 13        ← Wigner tomography pipeline
     ↓
   10, 11          ← Fock |1⟩ coherence
```

Use graphs `16` (cavity bringup), `17` (sideband bringup), `18` (sideband retuning), and `19` (cavity retuning) to automate these sequences.

---

## calibration_utils modules

Each node delegates analysis, plotting, and parameter management to a corresponding submodule in `calibration_utils/`:

| Module | Files | Purpose |
|--------|-------|---------|
| `cavity_mode_spectroscopy/` | analysis, parameters, plotting | Lorentzian fit to cavity resonance |
| `cavity_coherent_T1/` | analysis, parameters, plotting | Gumbel decay fit for T₁ in coherent state |
| `cavity_coherent_T2/` | analysis, parameters, plotting | Exponential-cosine fit for T₂ in coherent state |
| `cavity_fock1_T1/` | analysis, parameters, plotting | Exponential decay fit for Fock |1⟩ T₁ |
| `cavity_fock1_T2/` | analysis, parameters, plotting | Exponential-cosine fit for Fock |1⟩ T₂ |
| `cavity_reset_test/` | analysis, parameters, plotting | Reset fidelity metrics |
| `displacement_calibration_vacuum/` | analysis, parameters, plotting | Vacuum displacement amplitude calibration |
| `photon_number_resolved_spectroscopy/` | analysis, parameters, plotting | Per-Fock-level χ mapping |
| `dispersive_shift/` | analysis, parameters, plotting | χ extraction from qubit spectroscopy |
| `dispersive_shift_gef/` | analysis, parameters, plotting | χ extraction for GEF levels |
| `fNgN1_spectroscopy/` | analysis, parameters, plotting | Sideband spectroscopy fit |
| `fNgN1_time_rabi/` | analysis, parameters, plotting | Sideband Rabi fit |
| `fNgN1_ramsey/` | parameters | Ramsey parameters (Fock-conditioned) |
| `fNgN1_ge_iq_blobs/` | parameters | IQ blob parameters (Fock-conditioned) |
| `fNgN1_qubit_ge_spectroscopy/` | analysis, parameters, plotting | GE spectroscopy conditioned on N |
| `fNgN1_ge_ramsey/` | parameters | GE Ramsey parameters (Fock-conditioned) |
| `fNgN1_qubit_ef_spectroscopy/` | analysis, parameters, plotting | EF spectroscopy conditioned on N |
| `fNgN1_ef_ramsey/` | parameters | EF Ramsey parameters (Fock-conditioned) |
| `fNgN1_resonator_spectroscopy/` | analysis, parameters, plotting | Resonator spectroscopy conditioned on N |
| `coherent_ge_iq_blobs/` | parameters | IQ blobs in coherent state (GE) |
| `parity_time_measurement/` | analysis, parameters, plotting | t_parity and χ_eff fit |
| `wigner_tomography_2d/` | analysis, dataset, parameters, plotting | MLE Wigner reconstruction + photon statistics |
| `qubit_gef_thresholds/` | analysis, parameters, plotting | LDA threshold calibration for GEF |
| `active_gef_reset_test/` | parameters | Active reset verification parameters |
| `fNgN1_pulse_train/` | analysis, parameters, plotting | Pulse-train fidelity decay fit (Appendix F) |
| `sideband_snap_stark_phase/` | analysis, parameters, plotting | Test/reference fringe fit for the sideband SNAP parasitic Stark phase |

---

## Example results

### Cavity mode spectroscopy (node 01)
Lorentzian fit to the cavity resonance. Drives the cavity while reading out the qubit via the dispersive interaction.

<img src="../.img/cavity_mode_spectroscopy.png" width="700" alt="Cavity mode spectroscopy showing Lorentzian dip at cavity resonance">

### Displacement calibration — vacuum state (node 02)
Sweeps the displacement amplitude and fits the photon-number distribution to calibrate |α|² vs. DAC amplitude.

<img src="../.img/displacement_calibration_vacuum.png" width="700" alt="Displacement calibration in vacuum state">

### Cavity coherent T₁ (node 03)
Gumbel-shaped decay of a coherent state, giving T₁ ≈ 6.3 ms and mean photon number |α₀|² ≈ 9.67.

<img src="../.img/cavity_coherent_T1.png" width="700" alt="Cavity coherent T1 decay with Gumbel fit">

### Sideband spectroscopy f0g1 (node 06)
Identifies the |f,0⟩ ↔ |g,1⟩ transition frequency used for Fock-state preparation and the sideband bringup.

<img src="../.img/f0g1_spectroscopy.png" width="700" alt="Sideband f0g1 spectroscopy">

### Sideband time-Rabi f0g1 (node 06b)
Calibrates the π-pulse duration on the |f,0⟩ ↔ |g,1⟩ sideband to prepare the |1⟩ Fock state.

<img src="../.img/f0g1_time_rabi.png" width="700" alt="Sideband f0g1 time Rabi oscillations">

### Fock |1⟩ T₁ (node 10)
Exponential decay of the |1⟩ Fock state, giving T₁ ≈ 5.0 ms.

<img src="../.img/cavity_fock1_T1.png" width="700" alt="Fock state |1> T1 decay">

### Parity-time calibration (node 08)
Calibrates χ_eff and t_parity from the qubit Ramsey frequency while the cavity holds a |1⟩ Fock state.

<img src="../.img/parity_time_measurement.png" width="700" alt="Parity-time Ramsey showing oscillation at chi_eff with fit">

### Wigner tomography 2D (node 13)
Full 2D Wigner function reconstruction of a |1⟩ Fock state: measured raw W(α), reconstructed W(β) via MLE, photon-number distribution, and parity-corrected fidelity (F=93.86%, p₁₁=0.405, contrast pc=0.890).

<img src="../.img/wigner_tomography.png" width="900" alt="2D Wigner tomography of Fock |1> state: raw, reconstructed, photon statistics, parity corrected F=93.86%">

---

## QUAM components

The nodes use QUAM components defined in `quam-builder`:

- **`CavityMode`** — storage cavity mode with `displacement()`, `snap_gate()`, and `cavity_mode_drive`
- **`CavityTransmonPair`** — qubit-cavity pair with `sideband_drive`, `transitions`, `parity_time`, `parity_contrast`, and `play_sideband_flattop()`
- **`SNAPElementDrive` / `SNAPElementDriveMW`** — Fock-level selective drives with live χ-tracking via QUAM references
- **`SNAPGate`** — orchestrates multi-element SNAP pulses

See `quam_builder/architecture/superconducting/cavity/` and `quam_builder/architecture/superconducting/qubit_pair/cavity_transmon_pair.py`.

---

## Hardware compatibility

| Hardware | Status |
|----------|--------|
| OPX+ + Octave | Supported (IQ mixer path) |
| OPX1000 with MW-FEM | Supported (direct MW path via `SNAPElementDriveMW`) |

Wiring examples for both configurations are in `quam_config/wiring_examples/`.
