# Cavity Calibrations

This folder contains calibration nodes for **SRF transmon-cavity systems** (e.g. the NQI-SQMS TE6FNAL single-cell cavity). These nodes are built on top of the standard QUA-Libs calibration framework and target experiments specific to bosonic quantum error correction (QEC): dispersive coupling characterization, cavity coherence measurements, Wigner tomography, and parity-time calibration.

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
| 21 | `21_fock_prep_parity_diagnostic.py` | Fock preparation via sideband, checked with a parity measurement |
| 22 | `22_sideband_snap_stark_phase.py` | Parasitic AC-Stark phases a sideband SNAP layer leaves on the Fock levels it does not address (s12, s21). `pulse_variant` selects the flat-top or the gaussian SNAP waveform |
| 23 | `23_sideband_snap_spectroscopy.py` | Where the gaussian SNAP tone's line sits at its own amplitude → `snap_detuning_hz` |
| 24 | `24_sideband_snap_amplitude.py` | π amplitude of the gaussian SNAP tone → `snap_amplitude` |
| 25 | `25_sideband_snap_line_echo.py` | The SNAP line by rotary echo — amplitude-independent, and the one to trust → refines `snap_detuning_hz` |
| 26 | `26_sideband_snap_tone_graph.py` | Orchestrated bring-up graph for the gaussian SNAP tone on one rung (23 → 24 → 23 → 25 → 25) |
| 27 | `27_fNgN1_coherence.py` | Driven sideband vacuum-Rabi: one gef trace splits into relaxation `driven_T1`, pure dephasing `driven_Tphi`, the coupling `g`, and a coherence-limited `swap_fidelity` |
| 28 | `28_cavity_q_switch_spectroscopy.py` | Where the Q-switch pump's cavity→resonator conversion line sits → `q_switch.RF_frequency`. Run twice, around node 29: the pump Stark-pulls its own line |
| 29 | `29_cavity_q_switch_amplitude.py` | Operating pump amplitude and the quadratic rate coefficient `k` (Γ_qs = k·A²) → `q_switch.amplitude_scale`. Flags clipping / transmon heating as a turnover |
| 30 | `30_cavity_q_switch_reset_test.py` | Exponential drain at the operating point → `q_switch.reset_time`, `rate_hz`, and the speed-up over the cavity's own decay |
| 31 | `31_cavity_rpm.py` | Mode thermal population `n_th` by Rabi Population Measurement — a ratio of two Rabi amplitudes, so readout contrast cancels and the sub-percent regime opens up. `rpm_method` picks the sequence (sideband duration / sideband+EF amplitude / number-selective ge amplitude); reports an upper bound when the signal arm is consistent with zero |
| 32 | `32_cavity_q_switch_bringup_graph.py` | Orchestrated bring-up graph for the Q-switch cavity reset (28 → 29 → 28 → 30) |
| 33 | `33_fock_prep_fidelity.py` | How good is \|N⟩? A narrow PNRS peak per Fock level, post-selected on the vacuum / feedforward / parity filter chain, with the cumulative pass rates and the per-rung feedforward yield → `delta_f_focka` |
| 34 | `34_cavity_self_kerr.py` | The mode's self-Kerr `K` — how long a coherent state stays coherent, and the ceiling on SNAP layer depth |

> **Nodes 28, 29, 30 and 32 live on the `cavity-q-switch` branch, not here.**
> The Q-switch *enabling layer* is on this branch and is complete: the
> `q_switch` wiring strategy, the `QSwitchReset` component, and
> `cavity_mode.reset("q_switch", ...)`. Only the four calibration nodes that
> drive it are kept separate while the protocol is still being brought up. They
> are documented below because the mechanism matters for choosing a reset, and
> because the stored fields they write are already part of the QuAM schema.

### The two cavity reset mechanisms

The library can empty a storage mode two different ways, and they are calibrated by
different nodes. They are not variants of one protocol.

| | **Sideband cooling** (node 12) | **Q-switch** (nodes 28–30) |
|---|---|---|
| Mechanism | Drive `f{n−1}g{n}` to move a photon into the transmon, then wait for its f→e→g decay | Pump a beam-splitter coupling to the lossy readout resonator; the photon leaves through the output line |
| Rate limit | ≈ Γ_fe/2 — set by the transmon's \|f⟩ lifetime | Γ_qs = 4g_bs²/κ — set by the pump power and the resonator linewidth |
| Per rung? | Yes: one `sideband_cooling_time` per transition, and the cascade walks n … 1 | No: one rate for the whole mode, and one pulse drains any photon distribution |
| Scales with photon number? | Yes — total time grows with the highest occupied level | No |
| Touches the transmon? | Yes — leaves it excited, so a GEF reset is needed afterwards | No |
| Extra hardware | None (reuses the sideband drive) | A dedicated `q_switch` output line |
| Stored in | `pair.transitions[...].sideband_cooling_time` | `pair.q_switch` (`QSwitchReset`) |

Once nodes 28–30 have run, `cavity_mode.reset("q_switch", pair=pair, qubit=qubit)` is
available everywhere, and the cavity nodes accept `cavity_pre_reset_type='q_switch'`.

### The two sideband waveforms

Each sideband transition `f{k}g{k+1}` carries **two** pulses, calibrated separately:

| | waveform | per-rung knob | used for | calibrated by |
|---|---|---|---|---|
| regular sideband | flat-top (sin² ramps + square) | **duration** (`pi_flat_top_length_ns`) | ladder π, Fock prep, cooling | 06, 06b, 06c |
| sideband SNAP | **gaussian**, fixed length | **amplitude** (`snap_amplitude`) | SNAP layers | 23, 24, 25, 22 |

They are parameterised oppositely on purpose. The ladder pulse can take as long as
each rung needs. A SNAP layer cannot: layers on different rungs have to compose and
to be playable in parallel, so the tone keeps one length and varies its amplitude
instead.

The gaussian tone also sits on its own line. It delivers the ladder π's pulse area
in a different envelope, so it drives harder and AC-Stark-shifts its own transition
by of order a hundred kHz — `snap_detuning_hz`. A layer played at the ladder line is
most of a linewidth off.

The tone is created by `quam_builder.builder.superconducting.pulses.add_sideband_pulses`
(called from `build_quam`), which also solves its length: a gaussian encloses only
~60 % of the area of a flat-top of the same length and peak, so on a weakly coupled
sideband the SNAP tone comes out **longer** than the flat-top π, not shorter.

**SNAP tone bring-up order**, per rung (graph `26` runs all but the last two):

```
23 → 24 → 23 → 25 (N=2) → 25 (N=4) → 25 again, expecting ~0 → 22
```

The repeat of 23 is not belt-and-braces: node 24 changes the amplitude, and the line
follows the power. The second pass should find a pull scaled from the first by the
square of the amplitude ratio, which is the cheapest end-to-end check that the line
and the amplitude agree through the physics rather than merely being self-consistent.

Note: the qubit-side dispersive shift nodes (`07a_dispersive_shift.py`, `07b_dispersive_shift_gef.py`) live in `1Q_calibrations/`, not here — they characterize the GE/GEF qubit transitions themselves rather than a specific cavity mode.

### Bring-up order

For a fresh qubit-cavity system:

```
01 → (1Q: 07a, 07b) → 02 → 04 → 06 → 06b_time_rabi
     ↓
   03, 07          ← coherence characterization
     ↓
   08 → 13             ← Wigner tomography pipeline
     ↓
   10, 11          ← Fock |1⟩ coherence
     ↓
   31              ← mode thermal population (run once per mode: alice, bob)
     ↓
   28 → 29 → 28 → 30   ← Q-switch reset, if a q_switch line is wired (graph 32)
```

Use graphs `16` (cavity bringup), `17` (sideband bringup), `18` (sideband retuning), `19` (cavity retuning), and `32` (Q-switch reset bringup) to automate these sequences.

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
| `cavity_q_switch_common.py` | (single module) | Sequence machinery shared by nodes 28/29/30 — prerequisite checks, the pre-reset / test-state / pump / settle / probe stages, and the P(0) sign convention. One definition, so the three sweeps of the same experiment cannot drift apart |
| `cavity_q_switch_spectroscopy/` | analysis, parameters, plotting | Lorentzian (or Gaussian) fit to the Q-switch conversion peak in P(0) |
| `cavity_q_switch_amplitude/` | analysis, parameters, plotting | `P0 = P0_inf(1 − e^{−kA²t})` fit, operating-point choice from the sustained target crossing, and turnover detection by a line fit to the tail |
| `cavity_q_switch_reset_test/` | analysis, parameters, plotting | Exponential drain fit (Γ_qs, 1/e time) plus the sustained target crossing, with the passive-reference arm and the speed-up |
| `cavity_rpm/` | analysis, parameters, plotting | Two-arm Rabi amplitude ratio → thermal population, mean photon number, effective temperature, with signed null detection and upper bounds |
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
| `sideband_snap_spectroscopy/` | analysis, parameters, plotting | Dip fit for the gaussian SNAP tone's line, plus the self-Stark walk in amplitude² |
| `sideband_snap_amplitude/` | analysis, parameters, plotting | sin² transfer fit pinned at zero amplitude, with a grid seed over a_π |
| `sideband_snap_line_echo/` | analysis, parameters, plotting | Rotary-echo lobe fit and the write-significance gate |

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
