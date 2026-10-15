# Single-qubit calibrations

This folder takes a qubit from a raw QUAM machine to individually calibrated single-qubit operations, readout, and flux control.

Every node here runs standalone; the order below is what matters, since each step consumes what the previous one wrote into QUAM.

---

# Bring-up flow

The goal of bring-up is a qubit you can drive with calibrated $\pi$ / $\pi/2$ pulses, read out with state discrimination, and (if flux-tunable) park at a known idle bias. Coherence and RB at the end are the check that this actually worked.

Do time-of-flight ([`01a`](./01a_time_of_flight.py) / [`01b`](./01b_time_of_flight_mw_fem.py)) once per setup so the readout window is aligned, then:

### Flux-tunable transmon

```text
  02a  resonator spectroscopy
    |
  02c  resonator vs flux                         idle / sweet-spot bias
    |
  02b  resonator vs power                        readout power below bifurcation
    |
  03a  qubit spectroscopy
    |
  03b  qubit spectroscopy vs flux                frequency-vs-flux map
    |
  04a  Rabi chevron  -->  04b  power Rabi        coarse then pi-pulse amplitude
    |
  08b  readout power  -->  08a  readout freq  -->  07  IQ blobs
    |
  09a  Ramsey vs flux                            finer idle point + df/dPhi
    |
  04b  error-amp x180  -->  04b  error-amp x90   pi then pi/2, now with discrimination
    |
  06a  Ramsey  -->  05  T1  -->  06b  echo       coherence
    |
  10b  DRAG  -->  11a  RB                        gates, then a fidelity number
```

| Step                 | Why it is there                                                                                                |
| -------------------- | -------------------------------------------------------------------------------------------------------------- |
| `02a` → `02c`        | Find the resonator, then park the flux where the qubit (and resonator) should idle.                            |
| `02b`                | Map the resonator vs readout power to stay below bifurcation. Gives 08b a safe starting range.                 |
| `03a` → `03b`        | Find the qubit, then map frequency vs flux. Later nodes (including cryoscope **17c**) consume this conversion. |
| `04a` → `04b`        | Chevron sets a usable drive frequency and a rough amplitude; power Rabi sets the $\pi$ pulse.                  |
| `08b` → `08a` → `07` | Only after you can flip the qubit is readout worth optimizing. IQ blobs turn on state discrimination.          |
| `09a`                | Ramsey vs flux refines the idle point and the $\mathrm{d}f/\mathrm{d}\Phi$ used by flux pulses.                |
| error-amp `04b`      | Tight $\pi$ and $\pi/2$ amplitudes now that discrimination is on.                                              |
| `06a` → `05` → `06b` | $T_2^*$, $T_1$, $T_2$-echo. Not used to set pulses; they tell you whether the qubit is worth gating.           |
| `10b` → `11a`        | DRAG kills phase error on the drive; RB is the bring-up figure of merit.                                       |

### Fixed-frequency transmon

Same chain with the flux nodes dropped: no `02c`, `03b`, or `09a`. After IQ blobs it goes straight to error-amplified Rabi.

```text
  02a → 02b → 03a → 04a → 04b → 08b → 08a → 07
       → 04b x180 → 04b x90 → 06a → 05 → 06b → 10b → 11a
```

### Retuning

Once bring-up has succeeded, day-to-day drift does not need spectroscopy again. Re-run readout discrimination, re-find the idle point, tighten the pulse amplitudes, and re-measure RB:

- **Flux-tunable:** `07` → `09a` → `04b` error-amp x180 → `04b` error-amp x90 → `11a`
- **Fixed-frequency:** `07` → `06a` → `04b` error-amp x180 → `04b` error-amp x90 → `11a`

Go back to spectroscopy only if the qubit is genuinely lost.

---

# After bring-up

Needed before a CZ. For the full two-qubit calibration pipeline see the [CZ calibration README](../CZ_calibrations/README.md).

| Stage                     | Nodes                                                                                                                                                                                                              | Why                                                                                                                                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GEF (three-state) readout | [`12`](./12_Qubit_Spectroscopy_E_to_F.py) → [`13`](./13_power_rabi_ef.py) → [`14a`](./14a_gef_readout_frequency_optimization.py) → [`14b`](./14b_gef_readout_power_optimization.py) → [`15`](./15_iq_blobs_gef.py) | CZ leakage nodes measure $\vert f\rangle$ population. Order matters: 12 finds the EF frequency so 13 can drive it, 14a then 14b re-optimize readout frequency and power at three states, 15 rebuilds the classifier. |
| Timing                    | [`16a`](./16a_xyz_delay.py), [`16b`](./16b_xy_coupler_z_delay.py)                                                                                                                                                  | Align XY with qubit / coupler flux pulses.                                                                                                                                                                           |
| Flux-line distortions     | `17a` / `17b` → `17c`                                                                                                                                                                                              | Predistort the flux line so downstream CZ amplitudes are calibrated against a stable target. See the [visual guide](#flux-line-distortions-17a--17b--17c) below.                                                     |
| Always-on ZZ              | [`19`](./19_zz_off_jazz.py)                                                                                                                                                                                        | Park at the zero-ZZ bias. This keeps single-qubit RB clean and prevents always-on ZZ from biasing the CZ conditional phase.                                                                                          |

Optional checks: [`20`](./20_all_xy.py) (AllXY), [`11b`](./11b_single_qubit_randomized_benchmarking_interleaved.py) (interleaved RB).

Tunable-coupler hardware additionally has coupler spectroscopy ([`02d`](./02d_resonator_spectroscopy_vs_coupler_flux.py), [`03c`](./03c_qubit_spectroscopy_vs_coupler_flux.py), [`09b`](./09b_ramsey_vs_coupler_flux.py), [`22a`](./22a_three_tone_coupler_spectroscopy_flux_pulse.py) / [`22b`](./22b_three_tone_coupler_spectroscopy_vs_coupler_flux.py)) to set a `decouple_offset` before the CZ bootstrap.

---

# Flux-line distortions (17a / 17b / 17c)

Fitting flux-line distortions is more involved than the rest of bring-up — multiple timescales, two probe methods, and a GUI fit before the filters are committed — so this section is a visual guide to these calibrations.

Room-temperature electronics and the cryostat wiring distort the flux pulse, so the waveform the qubit sees is not the one you programmed. Predistortion filters must be fitted **before** any two-qubit tuning, otherwise every amplitude you calibrate downstream is calibrated against a moving target. On a CZ pair this is the **moving-qubit** flux line; the same nodes apply to any flux-tunable qubit.

| Timescale                      | Node                                                                                                         | Method                                    |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------- |
| Long (ns $\to$ tens of $\mu$s) | [`17a`](./17a_qubit_flux_long_distortion_qubitspec.py) / [`17b`](./17b_qubit_flux_long_distortion_ramsey.py) | Qubit spectroscopy / Ramsey vs flux delay |
| Short (~1 ns resolution)       | [`17c`](./17c_qubit_flux_short_distortion.py)                                                                | Cryoscope, optional FIR                   |

## Long-timescale distortions (17a / 17b)

Detune the qubit with a flux pulse and probe its frequency with a delayed microwave pulse. Reconstruct pulse amplitude vs. time and fit exponential filters.

**Ref:** Hellings et al., _arXiv_ (2025), _Calibrating Magnetic Flux Control in Superconducting Circuits by Compensating Distortions on Time Scales from Nanoseconds up to Tens of Microseconds_

<p align="center">
   <img src="../.img/long_distortions_method.png" width="420" alt="Method diagram">
</p>

<p align="center">
   <img src="../.img/long_distortions_fit.png" width="800" alt="Fit result">
</p>

## Cryoscope (17c)

Sweep square-pulse duration inside a Ramsey sequence to reconstruct the pulse shape at ~1 ns resolution and fit short-timescale corrections. Note that 17c consumes the frequency-to-flux conversion from **09a**, referenced by run ID rather than retyped.

**Ref:** Rol et al., _Appl. Phys. Lett._ (2019), _Time-domain Characterization and Correction of On-chip Distortion of Control Pulses in a Quantum Processor_

<p align="center">
   <img src="../.img/cryoscope_fit.png" width="800" alt="Cryoscope fit">
</p>

## GUI fitting (17a / 17b / 17c)

Acquire with `update_state=False`, reload by `load_data_id`, tune fit parameters in the GUI, then set `update_state_from_GUI=True` and re-run to commit filters to QUAM.

<p align="center">
   <img src="../.img/cs_fit_operation.png" width="420" alt="GUI operation">
</p>

**Done when:** the reconstructed step response is flat to within your target over the relevant pulse duration, and the fitted filters are committed to QUAM.

---

# Orchestrated graphs

These graphs run the chains above end to end in Qualibrate. Each is a single script you can execute once the QUAM machine is set up.

| Graph                    | Script                                                              | Chain                                                                                                      |
| ------------------------ | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Flux-tunable bring-up    | [`80`](./80_calibration_graph_bringup_flux_tunable_transmon.py)     | 02a → 02c → 03a → 03b → 04a → 04b → 08b → 08a → 07 → 09a → 04b x180 → 04b x90 → 06a → 05 → 06b → 10b → 11a |
| Flux-tunable retuning    | [`81`](./81_calibration_graph_retuning_flux_tunable_transmon.py)    | 07 → 09a → 04b x180 → 04b x90 → 11a                                                                        |
| Fixed-frequency bring-up | [`90`](./90_calibration_graph_bringup_fixed_frequency_transmon.py)  | 02a → 03a → 04a → 04b → 08b → 08a → 07 → 04b x180 → 04b x90 → 06a → 05 → 06b → 10b → 11a                   |
| Fixed-frequency retuning | [`91`](./91_calibration_graph_retuning_fixed_frequency_transmon.py) | 07 → 06a → 04b x180 → 04b x90 → 11a                                                                        |

The retuning graphs use tighter error-amplification sweeps (`amp_factor` 0.98–1.02, step 0.002, 200 pulses) and higher RB statistics (`num_random_sequences=500`) than bring-up, since you are refining rather than finding from scratch.

---

# Bring-up is complete when

- Single-qubit RB (`11a`) returns a fidelity you are happy with
- $T_1$ and $T_2$ are consistent with what the qubit should give
- State discrimination is on and the confusion matrix is clean
- (Flux-tunable) the idle point is set and the frequency-to-flux conversion is committed

**Next step:** for two-qubit gates, complete the "After bring-up" prerequisites above (GEF, timing, flux distortions, ZZ), then proceed to the [CZ calibration pipeline](../CZ_calibrations/README.md).

---

# NQI-SQMS (Fermilab) additions

See [`cavity_calibrations/`](../cavity_calibrations/README.md) for the cavity-specific nodes.

**License:** this folder mixes Quantum Machines' original nodes (see the repository root [`LICENSE`](../../../../LICENSE)) with later Fermilab additions. Files that NQI-SQMS added from scratch (not merely edited) carry a short header pointing to the Fermilab license text in [`cavity_calibrations/LICENSE`](../cavity_calibrations/LICENSE); QM-authored files, and files contributed via other branches/collaborators, are unmarked and remain under the root license.

A batch of CZ-calibration-focused nodes and helper `calibration_utils/` folders that had entered this repo via an unrelated branch merge (not part of this project) were removed on 2026-09-17; see git history for details.

**Relationship to QM main (merged 2026-09-21).** QM's newer versions are used everywhere except three areas where this branch deliberately keeps its own version, because the SRF adaptive graphs and notebooks depend on parameters QM's versions do not have:

| Node | Util | Kept-local features | QM change not adopted |
|------|------|---------------------|-----------------------|
| `02a_resonator_spectroscopy` | `resonator_spectroscopy/` | `readout_power_dbm`, `run_circle_fit`, `max_amp`, `save_readout_amplitude`, error codes | v2 rewrite with nested `sweep`/`analysis`/`escalation` parameters (#567) |
| `04b_power_rabi` | `power_rabi/` | `use_adaptive`, `operation_length_in_ns`, `PowerRabiErrorCode` | fit-quality gates and state-buffer fix (#570) |
| `15_iq_blobs_gef` | `iq_blobs_ef/` | `ge_pi_pulse` / `ef_pi_pulse`, LDA and two-cut classifiers | refactor onto `common_utils` helpers and the `active_gef` reset type (#595) |

QM's GEF-centres scaling fix (`gef_centers_in_raw_adc`) was ported into node 15. QM now also ships an equivalent of `14e_readout_gef_power_optimization` (`14b_gef_readout_power_optimization`); ours uses its own util folder, `readout_gef_power_optimization_sqms/`. Re-porting the local features onto QM's APIs is the main step before proposing these changes to QM.

---

## Nodes added by NQI-SQMS

### Resonator characterization
| Node | File | Purpose |
|------|------|---------|
| 02g | `02g_broad_resonator_spectroscopy.py` | Wide-span sweep to locate a resonator from scratch; used in adaptive discovery |
| 02e | `02e_resonator_punch_out.py` | Power-dependent punch-out to identify qubit hybridization |
| 02f | `02f_resonator_bringup_graph.py` | Orchestrated graph: spectroscopy → punch-out → frequency optimization |

### Qubit spectroscopy
| Node | File | Purpose |
|------|------|---------|
| 03d | `03d_qubit_spectroscopy_vs_power.py` | Adaptive power sweep; feeds error codes to the adaptive calibration flow |

### Pulse calibration & EF
| Node | File | Purpose |
|------|------|---------|
| 04d | `04d_time_rabi_ef.py` | Time-domain Rabi for EF gate duration calibration |
| 05c | `05c_x180_fine_calibration_graph.py` | Fine x180 calibration graph (power Rabi error amplification) |
| 05b | `05b_T1_ef.py` | T₁ of the \|f⟩ state |
| 06c | `06c_ramsey_ef.py` | Ramsey for \|f⟩ state frequency and T₂\* |

### Readout optimization
| Node | File | Purpose |
|------|------|---------|
| 07a | `07a_dispersive_shift.py` | Measure dispersive shift χ (qubit GE transition) |
| 07b | `07b_dispersive_shift_gef.py` | Measure χ for GEF levels |
| 08f | `08f_readout_depletion.py` | Optimize resonator depletion time |
| 08g | `08g_readout_clear_pulse_calibration.py` | Calibrate a CLEAR-style readout+active-reset pulse (`readout_clear`), shortening effective depletion time / residual-photon dephasing beyond 08f |
| 08d | `08d_readout_length_optimization.py` | Optimize readout pulse length for SNR |
| 08e | `08e_readout_frequency_amplitude_optimization.py` | 2D frequency × amplitude readout optimization |
| 14e | `14e_readout_gef_power_optimization.py` | GEF readout power optimization |
| 14c | `14c_readout_gef_length_optimization.py` | GEF readout length optimization |
| 14d | `14d_readout_gef_freq_amp_optimization.py` | GEF 2D frequency × amplitude optimization |

### Long-run monitoring
| Node | File | Purpose |
|------|------|---------|
| 29 | `29_T1_monitor.py` | Long-run T₁ monitoring (repeated measurements over time) |
| 32 | `32_T1_thermal_monitor.py` | T₁ monitoring normalized to thermal state as reference |

### Calibration graphs (orchestration)
| Node | File | Purpose |
|------|------|---------|
| 94 | `94_ge_readout_optimization_graph.py` | Readout optimization chain (GE) |
| 94b | `94b_gef_readout_optimization_graph.py` | Readout optimization chain (GEF) |
| 92 | `92_ge_bringup_graph.py` | GE bring-up from scratch |
| 92a | `92a_ge_discovery_graph.py` | Adaptive GE discovery (spectroscopy + power sweep + Rabi loop) |
| 93 | `93_ef_bringup_graph.py` | EF bring-up from a calibrated GE state |
| 93a | `93a_ef_discovery_graph.py` | Adaptive EF discovery graph |
| 96 | `96_ge_retuning_graph.py` | GE retuning from a known state |
| 97 | `97_ef_retuning_graph.py` | EF retuning graph |

---

## Changes to QM nodes (changelog)

The following QM nodes were modified. Changes are grouped by theme.

### Timing fix: `depletion_time * u.ns` → `depletion_time // 4`

**Affected:** `01a_time_of_flight.py`, `07_iq_blobs.py`, `02a_resonator_spectroscopy.py`, and all nodes that wait for resonator depletion.

**What changed:** Wait calls used `rr.wait(depletion_time * u.ns)`. Since `u.ns = 1` in `qualang_tools.units`, this passed nanoseconds directly to a function that expects QUA clock cycles (1 cycle = 4 ns). The fix uses `depletion_time // 4`.

**Why:** The original code produced waits that were 4× too short, causing readout contamination in high-depletion-time setups (e.g., SRF cavities).

### Adaptive calibration support (error codes + blacklisting)

**Affected:** `02a_resonator_spectroscopy.py`, `03a_qubit_spectroscopy.py`, `03b_qubit_spectroscopy_vs_flux.py`, `04b_power_rabi.py`.

**What changed:** Added `ErrorCode` / `CorrectiveAction` enum tracking to each node's `update_state` action. On specific failure modes (e.g., `NO_DIP_FOUND`, `NO_OSCILLATION`), failed frequencies or amplitudes are added to `machine.temp_calibration[qubit_name].blacklisted_*` so that upstream discovery nodes avoid retrying the same bad points.

**Why:** Enables the adaptive calibration graphs (`92a_ge_discovery_graph.py`, `93a_ef_discovery_graph.py`) to automatically re-route failed qubits through the discovery flow without human intervention. This introduced the concept of adaptive node chaining using `TemporaryCalibrationData`.

### Multiplexed readout separation

**Affected:** `07_iq_blobs.py`, `04b_power_rabi.py`, and several other nodes.

**What changed:** Separated the reset+drive loop from the readout loop into distinct `for i, qubit in ...` blocks with an `align()` between them.

**Why:** The original code drove and read each qubit sequentially. The fix enables proper simultaneous readout of all qubits.

### Readout power override via `tracked_updates`

**Affected:** `02a_resonator_spectroscopy.py`, `08a_readout_frequency_optimization.py`, `08b_readout_power_optimization.py`.

**What changed:** Added optional `readout_power_dbm` parameter. When set, the node temporarily adjusts `resonator.set_locked_output_power()` for the duration of the experiment, and reverts it in `update_state` via `tracked_resonator.revert_changes()`.

**Why:** SRF/3D cavity systems require low readout power during sensitive calibration steps to avoid drive-induced dephasing, without permanently altering the QUAM state.

### GE pi-pulse parameter

**Affected:** `07_iq_blobs.py`.

**What changed:** Excited-state preparation now uses `qubit.xy.play(node.parameters.ge_pi_pulse)` instead of hardcoded `"x180"`.

**Why:** Allows using a selective or differently-named π-pulse (e.g., with AC Stark shift compensation).

### GEF readout improvements

**Affected:** `15_iq_blobs_gef.py`.

**What changed:** Added GEF classifier support (LDA-based 3-state discrimination) and fixed crash for missing GEF classifier fields. Added missing optimization axes (power, length, 2D freq-amp) as new nodes (14c–14e).

**Why:** GEF readout is essential for EF-gate calibration and parity measurement in cavity QED systems.

### Bringup/retuning graph updates

**Affected:** `80_calibration_graph_bringup_flux_tunable_transmon.py`, `81_calibration_graph_retuning_flux_tunable_transmon.py`, `90_calibration_graph_bringup_fixed_frequency_transmon.py`, `91_calibration_graph_retuning_fixed_frequency_transmon.py`.

**What changed:** Updated to reference new readout optimization nodes (08d, 08e, 08f) and extended with EF calibration steps.

### Additional modifications

**Affected:** `06a_ramsey.py`, `06b_echo.py`, `10b_drag_calibration_180_minus_180.py`, `11a_single_qubit_randomized_benchmarking.py`, `11b_single_qubit_randomized_benchmarking_interleaved.py`, `12_Qubit_Spectroscopy_E_to_F.py`, `13_power_rabi_ef.py`, `16a_xyz_delay.py`, `16b_xy_coupler_z_delay.py`, `19_zz_off_jazz.py`.

**What changed:** Various bug fixes, parameter additions, analysis improvements, and hardware compatibility fixes across these nodes. See git diff vs. upstream/main for per-file details.

---

## calibration_utils — modified modules

| Module | Change |
|--------|--------|
| `resonator_spectroscopy/` | Added circle-fit analysis, error codes (`ResonatorSpectroscopyErrorCode`), `readout_power_dbm` parameter |
| `broad_resonator_spectroscopy/` | New — wide-span analysis with blacklist filtering for adaptive discovery |
| `power_rabi/` | Added `PowerRabiErrorCode`, `NO_OSCILLATION` blacklisting, `operation_length_in_ns` override |
| `qubit_spectroscopy/` | Added error codes, adaptive power sweep support |
| `iq_blobs/` | Added `ge_pi_pulse` parameter, multiplexed readout fix, histogram improvements |
| `iq_blobs_ef/` | GEF LDA classifier, crash fix for missing fields |
| `ramsey/` | Improved decay fit robustness, additional plotting modes |
| `ramsey_versus_flux_calibration/` | Extended for 2D flux-vs-frequency fitting |
| `drag_calibration_180_minus180/` | Added convergence diagnostics |
| `single_qubit_randomized_benchmarking/` | Added 1Q-Clifford diagnostic mode, raw-IQ plot support |
| `T1/analysis.py` | Improved exponential fit initial guess |
| `T2echo/analysis.py` | Improved echo decay robustness |
| `T1_ef/` | New — T₁ analysis for the \|f⟩ state |
| `T1_monitor/` | New — repeated T₁ measurement analysis |
| `T1_thermal_monitor/` | New — T₁ normalized to thermal reference |
| `dispersive_shift/` | New — χ extraction from qubit spectroscopy |
| `dispersive_shift_gef/` | New — χ extraction for GEF levels |
| `readout_depletion/` | New — depletion time optimization |
| `readout_length_optimization/` | New — readout length optimization |
| `readout_frequency_amplitude_optimization/` | New — 2D readout optimization |
| `readout_gef_*/` | New — GEF readout optimization variants (power, length, freq-amp) |
| `bringup_graphs.py` | New — shared utilities for bringup/retuning graphs (`_ensure_temp_calibration`, `should_keep_retuning`) |

All cavity-specific modules (`cavity_*`, `fNgN1_*`, `displacement_*`, `wigner_*`, `parity_*`) are documented in [`cavity_calibrations/README.md`](../cavity_calibrations/README.md).

---

## QUAM infrastructure additions

| File | Purpose |
|------|---------|
| `quam_config/recursive_calibration_scan.py` | Monkeypatches `QualibrationLibrary` to scan `1Q_calibrations/`, `CZ_calibrations/`, and `cavity_calibrations/` in a single call |
| `quam_config/data_fetch_retry_patch.py` | Retry logic for QM data fetching on transient failures |
| `quam_config/hardware_batching_patch.py` | Hardware slot batching for OPX1000 with many elements |
| `quam_config/wiring_examples/` | Wiring configs for OPX+/Octave+cavity and OPX1000/MW-FEM+cavity |
