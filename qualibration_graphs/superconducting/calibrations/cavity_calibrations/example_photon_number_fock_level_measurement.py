# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
"""
Photon-number (Fock level) measurement via single-frequency qubit spectroscopy.

This is a plain, standalone script -- NOT a QualibrationNode -- showing the
procedure for measuring the cavity photon-number population at Fock levels
n = 0, 1, 2 WITHOUT sweeping the qubit spectroscopy frequency, as node
04_photon_number_resolved_spectroscopy.py does.

Idea: each Fock level n produces a qubit ge peak at

    f_n = f_ge + n * chi        (chi = per-photon dispersive shift, calibrated)

Instead of scanning frequency to find these peaks, we look up f_n directly
from the calibrated QuAM state and drive/read out the qubit at exactly that
one frequency per level. Averaging many shots at f_n gives P(n) directly.

Run with:  python example_photon_number_fock_level_measurement.py
"""

from qm.qua import *
from qualang_tools.multi_user import qm_session

from quam_config import Quam

# ---------------------------------------------------------------------------
# 0) User settings
# ---------------------------------------------------------------------------
qubit_name = "q1"
mode_name = "alice"            # cavity mode coupled to this qubit ("alice" or "bob")
fock_levels = [0, 1, 2]        # photon numbers (Fock levels) to probe
displacement_alpha = 1.0       # desired coherent-state amplitude |alpha|
qubit_pulse = "selective_x180"  # narrow-bandwidth pulse that resolves chi
num_shots = 2000

# ---------------------------------------------------------------------------
# 1) Load the (updated/calibrated) QuAM state
# ---------------------------------------------------------------------------
machine = Quam.load()
qubit = machine.qubits[qubit_name]

# The CavityMode object owns the displacement drive channel.
cavity_mode = None
for cavity in machine.cavities.values():
    candidate = getattr(cavity, mode_name, None)
    if candidate is not None:
        cavity_mode = candidate
        break
if cavity_mode is None:
    raise KeyError(f"Cavity mode '{mode_name}' not found in machine.cavities")

# The CavityTransmonPair stores the calibrated qubit<->cavity coupling data:
# chi, displacement_alpha_max, and (optionally) per-Fock-level nonlinear
# corrections. It is keyed "{qubit_name}_{mode_name}" in machine.cavity_transmon_pairs.
pair_key = f"{qubit_name}_{mode_name}"
pair = machine.cavity_transmon_pairs[pair_key]

if pair.chi is None:
    raise ValueError(
        f"{pair_key}.chi is not calibrated. Run "
        f"04_photon_number_resolved_spectroscopy.py first."
    )

# ---------------------------------------------------------------------------
# 2) Pull the calibrated numbers out of QuAM and compute, for each Fock level
#    n, the single frequency f_n = f_ge + n*chi (+ nonlinear correction).
# ---------------------------------------------------------------------------

# displacement_alpha_max (calibrated by node 22) converts the requested |alpha|
# into the pulse's amplitude_scale: amplitude_scale = alpha / alpha_max.
alpha_max = float(pair.displacement_alpha_max) if pair.displacement_alpha_max else 1.0
amplitude_scale = displacement_alpha / alpha_max

# pair.ge_if_at_fock(qubit, n) returns:
#   qubit.xy.intermediate_frequency + n * pair.chi
#       + pair.transitions[f"f{n-1}g{n}"].delta_f_focka   (nonlinear correction,
#                                                           0 if not yet calibrated)
target_if = {n: int(pair.ge_if_at_fock(qubit, n)) for n in fock_levels}

print(f"chi            = {pair.chi:+.1f} Hz")
print(f"alpha_max      = {alpha_max}")
print(f"amplitude_scale = {amplitude_scale:.4f}")
for n, if_hz in target_if.items():
    rf_hz = qubit.xy.LO_frequency + if_hz
    print(f"  n={n}:  IF = {if_hz / 1e6:+.4f} MHz   RF = {rf_hz / 1e9:.6f} GHz")

# ---------------------------------------------------------------------------
# 3) Build the QUA program.
#    For each Fock level: reset cavity+qubit, displace, drive the qubit at
#    the single pre-computed frequency f_n, then read out.
#    No QUA-level frequency sweep is used -- the Python "for fock_n in
#    fock_levels" loop below is unrolled at compile time.
# ---------------------------------------------------------------------------
with program() as prog:
    n = declare(int)
    state = [declare(int) for _ in fock_levels]
    state_st = [declare_stream() for _ in fock_levels]

    with for_(n, 0, n < num_shots, n + 1):
        for idx, fock_n in enumerate(fock_levels):
            # --- Reset cavity (to vacuum) and qubit (to |g>) ---
            cavity_mode.reset("thermal", simulate=False)
            qubit.reset("thermal", simulate=False)

            # --- Displace the cavity to |alpha> ---
            align()
            cavity_mode.cavity_mode_drive.play("displacement", amplitude_scale=amplitude_scale)

            # --- Drive the qubit at the single frequency f_ge + fock_n*chi ---
            align(cavity_mode.cavity_mode_drive.name, qubit.xy.name)
            qubit.xy.update_frequency(target_if[fock_n])
            qubit.xy.play(qubit_pulse)

            # --- Readout ---
            align(qubit.xy.name, qubit.resonator.name)
            qubit.readout_state(state[idx], state_st=state_st[idx])

    with stream_processing():
        for idx in range(len(fock_levels)):
            state_st[idx].average().save(f"P_fock_{fock_levels[idx]}")

# ---------------------------------------------------------------------------
# 4) Run it and read back P(n) for n = 0, 1, 2
# ---------------------------------------------------------------------------
qmm = machine.connect()
config = machine.generate_config()

with qm_session(qmm, config, timeout=120) as qm:
    job = qm.execute(prog)
    job.result_handles.wait_for_all_values()
    populations = {
        n: float(job.result_handles.get(f"P_fock_{n}").fetch_all())
        for n in fock_levels
    }

print("\nMeasured photon-number populations:")
for n, p in populations.items():
    print(f"  P(n={n}) = {p:.4f}")
