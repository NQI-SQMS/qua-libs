# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
# %%
"""
Q-Switch Cavity Reset Bring-Up Graph

Calibrates the Q-switch (readout-assisted) cavity reset on one storage mode, from a bare
frequency guess to a stored reset duration.

What the Q-switch is.  A pump turns on a beam-splitter coupling g_bs (a-dag b + a b-dag)
between the storage mode a and the lossy readout resonator b.  In the overdamped limit
g_bs << kappa the storage mode inherits the resonator's loss at the engineered rate

    Gamma_qs = 4 g_bs^2 / kappa,

so the cavity's Q is switched down while the pump is on and the photons leave through the
resonator's output line.  Unlike the sideband cooling of node 12 this routes nothing
through the transmon, and one pulse drains an arbitrary photon distribution rather than
one rung at a time.

The chain:

  28 q_switch_spectroscopy  -> q_switch.RF_frequency   (provisional: the amplitude is
                               still a seed)
  29 q_switch_amplitude     -> q_switch.amplitude_scale (the operating point, and the
                               rate coefficient k)
  28 q_switch_spectroscopy  -> q_switch.RF_frequency   (re-measured at the operating
                               amplitude)
  30 q_switch_reset_test    -> q_switch.reset_time, rate_hz, speedup

Why node 28 runs twice.  Gamma_qs is quadratic in the pump amplitude, and the pump
Stark-shifts its own conversion resonance in proportion to its power - so the line and the
amplitude are coupled.  The first pass only has to get the line close enough that node 29
sees a drain at all; the second pass measures the line that the chosen operating amplitude
actually sits on.  The second pull should scale roughly as the square of the amplitude
ratio, which is the cheapest end-to-end check that the two measurements agree through the
physics rather than merely being self-consistent.  This mirrors the same argument in the
sideband SNAP tone graph (node 26).

Why the durations differ between the passes.  Node 28's resonance is sharpest when the
pump duration is of order one 1/e time: too short and nothing drains, too long and the
peak flattens into a meaningless plateau.  Before any rate is known that is a guess
(``q_switch_duration_seed_ns``); the second pass can use something closer to the truth,
scaled down because the operating amplitude is higher than the seed.  After node 30 has
measured ``rate_hz``, the exact value for a re-run is 1e9 / rate_hz.

Prerequisites, for the selected mode:
  - a 'q_switch' wiring line on the CavityTransmonPair and the pulses from
    ``quam_builder.builder.superconducting.pulses.add_q_switch_pulses``;
  - a starting guess on ``q_switch_drive.RF_frequency`` - the cavity-to-resonator
    detuning is the place to start, and ``frequency_span_seed_mhz`` has to be wide
    enough to cover how wrong it is;
  - nodes 06 / 06b for the sideband rungs the Fock test state needs, plus EF_x180 and
    selective_x180 for the probe;
  - node 02 (displacement calibration) only if a stage is switched to
    ``test_state='coherent'``.

Afterwards, ``cavity_mode.reset("q_switch", pair=pair, qubit=qubit)`` is usable anywhere
in the library, including as ``cavity_pre_reset_type='q_switch'`` in the cavity nodes - and
re-running node 30 with ``measure_passive_reference=True`` gives the speed-up factor over
the cavity's own decay.

Each node's own write gate means a pass that finds nothing leaves the stored value alone
rather than random-walking it, so re-running this graph is safe.
"""

from typing import List

from qualibrate import GraphParameters, QualibrationGraph, QualibrationLibrary

library = QualibrationLibrary.get_active_library()


class QSwitchBringUpParameters(GraphParameters):
    """Graph-flow parameters for the Q-switch cavity reset bring-up graph."""

    qubits: List[str] = ["q1"]
    mode_name: str = "alice"
    """Cavity mode to calibrate: 'alice' or 'bob'."""

    fock_level: int = 1
    """Fock level used as the test state throughout.  Level 1 is the cheapest probe, and
    the Q-switch rate is a property of the mode rather than of a rung.
    Changing this requires reloading the library."""

    frequency_span_seed_mhz: float = 20.0
    """Span for the FIRST spectroscopy pass [MHz].  Wide, because at that point the pump
    frequency is only known from the cavity-to-resonator detuning."""

    frequency_span_final_mhz: float = 4.0
    """Span for the SECOND spectroscopy pass [MHz].  Narrow: the line has been found once
    and only moves by the Stark pull between the seed and the operating amplitude."""

    q_switch_duration_seed_ns: int = 20_000
    """Pump duration for the first spectroscopy pass [ns].  A guess, since no rate is
    known yet - long enough that something drains at the seed amplitude."""

    q_switch_duration_final_ns: int = 5_000
    """Pump duration for the second spectroscopy pass and for node 29 [ns].  Shorter than
    the seed because the operating amplitude is higher and the rate goes as its square."""

    amplitude_scale_seed: float = 0.5
    """Pump amplitude for the first spectroscopy pass.  Deliberately modest: a pass at
    full power would Stark-pull the line it is trying to find, and the point of this pass
    is only to get close enough for node 29."""

    reset_duration_end_ns: int = 200_000
    """End of node 30's duration sweep [ns].  Trim this once node 29 has reported a rate:
    roughly 5e9 / rate_at_operating_hz is enough to see the exponential flatten."""

    target_P0: float = 0.99
    """Drained-population target, shared by nodes 29 and 30."""


with QualibrationGraph.build(
    "cavity_q_switch_bringup_graph",
    parameters=QSwitchBringUpParameters(),
) as graph:

    p = graph.parameters
    qubits = p.qubits
    mode = p.mode_name

    n_spec_seed = library.nodes["28_cavity_q_switch_spectroscopy"].copy(
        name="q_switch_spectroscopy_seed",
        qubits=qubits,
        mode_name=mode,
        fock_level=p.fock_level,
        frequency_span_in_mhz=p.frequency_span_seed_mhz,
        frequency_step_in_mhz=0.2,
        q_switch_duration_ns=p.q_switch_duration_seed_ns,
        q_switch_amplitude_scale=p.amplitude_scale_seed,
        num_shots=200,
    )
    n_amp = library.nodes["29_cavity_q_switch_amplitude"].copy(
        name="q_switch_amplitude",
        qubits=qubits,
        mode_name=mode,
        fock_level=p.fock_level,
        q_switch_duration_ns=p.q_switch_duration_final_ns,
        target_P0=p.target_P0,
        num_shots=200,
    )
    n_spec_measured = library.nodes["28_cavity_q_switch_spectroscopy"].copy(
        name="q_switch_spectroscopy_at_operating_amp",
        qubits=qubits,
        mode_name=mode,
        fock_level=p.fock_level,
        frequency_span_in_mhz=p.frequency_span_final_mhz,
        frequency_step_in_mhz=0.05,
        q_switch_duration_ns=p.q_switch_duration_final_ns,
        # None -> use the amplitude node 29 has just written, which is the whole point of
        # this second pass.
        q_switch_amplitude_scale=None,
        num_shots=300,
    )
    n_reset = library.nodes["30_cavity_q_switch_reset_test"].copy(
        name="q_switch_reset_test",
        qubits=qubits,
        mode_name=mode,
        fock_level=p.fock_level,
        reset_duration_start_in_ns=0,
        reset_duration_end_in_ns=p.reset_duration_end_ns,
        reset_duration_step_in_ns=max(p.reset_duration_end_ns // 100 // 4 * 4, 4),
        target_P0=p.target_P0,
        num_shots=500,
    )

    for node in [n_spec_seed, n_amp, n_spec_measured, n_reset]:
        graph.add_node(node)

    graph.connect(n_spec_seed, n_amp)
    graph.connect(n_amp, n_spec_measured)
    graph.connect(n_spec_measured, n_reset)


graph.run()
