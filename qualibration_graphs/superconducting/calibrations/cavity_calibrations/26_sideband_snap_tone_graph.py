# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).
# %%
"""
Sideband SNAP Tone Bring-Up Graph

Calibrates the GAUSSIAN sideband SNAP tone on a single f|k>g|k+1> rung,
selected by ``sideband_level`` (1-based, as in graphs 17 and 18):

  sideband_level = 1  ->  f0g1
  sideband_level = 2  ->  f1g2
  sideband_level = 3  ->  f2g3

This is the tone a SNAP layer is built from, and it is NOT the pulse the ladder
uses.  The ladder's flat-top pi (nodes 06 / 06b) keeps a fixed amplitude and
varies its duration per rung; the SNAP tone keeps a fixed length and varies its
amplitude, so that layers on different rungs compose and can be played in
parallel.  The two are calibrated independently.

The chain:

  23 snap_spectroscopy   -> snap_detuning_hz  (provisional: the amplitude is
                            still an equal-area seed)
  24 snap_amplitude      -> snap_amplitude    (the measured pi)
  23 snap_spectroscopy   -> snap_detuning_hz  (re-measured at the real amplitude)
  25 snap_line_echo N=2  -> refines snap_detuning_hz, wide scan
  25 snap_line_echo N=4  -> refines it again, narrow scan

Why node 23 runs twice.  The tone Stark-shifts its own transition in proportion
to its power, so the line and the amplitude are coupled: the first pass only has
to get the line close enough for node 24 to find a pi, and the second pass
measures the line that pi actually sits on.  The second pull should equal the
first scaled by the square of the amplitude ratio -- the cheapest end-to-end
check that the two agree through the physics rather than merely being
self-consistent.

Why node 25 runs twice.  The echo lobe narrows as 1/N, so N = 4 is the precise
measurement -- but it also raises side lobes, and an N = 4 scan over a span
meant for N = 2 has been seen to lock onto one and return a centre 220 kHz out.
Running N = 2 first brings the line inside the narrow N = 4 scan.

Prerequisites, for the selected rung:
  - nodes 06 and 06b (sideband frequency and flat-top pi): the SNAP tone's
    amplitude is seeded from the flat-top pi's pulse area;
  - the gaussian SNAP operation on the sideband drive, created by
    ``quam_builder.builder.superconducting.pulses.add_sideband_pulses``;
  - chi and the Fock-conditioned qubit offsets (nodes 04, 06e-06h).

Afterwards, run node 22 with ``pulse_variant = "gaussian"`` to measure the
layer's phase knob and its parasitic phases.

Node 25's own write gate means a pass that finds nothing significant leaves the
stored line alone rather than random-walking it, so re-running this graph is
safe.
"""

from typing import List

from qualibrate import GraphParameters, QualibrationGraph, QualibrationLibrary

library = QualibrationLibrary.get_active_library()


class SidebandSnapToneParameters(GraphParameters):
    """Graph-flow parameters for the gaussian SNAP tone bring-up graph."""

    qubits: List[str] = ["q1"]
    mode_name: str = "alice"
    """Cavity mode to calibrate: 'alice' or 'bob'."""
    sideband_level: int = 1
    """Sideband transition to calibrate (1-based): 1 -> f0g1, 2 -> f1g2, ...
    Changing this requires reloading the library."""


with QualibrationGraph.build(
    "sideband_snap_tone_graph",
    parameters=SidebandSnapToneParameters(),
) as graph:

    k = graph.parameters.sideband_level - 1
    qubits = graph.parameters.qubits
    mode = graph.parameters.mode_name

    n_spec_seed = library.nodes["23_sideband_snap_spectroscopy"].copy(
        name="snap_spectroscopy_seed",
        qubits=qubits,
        mode_name=mode,
        rung=k,
        num_shots=300,
    )
    n_amp = library.nodes["24_sideband_snap_amplitude"].copy(
        name="snap_amplitude",
        qubits=qubits,
        mode_name=mode,
        rung=k,
        n_pi=1,
        num_shots=300,
    )
    n_spec_measured = library.nodes["23_sideband_snap_spectroscopy"].copy(
        name="snap_spectroscopy_at_pi",
        qubits=qubits,
        mode_name=mode,
        rung=k,
        num_shots=300,
    )
    n_echo_wide = library.nodes["25_sideband_snap_line_echo"].copy(
        name="snap_line_echo_N2",
        qubits=qubits,
        mode_name=mode,
        rung=k,
        n_layers=2,
        # Centre on the stored line: node 23 has just written it.
        frequency_center_hz=0.0,
        num_shots=200,
    )
    n_echo_narrow = library.nodes["25_sideband_snap_line_echo"].copy(
        name="snap_line_echo_N4",
        qubits=qubits,
        mode_name=mode,
        rung=k,
        n_layers=4,
        frequency_center_hz=0.0,
        num_shots=200,
    )

    for node in [n_spec_seed, n_amp, n_spec_measured, n_echo_wide, n_echo_narrow]:
        graph.add_node(node)

    graph.connect(n_spec_seed, n_amp)
    graph.connect(n_amp, n_spec_measured)
    graph.connect(n_spec_measured, n_echo_wide)
    graph.connect(n_echo_wide, n_echo_narrow)


graph.run()
