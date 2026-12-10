"""Shared GEF-readout helpers: pulse setup, resonator IF, and reset.

Three-level discrimination needs a longer integration than the g/e readout, so these nodes
play a dedicated ``readout_GEF`` pulse instead of ``readout``. When the state does not carry
one yet it is derived from ``readout`` here.

A state built by ``quam_builder`` already contains a ``readout_GEF`` seeded with the builder
defaults (``length=2000``, ``amplitude=0.01``), which survives populate scripts that only tune
``readout``. That leftover drives the resonator far below the calibrated readout power, so the
g/e/f blobs never separate and the fits fail for reasons that are invisible in the node output.
:func:`ensure_gef_readout_pulse` therefore also reports how an existing pulse compares to
``readout``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Optional

from qm.qua import Math, align, assign, declare, else_, fixed, if_, update_frequency, wait, while_

# quam_builder's untouched default readout_GEF, reported whatever the readout amplitude is.
_BUILDER_DEFAULT_LENGTH = 2000
_BUILDER_DEFAULT_AMPLITUDE = 0.01
# Below this ratio of readout_GEF to readout amplitude the pulse is reported as suspect.
_AMPLITUDE_RATIO_WARNING = 0.25


def ensure_gef_readout_pulse(qubits, log_callable: Optional[Callable] = None) -> None:
    """Give every qubit a ``readout_GEF`` operation and report suspect existing ones.

    Missing operations are derived from ``readout``: 1.5x the length (rounded to a multiple of
    4 ns) and the same amplitude, with the g/e thresholds cleared since they do not apply to
    three-level discrimination.

    Args:
        qubits: The qubits the node operates on.
        log_callable: Where to report a suspect pulse, typically ``node.log``. It is called as
            ``log_callable(message, level="warning")``, so it must accept that keyword. Nothing
            is reported if None.
    """
    for qubit in qubits:
        readout_op = qubit.resonator.operations["readout"]
        gef_op = qubit.resonator.operations.get("readout_GEF")

        if gef_op is None:
            new_length = int(round(readout_op.length * 1.5 / 4) * 4)  # multiple of 4 ns
            qubit.resonator.operations["readout_GEF"] = dataclasses.replace(
                readout_op,
                length=new_length,
                threshold=None,
                rus_exit_threshold=None,
            )
            continue

        if log_callable is None:
            continue

        reason = _suspect_pulse_reason(gef_op, readout_op)
        if reason is not None:
            log_callable(
                f"{qubit.name}: {reason} Seed readout_GEF from the calibrated readout before "
                f"running this node, otherwise the g/e/f blobs are unlikely to separate.",
                level="warning",
            )


def _suspect_pulse_reason(gef_op, readout_op) -> Optional[str]:
    """Describe why ``gef_op`` looks unusable for g/e/f readout, or None if it looks fine.

    Amplitudes are read defensively: a pulse shape without an amplitude field, or one whose
    amplitude is unset, is left alone rather than raising inside a node's program build.
    """
    gef_amplitude = getattr(gef_op, "amplitude", None)
    readout_amplitude = getattr(readout_op, "amplitude", None)

    if gef_amplitude is None:
        return None

    if gef_op.length == _BUILDER_DEFAULT_LENGTH and gef_amplitude == _BUILDER_DEFAULT_AMPLITUDE:
        return (
            f"readout_GEF is still the untouched quam_builder default "
            f"(length {_BUILDER_DEFAULT_LENGTH} ns, amplitude {_BUILDER_DEFAULT_AMPLITUDE})."
        )

    if not readout_amplitude:
        return None

    ratio = abs(gef_amplitude) / abs(readout_amplitude)
    if ratio < _AMPLITUDE_RATIO_WARNING:
        return (
            f"readout_GEF amplitude {gef_amplitude:.4g} is far below the readout amplitude "
            f"{readout_amplitude:.4g} (ratio {ratio:.3g})."
        )

    return None


def gef_readout_frequency(qubit, extra_detuning: float = 0.0) -> float:
    """Resonator IF for a GEF readout: intermediate frequency plus ``GEF_frequency_shift``.

    ``extra_detuning`` is for a frequency sweep around the current GEF operating point
    (node 14). A missing shift is treated as 0.
    """
    shift = qubit.resonator.GEF_frequency_shift
    if shift is None:
        shift = 0
    return qubit.resonator.intermediate_frequency + shift + extra_detuning


def set_gef_readout_frequency(qubit, extra_detuning: float = 0.0) -> None:
    """Point the resonator NCO at the GEF readout frequency for this shot."""
    qubit.resonator.update_frequency(gef_readout_frequency(qubit, extra_detuning))


def reset_for_gef(qubit, reset_type: str, simulate: bool, u: Any) -> None:
    """Thermalize, or run ``active_gef`` and restore the GEF-detuned resonator IF.

    ``reset_qubit_active_gef``'s internal ``readout_state_gef`` leaves the resonator IF
    unshifted on return. GEF nodes measure off the g/e readout frequency, so the shift
    has to be put back before the next ``measure``.
    """
    if reset_type == "thermal":
        qubit.wait(2 * qubit.thermalization_time * u.ns)  # longer wait for |f> thermalization
        return
    qubit.reset(reset_type, simulate)
    set_gef_readout_frequency(qubit)


# ─────────────────────────────────────────────────────────────────────────────
# Active GEF reset seeded by a measurement the node already took
# ─────────────────────────────────────────────────────────────────────────────

def gef_state_from_iq(qubit, I, Q, state, amplitude_scale=None) -> None:
    """Assign ``state`` (0=g, 1=e, 2=f) from an (I, Q) pair that was already measured.

    Uses the same L1 nearest-centre rule as ``BaseTransmon.readout_state_gef``, so a
    seeded reset agrees with the real-time macro, but performs **no measurement** — the
    caller passes the quadratures it has in hand.

    ``I``/``Q`` must be in raw demod units, i.e. straight out of ``resonator.measure``,
    because that is the unit ``resonator.gef_centers`` is stored in.

    Parameters
    ----------
    amplitude_scale : QUA fixed or float, optional
        Scale applied to the stored centres before comparing.  Pass the sweep's amplitude
        prefactor when the measurement was taken at a scaled readout amplitude: the demod
        result is linear in drive amplitude, so the centres move with it while
        ``gef_centers`` stays pinned to the calibration amplitude.  Without this the
        classification is only valid near a prefactor of 1.
    """
    centers = [qubit.resonator.gef_centers[p] for p in range(3)]
    diff = declare(fixed, size=3)
    for p in range(3):
        c_i, c_q = centers[p][0], centers[p][1]
        if amplitude_scale is None:
            assign(diff[p], Math.abs(I - c_i) + Math.abs(Q - c_q))
        else:
            assign(diff[p], Math.abs(I - c_i * amplitude_scale) + Math.abs(Q - c_q * amplitude_scale))
    assign(state, Math.argmin(diff))


def apply_gef_correction(
    qubit,
    state,
    pi_01_pulse_name: str = "x180",
    pi_12_pulse_name: str = "EF_x180",
) -> None:
    """Play the pulses that take a qubit measured in ``state`` back to |g>.

    |e> takes one ge pi pulse; |f> takes an ef pi pulse followed by a ge pi pulse.  The xy
    NCO is left back on the ge frequency either way.
    """
    with if_(state == 1):
        update_frequency(qubit.xy.name, int(qubit.xy.intermediate_frequency), keep_phase=True)
        qubit.xy.play(pi_01_pulse_name)
    with if_(state == 2):
        update_frequency(
            qubit.xy.name, int(qubit.xy.intermediate_frequency - qubit.anharmonicity), keep_phase=True
        )
        qubit.xy.play(pi_12_pulse_name)
        update_frequency(qubit.xy.name, int(qubit.xy.intermediate_frequency), keep_phase=True)
        qubit.xy.play(pi_01_pulse_name)


def reset_gef_from_measurement(
    qubit,
    I,
    Q,
    *,
    amplitude_scale=None,
    verify_rounds: int = 1,
    pi_01_pulse_name: str = "x180",
    pi_12_pulse_name: str = "EF_x180",
    readout_pulse_name: str = "readout_GEF",
    max_attempts: int = 20,
) -> None:
    """Active g/e/f reset that starts from the readout the node has already performed.

    ``BaseTransmon.reset_qubit_active_gef`` opens with its own ``readout_state_gef``.  In a
    GEF characterisation node that measurement is redundant: the shot's own readout just
    told us the state, so the first correction can be driven from it and one full readout
    per shot is saved.

    Sequence::

        (caller has already measured I, Q)
        wait resonator depletion          <- cavity must ring down before driving xy
        classify (I, Q) -> state
        play correction pulses
        [verify_rounds x: measure, correct]   <- optional confirmation
        restore the GEF-shifted resonator IF

    The depletion wait is the part that matters for correctness: driving xy while photons
    are still in the resonator shifts the qubit (AC Stark) and the pi pulse misses.  It is
    waited here unconditionally, since the macro cannot see what the caller already did —
    a caller that waited depletion on the resonator and then aligned pays it twice, which
    is a few microseconds against the thermalization time this whole path saves.

    Aligns are qubit-scoped so that multiplexed qubits are not serialised against each
    other.

    Parameters
    ----------
    I, Q : QUA fixed
        The quadratures from this shot's readout, in raw demod units.
    amplitude_scale : QUA fixed or float, optional
        The readout amplitude prefactor used for that measurement — see
        :func:`gef_state_from_iq`.  Required for a meaningful seed inside an amplitude
        sweep; the verification rounds are unaffected since they measure at the
        calibrated ``readout_GEF`` amplitude.
    verify_rounds : int
        Confirmation measure-and-correct rounds after the seeded correction.  0 trusts the
        seed outright (fastest, and fine when the GEF centres are well calibrated); 1 is a
        good default; higher values loop until |g> is seen twice in a row, matching
        ``reset_qubit_active_gef``.
    """
    # Let the resonator ring down before any xy drive — this is what makes it safe to
    # reuse the measurement instead of waiting out a thermalization time.
    wait(qubit.resonator.depletion_time // 4, qubit.xy.name)
    qubit.align()

    state = declare(int)
    gef_state_from_iq(qubit, I, Q, state, amplitude_scale=amplitude_scale)
    apply_gef_correction(qubit, state, pi_01_pulse_name, pi_12_pulse_name)
    qubit.align()

    if verify_rounds > 0:
        success = declare(int)
        attempts = declare(int)
        assign(success, 0)
        assign(attempts, 0)
        # readout_state_gef already waits depletion_time on the resonator on its way out.
        with while_((success < verify_rounds) & (attempts < max_attempts)):
            qubit.readout_state_gef(state, readout_pulse_name)
            wait(qubit.resonator.depletion_time // 4, qubit.xy.name)
            qubit.align()
            # `!=` is not overloaded for QUA variables, so this has to be if_/else_.
            with if_(state == 0):
                assign(success, success + 1)
            with else_():
                assign(success, 0)
            apply_gef_correction(qubit, state, pi_01_pulse_name, pi_12_pulse_name)
            qubit.align()
            assign(attempts, attempts + 1)

    # readout_state_gef restores the unshifted resonator IF; GEF nodes measure off it.
    set_gef_readout_frequency(qubit)
