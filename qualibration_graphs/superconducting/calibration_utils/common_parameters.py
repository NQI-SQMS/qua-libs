# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Parameter mixins shared by the nodes that prepare Fock states via the sideband ladder.

Mixed into a node's ``Parameters`` *after* its own ``NodeSpecificParameters``:

.. code-block:: python

    class Parameters(
        NodeParameters,
        CommonNodeParameters,
        NodeSpecificParameters,
        FockPrepFilterParameters,
        QubitsExperimentNodeParameters,
    ):
        pass

Every field defaults to the behaviour the nodes had before these filters existed, so
adding the mixin to a node changes nothing until someone opts in.
"""

from typing import Literal

from qualibrate.core.parameters import RunnableParameters


class FockPrepFilterParameters(RunnableParameters):
    """Per-shot checks on a sideband-ladder Fock preparation.

    Climbing the ladder is open-loop: every rung can fail silently, and the error
    compounds, so by the time a node measures what it came to measure it may not be
    looking at the Fock state it thinks it prepared. These turn that into something
    measurable (see ``CavityTransmonPair.fock_prep_qua_filtered``).

    The checks compose as a chain — vacuum before the ladder, feedforward during it,
    parity after it — and each one costs extra readouts per shot, which is why they
    all default off.
    """

    fock_prep_protocol: Literal["sfo", "sfp", "pc"] = "sfo"
    """How the sideband ladder is climbed:

    'sfo' — plain open-loop ladder, no mid-sequence correction (default, unchanged).
    'sfp' — per-rung transmon-state feedforward retry using qubit.readout_state_gef.
            Requires calibrated gef_centers (node 15).
    'pc'  — per-step parity check + real-time correction
            (CavityTransmonPair.fock_prep_qua_pc). Requires pair.parity_time or
            pair.chi. Equivalent to the legacy use_per_step_parity_correction=True.
    """

    sfp_ff_repeat: int = 1
    """[protocol='sfp'] Consecutive |g> heralds required at each rung before advancing."""

    sfp_max_retries: int = 20
    """[protocol='sfp'] Hard cutoff on feedforward attempts per rung. A rung that hits
    this cutoff did NOT converge, and is what use_ff_filter rejects on."""

    sfp_verify_each_pulse: bool = True
    """[protocol='sfp'] Measure after x180 and after EF_x180 and repeat whichever did not
    take, rather than assuming both worked.

    This is what makes the feedforward herald mean anything. The herald reads |g> after
    the sideband as "the photon landed" -- but |g> is equally where an f->e->g decay
    leaves the transmon when the swap did NOT fire, and since every retry costs a readout,
    the loop gives the transmon more time to relax into exactly that false success. On
    q1/alice the unverified filter rejected ~0.1% of shots while a number-resolved probe
    showed ~19% carried no photon at all.

    Confirming |f> immediately before the swap closes the hole: a subsequent |g> then
    needs two decays inside one ~4 us swap against T1_f ~ 85 us. Costs up to two extra
    GEF readouts per rung. Set False to restore the previous (unverified) behaviour."""

    use_vacuum_filter: bool = False
    """Herald |g,0> before the ladder starts: a number-selective ge pi at n=0 fires only
    if the cavity is empty, and a GEF readout confirms the transmon is not stranded in
    |f>. Catches an incomplete reset, which otherwise looks like a preparation failure
    further down the chain. Costs two readouts plus a (long) selective pi per shot."""

    use_ff_filter: bool = False
    """Require every rung's feedforward to converge within sfp_max_retries. Implies
    fock_prep_protocol='sfp'. This is the check that scales with ladder depth — a 1%
    per-rung failure is invisible at |1> and dominant at |20>."""

    use_parity_filter: bool = False
    """After the ladder, run one parity Ramsey and require the measured parity to match
    the parity expected at the target Fock level. Requires pair.parity_time (node 08).

    Note this discriminates against the *vacuum* readout threshold, which drifts once
    the cavity holds photons, so it gets less reliable as the target level grows."""

    vacuum_filter_pulse_name: str = "selective_x180"
    """[use_vacuum_filter] Number-selective ge pi used for the vacuum check. Must be
    narrow compared to |chi| — a broadband pulse fires regardless of photon number and
    the filter silently passes everything."""

    max_prep_attempts: int = 10
    """Bound on the retry loop: on rejection the shot is reset and prepared again, up to
    this many times. A shot that exhausts the budget proceeds anyway with a known-bad
    state, so a low accept rate means the data is contaminated even with filters on —
    read prep_accept_rate before trusting the fit."""
