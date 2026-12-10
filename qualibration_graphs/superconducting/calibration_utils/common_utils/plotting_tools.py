# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../calibrations/cavity_calibrations/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

import textwrap

import matplotlib.pyplot as plt


def wrap_annotation(msg: str, width: int = 44) -> str:
    """Hard-wrap a failure reason so it stays inside a plot annotation box.

    Replaces five near-identical hand-rolled wrappers that differed only in
    their default width. Those had a bug this does not: a first word longer
    than `width` produced a leading blank line, because the running line was
    flushed while still empty.

    Parameters
    ----------
    msg : str
        Text to wrap. Existing newlines are not preserved.
    width : int, optional
        Maximum characters per line. Default 44, which fits the annotation
        boxes used by the cavity and sideband plots.

    Returns
    -------
    str
        `msg` with newlines inserted, or an empty string if `msg` is empty.
    """
    if not msg:
        return ""
    # break_long_words=False keeps parameter names and QuAM paths intact even
    # when they are longer than `width`; such a line simply overflows the box,
    # which is far easier to read than a name split mid-token.
    return textwrap.fill(msg, width=width, break_long_words=False, break_on_hyphens=False)


def patch_fig_info(node, more_info=""):
    snapshot_idx = node.snapshot_idx

    for num in plt.get_fignums():
        fig = plt.figure(num)

        st = fig._suptitle.get_text() if fig._suptitle else ""
        st += "\n" + more_info
        have_st = fig._suptitle is not None

        if have_st and not st.lstrip().startswith("#"):
            # prepend to existing
            fs = fig._suptitle.get_fontsize()
            pos = fig._suptitle.get_position()
            align = fig._suptitle.get_ha()
            fig.suptitle(f"#{snapshot_idx} - " + st, fontsize=fs, x=pos[0], y=pos[1], horizontalalignment=align)
        elif not have_st:
            # create new suptitle
            fig.suptitle(f"#{snapshot_idx}", fontsize=32)
            fig.subplots_adjust(top=0.80)  # make room only when adding fresh
