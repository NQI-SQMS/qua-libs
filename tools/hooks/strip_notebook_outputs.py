#!/usr/bin/env python
"""Strip or detect outputs in Jupyter notebooks, using only the standard library.

Notebook outputs in this repository carry measured device values: qubit
frequencies, T1 series, readout amplitudes, thermal populations. Those were
pushed to a public remote before this guard existed, so the rule now is that no
notebook is committed with outputs in it.

Deliberately stdlib-only. A hook that depends on a pip package fails on every
fresh clone until someone notices, and a hook that fails silently is worse than
no hook.

Usage:
    python strip_notebook_outputs.py --check PATH [PATH ...]   # exit 1 if any outputs
    python strip_notebook_outputs.py --write PATH [PATH ...]   # strip in place
"""

import argparse
import json
import sys


def _clear(nb):
    """Clear outputs and execution counts. Returns True if anything changed."""
    changed = False
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            cell["outputs"] = []
            changed = True
        if cell.get("execution_count") is not None:
            cell["execution_count"] = None
            changed = True
        # Papermill/VSCode stash execution metadata that leaks timings.
        meta = cell.get("metadata", {})
        for key in ("execution", "papermill", "collapsed", "scrolled"):
            if key in meta:
                del meta[key]
                changed = True
    # Top-level widget state can embed rendered values.
    if "widgets" in nb.get("metadata", {}):
        del nb["metadata"]["widgets"]
        changed = True
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="report, change nothing")
    mode.add_argument("--write", action="store_true", help="strip in place")
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)

    offenders = []
    for path in args.paths:
        try:
            with open(path, encoding="utf-8") as fh:
                nb = json.load(fh)
        except (OSError, ValueError) as exc:
            print(f"{path}: could not read as a notebook ({exc})", file=sys.stderr)
            return 2

        if not _clear(nb):
            continue

        if args.check:
            offenders.append(path)
        else:
            # newline="\n" so the rewrite does not depend on the platform.
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(nb, fh, indent=1, ensure_ascii=False)
                fh.write("\n")
            print(f"stripped {path}")

    if offenders:
        print("Refusing the commit: these notebooks still carry outputs.", file=sys.stderr)
        for path in offenders:
            print(f"  {path}", file=sys.stderr)
        print(
            "\nOutputs on this project contain measured device values.\n"
            "Strip them with:\n"
            "    python tools/hooks/strip_notebook_outputs.py --write "
            + " ".join(offenders)
            + "\nthen stage the result and commit again.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
