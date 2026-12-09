"""Command-line entry point: `oodor <command> [options]` or `python -m oodor <command>`.

    run            score arms on a dataset and cell          (oodor run --help)
    freeze         write frozen splits for a dataset         (oodor freeze --help)
    cutoff-sweep   cluster structure at several cutoffs      (oodor cutoff-sweep --help)
    neighbours     nearest-neighbour Tanimoto structure      (oodor neighbours --help)
"""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "run": "oodor.run",
    "freeze": "oodor.freeze",
    "cutoff-sweep": "oodor.cutoff_sweep",
    "neighbours": "oodor.nn_tanimoto",
}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] not in COMMANDS:
        print(f"oodor: unknown command {argv[0]!r}; choose from {', '.join(COMMANDS)}",
              file=sys.stderr)
        return 2
    sys.argv = [f"oodor {argv[0]}"] + argv[1:]
    try:
        importlib.import_module(COMMANDS[argv[0]]).main()
    except FileNotFoundError as e:
        print(f"oodor: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
