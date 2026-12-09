"""Where OODOR looks for source data and where it caches derived arrays.

Two environment variables, both optional:

    OODOR_DATA   directory holding the source datasets (default: ./data)
    OODOR_CACHE  directory for cached similarity matrices (default: ~/.cache/oodor)

The source datasets are not distributed with this package; see docs/DATA.md for what
to download and what each file must be called.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


DATA = _env_path("OODOR_DATA", Path.cwd() / "data")
CACHE = _env_path("OODOR_CACHE", Path.home() / ".cache" / "oodor")

M2OR_PAIRS = DATA / "M2OR_original_mol_OR_pairs.csv"
M2OR_ANNOTATIONS = DATA / "seqs_with_annotations.csv"
GSLF = DATA / "goodscents_leffingwell_all_percepts.csv"
GSLF_OPENPOM = DATA / "curated_GS_LF_merged_4983.csv"


def require(path: Path) -> Path:
    """Return `path`, or raise an error that says how to fix a missing input."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Source datasets are not shipped with OODOR: download "
            f"them as described in docs/DATA.md and point $OODOR_DATA at the folder "
            f"that holds them (currently {DATA}).")
    return path
