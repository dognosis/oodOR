"""Every filesystem location the package needs, in one place.

The rule: no module outside this one names an absolute path. Each location is an
environment variable with a default derived from one root, so a clone runs
somewhere other than the machine it was written on.

    OLFACTION_DATA     the data root. Defaults to the current working directory.
    OLFBENCH_ESM       the per-residue ESM-650M container (build_esm.py input).
    OLFBENCH_POC60     pocket_transfer result tables, for the grantham arm.
    OLFBENCH_CONG      Cong 2022 code, imported by the grantham arm.
    OLFBENCH_M2OR_RECEPTORS   M2OR's main_receptors.csv.

The source datasets are not in this repository and never will be: M2OR's licence is
unconfirmed and Saito 2009 is explicitly no-redistribution. These point at a copy the
user already has.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


# The data root. cwd rather than a hardcoded mount: the driver scripts all run from
# the data root anyway, so this preserves that behaviour without naming one machine.
ROOT = _env("OLFACTION_DATA", Path.cwd())

# Datasets live at the data root, not under molOR/: they are M2OR, GoodScents and
# Leffingwell, none of which belong to that model. molOR/data/datasets is left as a
# symlink there so molOR's own training scripts, which use relative paths, still run.
DATA = ROOT / "data"

# molOR's trained holdouts stay under molOR/: they ARE that model's runs.
MOLOR_RUNS = ROOT / "molOR/runs"

ESM_SOURCE = _env("OLFBENCH_ESM", DATA / "650m_per_residue_seq_embeddings.pth")
POC60 = _env("OLFBENCH_POC60", ROOT / "Docking_and_post_processing_Code/pocket_transfer/results")
CONG = _env("OLFBENCH_CONG", ROOT / "Cong_2022/cong_code")
M2OR_RECEPTORS = _env("OLFBENCH_M2OR_RECEPTORS", ROOT / "M2OR/main_receptors.csv")

CACHE = Path(__file__).parent / ".cache"


def missing(path: Path, what: str, env: str) -> FileNotFoundError:
    """One error shape for an absent input, naming the knob that moves it."""
    return FileNotFoundError(
        f"{what} not found at {path}. The source datasets do not ship with this "
        f"package. Point ${env} at your copy, or set $OLFACTION_DATA to the data "
        f"root that contains it.")
