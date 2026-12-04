"""olfbench -- a benchmark for machine olfaction.

    import olfbench as ob
    ds = ob.load("m2or")
    res = ob.run(ds, cell="target_cold", models=ob.models.FLOORS + ob.models.CLASSICAL)

Environment: conda env `molor_cu118` (rdkit 2023.03, sklearn 1.2.2, torch 2.0.1+cu118,
edlib). It is the only env on this machine with all four.
"""
from . import features, labels, metrics, models, splits  # noqa: F401
from .core import DATASETS, MODELS, Dataset, Fold, Model  # noqa: F401
from .datasets import load  # noqa: F401
from .run import run, run_grid  # noqa: F401

__version__ = "0.1.0"
