"""OODOR: an out-of-distribution benchmark for odorant-olfactory receptor prediction.

    import oodor
    ds = oodor.load("m2or")
    res = oodor.run(ds, cell="target_cold",
                    model_names=oodor.models.FLOORS + oodor.models.CLASSICAL)
"""
from . import features, labels, metrics, models, splits  # noqa: F401
from .core import DATASETS, MODELS, Dataset, Fold, Model  # noqa: F401
from .datasets import load  # noqa: F401
from .run import run, run_grid  # noqa: F401

__version__ = "0.1.0"
