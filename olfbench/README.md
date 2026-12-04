# olfbench

A benchmark for machine olfaction: one split grid, one set of floors, several
datasets, every arm retrained per fold.

Design and rationale: [`../docs/BENCHMARK_DESIGN.md`](../docs/BENCHMARK_DESIGN.md).

## Where the data lives

The source datasets are not in this package. `paths.py` holds every location and
each one is an environment variable; the only one most runs need is the data root:

```bash
export OLFACTION_DATA=/path/to/your/data/root   # defaults to the current directory
```

`OLFBENCH_ESM`, `OLFBENCH_POC60`, `OLFBENCH_CONG` and `OLFBENCH_M2OR_RECEPTORS`
override individual inputs; see `paths.py`.

## Run it

Needs rdkit, sklearn, edlib and (for the ESM arm only) torch in the same
environment.

```bash
# all four cells, floors + classical arms
python -m olfbench.run --dataset m2or --cell grid

# one cell, with the leak guarantee recomputed per fold
python -m olfbench.run --dataset m2or --cell target_cold --audit --ci

# a perceptual dataset: receptor cells come back N/A by design
python -m olfbench.run --dataset gslf --cell grid --max-folds 10
```

```python
import olfbench as ob
ds  = ob.load("m2or")
res = ob.run(ds, "target_cold", ob.models.FLOORS + ob.models.CLASSICAL)
print(ob.run.__module__)
```

## Layout

| File | What |
|---|---|
| `core.py` | `Dataset`, `Fold`, `Model`, the three registries |
| `datasets.py` | adapters; M2OR and GoodScents/Leffingwell are live, four are specified and pending |
| `labels.py` | how a spike rate or an EC50 becomes the 0/1 that gets scored |
| `splits.py` | cluster-based four-cell grid + the leak audit |
| `features.py` | ECFP, 7 physchem descriptors, pooled ESM-650M |
| `models.py` | floors, controls, classical arms |
| `metrics.py` | pooled AUC, within-target AUC, AUPRC, cluster bootstrap, fold-paired margins |
| `run.py` | the fold loop and the CLI |
| `build_esm.py` | one-time pooling of the 6.7 GB per-residue tensor |
| `paths.py` | every filesystem location, each with an environment override |

## Three rules the code enforces

1. **A model never sees test pairs.** `fit(ds, train, ctx)` gets one fold's training
   pairs; that is the entire contract.
2. **A cold split states its guarantee.** `splits.audit()` recomputes the maximum
   cross-split similarity from the fold, independently of the clustering that built it.
3. **An undefined cell says so.** A perceptual dataset's targets are words, so
   `target_cold` raises rather than returning a meaningless number.

## Not done yet

Adapters for Hallem 2006, Carey 2010, M2iOR and Mainland 2015 (each specified with
its source and label policy in `datasets._PENDING`); deep-model adapters; frozen
split files. `build_esm.py` has not been run — the ESM arm will raise until it is.
