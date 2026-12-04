"""The four-cell grid, built by clustering, plus the leak audit that proves it leak-free.

    cell            held out at test time        what it actually tests
    random          nothing                      memorisation of the training matrix
    molecule_cold   the odorant                  the chemistry side
    target_cold     the receptor / neuron        the protein side
    both_cold       both                         genuine transfer

CLUSTERS, NOT NAMES. Holding out by identifier is the bug this repo already measured:
M2OR's gene_id matching leaves six training sequences >=98.7% identical to a held OR4F
receptor, carrying 217 pairs (molOR/runs/check_or2j_leakage.py). Entities are clustered
by similarity and WHOLE CLUSTERS are held out, with single linkage, so the guarantee
"no training entity exceeds the cutoff against any test entity" holds exactly. Average
linkage does not give that guarantee -- it left 383 cross-cluster pairs above 60%.

`audit()` re-derives the guarantee from the fold as built rather than trusting the
clustering, and run.py and molor_folds.py both run it by default, so every result row
carries its max cross-split similarity and violation count. (Those land in the row
alongside fold.describe(), not in Fold.meta -- an earlier version of this docstring
said meta, which was never true of either entry point.) A split that cannot state its
max cross-split similarity is not a cold split.

PERCEPT DATASETS. target_cold and both_cold raise on a dataset whose targets have no
representation (Dataset.supports_target_cold is False). A perceptual set enters the
benchmark through `random` and `molecule_cold` and is scored there against the same
floors. That is a declared boundary of the benchmark, not a gap in it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .core import Dataset, Fold, split

CACHE = Path(__file__).parent / ".cache"
MOL_CUTOFF = 0.60       # Tanimoto similarity; >= this is "the same molecule family"
SEQ_CUTOFF = 0.60       # amino-acid identity; OR subfamilies are conventionally >60%


# ---------------------------------------------------------------- similarity
def _cache(key: str, build):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{key}.npy"
    if f.exists():
        return np.load(f)
    arr = build()
    np.save(f, arr)
    return arr


def molecule_similarity(smiles: list[str]) -> np.ndarray:
    """Tanimoto over 2048-bit ECFP4. Returns an n x n similarity matrix."""
    from .features import ecfp
    b = ecfp(smiles).astype(np.float32)
    inter = b @ b.T
    pop = b.sum(1)
    union = pop[:, None] + pop[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def sequence_identity(seqs: list[str]) -> np.ndarray:
    """1 - edit_distance/max_len, pairwise. Same definition as check_or2j_leakage.py."""
    import edlib
    n = len(seqs)
    S = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = edlib.align(seqs[i], seqs[j], task="distance")["editDistance"]
            S[i, j] = S[j, i] = 1.0 - d / max(len(seqs[i]), len(seqs[j]))
        if i and i % 200 == 0:
            print(f"    identity {i}/{n}", flush=True)
    return S


def _clusters(sim: np.ndarray, cutoff: float) -> np.ndarray:
    """Single-linkage clusters; two entities share a cluster iff a chain of >=cutoff
    similarity links them. Guarantees cross-cluster similarity < cutoff everywhere."""
    d = np.clip(1.0 - sim, 0, None)
    np.fill_diagonal(d, 0)
    d = (d + d.T) / 2
    return fcluster(linkage(squareform(d, checks=False), method="single"),
                    t=1.0 - cutoff, criterion="distance")


def _entity_similarity(ds: Dataset, axis: str) -> tuple[np.ndarray, pd.Index]:
    """The pairwise similarity matrix for one axis, and the entity index its rows follow.

    ONE DEFINITION OF THE ROW ORDER, IN ONE PLACE. entity_clusters() reads this matrix
    positionally; audit() reads it by entity id. If the two ever disagreed about which
    row is which entity, the audit would compare the wrong pairs and certify a dirty
    split as clean -- a silently wrong answer, which is worse than no audit at all. The
    order is therefore defined here and nowhere else: ids sorted, restricted to the ones
    `pairs` actually references (an entity no pair uses cannot leak through a fold).
    """
    if axis == "molecule":
        ents = ds.molecules.drop_duplicates("mol_id").set_index("mol_id")
        ents = ents.loc[sorted(set(ds.pairs.mol_id))]
        key = f"molsim_{ds.name}_{ds.fingerprint()}"
        sim = _cache(key, lambda: molecule_similarity(ents.smiles.astype(str).tolist()))
    else:
        if not ds.supports_target_cold:
            raise ValueError(
                f"{ds.name}: targets are {ds.target_kind}s with no representation, so a "
                "target-cold split is UNDEFINED for this dataset, not merely hard. "
                "Use cell='random' or 'molecule_cold'.")
        ents = ds.targets.drop_duplicates("target_id").set_index("target_id")
        ents = ents.loc[sorted(set(ds.pairs.target_id))]
        key = f"seqsim_{ds.name}_{ds.fingerprint()}"
        sim = _cache(key, lambda: sequence_identity(ents.sequence.astype(str).tolist()))
    return sim, ents.index


def entity_clusters(ds: Dataset, axis: str, cutoff: float) -> pd.Series:
    """cluster id per entity, indexed by mol_id or target_id."""
    sim, idx = _entity_similarity(ds, axis)
    return pd.Series(_clusters(sim, cutoff), index=idx, name="cluster")


# ---------------------------------------------------------------- leak audit
def audit(ds: Dataset, fold: Fold, axis: str, cutoff: float,
          recompute: bool = False) -> dict:
    """Check the leak guarantee against the FOLD as built, not against the clustering.

    Returns the largest similarity between any entity held out at test time and any
    entity left in training, and how many such pairs sit at or above `cutoff`. A
    cold split that cannot state this number is not a cold split.

    WHAT IT CHECKS, AND WHAT IT STOPPED CHECKING. By default the cross-split
    similarities are sliced out of the same cached matrix entity_clusters() used. So
    the audit still covers every step between a similarity number and a fold -- the
    linkage, the cutoff, the small-cluster merging, the cluster-to-pair mapping, the
    train/test index arrays -- which is where the OR4F-style bugs live. It no longer
    independently covers the similarity FUNCTION, because both sides now read the
    same numbers.

    WHY THAT TRADE. Recomputing meant a full O(n^2) pass of pairwise alignments per
    fold: on M2OR's 1,237 receptors that is ~764k edlib alignments, times ~100 folds
    in a target-cold grid. The cost is the whole reason run.py shipped with
    `audit=False`, which meant the guarantee behind the headline result was never
    actually recomputed on a grid run. An audit that runs on every fold is worth more
    than a stricter one that is switched off. `recompute=True` restores the
    independent pass for a spot check, molecule_similarity and sequence_identity have
    their own tests, and test_splits.py asserts the two paths agree.

    n_violations is reported as 0 rather than omitted when nothing is held out (a
    random split), so the column means the same thing in every row of a results CSV.
    """
    tr, te = ds.pairs.iloc[fold.train], ds.pairs.iloc[fold.test]
    col = "mol_id" if axis == "molecule" else "target_id"
    held, kept = sorted(set(te[col]) - set(tr[col])), sorted(set(tr[col]))
    if not held or not kept:
        return {f"max_{axis}_sim_across_split": np.nan,
                f"n_held_{axis}s": len(held), f"n_violations_{axis}": 0}

    if recompute:
        tbl = ds.molecules if axis == "molecule" else ds.targets
        ents = tbl.drop_duplicates(col).set_index(col).loc[held + kept]
        sim = (molecule_similarity(ents.smiles.astype(str).tolist()) if axis == "molecule"
               else sequence_identity(ents.sequence.astype(str).tolist()))
        cross = sim[:len(held), len(held):]
    else:
        sim, idx = _entity_similarity(ds, axis)
        hi, ki = idx.get_indexer(held), idx.get_indexer(kept)
        if (hi < 0).any() or (ki < 0).any():
            # get_indexer returns -1 for a label it cannot find, and -1 is a VALID
            # numpy index pointing at the last row. Silently auditing the wrong
            # entities is the one outcome this function must never produce.
            raise KeyError(
                f"audit: {int((hi < 0).sum() + (ki < 0).sum())} of {len(held) + len(kept)} "
                f"fold entities are absent from the {axis} similarity index")
        cross = sim[np.ix_(hi, ki)]
    return {f"max_{axis}_sim_across_split": float(cross.max()) if cross.size else np.nan,
            f"n_held_{axis}s": len(held),
            f"n_violations_{axis}": int((cross >= cutoff).sum())}


# ---------------------------------------------------------------- the cells
@split("random")
def random_split(ds: Dataset, n_folds=5, seed=0, **kw) -> list[Fold]:
    """Nothing is held out. The memorisation ceiling, and the only cell where a
    published number from a random-split paper is comparable."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds.pairs))
    return [Fold(np.setdiff1d(idx, part), part, "random", f"random_f{k}",
                 dict(seed=seed, n_folds=n_folds))
            for k, part in enumerate(np.array_split(idx, n_folds))]


def _cold(ds, axis, cutoff, min_per_class, max_folds, seed, merge_small=True) -> list[Fold]:
    """Leave-one-cluster-out, with small clusters BINNED TOGETHER rather than dropped.

    Why merging is legitimate. Single linkage at `cutoff` guarantees that any two
    entities in different clusters are below `cutoff` similarity. So holding out
    A union B leaves a training set that is still below `cutoff` against every held
    entity -- the leak guarantee is a property of the cut, not of how many clusters
    go into one fold. Merging changes WHAT the fold asks ("predict a heterogeneous
    group of unseen receptors" rather than "predict one unseen subfamily"), which is
    arguably the more realistic question, but it does not weaken the holdout.

    Without it, M2OR's imbalance (6.2% active) silently discards most of the matrix:
    246 of 344 molecule clusters and 99 of 193 receptor clusters are unscoreable
    alone. Those are not a random sample -- they are the small and the rare ones --
    so dropping them is a selection effect, and binning them is how it is avoided.

    Bins are filled by a deterministic, seeded pass so the fold set is reproducible.
    Every fold records whether it is a single cluster or a merge, so a reader can
    split the two apart at analysis time.
    """
    col = "mol_id" if axis == "molecule" else "target_id"
    cell = "molecule_cold" if axis == "molecule" else "target_cold"
    cl = entity_clusters(ds, axis, cutoff)
    ent_cluster = ds.pairs[col].map(cl).to_numpy()
    y = ds.pairs.y.to_numpy()

    def counts(mask):
        yy = y[mask]
        return int(yy.sum()), int(len(yy) - yy.sum())

    singles, leftovers = [], []
    for c in sorted(cl.unique()):
        mask = ent_cluster == c
        a, i = counts(mask)
        (singles if (a >= min_per_class and i >= min_per_class) else leftovers).append(c)

    groups = [[c] for c in singles]
    if merge_small and leftovers:
        rng = np.random.default_rng(seed)
        pool = list(rng.permutation(leftovers))
        bin_, merged, unused = [], [], []
        for c in pool:
            bin_.append(c)
            a, i = counts(np.isin(ent_cluster, bin_))
            if a >= min_per_class and i >= min_per_class:
                merged.append(list(bin_))
                bin_ = []
        unused = bin_
        groups += merged
        print(f"  {axis}-cold: {len(leftovers)} small clusters -> {len(merged)} merged "
              f"folds, {len(unused)} clusters still unusable")

    folds = []
    for g in groups:
        mask = np.isin(ent_cluster, g)
        test, train = np.flatnonzero(mask), np.flatnonzero(~mask)
        a, i = counts(mask)
        folds.append(Fold(train, test, cell,
                          f"{cell}_c{g[0]}" if len(g) == 1 else f"{cell}_m{g[0]}x{len(g)}",
                          dict(cutoff=cutoff, linkage="single",
                               held_clusters=len(g), merged=len(g) > 1,
                               n_clusters_total=int(cl.nunique()),
                               test_actives=a, test_inactives=i)))
    if max_folds:
        rng = np.random.default_rng(seed)
        keep = sorted(rng.permutation(len(folds))[:max_folds])
        folds = [folds[k] for k in keep]
    n_merged = sum(f.meta.get("merged", False) for f in folds)
    print(f"  {axis}-cold @ {cutoff}: {cl.nunique()} clusters -> {len(folds)} folds "
          f"({len(folds) - n_merged} single, {n_merged} merged)")
    return folds


@split("molecule_cold")
def molecule_cold(ds, cutoff=MOL_CUTOFF, min_per_class=5, max_folds=0, seed=0,
                  merge_small=True, **kw):
    """Hold out whole Tanimoto clusters of odorants. Defined for every dataset,
    perceptual ones included -- this is the cell that makes them comparable."""
    return _cold(ds, "molecule", cutoff, min_per_class, max_folds, seed, merge_small)


@split("target_cold")
def target_cold(ds, cutoff=SEQ_CUTOFF, min_per_class=5, max_folds=0, seed=0,
                merge_small=True, **kw):
    """Hold out whole sequence-identity clusters of receptors. UNDEFINED on percept."""
    return _cold(ds, "target", cutoff, min_per_class, max_folds, seed, merge_small)


@split("both_cold")
def both_cold(ds, mol_cutoff=MOL_CUTOFF, seq_cutoff=SEQ_CUTOFF, min_per_class=5,
              n_folds=10, frac=0.25, seed=0, **kw):
    """Hold out a FRACTION of molecule clusters and a fraction of target clusters; test
    on their intersection, train on pairs touching neither.

    Why fractions and not one cluster each: M2OR's pair matrix is sparse, so the
    intersection of one molecule cluster with one target cluster is almost always
    empty. Measured: single-cluster draws yield 1 scoreable fold from 500 attempts.
    Holding out `frac` of each axis gives a test cell with enough pairs to score,
    at the cost of a smaller training set -- which is the honest trade, because a
    both-cold number computed on 20 pairs is not a number.

    Each fold is an independent draw with a recorded seed, so the spread across folds
    reflects which entities were held out, not just which pairs.
    """
    mc = entity_clusters(ds, "molecule", mol_cutoff)
    tc = entity_clusters(ds, "target", seq_cutoff)
    pm, pt = ds.pairs.mol_id.map(mc).to_numpy(), ds.pairs.target_id.map(tc).to_numpy()
    y = ds.pairs.y.to_numpy()
    mols, tgts = np.unique(pm), np.unique(pt)
    folds = []
    for k in range(n_folds * 5):
        if len(folds) >= n_folds:
            break
        rng = np.random.default_rng(seed + k)
        hm = set(rng.choice(mols, max(1, int(len(mols) * frac)), replace=False).tolist())
        ht = set(rng.choice(tgts, max(1, int(len(tgts) * frac)), replace=False).tolist())
        held_m = np.isin(pm, list(hm))
        held_t = np.isin(pt, list(ht))
        test = np.flatnonzero(held_m & held_t)
        if test.size == 0:
            continue
        yy = y[test]
        if yy.sum() < min_per_class or (len(yy) - yy.sum()) < min_per_class:
            continue
        train = np.flatnonzero(~held_m & ~held_t)
        folds.append(Fold(train, test, "both_cold", f"both_cold_d{k}",
                          dict(mol_cutoff=mol_cutoff, seq_cutoff=seq_cutoff,
                               linkage="single", frac_held=frac, draw=k, seed=seed + k,
                               n_held_mol_clusters=len(hm), n_held_target_clusters=len(ht))))
    print(f"  both-cold: {len(folds)} scoreable folds at frac={frac}")
    return folds


def build(ds: Dataset, cell: str, **kw) -> list[Fold]:
    if cell not in SPLITS_LOCAL:
        raise KeyError(f"unknown cell {cell!r}")
    if cell in ("target_cold", "both_cold") and not ds.supports_target_cold:
        raise ValueError(
            f"cell {cell!r} is UNDEFINED for {ds.name} (targets are {ds.target_kind}s "
            "with no representation). The benchmark records this as N/A, not as a loss.")
    return SPLITS_LOCAL[cell](ds, **kw)


SPLITS_LOCAL = {"random": random_split, "molecule_cold": molecule_cold,
                "target_cold": target_cold, "both_cold": both_cold}
