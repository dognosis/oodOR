"""The four-cell grid, built by clustering, and the audit that checks it is leak-free.

    cell            held out at test time        what it tests
    random          nothing                      memorisation of the training matrix
    molecule_cold   the odorant                  the chemistry side
    target_cold     the receptor / neuron        the protein side
    both_cold       both                         transfer to unseen odorants and receptors

Entities are clustered by similarity and whole clusters are held out, using single
linkage, so no training entity reaches the cutoff against any test entity. Average
linkage does not give that guarantee, and neither does holding out by identifier: a
receptor's near-identical sibling can stay in training under a different id.

`audit()` recomputes the guarantee from the fold as built instead of trusting the
clustering. A split that cannot state its maximum cross-split similarity is not a cold
split.

Percept datasets (targets are words) have no target representation, so `target_cold`
and `both_cold` raise for them. They enter through `random` and `molecule_cold`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .core import Dataset, Fold, split
from .paths import CACHE

MOL_CUTOFF = 0.60       # Tanimoto similarity; >= this is "the same molecule family"
SEQ_CUTOFF = 0.60       # amino-acid identity; OR subfamilies are conventionally >60%


# ---------------------------------------------------------------- similarity
def _cache(key: str, build):
    CACHE.mkdir(parents=True, exist_ok=True)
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
    """Pairwise sequence identity, 1 - edit_distance / max_length."""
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
    """Single-linkage clusters: two entities share a cluster iff a chain of links at or
    above `cutoff` joins them. Every cross-cluster similarity is therefore < cutoff."""
    d = np.clip(1.0 - sim, 0, None)
    np.fill_diagonal(d, 0)
    d = (d + d.T) / 2
    return fcluster(linkage(squareform(d, checks=False), method="single"),
                    t=1.0 - cutoff, criterion="distance")


def _entity_similarity(ds: Dataset, axis: str) -> tuple[np.ndarray, pd.Index]:
    """The pairwise similarity matrix for one axis, and the entity index its rows follow.

    The row order is defined here and nowhere else: ids sorted, restricted to those a
    pair references. entity_clusters() reads the matrix by position and audit() by id,
    so if they disagreed about the order the audit would compare the wrong entities and
    could certify a leaky split as clean.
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
    """Check the leak guarantee against the fold as built, not against the clustering.

    Returns the largest similarity between any entity held out at test time and any
    entity left in training, and the number of such pairs at or above `cutoff`.

    By default the similarities are sliced from the matrix entity_clusters() used. That
    still covers every step between a similarity and a fold (linkage, cutoff, merging of
    small clusters, the mapping from clusters to pairs, the index arrays) but not the
    similarity function itself, which has its own tests. `recompute=True` recomputes the
    held and kept similarities independently, at O(n^2) cost per fold.

    When nothing is held out (the random cell) the violation count is 0, not missing,
    so the column means the same thing in every row.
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
    """Leave-one-cluster-out, with small clusters binned together instead of dropped.

    Merging is sound because single linkage guarantees any two entities in different
    clusters are below `cutoff`: holding out clusters A and B together leaves a training
    set that is still below the cutoff against every held entity. Merging changes what a
    fold asks (a mixed group of unseen entities rather than one unseen family), not how
    cold it is.

    Merging matters on imbalanced data. Where few pairs are active, most clusters are too
    small to score alone, and dropping them would silently select for the large and
    common ones. Bins are filled in a seeded, deterministic pass, and every fold records
    whether it is one cluster or a merge.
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
    """Hold out a fraction of the molecule clusters and of the target clusters; test on
    pairs touching both, train on pairs touching neither.

    A fraction rather than one cluster each: the pair matrix is sparse, so one molecule
    cluster crossed with one target cluster is almost always empty. Each fold is an
    independent draw with a recorded seed.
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
