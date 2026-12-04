"""Pool the 6.7 GB per-residue ESM-650M tensor down to one 1280-d vector per target.

Run once. Reading 6.7 GB off the Windows mount is slow, so the pooled result
(~6 MB) is cached in olfbench/.cache/esm650m_mean.npz and the big file is never
touched again.

    python -m olfbench.build_esm --inspect          # print the container's shape first
    python -m olfbench.build_esm

The source container's layout is not documented upstream, so --inspect prints it and
the loader handles the three plausible shapes rather than guessing one. If it is keyed
by sequence rather than seq_id, pass --key-by sequence and the M2OR adapter's
target->sequence map is used to translate.
"""
from __future__ import annotations

import argparse
import numpy as np

from .paths import CACHE, ESM_SOURCE

DEFAULT = str(ESM_SOURCE)


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DEFAULT)
    ap.add_argument("--key-by", default="auto", choices=["auto", "seq_id", "sequence"])
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    print(f"loading {a.source} (this is 6.7 GB; expect minutes on the mount)", flush=True)
    obj = torch.load(a.source, map_location="cpu")
    print(f"  container: {type(obj).__name__}")
    if isinstance(obj, dict):
        ks = list(obj)[:3]
        print(f"  {len(obj)} entries; first keys: {ks}")
        v = obj[ks[0]]
        print(f"  first value: {type(v).__name__} "
              f"{tuple(v.shape) if hasattr(v, 'shape') else ''}")
    if a.inspect:
        return
    if not isinstance(obj, dict):
        raise SystemExit("expected a dict of {key: per-residue tensor}; rerun --inspect "
                         "and extend this script for the shape it reports")

    ids, embs = [], []
    for k, v in obj.items():
        t = torch.as_tensor(v)
        if t.ndim == 3:        # (1, L, 1280)
            t = t[0]
        if t.ndim != 2:
            raise SystemExit(f"key {k!r}: expected (L, 1280), got {tuple(t.shape)}")
        ids.append(str(k))
        embs.append(t.float().mean(0).numpy())
    emb = np.stack(embs)
    print(f"  pooled {emb.shape[0]} targets x {emb.shape[1]} dims")

    if a.key_by == "sequence" or (a.key_by == "auto" and len(ids[0]) > 50):
        from .datasets import load
        ds = load("m2or")
        seq2id = dict(zip(ds.targets.sequence.astype(str), ds.targets.target_id))
        hit = [(seq2id[s], e) for s, e in zip(ids, emb) if s in seq2id]
        print(f"  keyed by sequence; matched {len(hit)}/{len(ids)} to M2OR target_ids")
        ids = [h[0] for h in hit]
        emb = np.stack([h[1] for h in hit])

    CACHE.mkdir(exist_ok=True)
    out = CACHE / "esm650m_mean.npz"
    np.savez_compressed(out, ids=np.array(ids, dtype=object), emb=emb)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
