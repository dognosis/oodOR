# Roadmap

Dated 2026-11-10. Ordered by what unblocks what, not by effort.

## Now — the release gate

| # | Item | Why it blocks release |
|---|---|---|
| 1 | Pick a licence for the code, and a separate one for the split files | A benchmark nobody may use is not a benchmark |
| 2 | Check M2OR and GoodScents/Leffingwell terms against "we ship indices, not rows" | This is the whole redistribution argument and it is unverified |
| 3 | Settle the `gslf` fold rule | Single linkage at 0.60 chains into one 1,828-molecule cluster; no perceptual cell can be reported until this is answered |
| 4 | De-hardcode the absolute paths in `features.py`, `build_esm.py`, `nn_tanimoto.py` | The repo does not run anywhere but one machine |

## Next — the credibility gate

| # | Item | Why it matters |
|---|---|---|
| 5 | Build the `carey` adapter | One receptor dataset of 596 molecules is the single biggest weakness; `carey` is the cheapest second |
| 6 | Then `hallem`, `mainland`, `m2ior` | Each turns a single-dataset claim into a cross-dataset one |
| 7 | Add a ceiling | Floors without a ceiling only bound the question from below. Replicate agreement where the data supports it |
| 8 | Wire in DataSAIL as an alternative splitter | The principled answer to (3), and an independent check on our own clustering |
| 9 | Run `build_esm.py`, unblock the ESM arm | A sequence-aware arm is currently unavailable, which weakens every receptor-side claim |

## Later

- Deep-model arms, registered the same way as the classical ones.
- A leaderboard format — a submission is a per-fold prediction file, scored by
  `molor_folds.py` against the frozen splits. The scoring path already exists; the
  submission format does not.
- Freeze a `gslf_v1` split set once (3) is settled.

## Fixed dates

| Date | What |
|---|---|
| 2026-11-15 – 18 | Target window for the preprint, code and frozen splits released together |
| 2026-11-26 | DOS 2026 abstract deadline |
| 2026-12-09 – 10 | DOS 2026, Tokyo |

## Not in scope

Modelling. This repo evaluates; it does not try to win its own benchmark. The
conflict of interest that creates is stated in `docs/BENCHMARK_DESIGN.md` and should
stay stated.

## Naming

The repo is `oodOR`; the Python package is still `olfbench`. Renaming the package
touches every import in the working monorepo and both queued runner scripts, so it
waits until no run is in flight. One commit when it happens, plus a re-run of
`tools/sync_from_monorepo.sh`.
