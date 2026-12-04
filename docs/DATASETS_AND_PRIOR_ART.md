# Receptor-odorant datasets and verified prior art

Compiled 2026-11-05 from a five-agent search plus three papers read from PDF. Everything
here was checked against a publisher record or a live site unless marked UNVERIFIED.
This file exists because the inventory was otherwise only in a chat transcript.

## Public datasets with receptor x odorant pairs

| Dataset | Citation | Size | Species | Labels | Licence / access |
|---|---|---|---|---|---|
| **M2OR** (what we use) | Lalis et al., *Nucleic Acids Res* 2024;52(D1):D1370. doi:10.1093/nar/gkad886 | 1,246 OR sequences, 768 odorants + 17 mixtures, 51,395 unique pairs, 75,050 experiments; 50% primary / 42% secondary / 8% dose-response | 11 mammalian | Binary + EC50 | Licence **not confirmed** — ask the authors before redistributing |
| **M2iOR** (new, 2026-11-02) | Geslin, …, Groot, Topin. **Submitted, no DOI** | 763 molecules, 338 ORs + 23 co-receptors, 35,891 experiments, 28 species / 6 orders | Insects | Same schema as M2OR: binary `Responsive` + `Parameter` in {primary, secondary, dose-response} | No licence stated. Live v1.0.3 at https://m2ior.chemsensim.fr/ |
| **Mainland et al. 2015** | *Sci Data* 2:150002. doi:10.1038/sdata.2015.2 | 511 human ORs x 73 odorants; 25 ORs with a significant agonist | Human | Luciferase, primary screen + dose-response | figshare; Pyrfume mirror `mainland_2015` |
| **Saito et al. 2009** | *Sci Signal* 2(60):ra9. doi:10.1126/scisignal.2000016 | 219 mouse + 245 human ORs vs 93 odorants; 340 interactions; EC50 for 62 x 63 | Mouse, human | Dose-response EC50 | AAAS "personal use, not for redistribution" — **no open licence** |
| **OlfactionBase** | Sharma et al., *NAR* 2021;50(D1):D678. PMID 34469532 | 5,109 chemicals, 2,067 ORs, 874 OR-odorant pairs (408 human / 466 mouse). **The paper's own Conclusions give different numbers (419 + 518)** | Human, mouse | Literature-curated, largely re-derived from Saito 2009 | Article CC BY 4.0; site states no data licence. Live at https://olfactionbase.com/ |
| **MORE** | Gupta et al., *iScience* 2022;25:103938. doi:10.1016/j.isci.2022.103938 | 30,741 data points, 758 odorants, 170 papers. No receptor or pair total given | 12 mosquito spp. + *D. melanogaster* | Four types: OR (empty-neuron ephys), SSR, EAG, behaviour. Continuous | Excel download, no registration, no licence stated |
| **Hallem & Carlson 2006** | *Cell* 125(1):143. PMID 16615896 | 24 receptors x 110 odorants = 2,640 pairs | *D. melanogaster* | Spike rate | Supplementary; also in Pyrfume and DoOR |
| **Carey et al. 2010** | *Nature*. PMID 20164927 | 50 receptors x 110 odorants = 5,500 pairs | *A. gambiae* | Spike rate | Supplementary. **This is LORAX's main dataset** |
| **DoOR 2.0** | Münch & Galizia, *Sci Rep* 2016. doi:10.1038/srep21841 | ~70 responding units, 42 source datasets; no totals stated | *D. melanogaster* | Merged consensus response model | R packages, Zenodo 46554/46555. Site warns "IMPORTANT UPDATES ARE MISSING IN THE DATA!" |
| **Pyrfume** | Castro, Mainland et al., *Sci Data* 2024. doi:10.1038/s41597-024-04051-z | Per-archive | Mixed | **Mostly perceptual.** Confirmed receptor archives: `mainland_2015`, `ahmed_2018`. Badge-tagged only: `burton_2022`, `chae_2019`, `jones_2019`, `ma_2012` | **MIT** (repo LICENSE) |

**Dead or unreachable:** OlfactionDB (`molsim.sci.univr.it`, connection refused), ODORactor
(`mdl.shsmu.edu.cn`, no response; cited second-hand as 1,608 ORs / 3,038 odorants / 627
pairs), HORDE (`genome.weizmann.ac.il/horde`, and sequence-only anyway), ORDB/SenseLab.

**UNVERIFIED, behind paywalls or login:** Nara 2011, Trimmer 2019, iOBPdb (an odorant-binding
protein resource, not receptors), BindingDB/Papyrus OR coverage. Note GPCRdb **excluded**
olfactory receptors until its 2025 release (doi:10.1093/nar/gkae1065) added them as
sequences only — so GPCR-ligand dataset audits do not cover ORs by inclusion.

## Prior art that must be cited

| Paper | What it established | Why it binds us |
|---|---|---|
| **Lalis et al. 2024**, *Chem Senses* 49:bjae037. doi:10.1093/chemse/bjae037 | Defines P(m activates r) ≈ B̂m·B̂r from receptor and molecule broadness; scores it at AUROC 0.72 against SVM 0.88, RF 0.74, BiLSTM 0.77, GNN 0.79; concludes models beat it "only by a small margin" | The marginal baseline on M2OR is theirs. **But: no splits anywhere in the paper**, their broadness is estimated on a table containing their test pairs, and the four model numbers come from four different papers with four different test sets |
| **LORAX**, McConachie et al., ICLR 2026. bioRxiv 10.1101/2025.11.04.686628 | Unseen-receptor and unseen-odorant cells with a naive baseline ("predicts the mean of the training set") | Closest prior art, and the fairest reading is that they have three of our four guards -- on the wrong table. **Their two tables do not overlap.** Table 2 (the cold cells, WITH the naive baseline) is **Carey 2010**: *A. gambiae*, 50 receptors x 110 odorants, spike rate, scored by **R-squared**, not AUC. Table 3 (**M2OR**, where they go head to head with MolOR and Hladis) has **no non-learned baseline at all** and the split is **5-fold cross-validation**, scored by AUROC/AveP/MCC. So: baseline yes, cold cells yes, never together on M2OR. Their baseline is also a **global mean** -- one number for every pair -- so it carries no per-entity base rate and cannot detect base-rate exploitation, which is the whole job of a marginal floor. No both-unseen cell; receptors held out by identity, not cluster. **Verified from the PDF (docs/lorax.pdf), 2026-12-04**, correcting an earlier "AUC only under random splits" note here. Two numbers of theirs that help us: unseen-receptor R-squared is **0.060 +/- 0.067** (ProSmith 0.088 +/- 0.169, "perform equivalently", p=1.000), and they write that the task "benefits mainly from LORAX's improved chemical representations, while the original protein representations are already sufficient" -- LoRA on the protein model made it worse. Hold back for Q&A only: their unseen-odorant naive mean of -1.016 is carried by one split at -4.924 (the other four are -0.02 to -0.05), and their own p is 0.069 |
| **Hladiš et al.**, ICLR 2023. openreview q9VherQJd8_ | Cold-receptor and cold-molecule splits for M2OR | Never crosses them; reports **zero** non-learned baselines |
| **MolOR**, Chithrananda, Amores & Yang, *Cell Syst* 2026;17(9):101711. doi:10.1016/j.cels.2026.101711 | The model under test | One subfamily holdout, no trivial baseline |
| **Volkov et al. 2022**, *J Med Chem* 65(11):7946 | Nearest-ligand/nearest-protein baselines match full models; "memorization largely dominates true learning"; diagnoses training-matrix density | The marginal-ceiling idea, four years earlier, in protein-ligand binding |
| **AI-Bind**, Chatterjee et al., *Nat Commun* 2023;14:1989. doi:10.1038/s41467-023-37572-z | Models exploit bipartite network topology, not node features | The mechanism |
| **Park & Marcotte 2012**, *Nat Methods* 9:1134; **Pahikkala et al. 2014/15**, *Brief Bioinform* 16:325. doi:10.1093/bib/bbu010 | The four-cell split grid (C1-C3 / S1-S4) | The grid is not ours |
| **Cichońska et al. 2021**, *Nat Commun* 12:3307 (IDG-DREAM) | Ceiling from experimental replicates, for compound-kinase pairs on unseen pairs, plus a baseline floor | The floor-and-ceiling pairing, in receptor-ligand prediction |
| **Keller et al. 2017**, *Science* 355:820 | Olfaction's ceiling from test-retest reliability; slope 0.80 ± 0.02 where 1.0 is optimal | Ceiling in our own field. Their floor is chance (AUC 0.5), **not** a marginal — that difference is ours |
| **Kampakis & Rovai**, arXiv:2609.12875 | Share-of-achievable reporting against a split-half reliability ceiling, on four Pyrfume descriptor corpora | Method we can borrow. Perceptual only, no receptor data. Preprint, code not released |
| **ODIEU / CIRANO**, Mascart, Tran, Samoilova, Storan, Liu & Koulakov. bioRxiv, posted 2026-03-05. doi:10.64898/2026.03.04.709650 | Benchmark for free-text odour descriptions over Leffingwell + Arctander + GoodScents (LAG). Scores a model against a **human-to-human ceiling**, not against 1.0: two annotators describing the same molecule agree at BLEU-1 59, CIRANO reaches 46; cosine 0.58 human-human vs 0.51 CIRANO vs 0.25 shuffled | Ceiling present, **floor absent**, and every split is random: 5-fold CV for the SBERT fine-tune, 80/20 molecule holdout for the odour-space mapping, LOOCV over 59 odorants for N2T. No similarity control anywhere, on a corpus where we measure **71.4% of molecules to have a >=0.60 Tanimoto neighbour**. Also names the arm to beat on `gslf`: **DeepNose**, AUC ~0.91 |
| **Seal et al. 2026**, *Nat Commun*. doi:10.1038/s41467-026-68725-5 | A **cell-count baseline** — count nuclei, ignore chemical structure — performs well across widely used small-molecule bioactivity benchmarks, because many of their assays are really reporting cell health. Recommends filtering such assays out *and* shipping the trivial baseline with the benchmark | Our whole argument, in another modality and from a bigger lab. Strongest external support for "a benchmark without a floor measures the confound". **Only the abstract is verified** — the head-to-head table, the splits and the class-balance discussion were not readable in the Article-in-Press mirror. Check the typeset version before quoting any number |
| **GraphNOSE**, arXiv:2609.05694, NeurIPS 2026 | Graph transformer on GS-LF. **All metrics are MACRO AUROC** -- per-descriptor AUROC averaged over labels; the paper says so explicitly and warns that "models often exhibit high micro-averaged ROC scores but suffer from low macro-averaged ROC". Table 3, held-out test: GraphNOSE **89.02-89.15**, OpenPOM **87.14 +/- 0.57**, best linear baseline LR+MACCS **84.76**, worst LR+TopTorsion 80.82. Separately, ~84% on their physico-chemical out-of-distribution split | Closest thing to a cold split on `gslf`, so internal issue 89 must cite it. The split is by property extremity, not structural similarity, and every "baseline" is a trained *model* -- none is chemistry-free. We measured the actual floor on their own curated file: **0.587 macro AUROC** from a per-molecule hit rate. Their models clear it by 0.26-0.30, so the perceptual literature is measuring real chemistry -- unlike the receptor track |
| **Roth 2026**, arXiv:2604.04199 | Leakage landscape over 2,047 binary benchmark datasets. Seed cherry-picking inflates AUC by **+0.045 in 92% of datasets**; holdout peeking +0.040; "screen selection" +0.013; duplicated rows up to +0.07 | Names our own exposure. The 14 hardcoded molOR clusters are a screen selection, and the fix is the 42 retrains. Tabular ML, not chemistry: it does **not** cover near-duplicate analogue leakage or bipartite/interaction data, so it supports the mechanism, not our setting |
| **DataSAIL**, Joeres, Blumenthal & Kalinina, *Nat Commun* 2025;16:3337. doi:10.1038/s41467-025-58606-8 | Leakage-reduced splitting as an NP-hard optimisation, handles interaction data | The principled alternative to our simpler single-linkage guarantee |

## Correction, 2026-11-19 -- three GraphNOSE figures were wrong

The GraphNOSE row above previously read "84.3% AUROC vs OpenPOM 80.84%, best linear
baseline MACCS + logistic regression 78.46%". **All three numbers were wrong.** They
were taken from a search summary rather than the paper, and the out-of-distribution
figure from the abstract was merged with the in-distribution baselines table.

| Previously written | Actual (Table 3, macro AUROC) |
|---|---|
| GraphNOSE 84.3 | **89.02** (lin) / **89.15** (trans) |
| OpenPOM 80.84 | **87.14 +/- 0.57** |
| LR + MACCS 78.46 | **84.76** |

`80.84` is close to `LR (TopTorsion) 80.82`, so the likely cause is reading across rows.
These wrong figures were published in commit 752bc6201 and pushed to the public
`dognosis/oodOR` repo. Do not reuse them.

## How near-duplicate are these molecule sets, measured

Every random molecule split in the papers above is a claim that the molecules are
independent. They are not. Measured here with Morgan r=2, 2048 bits, Tanimoto, each
molecule against every other in its own set (`olfbench/nn_tanimoto.py`, 2026-11-10):

| Set | Molecules | Median NN Tanimoto | >= 0.60 neighbour | >= 0.95 neighbour | Single-linkage clusters @0.60 |
|---|---|---|---|---|---|
| GoodScents + Leffingwell (`gslf`) | 5,862 | 0.714 | **71.4%** | 32.7% | 2,282 (38.9% of the count) |
| M2OR (`m2or`) | 596 | 0.643 | **55.7%** | 30.9% | 344 (57.7% of the count) |

Read it as: hold out a random 20% of `gslf` molecules and roughly seven in ten of them
have a >=0.60 analogue sitting in train. The p90 of the nearest-neighbour distribution
is 1.000 in **both** sets — about a third of each corpus has a fingerprint-identical
partner, which for M2OR is largely stereoisomers and tautomers collapsing under an
achiral fingerprint: ECFP4 as used here does not distinguish them.

**Two honest caveats, both against us.**

1. Single linkage **chains** on `gslf`: the largest cluster is 1,828 molecules, 31% of
   the set. Our 60% single-linkage rule gives a clean cross-fold guarantee on M2OR
   (largest cluster 38) but would produce one giant component on `gslf`. The fold rule
   decided in BENCHMARK_DESIGN.md is therefore **not portable to `gslf` as written**;
   internal issue 89 has to settle this before any perceptual cell is reported. DataSAIL is the
   principled answer.
2. A fingerprint-identical pair is not necessarily a leak — it may be the same compound
   entered twice under different names. That is a data-quality problem rather than a
   splitting one, and we have not separated the two.

## What cutoff would fix the chaining on `gslf`, measured

Caveat 1 says the 0.60 rule does not port. This says what would. One similarity matrix
per axis, cut at four thresholds, single linkage throughout
(`olfbench/cutoff_sweep.py`, recomputed 2026-11-26):

```
python -m olfbench.cutoff_sweep --dataset gslf
python -m olfbench.cutoff_sweep --dataset m2or
```

| cutoff | `gslf` clusters | largest | % of set | singletons |
|---|---|---|---|---|
| 0.60 | 2,282 | 1,828 | **31.2%** | 1,679 |
| 0.65 | 2,985 | 711 | 12.1% | 2,281 |
| **0.70** | 3,553 | **239** | **4.1%** | 2,813 |
| 0.80 | 4,187 | 75 | 1.3% | 3,487 |

M2OR on the same axis, for the comparison the rule was originally chosen against:

| cutoff | `m2or` clusters | largest | % of set | singletons |
|---|---|---|---|---|
| **0.60** | 344 | **38** | **6.4%** | 264 |
| 0.65 | 385 | 19 | 3.2% | 309 |
| 0.70 | 405 | 19 | 3.2% | 340 |
| 0.80 | 435 | 13 | 2.2% | 370 |

**`gslf` at 0.70 is structurally milder than M2OR at 0.60** — 4.1% against 6.4% — so
0.70 is the defensible cutoff for this dataset, and the recommendation is a little
more conservative than it needs to be. That is the right direction to err in.

Raising the cutoff weakens the guarantee each fold states: at 0.70, two molecules in
different folds may be 69% similar. The trade is explicit and belongs in the text of
any paper that uses the perceptual cells, not in a footnote.

### Correction, 2026-11-26 — two rows of this table were wrong

An earlier version of this sweep lived only in the `oodOR` README, where it had been
written by hand with no script behind it. Recomputing it moved two rows:

| cutoff | was | now |
|---|---|---|
| 0.65 | 2,974 clusters, largest 732 (12.5%) | **2,985 clusters, largest 711 (12.1%)** |
| 0.70 | 3,514 clusters, largest 300 (5.1%) | **3,553 clusters, largest 239 (4.1%)** |

The 0.60 and 0.80 rows reproduce exactly, and 0.60 agrees with `n_clusters_total` in
every committed molecule-cold result CSV, so this is a transcription fault in the two
middle rows rather than a different dataset build. The conclusion does not change —
0.70 remains the answer, by a slightly wider margin. Do not reuse the old figures.

## Receptors mapped to disease volatiles — already done, and by whom

This refutes any claim that nobody has connected ORs to diagnostic chemistry.

- **Lim et al. 2014**, *Adv Healthc Mater* 3(3):360-366. doi:10.1002/adhm.201300174. Screened a
  human OR library for one responding to heptanal (a lung-cancer biomarker), expressed it in
  HEK-293, built nanovesicle carbon-nanotube sensors, detected heptanal at 1e-14 M, and
  **distinguished lung-cancer patient blood from healthy blood in untreated plasma**.
- **Cho, Ko & Park 2021**, *Biotechnol Bioprocess Eng* 26(1):55-62. doi:10.1007/s12257-020-0132-4.
  SPME-GC/MS of a lung-cancer cell line vs control, then a human OR library screen identifying
  hOR4D11P for 2-ethyl-1-hexanol.
- **Li, Feng & Ge 2025**, *Chem Bio Eng* 2(10):576-592. doi:10.1021/cbe.5c00042. Review tabulating
  **canine ORs** in a nanovesicle transistor detecting hexanal at 1 fM, framed as lung cancer in
  blood. Track down the primary source before citing this one.
- **Chung et al. 2022**, "Odorant receptors in cancer", *BMB Rep* 55(2):72-80.

**What still holds:** these are one-receptor, one-analyte, hardware-first. No dataset and no
computational screen covers disease VOCs across the OR repertoire. Our own measurement
(`molOR/runs/receptor_chemistry_coverage.csv`): only **14%** of deorphanised human receptors
have ever been tested against a cancer volatile, and for the median receptor the nearest
cancer volatile sits at **0.33 Tanimoto**. Against the general exhalome the picture reverses —
92% have been tested on an exact match — so always say "cancer volatiles", never "breath".
