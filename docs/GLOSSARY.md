# Glossary

> **Category: reference.** Short definitions, one per term. Longer explanations
> get their own document — see [`README.md`](README.md).

Terms you need before working on each stage, in pipeline order. Each entry is
what the term means *here*, not the textbook definition.

See [`NAMING.md`](NAMING.md) for how files and folders are named.

---

## 0. Receptor biology — needed everywhere

**OR (olfactory receptor)** — the protein an odorant binds. Humans have ~400
working ones, dogs ~800. Each is a single protein chain.

**GPCR (G-protein-coupled receptor)** — the family ORs belong to. One chain that
threads through the cell membrane **seven times**. ORs are "class A" GPCRs, the
largest class.

**TM1–TM7** — the seven membrane-crossing helices of that one chain. They are
*segments of a single protein*, not seven separate chains. TM3, TM5 and TM6 line
the odorant pocket.

**ECL / ICL** — extracellular / intracellular loops, connecting the TMs on the
outside and inside of the cell.

**Orthosteric pocket** — the cavity near the **extracellular** end of the bundle
where the odorant binds. This is what we dock into.

**G protein** — the signalling partner that docks onto the **intracellular**
end, ~30 Å away on the opposite side of the membrane. It is a trimer: Gα, Gβ,
Gγ. ORs use **Gαolf**. When an odorant binds, the receptor changes shape, the G
protein binds, and the signal fires.

**Active vs inactive state** — two shapes of the same receptor. On activation
the intracellular end of **TM6 swings outward by roughly 10 Å**, opening the
G-protein site. The active state is unstable on its own, so experimental
structures trap it by solving the receptor *bound to* a G protein.

**mini-Gs** — an engineered, shortened Gαs used to trap active states for
structure determination. Present in PDB 8F76; absent from all our models.

**Allosteric coupling** — the pocket and the G-protein site are ~30 Å apart but
not independent; changing one shifts the other. This is why an inactive-state
model's pocket is not *identical* to an active-state pocket, only close.

---

## 1. Sequences

**FASTA** — plain-text sequence format. One `>` header line, then the residues
as single letters.

**Accession** — a database ID for one sequence. NCBI protein accessions look
like `XP_038488170` or `NP_110401`.

**GeneID** — NCBI's numeric ID for the *gene*, distinct from the protein
accession.

**UniProt ID** — another sequence database's ID, e.g. `Q9H255` = human OR51E2.

**MSA (multiple sequence alignment)** — many related sequences stacked up so
equivalent positions line up in columns. Structure predictors read an MSA to see
which positions evolution has kept fixed; those are usually structurally
important. Boltz builds one via `--use_msa_server`.

**TM7 check** — our filter (`ncbi_check_tm_s3.py`) confirming a predicted
sequence really has seven transmembrane helices before we spend compute folding
it.

---

## 2. Structure prediction

**Boltz / AlphaFold** — models that predict 3D structure from sequence. We use
**Boltz-2**, which can fold a protein *together with* a small molecule.

**Fold / prediction** — the output structure. It is a **prediction**, never a
measurement. Nothing in `receptor_prep_*` is experimental.

**apo** — receptor folded **alone**, no ligand. All 528 structures in
`receptor_prep_mainland/`.

**holo** — receptor folded **with** a ligand present. Our holo sets are
**co-folds**.

**Co-fold** — protein sequence and ligand SMILES given to Boltz together, so the
predicted pocket forms *around* that ligand. This is a *prediction of* induced
fit, not measured induced fit.

**Induced fit** — the real effect being imitated: a pocket changes shape when a
ligand binds, rather than being a fixed hole.

**CIF / mmCIF** — the structure file format Boltz writes. Holds protein and
ligand in one coordinate frame. `.pdb` is the older, more limited format.

**model_0** — Boltz ranks its outputs; `model_0` is the top-ranked one. We use
only `model_0`.

**pLDDT** — per-residue confidence, 0–1 (or 0–100). >0.9 very confident, <0.5
likely disordered. It is the model's opinion of itself, **not** accuracy.

**ipTM / ligand_iptm** — confidence in the *interface* between two chains, e.g.
how sure Boltz is about where the ligand sits relative to the protein. The
number to check on a co-fold.

**Recycling steps** — how many times the model re-feeds its own output back in
to refine it. We use 6.

---

## 3. Structure preparation

**PDBFixer** — repairs a raw structure: rebuilds missing atoms, adds hydrogens.
Adds ~2,600 hydrogens to a typical OR.

**Protonation** — deciding which atoms carry hydrogens at a given pH. Affects
charge, so it affects docking scores.

**Energy minimisation / relaxation** — nudging atoms downhill in energy to
remove strain. Done with **OpenMM** on GPU. Moves our CA atoms only ~0.1–0.2 Å,
so it does not change the coordinate frame.

**Clash** — two non-bonded atoms closer than physically possible. Counted in
`step1_fixed_clash_report.csv`.

**Ramachandran** — a plot of backbone angles. Real proteins cluster in known
regions; residues outside them signal a broken backbone.
`step4_receptor_validation.py` requires ≥80% favoured.

**PDBQT** — the file format docking engines want. Like a PDB plus partial
charges (`Q`) and rotatable-bond info (`T`). Made with **meeko**.

**Partial charge** — the fractional electric charge on each atom, used to score
electrostatic attraction.

---

## 4. Pocket detection

**P2Rank** — a tool that scans a structure's surface and predicts where ligands
bind. Outputs ranked pockets with scores and centres.

**Pocket rank (`p1`, `p2`, `p3`)** — P2Rank's ordering, best first. Rank 1 is
not guaranteed to be the real site; across our sets ~18% of true sites are rank
2 or 3.

**Centroid** — the average (x, y, z) of a set of atoms; the geometric centre.

**Docking box** — the cube the docking engine searches inside. In the m2or
pilots the box is centred on the **co-folded agonist's centroid**, not on a
P2Rank rank — we already know where the ligand went.

**Druggability** — a score for whether a pocket is the kind of cavity a
drug-like molecule can bind. Low for very small pockets.

---

## 5. Docking

**Docking** — searching for the position, orientation and shape of a ligand
inside a pocket, and scoring it.

**Pose** — one candidate placement of the ligand.

**Affinity score** — predicted binding strength, in kcal/mol. **More negative =
stronger.** A physics-based estimate, not a measurement.

**Vina / Uni-Dock** — the docking engines. Uni-Dock is the GPU version, used for
throughput.

**gnina** — a docking tool that scores poses with a convolutional neural net
instead of a physics function.

**CNNscore / CNNaffinity** — gnina's neural-net outputs. Higher CNNscore = more
confident the pose is real.

**Exhaustiveness** — how hard the search tries. Higher = slower and more
reproducible.

**Rescoring** — keeping poses from one engine and re-scoring them with another,
to check the ranking isn't an artefact of one scoring function.

**Redock** — docking again under changed settings, as a consistency check.

---

## 6. Evaluating results

**Active / inactive** — whether a compound was measured to trigger that receptor
in a real assay. Our ground truth, from M2OR or Mainland.

**EC50** — concentration producing half-maximal response. **Lower = more
potent.** Note it says nothing about molecular *size*.

**AUC / ROC-AUC** — how well a score separates actives from inactives. 1.0 =
perfect, 0.5 = coin flip. The headline metric for the pilots.

**Ligand efficiency (LE)** — affinity divided by heavy-atom count. Corrects for
big molecules scoring well just by being big.

**Heavy atom** — any atom that isn't hydrogen. The standard way to measure
molecular size here.

**Analog bias / similarity baseline** — the trap where a model looks predictive
but is only recognising that a test compound resembles a known active. The
baseline measures how far plain chemical similarity gets you, so real
predictions must beat it.

**Decoy** — a compound assumed inactive, used as a negative. Assumed, not
measured — a source of false negatives.

---

## 7. Comparing structures

Needed for `receptor_prep_m2or/compare_or51e2_cryoem.py`.

**CA (alpha carbon)** — the central backbone carbon of one amino acid, the one
the side chain hangs off. **One CA per residue** — a 302-residue chain has 302
CAs. Tracing CAs gives the backbone path and ignores side chains. *CA has
nothing to do with chains or TM helices.*

**Side chain** — the part of a residue that isn't backbone; what actually
contacts the ligand and what differs between residue types.

**Superposition** — rotating and translating one structure onto another so they
overlap as well as possible. You must superimpose before any distance
comparison; raw coordinates from two files are in unrelated frames.

**Kabsch / least-squares fit** — the standard superposition. Minimises the
**sum of squared** distances over the atoms you give it.

**RMSD (root-mean-square deviation)** — after superposition, the typical
distance between paired atoms, in Å. Lower = more similar. Because distances are
**squared**, RMSD is dominated by the worst-fitting regions: one displaced helix
can push a 1.5 Å RMSD to 4 Å while 90% of the structure is near-perfect. RMSD is
also not length-normalised, so 2 Å means different things for a 50- and a
500-residue protein.

**CA RMSD** — RMSD computed over CA atoms only. This is what "global RMSD"
usually means by default in structural biology. An **all-atom RMSD** includes
side chains and is always larger and noisier.

**TM-score** — an alternative to RMSD built to resist outliers. Each residue
pair contributes `1 / (1 + (d/d0)²)`, between 0 and 1, so a badly-placed region
contributes ~0 instead of exploding the score. Normalised by length, giving a
dimensionless 0–1 number with fixed meaning: **>0.5 = same fold, <0.17 =
unrelated**.

**d0** — the length-dependent distance scale inside the TM-score formula,
`1.24·(L−15)^(1/3) − 1.8`. It is what makes scores comparable across proteins of
different sizes.

**TM-align** — the standard tool. It *searches* for the superposition that
**maximises** the TM-score, iteratively dropping poorly-fitting regions from the
fit.

**Lower bound** — a value the true answer is guaranteed to be at least as large
as. Our script does one least-squares fit rather than searching for the
maximising one, so its TM-score can only be **too low, never too high**. Safe
for ranking our own models against each other; not comparable to published
TM-align numbers.

**Sequence alignment (for structures)** — matching up equivalent residues in two
structures before comparing them, needed because residue numbering differs
between files and experimental structures have unresolved gaps.

**Resolution** — how much detail an experimental structure actually resolves, in
Å. **Lower is better.** 8F76 is 3.1 Å: backbone reliable, side-chain rotamers
partly inferred, small ligands placed into limited density.

**FSC 0.143** — the cutoff criterion by which a cryo-EM resolution is quoted.
Just says how the number was defined.

**B-factor** — per-atom uncertainty in a deposited structure. Higher = less
certain. A **single uniform B-factor across a whole ligand** means it was placed
as a rigid group rather than refined atom by atom — a sign the density was weak.

**Noise floor** — the smallest difference worth interpreting, set by the
reference's own uncertainty. At 3.1 Å with a rigidly-placed 5-atom ligand,
sub-Å differences are ties, not results.

---

## 8. Repo mechanics

**Stub** — a small markdown file standing in for bulky data kept on Drive.
Records hash, size and shape so the real file can be identified.

**Pilot** — a numbered attempt at a method (`pilot_v1`, `pilot_v2`). Never
edited in place; a changed method means a new pilot.

**Manifest** — a CSV recording what went into a run, one row per item.
`holo_manifest.csv` records which agonist was co-folded into which receptor.

**Circularity** — scoring a ligand against a structure that was built around
that same ligand. Not a prediction. `holo_manifest.csv` records `agonist_cid`
precisely so that compound can be excluded when scoring.
