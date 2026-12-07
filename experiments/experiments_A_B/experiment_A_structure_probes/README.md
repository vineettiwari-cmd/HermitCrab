# Experiment A: does distillation put structure into the student?

**Question.** The `full` run retrieves the right ALIGNN structure 77 % of the time (top-1 of 11,731). Composition alone could explain that, because the teacher embedding also encodes which elements are present. This experiment separates the two explanations.

**What it does**
1. Takes the same lowest-`e_above_hull` structure step 1 used for every composition. It computes labels from the structure alone with pymatgen: crystal system, space group (top 15 + other), log2 Z, volume per atom, and mean coordination number. It also computes two composition-only controls: number of elements and mean electronegativity.
2. Fits linear and kNN probes on train compositions and scores them on test compositions. It does this for each of these:
   - the raw element fractions
   - stage A
   - every run you list
   - the teacher embedding, as the ceiling
3. Computes 95 % paired-bootstrap CIs for each run minus stage A.
4. **Fair retrieval control.** It trains identical fresh contrastive heads for every representation and then measures retrieval on test. If raw element fractions retrieve as well as the distilled student, retrieval is measuring composition identity.

**Where to put it**
```
~/material_discovery_gnn/experiments/experiment_A_structure_probes/   (this folder)
~/material_discovery_gnn/scripts/step2_align_crabnet_to_alignn.py      (the v3 you already have)
```
It reads the same paths as step 2: the stage-A checkpoint, the teacher packs, `data/splits/teacher_{train,test}.csv` and `models/alignment/<run>/best.pt`.

**Run**
```bash
pip install pymatgen scikit-learn tabulate      # tabulate is optional
cd ~/material_discovery_gnn/experiments/experiment_A_structure_probes
bash run.sh                                     # runs: label_s42 pred_latent_t1pred_s42 full_t1pred_s42
# or: RUNS="label_s42 full_t1pred_s42" WORKERS=12 bash run.sh
```
Results go to `~/material_discovery_gnn/results/structure_probes/SUMMARY.md`, along with CSVs and a JSON file.

**Cost.** Symmetry labels for about 20k train and about 12k test structures take roughly 5–15 min with 8 workers. They are cached in `structure_labels_*.csv`, so a rerun skips that step. `--max_train` sets the train cap. Probes and retrieval heads take a few minutes on the GPU.

**How to read it**
- **SUPPORTED:** at least two structural labels improve significantly over stage A, and by more than the `label_s42` fine-tune control, while the composition controls stay flat (change below 0.02). In that case the paper's claim can be "contrastive alignment injects structural information".
- **PARTIAL or NOT SUPPORTED:** report retrieval as cross-modal alignment only, not as structure transfer.
- The fresh-head retrieval table is the fair comparison. The 77 % figure from the run itself uses heads that were trained jointly with the encoder.

**Synthetic test (already run).** See `SYNTHETIC_TEST_RESULT.md`. The test used a small fake project with a known answer: structure prototype partly random within a chemistry family.
- Teacher z reaches 1.00 crystal-system accuracy, which confirms the polymorph choice matches step 1.
- Element fractions reach 0.60. Structure really goes beyond composition here, so the probes can measure it.
- The tiny synthetic run gave PARTIAL. Element fractions retrieved better than any student (0.83 vs 0.72), which is exactly the confound this experiment is designed to expose.
