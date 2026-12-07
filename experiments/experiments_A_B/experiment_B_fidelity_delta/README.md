# Experiment B: is a fidelity-aware teacher (Δ heads) worth building?

**Question.** L_pred can add accuracy on Tier 2/3 only if a fidelity-corrected teacher is better than the student on those tiers. The raw teacher is tier-blind, so its outputs are mostly GGA-level. This checks that cheaply, before any change to ALIGNN or step 2.

**What it does.** For each tier separately, it fits these corrections:
- **bias:** adds a constant offset to the teacher prediction.
- **linear:** a·pred + b.
- **Δ-ridge:** pred + ridge([pred, z_T]).
- **Δ-MLP:** pred + MLP([pred, z_T]), used only when there are at least 500 fit rows.

It also fits two combinations with the student:
- **blend:** a weighted average of the student and the best corrected teacher, with the weight tuned.
- **stack:** ridge([student, teacher, z_T]).

The corrections are fitted on **validation** rows, where both models are out-of-sample. Choices are made with 5-fold CV inside val. Test is used once, on the test rows that have a teacher structure, with 95 % paired-bootstrap CIs against the student.

Student predictions are recomputed from `best.pt`. They are checked to match the run's `test_predictions.csv` to within 1e-3 eV, and the script stops if they don't.

**Where to put it**
```
~/material_discovery_gnn/experiments/experiment_B_fidelity_delta/   (this folder)
```
It needs `models/alignment/<run>/best.pt` and the step-1 teacher packs. It has no structure parsing and takes about 1–5 min.

**Run**
```bash
cd ~/material_discovery_gnn/experiments/experiment_B_fidelity_delta
bash run.sh                         # run = full_t1pred_s42
RUN=label_s42 bash run.sh           # same check against the no-teacher control
SAVE_PACKS=1 bash run.sh            # also writes teacher_pred_by_tier packs (only if the verdict says build)
```
Results go to `~/material_discovery_gnn/results/fidelity_delta/<run>/SUMMARY.md`, along with `tier_comparison.csv` and `verdict.json`.

**Decision rule** (Tier 2 or Tier 3). Δ heads are WORTH BUILDING if either:
- the best corrected teacher beats the student by at least 0.03 eV with a CI that excludes 0, or
- the blend or stack improves the student by at least 0.02 eV with a CI that excludes 0.

Otherwise, do not build them. A fidelity-aware L_pred cannot add accuracy, so the effort goes to Experiment A.

If a tier has fewer than 150 val rows with a teacher, that tier is fitted on train and flagged in the output. The teacher has seen those train compositions, so those numbers are optimistic.

**Synthetic tests (already run)**
- **Positive case.** Tier 3 = 1.3·GGA + 0.6 in the fake data. The raw teacher is biased by −1.23 eV on Tier 3. The script picked the *linear* correction, which is the true form, and cut Tier-3 MAE from 1.23 to 0.22 eV. Verdict: build. See `SYNTHETIC_TEST_RESULT.md`.
- **Negative control.** The teacher predictions and embeddings were replaced with random noise. Every tier came out "not worth it" and the blend weight went to the student, which is correct.
