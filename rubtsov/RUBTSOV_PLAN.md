# Dealing with Rubtsov et al.: which way to go and what to do

Paper: Rubtsov, Kuratov, Dudakov & Korolev, *Enhancing composition-based materials property prediction by
cross-modal knowledge transfer*, arXiv 2511.03371. Code, data split and model are public (MIT licence):
github.com/korolewadim/multimat-modernbert and huggingface.co/korolewadim/multimat-modernbert.

## 1. What their "15 %" actually is

| Their claim | Reference model | Numbers (MAE, eV) | What it means for us |
|---|---|---|---|
| −15.2 % average over 4 SNUMAT band-gap tasks | **MatBERT** (a text model) | SNUMAT HSE: 0.553 → **0.434** | Measured against a weak text baseline, not against CrabNet or Roost |
| Matbench experimental band gap | **CrabNet** | 0.338 → 0.312 (−7.7 %) | Against CrabNet itself the gain is about half |
| Matbench MP band gap | Finder | 0.231 vs 0.253 | Their model is **worse** here |

Their method (imKT) is a ModernBERT language model. It reads a composition as text ("Li 1 Ba 1 B 3 S 6",
elements sorted by electronegativity). It is pre-trained in two steps: first masked-token prediction, then
regression onto embeddings of MultiMat, a crystal-structure model trained on structure, density of states,
charge density and text. Finally it is fine-tuned per task: L1 loss, lr 3e-5, 30 epochs, batch 64, best
epoch on validation loss.

Our current number is **−4.2 % on Tier 3, measured against our own CrabNet without a teacher**. Their −15 %
is measured against MatBERT. The two percentages are not comparable, and a reviewer will see that at once.
So "beating 15 %" only means something on **the same rows with the same reference model**. That is what
these scripts do.

## 2. The two ways, and why we do both

**Way A: their model on our data.** Fine-tune their released imKT model on our Tier-3 (HSE / TBmBJ) and
Tier-2 rows, with our exact train/val/test split. Then compare it row by row with our distilled student.
- This answers: *is our distilled CrabNet better than the best published cross-modal composition model, on
  the task the paper is about (multi-fidelity, high-fidelity gaps)?*
- It is cheap: about 11.6k Tier-3 rows, a few minutes per run.
- Weakness: it is our benchmark, and a sceptic can say we tuned on it.

**Way B: our model on their benchmark.** Fine-tune our student (stage A, the control and the distilled
model) on **their** SNUMAT-HSE split, which is in their repo. Optionally also Matbench `expt_gap` with the
official 5-fold CV. Compare with their published 0.434 and with our own rerun of their recipe.
- This answers: *on a published benchmark, chosen by them, how does our method compare?* This is the number
  reviewers trust.
- Weakness: **leakage**. Our training data very likely contains SNUMAT HSE values for many of the same
  compositions as their test set. `prepare` flags every test row whose composition appears in our
  train/val data, and every table is reported on the full test set **and** on the leak-free subset.

**Decision: do both, and use Way B as the headline.**
1. Way B on the leak-free subset is the only comparison a reviewer cannot argue with, because it uses their
   split, their numbers and no shared labels.
2. Way A supports the paper's own story (multi-fidelity distillation on Tier 3).
3. Step 1 (reproducing their number) has to pass first. If our rerun of their recipe is not close to 0.434,
   every later comparison is in doubt.

## 3. What to do, step by step

`run_rubtsov.sh` does steps 1–5 in order. Each can also be run on its own (`STEPS="2" bash …`).

**Step 0. Environment for the text models (once, about 10 min).** ModernBERT needs a recent `transformers`.
Your torch 2.1 env may not have it, so use a separate env:
```bash
conda create -n rubtsov python=3.11 -y
conda activate rubtsov
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install "transformers>=4.48" accelerate pandas scikit-learn
conda activate alignn_train          # back to the main env for everything else
```

**Step 1. Get their code and build the benchmarks (alignn_train, about 5 min).**
```bash
cd ~/material_discovery_gnn/scripts
git clone https://github.com/korolewadim/multimat-modernbert ~/multimat-modernbert
python3 ../rubtsov/rubtsov_benchmark.py prepare --repo ~/multimat-modernbert
```
Read the leakage lines it prints. For example, `snumat_hse/test: 1,038 rows | in our train: 63% | leak-free: 384`
would mean only the leak-free rows are a fair Way-B test.

**Step 2. Reproduce their number (gate).** Fine-tune their model on their split, 3 seeds:
```bash
conda activate rubtsov
python3 ../rubtsov/rubtsov_benchmark.py text --bench snumat_hse --seed 42      # also 43, 44
python3 ../rubtsov/rubtsov_benchmark.py text --bench snumat_hse --model m3rg-iitd/matscibert --seed 42
```
- **Pass:** mean test MAE between about 0.41 and 0.46 (published 0.434 ± 0.003). Continue.
- **Fail:** stop. Check the transformers version and the model download, and run in fp32 (the default).

**Step 3. Way A (rubtsov env, about 30 min).** `text --bench ours_t3` and `--bench ours_t2`, 3 seeds.

**Step 4. Way B (alignn_train, about 30–60 min).**
```bash
python3 ../rubtsov/rubtsov_benchmark.py student --bench snumat_hse --init stageA         --seed 42
python3 ../rubtsov/rubtsov_benchmark.py student --bench snumat_hse --init final_ctrl_s42 --seed 42
python3 ../rubtsov/rubtsov_benchmark.py student --bench snumat_hse --init final_best_s42 --seed 42
```
`--init` chooses the starting weights. stageA is CrabNet before distillation. final_ctrl is the no-teacher
control from `run_tuning.sh`. final_best is our distilled model. Each one fine-tunes the Tier-3 head and
the encoder on their train split, with L1 loss (theirs), and picks the epoch with the best val MAE.
Comparing final_ctrl with final_best isolates the effect of distillation on their benchmark.

**Step 5. Report.** `python3 ../rubtsov/rubtsov_benchmark.py report` writes `models/rubtsov/RUBTSOV_REPORT.md`.
It has one table per benchmark, with mean ± sd over seeds and a paired Δ with 95 % CI against imKT.

## 4. How to read the outcome, and what goes in the paper

| Outcome | What we write |
|---|---|
| final_best beats imKT on SNUMAT leak-free **and** on ours_t3, CI excludes 0 | Headline: "outperforms the state-of-the-art cross-modal composition model (Rubtsov et al.) by X % on their own benchmark". Way A as support |
| final_best beats final_ctrl but not imKT | Honest framing: distillation from a structure GNN is a cheap, complementary route (CrabNet, ~10 min of fine-tuning, no 150M-parameter language model, no MultiMat pre-training). Report the efficiency numbers: parameters, training time, inference speed |
| imKT beats us on SNUMAT but we win on ours_t3 | The gain comes from multi-fidelity: imKT has no fidelity awareness. Present it as the paper's point |
| imKT wins everywhere | Their transfer is stronger. Our contribution becomes the analysis (teacher must be fidelity-aware; when distillation helps). Possible future work: distil from **both** (imKT as a third modality) |

**How to quote percentages fairly.** Always state the reference model next to the percentage. Give two
numbers:
- **vs the strongest baseline on the same rows** (normally imKT itself). This is the number that counts.
- **vs MatBERT**, only to put our result on their own scale. On SNUMAT HSE, beating their "15 %" in their
  own sense means MAE ≤ 0.47 eV vs MatBERT's 0.553. That is a weaker claim, and we should say so.

## 5. Caveats to state in the paper

- **Leakage, Way B.** Report the leak-free subset. Even better for the final version: retrain stage A and
  step 2 with SNUMAT-test compositions removed from our training data. That costs about one stage-A run
  plus one step-2 run; the teacher can stay, because it only sees our train split.
- **Their pre-training, Way A.** MultiMat was trained on Materials Project structures and densities of
  states, which carry GGA band-gap information. Some of our test compositions are likely among them. This
  favours imKT, not us, so a win for us is conservative.
- **Compositions our student cannot read.** These have more than 9 elements or an unknown element. They get
  the train median; `student` prints how many there are. Say so if it is more than ~1 %.
- **Seeds.** 3 seeds everywhere. Paired bootstrap on identical rows. Test is read once.
