<div align="center">

# 🐚 HermitCrab

**Fidelity-aware distillation of crystal-structure knowledge into a composition-only transformer for multi-fidelity band-gap prediction**

[![Data & models DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24919779.svg)](https://doi.org/10.5281/zenodo.24919779)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Vineet Tiwari · Aditya Srivastava · Manish Kumar
School of Electronics Engineering, Vellore Institute of Technology, Vellore, India

</div>

---
<img width="800" height="450" alt="HermitCrab_highlight" src="https://github.com/user-attachments/assets/f4ce4cc7-613d-463b-aa4a-46220c432ea2" />

▶ Full 80-second narrated teaser:

https://github.com/user-attachments/assets/d59ba432-712e-4d1d-a469-ac974525b51b



## The idea in one paragraph

A hermit crab does not grow its own shell. It borrows one and carries it everywhere. **HermitCrab**
does the same with crystal structure. Structure-based graph networks such as ALIGNN predict band gaps
well, but they need a relaxed crystal structure, which a new material usually doesn't have yet.
Composition-only models such as CrabNet need only the formula, but they cannot see structure.
HermitCrab is a composition-only transformer that **borrows structural knowledge from an ALIGNN
teacher during training**. At prediction time it needs nothing but the chemical formula, and it
predicts band gaps at three levels of theory (fidelity tiers).

<div align="center">

| | Needs a structure? | Sees structural information? | Multi-fidelity? |
|---|:---:|:---:|:---:|
| ALIGNN (teacher) | ✅ yes | ✅ yes | ✅ yes |
| CrabNet | ❌ no | ❌ no | ❌ no |
| **HermitCrab** | ❌ **no** | ✅ **yes, learned from the teacher** | ✅ **yes** |

</div>

## How it works

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        direction TB
        S1["Structures + band gaps<br/>MP · JARVIS-DFT · C2DB<br/>SNUMAT · halide perovskites"]
        S2["Formulas + band gaps<br/>all of the above + OQMD"]
    end
    subgraph TEACH["2 · Teacher"]
        T["Fidelity-aware ALIGNN<br/>crystal graph → band gap<br/>per tier + structure embeddings"]
    end
    subgraph STU["3 · Student"]
        A["Stage A: pretrain<br/>composition transformer<br/>(multi-task, 3 tiers)"]
        B["Stage B: distil<br/>align student latents<br/>to teacher embeddings"]
    end
    P["🐚 HermitCrab<br/>formula in →<br/>band gap per tier out"]
    S1 --> T
    S2 --> A
    T --> B
    A --> B --> P
```

1. **Data.** Band gaps from six databases are put on three fidelity tiers:
   **Tier 1** GGA/PBE/optB88vdW, **Tier 2** TBmBJ, **Tier 3** HSE06 and G0W0.
2. **Teacher.** A fidelity-aware ALIGNN (4 ALIGNN + 4 GCN layers, hidden size 256, 8 Å cutoff,
   12 neighbours, 4.27 M parameters) learns band gaps from crystal structures, with a delta head
   per tier.
3. **Student, stage A.** A CrabNet-style transformer (4 layers, 4 heads, width 256, 2.43 M
   parameters) is pretrained on ~600 k composition-level records across all tiers.
4. **Student, stage B (distillation).** For compositions that have a structure, the student's latent
   representation is pulled towards the teacher's structure embedding (latent alignment, weight 1.0)
   and made to tell compositions apart in the same way the teacher does (contrastive loss,
   weight 0.5). There is no prediction-matching term, so the student learns *how the teacher
   represents structure*, not just its outputs.
5. **Checkpoint selection** uses a guarded validation score: macro-averaged tier MAE plus a penalty
   if accuracy drifts on compositions that have no structure.

Every result is checked against a **control**: the same student, with the same data and training,
but without distillation. Gains are reported over three seeds with paired bootstrap tests.

## Results at a glance

**Matbench `expt_gap`** (experimental band gaps, official 5-fold splits, MAE in eV):

| Model | All 4,604 test compounds | 1,275 compounds unseen in our data |
|---|:---:|:---:|
| XStack | 0.2773 | 0.3069 |
| **HermitCrab (3-seed ensemble)** | **0.2858** | **0.3247** |
| Darwin | 0.2865 | 0.3243 |
| HermitCrab (single model, mean of 3 seeds) | 0.2889 | 0.3289 |
| HermitCrab control (no distillation, ensemble) | 0.3127 | 0.3463 |
| TabPFN_HYD_Universal_FT | 0.3171 | 0.3189 |
| Ax/SAASBO CrabNet v1.2.7 | 0.3310 | 0.3551 |
| CrabNet | 0.3463 | 0.3615 |

- On the official metric, HermitCrab would place **second**, statistically tied with Darwin.
- **Distillation helps in both views**: about 8.6 % lower error than the identical control on all
  compounds, and about 6 % lower on unseen ones.
- It is the **best CrabNet-family model** in both views.

> **Overlap disclosure.** HermitCrab is pretrained on DFT band gaps, never experimental ones. Even so,
> 72 % of the Matbench test compositions also appear in our DFT data. The right-hand column scores
> every entry, from its own published predictions, on the 1,275 compositions that never appear in
> our data. `matbench/compare_leakfree.py` reproduces this table.

Full results on our multi-fidelity benchmark, including the ablations, the distillation baselines
(KD, FitNets, CRD), the structure probes and the tuning runs, are in the paper. Every trained model
behind them is in the Zenodo record.

## Quick start

### 1 · Get the code and environment

```bash
git clone https://github.com/vineettiwari-cmd/HermitCrab.git
cd HermitCrab
conda env create -f environment.yml      # creates the "alignn_train" environment
conda activate alignn_train
```

### 2 · Get the data and trained models (≈ 6 GB)

All datasets, checkpoints and predictions are on Zenodo:
**[doi.org/10.5281/zenodo.24919779](https://doi.org/10.5281/zenodo.24919779)**.
`setup_data.py` downloads them (or uses files you downloaded yourself), checks them against
`MANIFEST.csv` and puts them where the scripts expect them:

```bash
python setup_data.py --download                      # download everything and set it up
python setup_data.py --from ~/Downloads/zenodo_files  # or: use files you already downloaded
python setup_data.py --download --only data_teacher.zip models_distilled_final.zip   # just a part
```

It only writes inside `data/`, `models/` and `logs/` in this folder, and it never overwrites
existing files unless you add `--overwrite`.

<details>
<summary><b>What each Zenodo file contains</b></summary>

| File | Contents | Goes to |
|---|---|---|
| `data_teacher.zip` | Unified tiered teacher dataset: 305,114 records on 268,221 unique structures | `data/teacher/` |
| `data_student.zip` | Composition-level student dataset: 599,559 records | `data/composition/` |
| `data_splits.zip` | Train/val/test splits (80/10/10 by composition) and split audits | `data/splits/` |
| `data_logs.zip` | Training logs of every run | `logs/` |
| `models_teacher_final.zip` | Final fidelity-aware ALIGNN teacher | `models/alignn_teacher_fidelity/` |
| `models_teacher_final_embeddings.zip` | Its structure embeddings (train/val/test) | `models/alignment/teacher_embeddings_alignn_fidelity/` |
| `models_teacher_old.zip`, `models_teacher_old_embeddings.zip` | Earlier teacher, used in the teacher ablation | `models/alignn_teacher/`, `models/alignment/teacher_embeddings/` |
| `models_student_stageA.zip` | Stage-A pretrained student | `models/crabnet_student/` |
| `models_distilled_final.zip` | **Final HermitCrab** (`final_best_s42/43/44`) and controls (`final_ctrl_s*`) | `models/alignment/` |
| `models_ablations.zip` | Distillation baselines and ablations (`kdb_*`, `latcon_*`, `label*`, `pred*`, `full*`) | `models/alignment/` |
| `models_tuning.zip` | Hyper-parameter tuning runs (`tune_*`) | `models/alignment/` |
| `models_benchmarks_rubtsov_matbench.zip` | Matbench and external-benchmark predictions | `models/rubtsov/` |
| `models_baselines.zip` | Composition baselines (Magpie + RF/GBM, ElemNet, Roost, AR1-GP, …) | `models/baselines/` |
| `data_DATA_SOURCES.md` | Data attribution and the C2DB notice | `data/DATA_SOURCES.md` |
| `MANIFEST.csv` | SHA-256 checksum of every file | (used by `setup_data.py`) |

</details>

### 3 · Reproduce the paper

With the data from step 2 in place, you can start at any stage. Each script's settings are at the
top of the file.

| Stage | What it does | Run |
|---|---|---|
| **Teacher** | Train the fidelity-aware ALIGNN | `python scripts/train_alignn_teacher_fidelity.py` |
| **Embeddings** | Export teacher structure embeddings | `python scripts/step1_extract_teacher_embeddings_real_final.py` |
| **Stage A** | Pretrain the composition student | `python scripts/train_crabnet_student_final.py` |
| **Tuning** | Grid over the distillation weights | `bash scripts/run_tuning.sh` |
| **Distillation** | Train HermitCrab (one seed) | `bash scripts/run_distillation.sh` |
| **Seeds** | Final model and control, seeds 42–44 | `bash scripts/run_seeds_latcon.sh` |
| **Baselines** | Composition and distillation baselines | `python baselines/run_baselines.py` · `bash baselines/run_distill_baselines.sh` |
| **Probes** | Does the student encode structure? | `bash experiments/experiments_A_B/experiment_A_structure_probes/run.sh` |
| **Fidelity check** | Tier-wise comparison | `bash experiments/experiments_A_B/experiment_B_fidelity_delta/run.sh` |
| **Benchmarks** | Matbench `expt_gap` and external sets | `bash rubtsov/run_rubtsov.sh` |
| **Matbench files** | Check folds, unseen-compound comparison, submission file | `python matbench/matbench_check.py` · `python matbench/compare_leakfree.py --repo <matbench clone>` · `python matbench/make_matbench_submission.py --name HermitCrab` |
| **Figures & tables** | Every figure and table in the paper | `python figures/make_paper_figures.py` |

<details>
<summary><b>Rebuilding the datasets from the original databases</b></summary>

You only need this if you want to regenerate `data/` instead of downloading it.

**Structure-based teacher data** (`data_preparation/`):

1. Collect the sources:
   - Materials Project: `download_raw_materials_project.py`, `combine_raw_materials_project.py`
   - JARVIS-DFT: `download_raw_jarvis.py`, `extract_raw_jarvis_structures.py`
   - C2DB: `C2DB/build_raw_c2db4.py`. C2DB is available from its authors on request; see below.
   - SNUMAT and halide perovskites: `standardize_snumat_halide.py`
2. Clean and standardise: `stage_a_clean.py`, `stage_a_JARVIS_clean.py`, `stage_b_c_standardize.py`
3. Unify into the tiered teacher dataset: `build_unified_teacher_index_3.py`,
   `build_unified_teacher_database_1.py`, `fixing_final_teacher.py`
4. Quality checks: `data_preparation/checks/`

**Composition data, OQMD and splits** (`scripts/`):

1. OQMD: `download_oqmd_entire.py` / `download_oqmd_API.py`, `extract_oqmd.py`,
   `build_oqmd_raw_all.py`, `build_oqmd_raw_complete.py`, `validate_oqmd_raw.py`
2. Merge and canonicalise: `canonicalize_and_build_universe.py`, `merge_student_tiers.py`,
   `final_final_modelling_data.py`
3. Composition-level splits: `split_creation.py` (uses `global_composition_splits.py`)
4. Audits: `audit_*.py`, `final_modelling_data_audit.py`, `final_splits_audit.py`, `dataset_audit.py`

</details>

## Repository layout

```
HermitCrab/
├── data_preparation/     collect, clean and unify the structure-based teacher data
│   ├── C2DB/             C2DB parser
│   └── checks/           data-quality audits
├── scripts/              OQMD, splits, teacher, student, distillation, analysis
├── baselines/            composition-only and distillation baselines
├── experiments/          structure probes (A) and fidelity check (B)
├── rubtsov/              Matbench expt_gap and external benchmarks
├── matbench/             official-fold check, unseen-compound comparison, submission file
├── figures/              all paper figures and tables
├── setup_data.py         downloads and places the Zenodo data and models
├── environment.yml       conda environment
├── CITATION.cff          citation metadata
└── LICENSE               MIT (code)
```

## Data sources and attribution

HermitCrab is built on public band-gap data. Please cite the original databases when you use the data:

| Database | Used for | Reference |
|---|---|---|
| Materials Project | structures, PBE gaps | Jain *et al.*, *APL Mater.* **1**, 011002 (2013) |
| JARVIS-DFT (3D, 2D) | structures, optB88vdW and TBmBJ gaps | Choudhary *et al.*, *npj Comput. Mater.* **6**, 173 (2020) |
| C2DB | 2D structures, HSE06 and G0W0 gaps | Haastrup *et al.*, *2D Mater.* **5**, 042002 (2018); Gjerding *et al.*, *2D Mater.* **8**, 044002 (2021) |
| SNUMAT | hybrid-functional gaps | Kim *et al.*, *Sci. Data* **7**, 387 (2020) |
| OQMD | composition-level PBE gaps | Saal *et al.*, *JOM* **65**, 1501 (2013); Kirklin *et al.*, *npj Comput. Mater.* **1**, 15010 (2015) |
| Halide perovskites | structures and gaps | see the paper |

> **C2DB.** C2DB data were provided by Prof. Kristian S. Thygesen (Technical University of Denmark)
> and are redistributed in the Zenodo record **with his permission**. C2DB rows are marked in the
> source column of every data file. `DATA_SOURCES.md` in the Zenodo record lists how many rows
> come from C2DB in each file.

The models build on **ALIGNN** (Choudhary & DeCost, *npj Comput. Mater.* **7**, 185 (2021)) and
**CrabNet** (Wang *et al.*, *npj Comput. Mater.* **7**, 77 (2021)).

## Citing HermitCrab

If you use this code, the data or the models, please cite the paper and the Zenodo record:

```bibtex
@unpublished{tiwari2026hermitcrab,
  author = {Tiwari, Vineet and Srivastava, Aditya and Kumar, Manish},
  title  = {HermitCrab: fidelity-aware distillation of crystal-structure knowledge into a
            composition-only transformer for multi-fidelity band-gap prediction},
  note   = {Manuscript under review},
  year   = {2026}
}

@dataset{tiwari2026hermitcrab_data,
  author    = {Tiwari, Vineet and Srivastava, Aditya and Kumar, Manish},
  title     = {HermitCrab: multi-fidelity band-gap datasets, trained models and predictions},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24919779}
}
```

GitHub also offers ready-made citations from **"Cite this repository"** in the sidebar.

## License

- **Code:** MIT. See [`LICENSE`](LICENSE).
- **Data and models (Zenodo):** CC BY 4.0. The underlying calculations remain subject to the terms
  of their source databases.

## Contact

Vineet Tiwari: vineet.praveen2023@vitstudent.ac.in. Questions and issues are welcome on the
GitHub issue tracker.
