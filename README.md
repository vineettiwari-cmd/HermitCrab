# HermitCrab

Fidelity-aware distillation of crystal-structure knowledge from an ALIGNN teacher into a
composition-only CrabNet student for multi-fidelity band-gap prediction.

Data and trained models: Zenodo DOI (to be added).

## Layout
- `data_preparation/`: collecting and cleaning the structure-based teacher data (MP, JARVIS,
  C2DB, SNUMAT, halide perovskites), then building the unified tiered teacher dataset.
- `scripts/`: OQMD collection, student dataset and splits, teacher training, student
  pretraining, distillation (`step1_*`, `step2_*`, `run_*.sh`) and analysis.
- `baselines/`, `experiments/`, `rubtsov/`, `matbench/`: baselines, structure probes,
  external benchmarks and the Matbench check and submission.
- `figures/make_paper_figures.py`: all figures and tables in the paper.

The full README (how to run each step) is still to be written.
