# Experiment A: structure probes and retrieval control

## Linear probe scores on test compositions (accuracy for classes, R² otherwise)

| label                  |   composition_fractions |   stageA |   label_s42 |   full_t1pred_s42 |   teacher_z |
|:-----------------------|------------------------:|---------:|------------:|------------------:|------------:|
| crystal_system         |                  0.6049 |   0.6049 |      0.6049 |            0.6049 |      1      |
| spacegroup             |                  0.4938 |   0.5062 |      0.5062 |            0.5185 |      1      |
| log2_Z                 |                  0.5427 |   0.5253 |      0.4927 |            0.5314 |      0.9958 |
| volume_per_atom        |                  0.4286 |   0.5214 |      0.5397 |            0.5493 |      0.5836 |
| mean_coordination      |                  0.6981 |   0.6622 |      0.6638 |            0.6824 |      0.6255 |
| n_elements             |                  0.2309 |   0.9346 |      0.9354 |            0.9326 |      0.449  |
| mean_electronegativity |                  1      |   0.9365 |      0.9316 |            0.9414 |      0.9468 |

## kNN probe scores

| label                  |   composition_fractions |   stageA |   label_s42 |   full_t1pred_s42 |   teacher_z |
|:-----------------------|------------------------:|---------:|------------:|------------------:|------------:|
| crystal_system         |                  0.7037 |   0.642  |      0.642  |            0.6667 |      1      |
| spacegroup             |                  0.5556 |   0.5309 |      0.5309 |            0.5309 |      1      |
| log2_Z                 |                  0.2935 |   0.4001 |      0.3818 |            0.3962 |      1      |
| volume_per_atom        |                  0.3595 |   0.4362 |      0.4623 |            0.4449 |      0.6056 |
| mean_coordination      |                  0.7599 |   0.7413 |      0.7406 |            0.7538 |      0.6214 |
| n_elements             |                  0.5682 |   0.7775 |      0.7621 |            0.7713 |      0.4536 |
| mean_electronegativity |                  0.9852 |   0.9693 |      0.9713 |            0.9766 |      0.882  |

## Change vs stageA (linear probe) with 95 % paired-bootstrap CI

| label                  | full_t1pred_s42              | label_s42                  |
|:-----------------------|:-----------------------------|:---------------------------|
| crystal_system         | +0.0000 [-0.0494, +0.0494]   | +0.0000 [-0.0494, +0.0494] |
| spacegroup             | +0.0123 [-0.0247, +0.0497]   | +0.0000 [-0.0494, +0.0494] |
| log2_Z                 | +0.0061 [-0.0143, +0.0245]   | -0.0326 [-0.0923, +0.0023] |
| volume_per_atom        | +0.0278 [-0.0139, +0.0969]   | +0.0183 [-0.0080, +0.0613] |
| mean_coordination      | +0.0202 [+0.0061, +0.0442] * | +0.0015 [-0.0100, +0.0217] |
| n_elements             | -0.0020 [-0.0128, +0.0077]   | +0.0007 [-0.0094, +0.0109] |
| mean_electronegativity | +0.0049 [-0.0019, +0.0120]   | -0.0049 [-0.0153, +0.0036] |

## Retrieval with fresh identical heads (test compositions)

|                       |   top1 |   top5 |   top10 |   median_rank |   n |
|:----------------------|-------:|-------:|--------:|--------------:|----:|
| composition_fractions | 0.8272 | 1      |       1 |             1 |  81 |
| stageA                | 0.679  | 0.963  |       1 |             1 |  81 |
| label_s42             | 0.7037 | 0.963  |       1 |             1 |  81 |
| full_t1pred_s42       | 0.716  | 0.9877 |       1 |             1 |  81 |

Retrieval reported by the runs themselves (their own trained heads): full_t1pred_s42: top1=0.7778

## Verdict

**full_t1pred_s42**
- structural labels significantly improved vs stageA: ['mean_coordination']
- of those, improved more than the no-teacher fine-tune control ['label_s42']: ['mean_coordination']
- largest change on composition-only controls: 0.0049 (stable)
- retrieval top-1 with fresh heads: element fractions 0.827, stageA 0.679, full_t1pred_s42 0.716
- **PARTIAL: some structural labels improve; check whether the fine-tune control explains them. Retrieval note: raw element fractions reach 0.827 top-1 vs 0.716 for full_t1pred_s42 with identical fresh heads, so retrieval mostly measures composition identity and should not be reported as evidence of structure transfer on its own.**


Runtime 15s. Files: probe_scores.csv, deltas_vs_stageA.csv, retrieval_control.json, structure_labels_*.csv