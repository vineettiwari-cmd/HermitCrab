# Experiment B: fidelity-corrected teacher vs student (full_t1pred_s42)

Test rows with a teacher structure only; MAE in eV; Δ = variant − student (negative = better than the student); 95 % paired-bootstrap CI.

## TIER_1  (n_test=122; corrections fitted on val n=156; blend weight on student w=0.05)

| variant        |    MAE |    bias |   delta_vs_student |   ci_low |   ci_high |   oof_MAE_on_fit_rows |
|:---------------|-------:|--------:|-------------------:|---------:|----------:|----------------------:|
| student        | 0.3995 | -0.0124 |             0      |   0      |    0      |                0.3866 |
| teacher_raw    | 0.1498 |  0.0046 |            -0.2497 |  -0.2964 |   -0.2054 |                0.1373 |
| teacher_bias   | 0.1501 | -0.0121 |            -0.2494 |  -0.2968 |   -0.2055 |                0.1396 |
| teacher_linear | 0.15   | -0.0121 |            -0.2496 |  -0.297  |   -0.2057 |                0.1397 |
| teacher_dridge | 0.1642 | -0.003  |            -0.2354 |  -0.284  |   -0.1895 |                0.1276 |
| stack          | 0.2483 | -0.0297 |            -0.1512 |  -0.2041 |   -0.0969 |                0.1682 |
| blend          | 0.1535 | -0.0034 |            -0.246  |  -0.295  |   -0.2    |                0.1255 |

## TIER_2  (n_test=8; corrections fitted on train n=91; blend weight on student w=0.60)

| variant        |    MAE |    bias |   delta_vs_student |   ci_low |   ci_high |   oof_MAE_on_fit_rows |
|:---------------|-------:|--------:|-------------------:|---------:|----------:|----------------------:|
| student        | 0.5769 | -0.4407 |             0      |   0      |    0      |                0.133  |
| teacher_raw    | 0.7312 | -0.7312 |             0.1543 |  -0.1442 |    0.478  |                0.5916 |
| teacher_bias   | 0.2068 | -0.1436 |            -0.3701 |  -0.6589 |   -0.0621 |                0.1648 |
| teacher_linear | 0.168  | -0.114  |            -0.409  |  -0.6824 |   -0.0913 |                0.15   |
| teacher_dridge | 0.2044 | -0.1497 |            -0.3726 |  -0.6651 |   -0.0534 |                0.1555 |
| stack          | 0.3863 | -0.2567 |            -0.1906 |  -0.5406 |    0.1482 |                0.2653 |
| blend          | 0.3941 | -0.31   |            -0.1828 |  -0.3099 |   -0.0425 |                0.1089 |

## TIER_3  (n_test=17; corrections fitted on train n=160; blend weight on student w=0.65)

| variant        |    MAE |    bias |   delta_vs_student |   ci_low |   ci_high |   oof_MAE_on_fit_rows |
|:---------------|-------:|--------:|-------------------:|---------:|----------:|----------------------:|
| student        | 0.6092 | -0.1414 |             0      |   0      |    0      |                0.1176 |
| teacher_raw    | 1.2301 | -1.2301 |             0.6208 |   0.4131 |    0.8205 |                1.1733 |
| teacher_bias   | 0.3165 | -0.0568 |            -0.2928 |  -0.4801 |   -0.1205 |                0.229  |
| teacher_linear | 0.2243 |  0.0028 |            -0.3849 |  -0.5815 |   -0.1869 |                0.1631 |
| teacher_dridge | 0.2283 | -0.052  |            -0.381  |  -0.5798 |   -0.1931 |                0.176  |
| stack          | 0.3961 | -0.2009 |            -0.2131 |  -0.3511 |   -0.0877 |                0.1895 |
| blend          | 0.4443 | -0.0909 |            -0.165  |  -0.2268 |   -0.1019 |                0.1018 |

## Verdict

- **TIER_1** (Tier 1 shown for reference; the decision rests on Tiers 2 and 3): student 0.3995 | raw teacher 0.1498 | best corrected teacher (teacher_dridge) 0.1642 (gain +0.2354, significant) | best combination (blend) 0.1535 (gain +0.2460, significant) -> WORTH BUILDING
- **TIER_2**: student 0.5769 | raw teacher 0.7312 | best corrected teacher (teacher_linear) 0.1680 (gain +0.4090, significant) | best combination (stack) 0.3863 (gain +0.1906, n.s.) -> WORTH BUILDING
- **TIER_3**: student 0.6092 | raw teacher 1.2301 | best corrected teacher (teacher_linear) 0.2243 (gain +0.3849, significant) | best combination (stack) 0.3961 (gain +0.2131, significant) -> WORTH BUILDING

**DECISION: build fidelity-aware Δ heads.** A tier-corrected teacher carries information the student does not have on Tier 2/3. Next: run step 2 with tier-specific teacher targets (rerun this script with --save_packs to write teacher_pred_by_tier).

Runtime 1s. Full table: tier_comparison.csv