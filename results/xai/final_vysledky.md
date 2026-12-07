# Finálne výsledky (v4)

## RQ1 – klasifikácia

### Ladenie lr (validation)

|   learning_rate |   best_epoch |   best_val_macro_f1 | selected   | dataset   | model      |
|----------------:|-------------:|--------------------:|:-----------|:----------|:-----------|
|           1e-05 |            1 |              0.922  | False      | toxicsk   | slovakbert |
|           2e-05 |            2 |              0.9273 | False      | toxicsk   | slovakbert |
|           3e-05 |            5 |              0.9275 | True       | toxicsk   | slovakbert |
|           1e-05 |            5 |              0.8976 | False      | toxicsk   | xlmr       |
|           2e-05 |            3 |              0.9075 | True       | toxicsk   | xlmr       |
|           3e-05 |            3 |              0.898  | False      | toxicsk   | xlmr       |
|           1e-05 |            3 |              0.7392 | True       | hss       | slovakbert |
|           2e-05 |            3 |              0.7341 | False      | hss       | slovakbert |
|           3e-05 |            3 |              0.7297 | False      | hss       | slovakbert |
|           1e-05 |            3 |              0.7052 | True       | hss       | xlmr       |
|           2e-05 |            3 |              0.6936 | False      | hss       | xlmr       |
|           3e-05 |            3 |              0.7024 | False      | hss       | xlmr       |

### Baseline väčšinovej triedy

| dataset   |   majority_class |   macro_f1 |   accuracy |   n_test |
|:----------|-----------------:|-----------:|-----------:|---------:|
| toxicsk   |                0 |     0.3181 |     0.4665 |      881 |
| hss       |                0 |     0.421  |     0.7271 |     1319 |

### 3 seedy

| dataset   | model      |   n_seeds |   macro_f1_mean |   macro_f1_sd |   macro_f1_min |   macro_f1_max |   f1_class0_mean |   f1_class0_sd |   f1_class0_min |   f1_class0_max |   f1_class1_mean |   f1_class1_sd |   f1_class1_min |   f1_class1_max |   accuracy_mean |   accuracy_sd |   accuracy_min |   accuracy_max |   roc_auc_mean |   roc_auc_sd |   roc_auc_min |   roc_auc_max |   pr_auc_mean |   pr_auc_sd |   pr_auc_min |   pr_auc_max |   ece_mean |   ece_sd |   ece_min |   ece_max |
|:----------|:-----------|----------:|----------------:|--------------:|---------------:|---------------:|-----------------:|---------------:|----------------:|----------------:|-----------------:|---------------:|----------------:|----------------:|----------------:|--------------:|---------------:|---------------:|---------------:|-------------:|--------------:|--------------:|--------------:|------------:|-------------:|-------------:|-----------:|---------:|----------:|----------:|
| hss       | slovakbert |         3 |          0.7395 |        0.0062 |         0.733  |         0.7454 |           0.8582 |         0.0058 |          0.852  |          0.8635 |           0.6207 |         0.0182 |          0.6024 |          0.6389 |          0.7938 |        0.0035 |         0.79   |         0.7968 |         0.8152 |       0.0053 |        0.8097 |        0.8202 |        0.6667 |      0.0079 |       0.6619 |       0.6759 |     0.0803 |   0.021  |    0.0608 |    0.1025 |
| hss       | xlmr       |         3 |          0.7102 |        0.0049 |         0.7052 |         0.7151 |           0.8472 |         0.0067 |          0.8396 |          0.852  |           0.5731 |         0.0111 |          0.5604 |          0.5808 |          0.7751 |        0.0065 |         0.768  |         0.7809 |         0.7743 |       0.0049 |        0.7688 |        0.778  |        0.5898 |      0.0063 |       0.5834 |       0.5961 |     0.0931 |   0.0243 |    0.0656 |    0.1119 |
| toxicsk   | slovakbert |         3 |          0.9427 |        0.0107 |         0.9318 |         0.9533 |           0.9397 |         0.0105 |          0.9292 |          0.9502 |           0.9457 |         0.011  |          0.9344 |          0.9563 |          0.9429 |        0.0108 |         0.9319 |         0.9535 |         0.9855 |       0.0018 |        0.9834 |        0.9866 |        0.9873 |      0.0033 |       0.9834 |       0.9893 |     0.0443 |   0.0082 |    0.0356 |    0.052  |
| toxicsk   | xlmr       |         3 |          0.9161 |        0.0102 |         0.9068 |         0.9271 |           0.9117 |         0.0098 |          0.9035 |          0.9225 |           0.9206 |         0.0108 |          0.9101 |          0.9316 |          0.9164 |        0.0103 |         0.9069 |         0.9274 |         0.9723 |       0.0049 |        0.9694 |        0.9779 |        0.9749 |      0.0056 |       0.9715 |       0.9813 |     0.0694 |   0.01   |    0.0583 |    0.0778 |

### Párové testy pre každý seed (opis)

| dataset   |   seed |   only_a_correct |   only_b_correct |      p |   diff |   ci_low |   ci_high |   share_diff_le_0 |    n |
|:----------|-------:|-----------------:|-----------------:|-------:|-------:|---------:|----------:|------------------:|-----:|
| toxicsk   |     42 |               58 |               17 | 0      | 0.0465 |   0.0272 |    0.0658 |            0      |  881 |
| toxicsk   |     43 |               49 |               34 | 0.1239 | 0.0173 |  -0.0032 |    0.0364 |            0.043  |  881 |
| toxicsk   |     44 |               38 |               24 | 0.098  | 0.016  |  -0.0022 |    0.0331 |            0.04   |  881 |
| hss       |     42 |              106 |               77 | 0.0382 | 0.0352 |   0.0127 |    0.0588 |            0.001  | 1319 |
| hss       |     43 |               96 |               78 | 0.1973 | 0.025  |   0.0009 |    0.0494 |            0.0205 | 1319 |
| hss       |     44 |               99 |               72 | 0.0465 | 0.0278 |   0.0044 |    0.0526 |            0.0105 | 1319 |

### Záver RQ1 – konzistentnosť a súhrnný rozdiel [P1]

| dataset   |   n_seeds |   seeds_A_better |   seeds_B_better |   diff_mean |   diff_min |   diff_max |   pooled_diff |   pooled_ci_low |   pooled_ci_high |   seeds_mcnemar_p_lt_0.05 | zaver                                                             |
|:----------|----------:|-----------------:|-----------------:|------------:|-----------:|-----------:|--------------:|----------------:|-----------------:|--------------------------:|:------------------------------------------------------------------|
| hss       |         3 |                3 |                0 |      0.0293 |      0.025 |     0.0352 |        0.0293 |          0.0103 |           0.0493 |                         2 | konzistentný smer vo všetkých seedoch a súhrnný interval bez nuly |
| toxicsk   |         3 |                3 |                0 |      0.0266 |      0.016 |     0.0465 |        0.0266 |          0.0122 |           0.0412 |                         1 | konzistentný smer vo všetkých seedoch a súhrnný interval bez nuly |

## Pilot v2 (validation)

### Diagnostika IG baseline

| baseline   |   mean_p1 |   sd_p1 |   min_p1 |   max_p1 |   share_p1_gt_0.5 |   share_extreme |   pad_row_l1 | dataset   | model      |
|:-----------|----------:|--------:|---------:|---------:|------------------:|----------------:|-------------:|:----------|:-----------|
| zero       |     0.663 |   0.428 |    0.001 |    1     |             0.663 |           0.827 |       25.058 | toxicsk   | slovakbert |
| pad        |     0.035 |   0.165 |    0     |    0.998 |             0.03  |           0.977 |       25.058 | toxicsk   | slovakbert |
| unk        |     0.016 |   0.091 |    0     |    0.91  |             0.01  |           0.973 |       25.058 | toxicsk   | slovakbert |
| mask       |     0.003 |   0.001 |    0.001 |    0.005 |             0     |           1     |       25.058 | toxicsk   | slovakbert |
| mean       |     0.023 |   0.14  |    0     |    1     |             0.023 |           0.99  |       25.058 | toxicsk   | slovakbert |
| zero       |     0.649 |   0.212 |    0.009 |    0.907 |             0.84  |           0.06  |        5.849 | toxicsk   | xlmr       |
| pad        |     0.713 |   0.223 |    0.009 |    0.932 |             0.79  |           0.13  |        5.849 | toxicsk   | xlmr       |
| unk        |     0.791 |   0.225 |    0.022 |    0.961 |             0.887 |           0.537 |        5.849 | toxicsk   | xlmr       |
| mask       |     0.068 |   0.096 |    0.009 |    0.904 |             0.02  |           0.953 |        5.849 | toxicsk   | xlmr       |
| mean       |     0.139 |   0.269 |    0.002 |    0.842 |             0.147 |           0.79  |        5.849 | toxicsk   | xlmr       |
| zero       |     0.471 |   0.28  |    0.12  |    0.926 |             0.333 |           0.157 |       25.061 | hss       | slovakbert |
| pad        |     0.112 |   0.044 |    0.065 |    0.247 |             0     |           0.55  |       25.061 | hss       | slovakbert |
| unk        |     0.098 |   0.036 |    0.06  |    0.211 |             0     |           0.697 |       25.061 | hss       | slovakbert |
| mask       |     0.058 |   0.009 |    0.049 |    0.149 |             0     |           0.993 |       25.061 | hss       | slovakbert |
| mean       |     0.293 |   0.196 |    0.093 |    0.889 |             0.133 |           0.05  |       25.061 | hss       | slovakbert |
| zero       |     0.207 |   0.135 |    0.056 |    0.612 |             0.073 |           0.11  |        5.849 | hss       | xlmr       |
| pad        |     0.237 |   0.095 |    0.075 |    0.485 |             0     |           0.023 |        5.849 | hss       | xlmr       |
| unk        |     0.493 |   0.193 |    0.066 |    0.762 |             0.513 |           0.003 |        5.849 | hss       | xlmr       |
| mask       |     0.105 |   0.054 |    0.035 |    0.342 |             0     |           0.477 |        5.849 | hss       | xlmr       |
| mean       |     0.173 |   0.071 |    0.063 |    0.318 |             0     |           0.11  |        5.849 | hss       | xlmr       |

### Výstup all-<mask> baseline [Q1]

| dataset   | model      |   n |   mean_p1_baseline |     sd |    min |    max |   share_extreme |   share_baseline_pred_toxic |
|:----------|:-----------|----:|-------------------:|-------:|-------:|-------:|----------------:|----------------------------:|
| hss       | slovakbert |  62 |             0.0591 | 0.011  | 0.0503 | 0.1319 |          0.9839 |                           0 |
| hss       | xlmr       |  62 |             0.0944 | 0.039  | 0.0452 | 0.1779 |          0.5484 |                           0 |
| toxicsk   | slovakbert |  60 |             0.0033 | 0.0013 | 0.001  | 0.0046 |          1      |                           0 |
| toxicsk   | xlmr       |  60 |             0.0625 | 0.0688 | 0.0132 | 0.4591 |          0.9333 |                           0 |

### Výber rozpočtu LIME/SHAP [Q3]

| method   | dataset   | model      |   factor |   budget |   median_spearman |   median_jaccard@k |   n | selected_here   | rule_reached   |   final_factor |
|:---------|:----------|:-----------|---------:|---------:|------------------:|-------------------:|----:|:----------------|:---------------|---------------:|
| lime     | hss       | slovakbert |        1 |      500 |            0.9675 |                  1 |  62 | True            | True           |              2 |
| lime     | hss       | slovakbert |        2 |     1000 |            0.9658 |                  1 |  62 | False           | True           |              2 |
| lime     | hss       | slovakbert |        4 |     2000 |            0.9709 |                  1 |  62 | False           | True           |              2 |
| lime     | hss       | xlmr       |        1 |      500 |            0.9622 |                  1 |  62 | True            | True           |              2 |
| lime     | hss       | xlmr       |        2 |     1000 |            0.964  |                  1 |  62 | False           | True           |              2 |
| lime     | hss       | xlmr       |        4 |     2000 |            0.9771 |                  1 |  62 | False           | True           |              2 |
| lime     | toxicsk   | slovakbert |        1 |      500 |            0.8893 |                  1 |  60 | False           | True           |              2 |
| lime     | toxicsk   | slovakbert |        2 |     1000 |            0.9353 |                  1 |  60 | True            | True           |              2 |
| lime     | toxicsk   | slovakbert |        4 |     2000 |            0.9534 |                  1 |  60 | False           | True           |              2 |
| lime     | toxicsk   | xlmr       |        1 |      500 |            0.917  |                  1 |  60 | False           | True           |              2 |
| lime     | toxicsk   | xlmr       |        2 |     1000 |            0.9598 |                  1 |  60 | True            | True           |              2 |
| lime     | toxicsk   | xlmr       |        4 |     2000 |            0.9655 |                  1 |  60 | False           | True           |              2 |
| shap     | hss       | slovakbert |        1 |      500 |            1      |                  1 |  62 | True            | True           |              1 |
| shap     | hss       | slovakbert |        2 |     1000 |            1      |                  1 |  62 | False           | True           |              1 |
| shap     | hss       | slovakbert |        4 |     2000 |            1      |                  1 |  62 | False           | True           |              1 |
| shap     | hss       | xlmr       |        1 |      500 |            1      |                  1 |  62 | True            | True           |              1 |
| shap     | hss       | xlmr       |        2 |     1000 |            1      |                  1 |  62 | False           | True           |              1 |
| shap     | hss       | xlmr       |        4 |     2000 |            1      |                  1 |  62 | False           | True           |              1 |
| shap     | toxicsk   | slovakbert |        1 |      500 |            1      |                  1 |  60 | True            | True           |              1 |
| shap     | toxicsk   | slovakbert |        2 |     1000 |            1      |                  1 |  60 | False           | True           |              1 |
| shap     | toxicsk   | slovakbert |        4 |     2000 |            1      |                  1 |  60 | False           | True           |              1 |
| shap     | toxicsk   | xlmr       |        1 |      500 |            1      |                  1 |  60 | True            | True           |              1 |
| shap     | toxicsk   | xlmr       |        2 |     1000 |            1      |                  1 |  60 | False           | True           |              1 |
| shap     | toxicsk   | xlmr       |        4 |     2000 |            1      |                  1 |  60 | False           | True           |              1 |

### IG n_steps [Q3]

| dataset   | model      |   n_steps |   ok_share | selected   | rule_reached   |
|:----------|:-----------|----------:|-----------:|:-----------|:---------------|
| hss       | slovakbert |        50 |     0.9516 | False      | True           |
| hss       | slovakbert |       100 |     1      | False      | True           |
| hss       | slovakbert |       200 |     1      | False      | True           |
| hss       | slovakbert |       300 |     1      | True       | True           |
| hss       | xlmr       |        50 |     0.9355 | False      | True           |
| hss       | xlmr       |       100 |     1      | False      | True           |
| hss       | xlmr       |       200 |     1      | False      | True           |
| hss       | xlmr       |       300 |     1      | True       | True           |
| toxicsk   | slovakbert |        50 |     0.4667 | False      | True           |
| toxicsk   | slovakbert |       100 |     0.6667 | False      | True           |
| toxicsk   | slovakbert |       200 |     0.8667 | False      | True           |
| toxicsk   | slovakbert |       300 |     0.95   | True       | True           |
| toxicsk   | xlmr       |        50 |     0.6833 | False      | True           |
| toxicsk   | xlmr       |       100 |     0.9167 | False      | True           |
| toxicsk   | xlmr       |       200 |     0.9833 | False      | True           |
| toxicsk   | xlmr       |       300 |     0.9833 | True       | True           |

## Zmrazené nastavenia XAI

```
{
 "overrides": {
  "lime_num_samples": 1000,
  "shap_max_evals": 500,
  "ig_n_steps": 300,
  "ig_steps_escalation": [
   1200,
   4800
  ],
  "ig_steps_check": 1200
 },
 "ig_baseline": "mask",
 "ig_baseline_sensitivity": [
  "zero",
  "pad"
 ],
 "rules": {
  "budget_min_gain": 0.02,
  "budget_grid_factors": [
   1,
   2,
   4
  ],
  "budget_ref_factor": 8,
  "ig_steps_grid": [
   50,
   100,
   200,
   300
  ],
  "ig_min_ok_share": 0.95,
  "ig_completeness_tol": 0.05
 },
 "budget_rule_reached": {
  "lime": true,
  "shap": true
 },
 "ig_rule_reached": true,
 "mask_baseline_check": [
  {
   "dataset": "hss",
   "model": "slovakbert",
   "n": 62,
   "mean_p1_baseline": 0.0591,
   "sd": 0.011,
   "min": 0.0503,
   "max": 0.1319,
   "share_extreme": 0.9839,
   "share_baseline_pred_toxic": 0.0
  },
  {
   "dataset": "hss",
   "model": "xlmr",
   "n": 62,
   "mean_p1_baseline": 0.0944,
   "sd": 0.039,
   "min": 0.0452,
   "max": 0.1779,
   "share_extreme": 0.5484,
   "share_baseline_pred_toxic": 0.0
  },
  {
   "dataset": "toxicsk",
   "model": "slovakbert",
   "n": 60,
   "mean_p1_baseline": 0.0033,
   "sd": 0.0013,
   "min": 0.001,
   "max": 0.0046,
   "share_extreme": 1.0,
   "share_baseline_pred_toxic": 0.0
  },
  {
   "dataset": "toxicsk",
   "model": "xlmr",
   "n": 60,
   "mean_p1_baseline": 0.0625,
   "sd": 0.0688,
   "min": 0.0132,
   "max": 0.4591,
   "share_extreme": 0.9333,
   "share_baseline_pred_toxic": 0.0
  }
 ],
 "manual_overrides": {
  "ig_steps_escalation": [
   1200,
   4800
  ],
  "ig_steps_check": 1200
 },
 "effective_batch_size": 16,
 "frozen_utc": "2026-12-01T13:19:48Z",
 "basis": "pilot v2 na validation (PILOT2_ROOT); test pre XAI e\u0161te nebol otvoren\u00fd",
 "sha256": "a9d855e88a2c75fb"
}
```

## RQ2 – testy

| dataset   | model      | table         | metric         |    n |   friedman_p |   kendall_w | order            |   rank_ig |   rank_lime |   rank_shap |   ig vs lime_p_holm |   ig vs shap_p_holm |   lime vs shap_p_holm |   ig vs lime_r |   ig vs shap_r |   lime vs shap_r |
|:----------|:-----------|:--------------|:---------------|-----:|-------------:|------------:|:-----------------|----------:|------------:|------------:|--------------------:|--------------------:|----------------------:|---------------:|---------------:|-----------------:|
| toxicsk   | slovakbert | faithfulness  | comp_gain      |  740 |       0      |      0.26   | lime > shap > ig |     2.497 |       1.536 |       1.966 |              0      |              0      |                0      |        -0.8304 |        -0.5835 |           0.4775 |
| toxicsk   | slovakbert | faithfulness  | suff_gain      |  740 |       0      |      0.0574 | lime > shap > ig |     2.222 |       1.77  |       2.007 |              0      |              0      |                0      |        -0.4781 |        -0.2556 |           0.3099 |
| toxicsk   | slovakbert | faithfulness  | naopc          |  726 |       0      |      0.3026 | lime > shap > ig |     2.576 |       1.55  |       1.873 |              0      |              0      |                0      |        -0.8741 |        -0.7265 |           0.443  |
| toxicsk   | slovakbert | faithfulness  | mask_comp_gain |  740 |       0      |      0.1    | lime > shap > ig |     2.257 |       1.669 |       2.074 |              0      |              0      |                0      |        -0.543  |        -0.2681 |           0.4046 |
| toxicsk   | slovakbert | faithfulness  | mask_suff_gain |  740 |       0      |      0.0283 | lime > ig > shap |     2.043 |       1.823 |       2.134 |              0      |              0.2994 |                0      |        -0.239  |         0.0458 |           0.323  |
| toxicsk   | slovakbert | repeatability | spearman       |  200 |     nan      |    nan      | shap > lime      |   nan     |       1.942 |       1.058 |            nan      |            nan      |                0      |       nan      |       nan      |          -1      |
| toxicsk   | slovakbert | robustness    | spearman       |  200 |       0.0001 |      0.0456 | shap > lime > ig |     2.212 |       1.99  |       1.798 |              0.011  |              0.0002 |                0.1036 |        -0.2304 |        -0.3357 |          -0.1419 |
| toxicsk   | xlmr       | faithfulness  | comp_gain      |  740 |       0      |      0.4317 | lime > shap > ig |     2.638 |       1.382 |       1.98  |              0      |              0      |                0      |        -0.9114 |        -0.7009 |           0.6907 |
| toxicsk   | xlmr       | faithfulness  | suff_gain      |  740 |       0      |      0.1176 | lime > shap > ig |     2.355 |       1.709 |       1.936 |              0      |              0      |                0      |        -0.578  |        -0.4204 |           0.2027 |
| toxicsk   | xlmr       | faithfulness  | naopc          |  726 |       0      |      0.4492 | lime > shap > ig |     2.693 |       1.41  |       1.897 |              0      |              0      |                0      |        -0.9463 |        -0.7815 |           0.5829 |
| toxicsk   | xlmr       | faithfulness  | mask_comp_gain |  740 |       0      |      0.2159 | lime > shap > ig |     2.458 |       1.566 |       1.976 |              0      |              0      |                0      |        -0.7287 |        -0.5293 |           0.4245 |
| toxicsk   | xlmr       | faithfulness  | mask_suff_gain |  740 |       0      |      0.0314 | lime > shap > ig |     2.177 |       1.837 |       1.986 |              0      |              0      |                0.0008 |        -0.3114 |        -0.2208 |           0.1551 |
| toxicsk   | xlmr       | repeatability | spearman       |  200 |     nan      |    nan      | shap > lime      |   nan     |       1.91  |       1.09  |            nan      |            nan      |                0      |       nan      |       nan      |          -1      |
| toxicsk   | xlmr       | robustness    | spearman       |  200 |       0.0051 |      0.0264 | shap > lime > ig |     2.182 |       1.91  |       1.908 |              0      |              0.0003 |                0.6825 |        -0.3947 |        -0.3206 |           0.0349 |
| hss       | slovakbert | faithfulness  | comp_gain      | 1233 |       0      |      0.3844 | lime > shap > ig |     2.646 |       1.461 |       1.893 |              0      |              0      |                0      |        -0.8969 |        -0.6961 |           0.5345 |
| hss       | slovakbert | faithfulness  | suff_gain      | 1233 |       0      |      0.05   | shap > lime > ig |     2.249 |       1.891 |       1.86  |              0      |              0      |                0.1594 |        -0.3534 |        -0.3907 |          -0.0497 |
| hss       | slovakbert | faithfulness  | naopc          | 1168 |       0      |      0.3564 | lime > shap > ig |     2.66  |       1.562 |       1.778 |              0      |              0      |                0      |        -0.8939 |        -0.795  |           0.2893 |
| hss       | slovakbert | faithfulness  | mask_comp_gain | 1233 |       0      |      0.1467 | lime > shap > ig |     2.39  |       1.65  |       1.959 |              0      |              0      |                0      |        -0.6321 |        -0.4382 |           0.352  |
| hss       | slovakbert | faithfulness  | mask_suff_gain | 1233 |       0      |      0.0135 | lime > shap > ig |     2.086 |       1.873 |       2.041 |              0      |              0.0066 |                0      |        -0.197  |        -0.0914 |           0.1766 |
| hss       | slovakbert | repeatability | spearman       |  199 |     nan      |    nan      | shap > lime      |   nan     |       1.91  |       1.09  |            nan      |            nan      |                0      |       nan      |       nan      |          -1      |
| hss       | slovakbert | robustness    | spearman       |  197 |       0.4646 |      0.0039 | lime > shap > ig |     2.056 |       1.934 |       2.01  |              0.1907 |              0.4522 |                0.4641 |        -0.154  |        -0.1005 |           0.0621 |
| hss       | xlmr       | faithfulness  | comp_gain      | 1233 |       0      |      0.4137 | lime > shap > ig |     2.65  |       1.395 |       1.954 |              0      |              0      |                0      |        -0.9315 |        -0.719  |           0.6642 |
| hss       | xlmr       | faithfulness  | suff_gain      | 1233 |       0      |      0.084  | shap > lime > ig |     2.326 |       1.857 |       1.817 |              0      |              0      |                0.0019 |        -0.4069 |        -0.4889 |          -0.1071 |
| hss       | xlmr       | faithfulness  | naopc          | 1168 |       0      |      0.3494 | lime > shap > ig |     2.635 |       1.486 |       1.879 |              0      |              0      |                0      |        -0.8555 |        -0.7103 |           0.4518 |
| hss       | xlmr       | faithfulness  | mask_comp_gain | 1233 |       0      |      0.1817 | lime > shap > ig |     2.432 |       1.6   |       1.968 |              0      |              0      |                0      |        -0.7081 |        -0.4716 |           0.4214 |
| hss       | xlmr       | faithfulness  | mask_suff_gain | 1233 |       0      |      0.0114 | lime > shap > ig |     2.103 |       1.895 |       2.002 |              0      |              0      |                0.0008 |        -0.207  |        -0.1508 |           0.1152 |
| hss       | xlmr       | repeatability | spearman       |  199 |     nan      |    nan      | shap > lime      |   nan     |       1.93  |       1.07  |            nan      |            nan      |                0      |       nan      |       nan      |          -1      |
| hss       | xlmr       | robustness    | spearman       |  199 |       0.0691 |      0.0134 | lime > shap > ig |     2.116 |       1.887 |       1.997 |              0.0072 |              0.1512 |                0.1512 |        -0.2519 |        -0.1475 |           0.1427 |

## RQ3 – porovnanie modelov v rámci datasetu

| dataset   | aspect                               | metric    | method   |    n |   mean_a |   mean_b |     diff |   median_diff |   rank_biserial_r |   wilcoxon_p |   p_holm |   n_pairs_intersection |   n_pairs_all |   n_texts_all |
|:----------|:-------------------------------------|:----------|:---------|-----:|---------:|---------:|---------:|--------------:|------------------:|-------------:|---------:|-----------------------:|--------------:|--------------:|
| toxicsk   | faithfulness                         | naopc     | ig       |  726 |   0.6168 |   0.5466 |   0.0701 |        0.0048 |            0.2305 |       0      |   0      |                    nan |           nan |           nan |
| toxicsk   | faithfulness                         | naopc     | lime     |  726 |   0.9271 |   0.9193 |   0.0078 |        0.0003 |            0.173  |       0.0001 |   0.0001 |                    nan |           nan |           nan |
| toxicsk   | faithfulness                         | naopc     | shap     |  726 |   0.8563 |   0.8135 |   0.0427 |        0.0005 |            0.2055 |       0      |   0      |                    nan |           nan |           nan |
| toxicsk   | faithfulness                         | comp_gain | ig       |  740 |   0.1997 |   0.1587 |   0.041  |        0.0003 |            0.2014 |       0      |   0      |                    nan |           nan |           nan |
| toxicsk   | faithfulness                         | comp_gain | lime     |  740 |   0.2819 |   0.294  |  -0.0121 |       -0.0002 |           -0.0719 |       0.0901 |   0.1801 |                    nan |           nan |           nan |
| toxicsk   | faithfulness                         | comp_gain | shap     |  740 |   0.2579 |   0.2668 |  -0.0089 |       -0      |           -0.0062 |       0.8836 |   0.8836 |                    nan |           nan |           nan |
| toxicsk   | robustness (prienik)                 | spearman  | ig       |  nan |   0.7916 |   0.7213 | nan      |      nan      |            0.1416 |       0.0087 |   0.0174 |                    506 |           556 |           nan |
| toxicsk   | robustness (prienik)                 | spearman  | lime     |  nan |   0.8372 |   0.8228 | nan      |      nan      |            0.1338 |       0.0164 |   0.0174 |                    506 |           556 |           nan |
| toxicsk   | robustness (prienik)                 | spearman  | shap     |  nan |   0.8626 |   0.8256 | nan      |      nan      |            0.2083 |       0.0003 |   0.001  |                    506 |           556 |           nan |
| toxicsk   | cross-seed (zhoda 3 seedov, prienik) | spearman  | ig       |  172 |   0.6245 |   0.4502 |   0.1743 |        0.1123 |            0.4872 |       0      |   0      |                    nan |           nan |           200 |
| toxicsk   | cross-seed (zhoda 3 seedov, prienik) | spearman  | lime     |  172 |   0.7362 |   0.7247 |   0.0115 |        0      |           -0.0078 |       0.9321 |   0.9321 |                    nan |           nan |           200 |
| toxicsk   | cross-seed (zhoda 3 seedov, prienik) | spearman  | shap     |  172 |   0.6882 |   0.6281 |   0.0601 |        0.0303 |            0.2019 |       0.0254 |   0.0508 |                    nan |           nan |           200 |
| hss       | faithfulness                         | naopc     | ig       | 1168 |   0.6114 |   0.5994 |   0.012  |        0.0115 |            0.0421 |       0.2141 |   0.4083 |                    nan |           nan |           nan |
| hss       | faithfulness                         | naopc     | lime     | 1168 |   0.819  |   0.8208 |  -0.0018 |        0.0116 |            0.0435 |       0.2042 |   0.4083 |                    nan |           nan |           nan |
| hss       | faithfulness                         | naopc     | shap     | 1168 |   0.7836 |   0.7638 |   0.0198 |        0.0257 |            0.1314 |       0.0001 |   0.0003 |                    nan |           nan |           nan |
| hss       | faithfulness                         | comp_gain | ig       | 1233 |   0.1346 |   0.1143 |   0.0203 |        0.003  |            0.0901 |       0.0062 |   0.0123 |                    nan |           nan |           nan |
| hss       | faithfulness                         | comp_gain | lime     | 1233 |   0.1995 |   0.2127 |  -0.0131 |       -0.0134 |           -0.1545 |       0      |   0      |                    nan |           nan |           nan |
| hss       | faithfulness                         | comp_gain | shap     | 1233 |   0.1813 |   0.1856 |  -0.0043 |       -0.0057 |           -0.0599 |       0.0686 |   0.0686 |                    nan |           nan |           nan |
| hss       | robustness (prienik)                 | spearman  | ig       |  nan |   0.8476 |   0.7889 | nan      |      nan      |            0.2885 |       0      |   0      |                    475 |           545 |           nan |
| hss       | robustness (prienik)                 | spearman  | lime     |  nan |   0.872  |   0.8249 | nan      |      nan      |            0.2291 |       0      |   0      |                    475 |           545 |           nan |
| hss       | robustness (prienik)                 | spearman  | shap     |  nan |   0.8783 |   0.8102 | nan      |      nan      |            0.3331 |       0      |   0      |                    475 |           545 |           nan |
| hss       | cross-seed (zhoda 3 seedov, prienik) | spearman  | ig       |  161 |   0.5306 |   0.4978 |   0.0328 |        0.0179 |            0.1286 |       0.161  |   0.161  |                    nan |           nan |           199 |
| hss       | cross-seed (zhoda 3 seedov, prienik) | spearman  | lime     |  161 |   0.7308 |   0.6249 |   0.1059 |        0.0607 |            0.4131 |       0      |   0      |                    nan |           nan |           199 |
| hss       | cross-seed (zhoda 3 seedov, prienik) | spearman  | shap     |  161 |   0.6605 |   0.5358 |   0.1247 |        0.1429 |            0.4521 |       0      |   0      |                    nan |           nan |           199 |

## RQ3 – konzistentnosť naprieč nastaveniami [P4]

| table         | metric         |   n_settings | orders                                                                                                                                | same_best_everywhere   | same_order_everywhere   |   kendall_w_across_settings |   ig vs lime r_min |   ig vs lime r_max |   ig vs lime same_sign |   ig vs shap r_min |   ig vs shap r_max |   ig vs shap same_sign |   lime vs shap r_min |   lime vs shap r_max | lime vs shap same_sign   |
|:--------------|:---------------|-------------:|:--------------------------------------------------------------------------------------------------------------------------------------|:-----------------------|:------------------------|----------------------------:|-------------------:|-------------------:|-----------------------:|-------------------:|-------------------:|-----------------------:|---------------------:|---------------------:|:-------------------------|
| faithfulness  | comp_gain      |            4 | toxicsk/slovakbert: lime > shap > ig | toxicsk/xlmr: lime > shap > ig | hss/slovakbert: lime > shap > ig | hss/xlmr: lime > shap > ig | True                   | True                    |                       1     |             -0.931 |             -0.83  |                      1 |             -0.719 |             -0.583 |                      1 |                0.477 |                0.691 | True                     |
| faithfulness  | mask_comp_gain |            4 | toxicsk/slovakbert: lime > shap > ig | toxicsk/xlmr: lime > shap > ig | hss/slovakbert: lime > shap > ig | hss/xlmr: lime > shap > ig | True                   | True                    |                       1     |             -0.729 |             -0.543 |                      1 |             -0.529 |             -0.268 |                      1 |                0.352 |                0.424 | True                     |
| faithfulness  | mask_suff_gain |            4 | toxicsk/slovakbert: lime > ig > shap | toxicsk/xlmr: lime > shap > ig | hss/slovakbert: lime > shap > ig | hss/xlmr: lime > shap > ig | True                   | False                   |                       0.812 |             -0.311 |             -0.197 |                      1 |             -0.221 |              0.046 |                      0 |                0.115 |                0.323 | True                     |
| faithfulness  | naopc          |            4 | toxicsk/slovakbert: lime > shap > ig | toxicsk/xlmr: lime > shap > ig | hss/slovakbert: lime > shap > ig | hss/xlmr: lime > shap > ig | True                   | True                    |                       1     |             -0.946 |             -0.855 |                      1 |             -0.795 |             -0.71  |                      1 |                0.289 |                0.583 | True                     |
| faithfulness  | suff_gain      |            4 | toxicsk/slovakbert: lime > shap > ig | toxicsk/xlmr: lime > shap > ig | hss/slovakbert: shap > lime > ig | hss/xlmr: shap > lime > ig | False                  | False                   |                       0.75  |             -0.578 |             -0.353 |                      1 |             -0.489 |             -0.256 |                      1 |               -0.107 |                0.31  | False                    |
| repeatability | spearman       |            4 | toxicsk/slovakbert: shap > lime | toxicsk/xlmr: shap > lime | hss/slovakbert: shap > lime | hss/xlmr: shap > lime                     | True                   | True                    |                       1     |            nan     |            nan     |                    nan |            nan     |            nan     |                    nan |               -1     |               -1     | True                     |
| robustness    | spearman       |            4 | toxicsk/slovakbert: shap > lime > ig | toxicsk/xlmr: shap > lime > ig | hss/slovakbert: lime > shap > ig | hss/xlmr: lime > shap > ig | False                  | False                   |                       0.75  |             -0.395 |             -0.154 |                      1 |             -0.336 |             -0.1   |                      1 |               -0.142 |                0.143 | False                    |

## userNNNN – rozklad efektu [P5]

| efekt             |   n |    mean |   median |   share_abs_gt_0.05 |   flip_rate_zasahu | dataset   | model      |
|:------------------|----:|--------:|---------:|--------------------:|-------------------:|:----------|:-----------|
| identifier_effect | 624 |  0.0044 |   0.0008 |              0.1138 |             0.0304 | hss       | slovakbert |
| presence_effect   | 624 |  0.0067 |   0.002  |              0.117  |           nan      | hss       | slovakbert |
| total_effect      | 624 |  0.0111 |   0.0034 |              0.1426 |             0.0401 | hss       | slovakbert |
| renumber_effect   | 624 |  0.0002 |   0.0001 |              0.0481 |             0.016  | hss       | slovakbert |
| identifier_effect | 624 |  0.0036 |  -0.0027 |              0.1554 |             0.0321 | hss       | xlmr       |
| presence_effect   | 624 | -0.0012 |  -0.003  |              0.1699 |           nan      | hss       | xlmr       |
| total_effect      | 624 |  0.0024 |  -0.0067 |              0.2228 |             0.0304 | hss       | xlmr       |
| renumber_effect   | 624 |  0.0026 |   0.0001 |              0.0561 |             0.0176 | hss       | xlmr       |

## toxicsk / slovakbert
**faithfulness**

|    | method   |   n |   comp_gain | comp_gain_ci   |   suff_gain | suff_gain_ci   |   naopc | naopc_ci       |   mask_comp_gain | mask_comp_gain_ci   |   mask_suff_gain | mask_suff_gain_ci   |   comp_aopc | comp_aopc_ci   |   suff_aopc | suff_aopc_ci   |   gini | gini_ci        |   eff_units_rel | eff_units_rel_ci   |    sec | sec_ci         |
|---:|:---------|----:|------------:|:---------------|------------:|:---------------|--------:|:---------------|-----------------:|:--------------------|-----------------:|:--------------------|------------:|:---------------|------------:|:---------------|-------:|:---------------|----------------:|:-------------------|-------:|:---------------|
|  0 | ig       | 740 |      0.1997 | [0.178; 0.219] |      0.2671 | [0.245; 0.291] |  0.6168 | [0.586; 0.644] |           0.1927 | [0.172; 0.212]      |           0.2673 | [0.244; 0.290]      |      0.2832 | [0.255; 0.311] |      0.0828 | [0.068; 0.099] | 0.4784 | [0.468; 0.489] |          0.6425 | [0.631; 0.655]     | 1.4422 | [1.307; 1.600] |
|  1 | lime     | 740 |      0.2819 | [0.260; 0.301] |      0.3162 | [0.295; 0.339] |  0.9271 | [0.914; 0.940] |           0.2471 | [0.225; 0.268]      |           0.2983 | [0.275; 0.321]      |      0.3655 | [0.336; 0.393] |      0.0336 | [0.024; 0.043] | 0.4403 | [0.426; 0.454] |          0.6701 | [0.655; 0.687]     | 0.541  | [0.494; 0.590] |
|  2 | shap     | 740 |      0.2579 | [0.237; 0.278] |      0.3101 | [0.288; 0.332] |  0.8563 | [0.835; 0.874] |           0.2346 | [0.212; 0.255]      |           0.2798 | [0.257; 0.302]      |      0.3415 | [0.311; 0.369] |      0.0398 | [0.029; 0.050] | 0.533  | [0.518; 0.549] |          0.5489 | [0.531; 0.567]     | 0.2033 | [0.182; 0.225] |

**faithfulness_by_outcome**

| outcome   |     ig |   lime |   shap |
|:----------|-------:|-------:|-------:|
| FN        | 0.0986 | 0.3393 | 0.2657 |
| FP        | 0.2881 | 0.5733 | 0.5207 |
| TN        | 0.0278 | 0.0993 | 0.0778 |
| TP        | 0.3391 | 0.4203 | 0.3965 |

**faithfulness_by_pred**

|    | predikovana_trieda   | method   |   comp_gain |   naopc |   suff_gain |
|---:|:---------------------|:---------|------------:|--------:|------------:|
|  0 | netoxická            | ig       |      0.0306 |  0.3175 |      0.0227 |
|  1 | netoxická            | lime     |      0.1086 |  0.867  |      0.0502 |
|  2 | netoxická            | shap     |      0.0852 |  0.7569 |      0.047  |
|  3 | toxická              | ig       |      0.338  |  0.869  |      0.4671 |
|  4 | toxická              | lime     |      0.4237 |  0.9777 |      0.5339 |
|  5 | toxická              | shap     |      0.3992 |  0.94   |      0.5254 |

**faithfulness_by_length**

| dĺžka   |   ('mean', 'ig') |   ('mean', 'lime') |   ('mean', 'shap') |   ('count', 'ig') |   ('count', 'lime') |   ('count', 'shap') |
|:--------|-----------------:|-------------------:|-------------------:|------------------:|--------------------:|--------------------:|
| 5–15    |           0.2126 |             0.2876 |             0.2619 |               447 |                 447 |                 447 |
| < 5     |           0.1495 |             0.1807 |             0.1807 |               130 |                 130 |                 130 |
| > 15    |           0.2043 |             0.347  |             0.3085 |               163 |                 163 |                 163 |

**ig_diagnostics**

|    | baseline   |   completeness_ok | steps                               |   f_baseline_mean |   f_x_minus_f_baseline_mean |   unassigned_share_mean |   naopc_computed_share |
|---:|:-----------|------------------:|:------------------------------------|------------------:|----------------------------:|------------------------:|-----------------------:|
|  0 | mask       |                 1 | {300.0: 680, 1200.0: 59, 4800.0: 1} |          0.450586 |                    0.544906 |             0.000413692 |               0.981081 |

**lime_r2_median**

|    |   median_r2 |
|---:|------------:|
|  0 |    0.374175 |

**repeatability**

|    | method   | variant   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |   rel_sd | rel_sd_ci      |
|---:|:---------|:----------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|---------:|:---------------|
|  0 | lime     | 5 seedov  | 200 |     0.8205 | [0.799; 0.840] |      0.7374 | [0.701; 0.772] |             0.6231 | [0.580; 0.663]        |      0.1828 | [0.157; 0.213] |   0.1912 | [0.167; 0.219] |
|  1 | shap     | 5 seedov  | 200 |     1      | [1.000; 1.000] |      1      | [1.000; 1.000] |             1      | [1.000; 1.000]        |      0      | [0.000; 0.000] |   0      | [0.000; 0.000] |

**sensitivity**

|    | method   | variant            |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:-------------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | baseline mask→pad  | 200 |     0.3955 | [0.340; 0.443] |      0.4217 | [0.365; 0.471] |             0.3622 | [0.307; 0.413]        |      0.8248 | [0.772; 0.879] |
|  1 | ig       | baseline mask→zero | 200 |     0.3286 | [0.272; 0.388] |      0.3753 | [0.327; 0.427] |             0.3241 | [0.272; 0.379]        |      0.9296 | [0.881; 0.981] |
|  2 | ig       | n_steps 300+→1200  | 200 |     1      | [1.000; 1.000] |      1      | [1.000; 1.000] |             1      | [1.000; 1.000]        |      0.0003 | [0.000; 0.001] |
|  3 | lime     | num_samples ×2     | 200 |     0.8489 | [0.821; 0.871] |      0.7733 | [0.728; 0.818] |             0.6707 | [0.615; 0.723]        |      0.1479 | [0.124; 0.174] |
|  4 | lime     | num_samples ×4     | 200 |     0.8575 | [0.833; 0.879] |      0.7625 | [0.714; 0.807] |             0.6772 | [0.622; 0.726]        |      0.1376 | [0.116; 0.164] |
|  5 | shap     | max_evals ×2       | 200 |     0.9999 | [1.000; 1.000] |      0.9991 | [0.997; 1.000] |             0.9927 | [0.984; 0.999]        |      0.0007 | [0.000; 0.002] |
|  6 | shap     | max_evals ×4       | 200 |     0.9999 | [1.000; 1.000] |      0.9991 | [0.997; 1.000] |             0.9932 | [0.986; 0.999]        |      0.0007 | [0.000; 0.002] |

**model_flip_rate**

|    | perturbation   |   n |   flip_rate |   delta_p_mean |
|---:|:---------------|----:|------------:|---------------:|
|  0 | case           | 200 |      0.02   |         0.0191 |
|  1 | diacritics     | 159 |      0.0252 |         0.0232 |
|  2 | typo           | 197 |      0.0558 |         0.0621 |

**robustness**

|    | method   | perturbation   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:---------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | case           | 196 |     0.8173 | [0.782; 0.851] |      0.7637 | [0.717; 0.808] |             0.6844 | [0.633; 0.735]        |      0.3407 | [0.297; 0.382] |
|  1 | ig       | diacritics     | 155 |     0.872  | [0.839; 0.899] |      0.78   | [0.727; 0.829] |             0.7018 | [0.642; 0.764]        |      0.2493 | [0.212; 0.292] |
|  2 | ig       | typo           | 186 |     0.6591 | [0.601; 0.713] |      0.6621 | [0.611; 0.713] |             0.5456 | [0.489; 0.599]        |      0.588  | [0.530; 0.653] |
|  3 | lime     | case           | 196 |     0.8364 | [0.797; 0.873] |      0.794  | [0.750; 0.837] |             0.7055 | [0.652; 0.758]        |      0.2299 | [0.188; 0.275] |
|  4 | lime     | diacritics     | 155 |     0.9321 | [0.912; 0.952] |      0.8656 | [0.825; 0.904] |             0.766  | [0.707; 0.820]        |      0.1261 | [0.100; 0.157] |
|  5 | lime     | typo           | 186 |     0.7371 | [0.684; 0.786] |      0.6788 | [0.628; 0.728] |             0.5998 | [0.539; 0.657]        |      0.392  | [0.336; 0.450] |
|  6 | shap     | case           | 196 |     0.854  | [0.813; 0.891] |      0.7869 | [0.737; 0.833] |             0.7262 | [0.671; 0.779]        |      0.1865 | [0.143; 0.236] |
|  7 | shap     | diacritics     | 155 |     0.9478 | [0.932; 0.964] |      0.9304 | [0.901; 0.958] |             0.8826 | [0.841; 0.920]        |      0.1078 | [0.079; 0.140] |
|  8 | shap     | typo           | 186 |     0.7669 | [0.714; 0.813] |      0.7158 | [0.663; 0.765] |             0.6544 | [0.596; 0.709]        |      0.3688 | [0.306; 0.433] |

**robustness_vs_repeatability**

|    | method   |   robust_spearman |   robust_l2_change |   repeat_spearman |   repeat_l2_change | repeat_source                 |   excess_spearman_drop |
|---:|:---------|------------------:|-------------------:|------------------:|-------------------:|:------------------------------|-----------------------:|
|  0 | ig       |            0.7783 |             0.4    |            1      |             0      | deterministická (z definície) |                 0.2217 |
|  1 | lime     |            0.8296 |             0.256  |            0.8205 |             0.1828 | namerané                      |                -0.0092 |
|  2 | shap     |            0.8509 |             0.2269 |            1      |             0      | namerané                      |                 0.1491 |

**cross_seed**

|    | method   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | 366 |     0.6157 | [0.580; 0.652] |      0.604  | [0.566; 0.644] |             0.465  | [0.422; 0.509]        |      0.598  | [0.559; 0.639] |
|  1 | lime     | 366 |     0.7351 | [0.709; 0.758] |      0.6692 | [0.633; 0.705] |             0.5551 | [0.515; 0.596]        |      0.4059 | [0.375; 0.438] |
|  2 | shap     | 366 |     0.6841 | [0.655; 0.712] |      0.6315 | [0.594; 0.671] |             0.5179 | [0.474; 0.560]        |      0.524  | [0.486; 0.568] |

**cross_seed_pred_change**

|    | skupina                                              |   n_texts |   share | zmeny_podla_vysledku         |   spearman |   jaccard@k |
|---:|:-----------------------------------------------------|----------:|--------:|:-----------------------------|-----------:|------------:|
|  0 | všetky texty                                         |       200 |   1     | nan                          |   nan      |    nan      |
|  1 | seedy sa zhodujú (primárna analýza)                  |       183 |   0.915 | nan                          |   nan      |    nan      |
|  2 | predikcia sa medzi seedmi mení                       |        17 |   0.085 | {'TP': 11, 'TN': 5, 'FP': 1} |   nan      |    nan      |
|  3 | opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        17 | nan     | nan                          |     0.4113 |      0.4426 |
|  4 | opisne – zhoda vysvetlení pri zmene predikcie (lime) |        17 | nan     | nan                          |     0.6596 |      0.5139 |
|  5 | opisne – zhoda vysvetlení pri zmene predikcie (shap) |        17 | nan     | nan                          |     0.5576 |      0.4813 |

**method_agreement**

|    | pair      |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |
|---:|:----------|----:|-----------:|:---------------|------------:|:---------------|
|  0 | ig–lime   | 740 |     0.4256 | [0.400; 0.452] |      0.4639 | [0.437; 0.490] |
|  1 | ig–shap   | 740 |     0.3492 | [0.318; 0.379] |      0.3983 | [0.372; 0.424] |
|  2 | lime–shap | 740 |     0.6607 | [0.640; 0.677] |      0.5664 | [0.538; 0.592] |

## toxicsk / xlmr
**faithfulness**

|    | method   |   n |   comp_gain | comp_gain_ci   |   suff_gain | suff_gain_ci   |   naopc | naopc_ci       |   mask_comp_gain | mask_comp_gain_ci   |   mask_suff_gain | mask_suff_gain_ci   |   comp_aopc | comp_aopc_ci   |   suff_aopc | suff_aopc_ci   |   gini | gini_ci        |   eff_units_rel | eff_units_rel_ci   |    sec | sec_ci         |
|---:|:---------|----:|------------:|:---------------|------------:|:---------------|--------:|:---------------|-----------------:|:--------------------|-----------------:|:--------------------|------------:|:---------------|------------:|:---------------|-------:|:---------------|----------------:|:-------------------|-------:|:---------------|
|  0 | ig       | 740 |      0.1587 | [0.141; 0.178] |      0.2133 | [0.194; 0.232] |  0.5466 | [0.518; 0.573] |           0.1591 | [0.141; 0.178]      |           0.2205 | [0.202; 0.238]      |      0.2441 | [0.222; 0.268] |      0.1    | [0.083; 0.116] | 0.5054 | [0.495; 0.514] |          0.6161 | [0.606; 0.628]     | 1.1881 | [1.088; 1.348] |
|  1 | lime     | 740 |      0.294  | [0.275; 0.314] |      0.2846 | [0.266; 0.303] |  0.9193 | [0.909; 0.930] |           0.2675 | [0.247; 0.288]      |           0.2552 | [0.239; 0.272]      |      0.3794 | [0.353; 0.406] |      0.0287 | [0.018; 0.040] | 0.4308 | [0.419; 0.443] |          0.6856 | [0.672; 0.699]     | 0.6945 | [0.633; 0.760] |
|  2 | shap     | 740 |      0.2668 | [0.246; 0.287] |      0.2842 | [0.266; 0.303] |  0.8135 | [0.794; 0.833] |           0.2467 | [0.227; 0.267]      |           0.252  | [0.235; 0.269]      |      0.3522 | [0.326; 0.380] |      0.0291 | [0.019; 0.040] | 0.3954 | [0.382; 0.408] |          0.7115 | [0.698; 0.725]     | 0.2277 | [0.203; 0.253] |

**faithfulness_by_outcome**

| outcome   |     ig |   lime |   shap |
|:----------|-------:|-------:|-------:|
| FN        | 0.123  | 0.4024 | 0.3497 |
| FP        | 0.4479 | 0.572  | 0.5625 |
| TN        | 0.028  | 0.1208 | 0.0918 |
| TP        | 0.2633 | 0.419  | 0.3956 |

**faithfulness_by_pred**

|    | predikovana_trieda   | method   |   comp_gain |   naopc |   suff_gain |
|---:|:---------------------|:---------|------------:|--------:|------------:|
|  0 | netoxická            | ig       |      0.0392 |  0.3117 |      0.0442 |
|  1 | netoxická            | lime     |      0.1539 |  0.8651 |      0.0644 |
|  2 | netoxická            | shap     |      0.1221 |  0.7002 |      0.0576 |
|  3 | toxická              | ig       |      0.27   |  0.7727 |      0.371  |
|  4 | toxická              | lime     |      0.4246 |  0.9715 |      0.4899 |
|  5 | toxická              | shap     |      0.4017 |  0.9226 |      0.4955 |

**faithfulness_by_length**

| dĺžka   |   ('mean', 'ig') |   ('mean', 'lime') |   ('mean', 'shap') |   ('count', 'ig') |   ('count', 'lime') |   ('count', 'shap') |
|:--------|-----------------:|-------------------:|-------------------:|------------------:|--------------------:|--------------------:|
| 5–15    |           0.1771 |             0.3008 |             0.2718 |               447 |                 447 |                 447 |
| < 5     |           0.1135 |             0.1892 |             0.1864 |               130 |                 130 |                 130 |
| > 15    |           0.144  |             0.3588 |             0.3171 |               163 |                 163 |                 163 |

**ig_diagnostics**

|    | baseline   |   completeness_ok | steps                              |   f_baseline_mean |   f_x_minus_f_baseline_mean |   unassigned_share_mean |   naopc_computed_share |
|---:|:-----------|------------------:|:-----------------------------------|------------------:|----------------------------:|------------------------:|-----------------------:|
|  0 | mask       |          0.998649 | {300.0: 737, 1200.0: 2, 4800.0: 1} |           0.49479 |                    0.482933 |                       0 |               0.981081 |

**lime_r2_median**

|    |   median_r2 |
|---:|------------:|
|  0 |     0.46592 |

**repeatability**

|    | method   | variant   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |   rel_sd | rel_sd_ci      |
|---:|:---------|:----------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|---------:|:---------------|
|  0 | lime     | 5 seedov  | 200 |     0.8813 | [0.865; 0.899] |      0.8174 | [0.787; 0.847] |              0.705 | [0.663; 0.743]        |      0.1686 | [0.146; 0.195] |    0.167 | [0.147; 0.191] |
|  1 | shap     | 5 seedov  | 200 |     1      | [1.000; 1.000] |      1      | [1.000; 1.000] |              1     | [1.000; 1.000]        |      0      | [0.000; 0.000] |    0     | [0.000; 0.000] |

**sensitivity**

|    | method   | variant            |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:-------------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | baseline mask→pad  | 200 |     0.1603 | [0.096; 0.223] |      0.3193 | [0.271; 0.365] |             0.24   | [0.190; 0.287]        |      1.0903 | [1.040; 1.144] |
|  1 | ig       | baseline mask→zero | 200 |     0.196  | [0.128; 0.259] |      0.3394 | [0.289; 0.389] |             0.2399 | [0.190; 0.290]        |      1.0383 | [0.989; 1.096] |
|  2 | ig       | n_steps 300+→1200  | 200 |     1      | [1.000; 1.000] |      1      | [1.000; 1.000] |             1      | [1.000; 1.000]        |      0      | [0.000; 0.000] |
|  3 | lime     | num_samples ×2     | 200 |     0.9076 | [0.892; 0.924] |      0.8745 | [0.839; 0.907] |             0.7543 | [0.707; 0.801]        |      0.1349 | [0.116; 0.157] |
|  4 | lime     | num_samples ×4     | 200 |     0.9183 | [0.904; 0.933] |      0.8752 | [0.840; 0.907] |             0.7941 | [0.749; 0.837]        |      0.127  | [0.109; 0.149] |
|  5 | shap     | max_evals ×2       | 200 |     0.9995 | [0.999; 1.000] |      0.996  | [0.991; 0.999] |             0.9896 | [0.979; 0.998]        |      0.0037 | [0.001; 0.007] |
|  6 | shap     | max_evals ×4       | 200 |     0.9995 | [0.999; 1.000] |      0.996  | [0.991; 0.999] |             0.9896 | [0.979; 0.998]        |      0.0039 | [0.001; 0.007] |

**model_flip_rate**

|    | perturbation   |   n |   flip_rate |   delta_p_mean |
|---:|:---------------|----:|------------:|---------------:|
|  0 | case           | 200 |      0.045  |         0.0448 |
|  1 | diacritics     | 159 |      0.0252 |         0.0297 |
|  2 | typo           | 197 |      0.1371 |         0.1362 |

**robustness**

|    | method   | perturbation   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:---------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | case           | 191 |     0.7452 | [0.696; 0.789] |      0.7137 | [0.666; 0.765] |             0.637  | [0.583; 0.692]        |      0.4257 | [0.376; 0.482] |
|  1 | ig       | diacritics     | 155 |     0.7448 | [0.680; 0.800] |      0.7409 | [0.683; 0.793] |             0.6248 | [0.561; 0.687]        |      0.4086 | [0.351; 0.478] |
|  2 | ig       | typo           | 170 |     0.6688 | [0.602; 0.733] |      0.6346 | [0.578; 0.694] |             0.5088 | [0.445; 0.572]        |      0.5264 | [0.465; 0.588] |
|  3 | lime     | case           | 191 |     0.8535 | [0.822; 0.883] |      0.7648 | [0.719; 0.811] |             0.6718 | [0.621; 0.728]        |      0.3127 | [0.267; 0.355] |
|  4 | lime     | diacritics     | 155 |     0.8833 | [0.849; 0.912] |      0.7933 | [0.742; 0.844] |             0.7369 | [0.684; 0.795]        |      0.2409 | [0.198; 0.284] |
|  5 | lime     | typo           | 170 |     0.7294 | [0.672; 0.780] |      0.6925 | [0.639; 0.743] |             0.5731 | [0.512; 0.629]        |      0.4672 | [0.410; 0.526] |
|  6 | shap     | case           | 191 |     0.8533 | [0.820; 0.885] |      0.7642 | [0.714; 0.811] |             0.668  | [0.607; 0.720]        |      0.2196 | [0.181; 0.260] |
|  7 | shap     | diacritics     | 155 |     0.8762 | [0.837; 0.909] |      0.8134 | [0.763; 0.864] |             0.7454 | [0.684; 0.810]        |      0.2065 | [0.158; 0.258] |
|  8 | shap     | typo           | 170 |     0.7389 | [0.678; 0.789] |      0.6876 | [0.635; 0.741] |             0.5682 | [0.509; 0.636]        |      0.4458 | [0.385; 0.504] |

**robustness_vs_repeatability**

|    | method   |   robust_spearman |   robust_l2_change |   repeat_spearman |   repeat_l2_change | repeat_source                 |   excess_spearman_drop |
|---:|:---------|------------------:|-------------------:|------------------:|-------------------:|:------------------------------|-----------------------:|
|  0 | ig       |            0.7199 |             0.4537 |            1      |             0      | deterministická (z definície) |                 0.2801 |
|  1 | lime     |            0.8216 |             0.342  |            0.8813 |             0.1686 | namerané                      |                 0.0598 |
|  2 | shap     |            0.8225 |             0.2902 |            1      |             0      | namerané                      |                 0.1775 |

**cross_seed**

|    | method   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | 362 |     0.4527 | [0.406; 0.497] |      0.4751 | [0.435; 0.514] |             0.3735 | [0.331; 0.414]        |      0.7859 | [0.742; 0.832] |
|  1 | lime     | 362 |     0.7203 | [0.690; 0.747] |      0.6474 | [0.613; 0.681] |             0.5575 | [0.516; 0.596]        |      0.4775 | [0.444; 0.514] |
|  2 | shap     | 362 |     0.6232 | [0.587; 0.656] |      0.5614 | [0.521; 0.599] |             0.478  | [0.437; 0.519]        |      0.6116 | [0.573; 0.652] |

**cross_seed_pred_change**

|    | skupina                                              |   n_texts |   share | zmeny_podla_vysledku        |   spearman |   jaccard@k |
|---:|:-----------------------------------------------------|----------:|--------:|:----------------------------|-----------:|------------:|
|  0 | všetky texty                                         |       200 |   1     | nan                         |   nan      |    nan      |
|  1 | seedy sa zhodujú (primárna analýza)                  |       181 |   0.905 | nan                         |   nan      |    nan      |
|  2 | predikcia sa medzi seedmi mení                       |        19 |   0.095 | {'FN': 9, 'FP': 6, 'TN': 4} |   nan      |    nan      |
|  3 | opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        19 | nan     | nan                         |     0.3933 |      0.4122 |
|  4 | opisne – zhoda vysvetlení pri zmene predikcie (lime) |        19 | nan     | nan                         |     0.685  |      0.555  |
|  5 | opisne – zhoda vysvetlení pri zmene predikcie (shap) |        19 | nan     | nan                         |     0.6136 |      0.459  |

**method_agreement**

|    | pair      |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |
|---:|:----------|----:|-----------:|:---------------|------------:|:---------------|
|  0 | ig–lime   | 740 |     0.2967 | [0.267; 0.328] |      0.3901 | [0.367; 0.415] |
|  1 | ig–shap   | 740 |     0.2797 | [0.252; 0.307] |      0.3784 | [0.353; 0.404] |
|  2 | lime–shap | 740 |     0.6404 | [0.619; 0.664] |      0.603  | [0.576; 0.629] |

## hss / slovakbert
**faithfulness**

|    | method   |    n |   comp_gain | comp_gain_ci   |   suff_gain | suff_gain_ci   |   naopc | naopc_ci       |   mask_comp_gain | mask_comp_gain_ci   |   mask_suff_gain | mask_suff_gain_ci   |   comp_aopc | comp_aopc_ci   |   suff_aopc | suff_aopc_ci     |   gini | gini_ci        |   eff_units_rel | eff_units_rel_ci   |    sec | sec_ci         |
|---:|:---------|-----:|------------:|:---------------|------------:|:---------------|--------:|:---------------|-----------------:|:--------------------|-----------------:|:--------------------|------------:|:---------------|------------:|:-----------------|-------:|:---------------|----------------:|:-------------------|-------:|:---------------|
|  0 | ig       | 1233 |      0.1346 | [0.125; 0.145] |      0.1362 | [0.126; 0.147] |  0.6114 | [0.595; 0.628] |           0.1344 | [0.124; 0.144]      |           0.1433 | [0.133; 0.154]      |      0.1632 | [0.150; 0.176] |     -0.0019 | [-0.013; 0.008]  | 0.4646 | [0.458; 0.472] |          0.6692 | [0.661; 0.677]     | 1.2646 | [1.228; 1.298] |
|  1 | lime     | 1233 |      0.1995 | [0.190; 0.210] |      0.1537 | [0.143; 0.166] |  0.819  | [0.807; 0.830] |           0.173  | [0.164; 0.183]      |           0.1553 | [0.144; 0.166]      |      0.2282 | [0.216; 0.241] |     -0.0194 | [-0.029; -0.010] | 0.4777 | [0.470; 0.486] |          0.6459 | [0.637; 0.656]     | 1.0305 | [0.967; 1.089] |
|  2 | shap     | 1233 |      0.1813 | [0.171; 0.192] |      0.1581 | [0.146; 0.170] |  0.7836 | [0.771; 0.796] |           0.162  | [0.152; 0.172]      |           0.1518 | [0.141; 0.162]      |      0.21   | [0.197; 0.223] |     -0.0237 | [-0.033; -0.015] | 0.5121 | [0.503; 0.521] |          0.6035 | [0.593; 0.614]     | 0.383  | [0.354; 0.410] |

**faithfulness_by_outcome**

| outcome   |     ig |   lime |   shap |
|:----------|-------:|-------:|-------:|
| FN        | 0.0696 | 0.1611 | 0.1385 |
| FP        | 0.3198 | 0.3844 | 0.3751 |
| TN        | 0.0517 | 0.1114 | 0.0907 |
| TP        | 0.3105 | 0.3805 | 0.3667 |

**faithfulness_by_pred**

|    | predikovana_trieda   | method   |   comp_gain |   naopc |   suff_gain |
|---:|:---------------------|:---------|------------:|--------:|------------:|
|  0 | netoxická            | ig       |      0.0539 |  0.4921 |      0.03   |
|  1 | netoxická            | lime     |      0.1176 |  0.7587 |      0.0346 |
|  2 | netoxická            | shap     |      0.0966 |  0.7137 |      0.036  |
|  3 | toxická              | ig       |      0.3142 |  0.8834 |      0.3729 |
|  4 | toxická              | lime     |      0.3821 |  0.9565 |      0.4191 |
|  5 | toxická              | shap     |      0.37   |  0.9431 |      0.4301 |

**faithfulness_by_length**

| dĺžka   |   ('mean', 'ig') |   ('mean', 'lime') |   ('mean', 'shap') |   ('count', 'ig') |   ('count', 'lime') |   ('count', 'shap') |
|:--------|-----------------:|-------------------:|-------------------:|------------------:|--------------------:|--------------------:|
| 5–15    |           0.1156 |             0.1754 |             0.1577 |               706 |                 706 |                 706 |
| < 5     |           0.045  |             0.0659 |             0.0612 |                97 |                  97 |                  97 |
| > 15    |           0.1859 |             0.2694 |             0.2471 |               430 |                 430 |                 430 |

**ig_diagnostics**

|    | baseline   |   completeness_ok | steps         |   f_baseline_mean |   f_x_minus_f_baseline_mean |   unassigned_share_mean |   naopc_computed_share |
|---:|:-----------|------------------:|:--------------|------------------:|----------------------------:|------------------------:|-----------------------:|
|  0 | mask       |                 1 | {300.0: 1233} |          0.668693 |                    0.182125 |                       0 |               0.947283 |

**lime_r2_median**

|    |   median_r2 |
|---:|------------:|
|  0 |    0.629268 |

**repeatability**

|    | method   | variant   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |   rel_sd | rel_sd_ci      |
|---:|:---------|:----------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|---------:|:---------------|
|  0 | lime     | 5 seedov  | 199 |      0.918 | [0.901; 0.932] |      0.8445 | [0.819; 0.868] |              0.738 | [0.699; 0.777]        |      0.1423 | [0.129; 0.157] |   0.1374 | [0.125; 0.151] |
|  1 | shap     | 5 seedov  | 199 |      1     | [1.000; 1.000] |      1      | [1.000; 1.000] |              1     | [1.000; 1.000]        |      0      | [0.000; 0.000] |   0      | [0.000; 0.000] |

**sensitivity**

|    | method   | variant            |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:-------------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | baseline mask→pad  | 199 |     0.3486 | [0.302; 0.400] |      0.3288 | [0.289; 0.373] |             0.2329 | [0.192; 0.281]        |      0.9573 | [0.906; 1.009] |
|  1 | ig       | baseline mask→zero | 199 |     0.3022 | [0.250; 0.357] |      0.308  | [0.272; 0.348] |             0.2041 | [0.164; 0.246]        |      1.0417 | [0.991; 1.088] |
|  2 | ig       | n_steps 300+→1200  | 199 |     1      | [1.000; 1.000] |      1      | [1.000; 1.000] |             1      | [1.000; 1.000]        |      0      | [0.000; 0.000] |
|  3 | lime     | num_samples ×2     | 199 |     0.9391 | [0.925; 0.951] |      0.8559 | [0.822; 0.888] |             0.7478 | [0.704; 0.792]        |      0.1151 | [0.104; 0.128] |
|  4 | lime     | num_samples ×4     | 199 |     0.9332 | [0.908; 0.951] |      0.873  | [0.841; 0.901] |             0.7818 | [0.737; 0.822]        |      0.1078 | [0.097; 0.119] |
|  5 | shap     | max_evals ×2       | 199 |     0.9932 | [0.990; 0.996] |      0.974  | [0.962; 0.985] |             0.9356 | [0.906; 0.962]        |      0.0193 | [0.012; 0.028] |
|  6 | shap     | max_evals ×4       | 199 |     0.9911 | [0.987; 0.995] |      0.972  | [0.959; 0.984] |             0.9326 | [0.902; 0.960]        |      0.0229 | [0.014; 0.033] |

**model_flip_rate**

|    | perturbation   |   n |   flip_rate |   delta_p_mean |
|---:|:---------------|----:|------------:|---------------:|
|  0 | case           | 199 |      0.0201 |         0.0209 |
|  1 | diacritics     | 150 |      0.0467 |         0.0237 |
|  2 | typo           | 196 |      0.0969 |         0.0632 |

**robustness**

|    | method   | perturbation   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:---------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | case           | 195 |     0.8745 | [0.844; 0.899] |      0.7606 | [0.721; 0.800] |             0.6729 | [0.628; 0.721]        |      0.2828 | [0.248; 0.318] |
|  1 | ig       | diacritics     | 143 |     0.9213 | [0.893; 0.945] |      0.8702 | [0.832; 0.909] |             0.7312 | [0.678; 0.785]        |      0.2182 | [0.178; 0.260] |
|  2 | ig       | typo           | 177 |     0.7437 | [0.696; 0.786] |      0.6554 | [0.609; 0.701] |             0.4953 | [0.441; 0.550]        |      0.5599 | [0.503; 0.615] |
|  3 | lime     | case           | 195 |     0.8966 | [0.866; 0.922] |      0.8483 | [0.811; 0.882] |             0.6998 | [0.644; 0.749]        |      0.2429 | [0.211; 0.278] |
|  4 | lime     | diacritics     | 143 |     0.925  | [0.902; 0.944] |      0.8435 | [0.802; 0.883] |             0.7104 | [0.659; 0.764]        |      0.1812 | [0.153; 0.210] |
|  5 | lime     | typo           | 177 |     0.7918 | [0.749; 0.830] |      0.7038 | [0.655; 0.747] |             0.5466 | [0.490; 0.606]        |      0.4154 | [0.369; 0.466] |
|  6 | shap     | case           | 195 |     0.9098 | [0.890; 0.928] |      0.8458 | [0.809; 0.880] |             0.7235 | [0.670; 0.775]        |      0.2023 | [0.175; 0.234] |
|  7 | shap     | diacritics     | 143 |     0.925  | [0.898; 0.947] |      0.8064 | [0.763; 0.848] |             0.6546 | [0.600; 0.715]        |      0.1806 | [0.150; 0.214] |
|  8 | shap     | typo           | 177 |     0.7893 | [0.748; 0.827] |      0.6799 | [0.632; 0.726] |             0.5383 | [0.483; 0.598]        |      0.4198 | [0.371; 0.469] |

**robustness_vs_repeatability**

|    | method   |   robust_spearman |   robust_l2_change |   repeat_spearman |   repeat_l2_change | repeat_source                 |   excess_spearman_drop |
|---:|:---------|------------------:|-------------------:|------------------:|-------------------:|:------------------------------|-----------------------:|
|  0 | ig       |            0.8425 |             0.3601 |             1     |             0      | deterministická (z definície) |                 0.1575 |
|  1 | lime     |            0.8685 |             0.2851 |             0.918 |             0.1423 | namerané                      |                 0.0496 |
|  2 | shap     |            0.8726 |             0.271  |             1     |             0      | namerané                      |                 0.1274 |

**cross_seed**

|    | method   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | 358 |     0.5368 | [0.499; 0.570] |      0.4664 | [0.432; 0.499] |             0.3083 | [0.271; 0.346]        |      0.7918 | [0.753; 0.832] |
|  1 | lime     | 358 |     0.7409 | [0.713; 0.769] |      0.6238 | [0.590; 0.658] |             0.4407 | [0.404; 0.480]        |      0.5131 | [0.482; 0.544] |
|  2 | shap     | 358 |     0.6736 | [0.646; 0.703] |      0.5661 | [0.532; 0.599] |             0.4284 | [0.391; 0.465]        |      0.6683 | [0.632; 0.706] |

**cross_seed_pred_change**

|    | skupina                                              |   n_texts |    share | zmeny_podla_vysledku        |   spearman |   jaccard@k |
|---:|:-----------------------------------------------------|----------:|---------:|:----------------------------|-----------:|------------:|
|  0 | všetky texty                                         |       199 |   1      | nan                         |   nan      |    nan      |
|  1 | seedy sa zhodujú (primárna analýza)                  |       179 |   0.8995 | nan                         |   nan      |    nan      |
|  2 | predikcia sa medzi seedmi mení                       |        20 |   0.1005 | {'TP': 9, 'FP': 7, 'TN': 4} |   nan      |    nan      |
|  3 | opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        20 | nan      | nan                         |     0.4912 |      0.435  |
|  4 | opisne – zhoda vysvetlení pri zmene predikcie (lime) |        20 | nan      | nan                         |     0.7808 |      0.6653 |
|  5 | opisne – zhoda vysvetlení pri zmene predikcie (shap) |        20 | nan      | nan                         |     0.6949 |      0.5653 |

**method_agreement**

|    | pair      |    n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |
|---:|:----------|-----:|-----------:|:---------------|------------:|:---------------|
|  0 | ig–lime   | 1233 |     0.4689 | [0.451; 0.487] |      0.4346 | [0.416; 0.452] |
|  1 | ig–shap   | 1233 |     0.4428 | [0.425; 0.461] |      0.4076 | [0.390; 0.425] |
|  2 | lime–shap | 1233 |     0.7479 | [0.737; 0.759] |      0.6336 | [0.617; 0.650] |

## hss / xlmr
**faithfulness**

|    | method   |    n |   comp_gain | comp_gain_ci   |   suff_gain | suff_gain_ci   |   naopc | naopc_ci       |   mask_comp_gain | mask_comp_gain_ci   |   mask_suff_gain | mask_suff_gain_ci   |   comp_aopc | comp_aopc_ci   |   suff_aopc | suff_aopc_ci   |   gini | gini_ci        |   eff_units_rel | eff_units_rel_ci   |    sec | sec_ci         |
|---:|:---------|-----:|------------:|:---------------|------------:|:---------------|--------:|:---------------|-----------------:|:--------------------|-----------------:|:--------------------|------------:|:---------------|------------:|:---------------|-------:|:---------------|----------------:|:-------------------|-------:|:---------------|
|  0 | ig       | 1233 |      0.1143 | [0.106; 0.123] |      0.0863 | [0.079; 0.094] |  0.5994 | [0.584; 0.614] |           0.1165 | [0.109; 0.125]      |           0.1039 | [0.096; 0.111]      |      0.1506 | [0.140; 0.162] |      0.0438 | [0.033; 0.056] | 0.4526 | [0.446; 0.459] |          0.6848 | [0.678; 0.692]     | 1.3203 | [1.228; 1.443] |
|  1 | lime     | 1233 |      0.2127 | [0.204; 0.222] |      0.1112 | [0.104; 0.119] |  0.8208 | [0.811; 0.831] |           0.1794 | [0.170; 0.189]      |           0.1193 | [0.112; 0.127]      |      0.249  | [0.238; 0.261] |      0.0189 | [0.008; 0.030] | 0.4576 | [0.451; 0.465] |          0.6749 | [0.667; 0.683]     | 0.969  | [0.911; 1.025] |
|  2 | shap     | 1233 |      0.1856 | [0.177; 0.196] |      0.1161 | [0.108; 0.124] |  0.7638 | [0.751; 0.775] |           0.163  | [0.154; 0.173]      |           0.1168 | [0.109; 0.124]      |      0.2219 | [0.211; 0.234] |      0.014  | [0.003; 0.025] | 0.4287 | [0.421; 0.437] |          0.7004 | [0.691; 0.709]     | 0.3726 | [0.345; 0.398] |

**faithfulness_by_outcome**

| outcome   |     ig |   lime |   shap |
|:----------|-------:|-------:|-------:|
| FN        | 0.0783 | 0.2104 | 0.1794 |
| FP        | 0.2704 | 0.3704 | 0.3546 |
| TN        | 0.0556 | 0.1438 | 0.1126 |
| TP        | 0.2356 | 0.348  | 0.3297 |

**faithfulness_by_pred**

|    | predikovana_trieda   | method   |   comp_gain |   naopc |   suff_gain |
|---:|:---------------------|:---------|------------:|--------:|------------:|
|  0 | netoxická            | ig       |      0.0591 |  0.5123 |      0.031  |
|  1 | netoxická            | lime     |      0.1539 |  0.7737 |      0.0449 |
|  2 | netoxická            | shap     |      0.1227 |  0.7    |      0.048  |
|  3 | toxická              | ig       |      0.2504 |  0.8169 |      0.2226 |
|  4 | toxická              | lime     |      0.3576 |  0.9385 |      0.2744 |
|  5 | toxická              | shap     |      0.3404 |  0.9232 |      0.2837 |

**faithfulness_by_length**

| dĺžka   |   ('mean', 'ig') |   ('mean', 'lime') |   ('mean', 'shap') |   ('count', 'ig') |   ('count', 'lime') |   ('count', 'shap') |
|:--------|-----------------:|-------------------:|-------------------:|------------------:|--------------------:|--------------------:|
| 5–15    |           0.0925 |             0.1738 |             0.1502 |               706 |                 706 |                 706 |
| < 5     |           0.0307 |             0.0705 |             0.0622 |                97 |                  97 |                  97 |
| > 15    |           0.169  |             0.3086 |             0.2716 |               430 |                 430 |                 430 |

**ig_diagnostics**

|    | baseline   |   completeness_ok | steps                               |   f_baseline_mean |   f_x_minus_f_baseline_mean |   unassigned_share_mean |   naopc_computed_share |
|---:|:-----------|------------------:|:------------------------------------|------------------:|----------------------------:|------------------------:|-----------------------:|
|  0 | mask       |          0.999189 | {300.0: 1226, 1200.0: 4, 4800.0: 3} |          0.678329 |                    0.148901 |                       0 |               0.947283 |

**lime_r2_median**

|    |   median_r2 |
|---:|------------:|
|  0 |    0.598625 |

**repeatability**

|    | method   | variant   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |   rel_sd | rel_sd_ci      |
|---:|:---------|:----------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|---------:|:---------------|
|  0 | lime     | 5 seedov  | 199 |      0.933 | [0.924; 0.942] |      0.8466 | [0.820; 0.871] |             0.7263 | [0.688; 0.764]        |      0.1513 | [0.137; 0.166] |   0.1409 | [0.128; 0.154] |
|  1 | shap     | 5 seedov  | 199 |      1     | [1.000; 1.000] |      1      | [1.000; 1.000] |             1      | [1.000; 1.000]        |      0      | [0.000; 0.000] |   0      | [0.000; 0.000] |

**sensitivity**

|    | method   | variant            |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:-------------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | baseline mask→pad  | 199 |     0.3361 | [0.293; 0.382] |      0.3247 | [0.284; 0.368] |             0.2207 | [0.179; 0.266]        |      1.0411 | [0.996; 1.087] |
|  1 | ig       | baseline mask→zero | 199 |     0.3436 | [0.293; 0.393] |      0.3212 | [0.281; 0.365] |             0.2131 | [0.172; 0.256]        |      1.0089 | [0.963; 1.055] |
|  2 | ig       | n_steps 300+→1200  | 199 |     0.998  | [0.994; 1.000] |      1      | [1.000; 1.000] |             0.995  | [0.985; 1.000]        |      0.0087 | [0.000; 0.022] |
|  3 | lime     | num_samples ×2     | 199 |     0.9516 | [0.944; 0.959] |      0.8786 | [0.848; 0.907] |             0.7748 | [0.733; 0.815]        |      0.1188 | [0.107; 0.132] |
|  4 | lime     | num_samples ×4     | 199 |     0.9553 | [0.947; 0.963] |      0.8978 | [0.870; 0.924] |             0.7894 | [0.746; 0.827]        |      0.1117 | [0.100; 0.124] |
|  5 | shap     | max_evals ×2       | 199 |     0.9931 | [0.989; 0.996] |      0.9746 | [0.962; 0.985] |             0.9346 | [0.906; 0.963]        |      0.0208 | [0.012; 0.030] |
|  6 | shap     | max_evals ×4       | 199 |     0.9905 | [0.985; 0.995] |      0.9704 | [0.956; 0.983] |             0.927  | [0.896; 0.957]        |      0.025  | [0.015; 0.037] |

**model_flip_rate**

|    | perturbation   |   n |   flip_rate |   delta_p_mean |
|---:|:---------------|----:|------------:|---------------:|
|  0 | case           | 199 |      0.0653 |         0.0417 |
|  1 | diacritics     | 150 |      0.0667 |         0.0453 |
|  2 | typo           | 196 |      0.1122 |         0.0924 |

**robustness**

|    | method   | perturbation   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|:---------------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | case           | 186 |     0.8198 | [0.773; 0.856] |      0.6927 | [0.643; 0.735] |             0.5321 | [0.475; 0.585]        |      0.3793 | [0.339; 0.429] |
|  1 | ig       | diacritics     | 140 |     0.816  | [0.767; 0.854] |      0.69   | [0.640; 0.743] |             0.5478 | [0.489; 0.607]        |      0.4013 | [0.349; 0.456] |
|  2 | ig       | typo           | 174 |     0.713  | [0.661; 0.763] |      0.6173 | [0.566; 0.668] |             0.4713 | [0.418; 0.525]        |      0.5442 | [0.488; 0.603] |
|  3 | lime     | case           | 186 |     0.8683 | [0.837; 0.899] |      0.7786 | [0.734; 0.822] |             0.642  | [0.589; 0.693]        |      0.2972 | [0.256; 0.343] |
|  4 | lime     | diacritics     | 140 |     0.8572 | [0.818; 0.891] |      0.7512 | [0.698; 0.800] |             0.6227 | [0.559; 0.681]        |      0.3212 | [0.274; 0.372] |
|  5 | lime     | typo           | 174 |     0.7314 | [0.681; 0.782] |      0.6429 | [0.592; 0.696] |             0.4743 | [0.416; 0.533]        |      0.5251 | [0.470; 0.580] |
|  6 | shap     | case           | 186 |     0.8541 | [0.815; 0.891] |      0.777  | [0.731; 0.820] |             0.6232 | [0.572; 0.677]        |      0.2386 | [0.211; 0.270] |
|  7 | shap     | diacritics     | 140 |     0.8259 | [0.783; 0.866] |      0.7449 | [0.694; 0.799] |             0.5749 | [0.511; 0.641]        |      0.3165 | [0.273; 0.366] |
|  8 | shap     | typo           | 174 |     0.7454 | [0.705; 0.787] |      0.6521 | [0.602; 0.698] |             0.4546 | [0.396; 0.510]        |      0.4817 | [0.436; 0.530] |

**robustness_vs_repeatability**

|    | method   |   robust_spearman |   robust_l2_change |   repeat_spearman |   repeat_l2_change | repeat_source                 |   excess_spearman_drop |
|---:|:---------|------------------:|-------------------:|------------------:|-------------------:|:------------------------------|-----------------------:|
|  0 | ig       |            0.7816 |             0.4429 |             1     |             0      | deterministická (z definície) |                 0.2184 |
|  1 | lime     |            0.8176 |             0.3832 |             0.933 |             0.1513 | namerané                      |                 0.1155 |
|  2 | shap     |            0.8084 |             0.345  |             1     |             0      | namerané                      |                 0.1916 |

**cross_seed**

|    | method   |   n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |   rank_agreement@k | rank_agreement@k_ci   |   l2_change | l2_change_ci   |
|---:|:---------|----:|-----------:|:---------------|------------:|:---------------|-------------------:|:----------------------|------------:|:---------------|
|  0 | ig       | 354 |     0.5061 | [0.473; 0.537] |      0.4291 | [0.393; 0.463] |             0.3057 | [0.269; 0.345]        |      0.8836 | [0.847; 0.924] |
|  1 | lime     | 354 |     0.6354 | [0.599; 0.669] |      0.5328 | [0.497; 0.566] |             0.3618 | [0.324; 0.402]        |      0.6661 | [0.629; 0.708] |
|  2 | shap     | 354 |     0.5462 | [0.509; 0.577] |      0.4624 | [0.429; 0.493] |             0.3291 | [0.293; 0.367]        |      0.682  | [0.649; 0.716] |

**cross_seed_pred_change**

|    | skupina                                              |   n_texts |    share | zmeny_podla_vysledku                  |   spearman |   jaccard@k |
|---:|:-----------------------------------------------------|----------:|---------:|:--------------------------------------|-----------:|------------:|
|  0 | všetky texty                                         |       199 |   1      | nan                                   |   nan      |    nan      |
|  1 | seedy sa zhodujú (primárna analýza)                  |       177 |   0.8894 | nan                                   |   nan      |    nan      |
|  2 | predikcia sa medzi seedmi mení                       |        22 |   0.1106 | {'FP': 12, 'TP': 6, 'TN': 3, 'FN': 1} |   nan      |    nan      |
|  3 | opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        22 | nan      | nan                                   |     0.5052 |      0.5402 |
|  4 | opisne – zhoda vysvetlení pri zmene predikcie (lime) |        22 | nan      | nan                                   |     0.7469 |      0.6094 |
|  5 | opisne – zhoda vysvetlení pri zmene predikcie (shap) |        22 | nan      | nan                                   |     0.6406 |      0.6494 |

**method_agreement**

|    | pair      |    n |   spearman | spearman_ci    |   jaccard@k | jaccard@k_ci   |
|---:|:----------|-----:|-----------:|:---------------|------------:|:---------------|
|  0 | ig–lime   | 1233 |     0.3713 | [0.352; 0.390] |      0.3658 | [0.350; 0.383] |
|  1 | ig–shap   | 1233 |     0.3384 | [0.317; 0.358] |      0.3439 | [0.326; 0.361] |
|  2 | lime–shap | 1233 |     0.6915 | [0.678; 0.706] |      0.5624 | [0.545; 0.581] |
