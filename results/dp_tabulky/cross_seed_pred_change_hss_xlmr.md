| skupina                                              |   n_texts |    share | zmeny_podla_vysledku                  |   spearman |   jaccard@k |
|:-----------------------------------------------------|----------:|---------:|:--------------------------------------|-----------:|------------:|
| všetky texty                                         |       199 |   1      | nan                                   |   nan      |    nan      |
| seedy sa zhodujú (primárna analýza)                  |       177 |   0.8894 | nan                                   |   nan      |    nan      |
| predikcia sa medzi seedmi mení                       |        22 |   0.1106 | {'FP': 12, 'TP': 6, 'TN': 3, 'FN': 1} |   nan      |    nan      |
| opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        22 | nan      | nan                                   |     0.5052 |      0.5402 |
| opisne – zhoda vysvetlení pri zmene predikcie (lime) |        22 | nan      | nan                                   |     0.7469 |      0.6094 |
| opisne – zhoda vysvetlení pri zmene predikcie (shap) |        22 | nan      | nan                                   |     0.6406 |      0.6494 |