| skupina                                              |   n_texts |   share | zmeny_podla_vysledku        |   spearman |   jaccard@k |
|:-----------------------------------------------------|----------:|--------:|:----------------------------|-----------:|------------:|
| všetky texty                                         |       200 |   1     | nan                         |   nan      |    nan      |
| seedy sa zhodujú (primárna analýza)                  |       181 |   0.905 | nan                         |   nan      |    nan      |
| predikcia sa medzi seedmi mení                       |        19 |   0.095 | {'FN': 9, 'FP': 6, 'TN': 4} |   nan      |    nan      |
| opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        19 | nan     | nan                         |     0.3933 |      0.4122 |
| opisne – zhoda vysvetlení pri zmene predikcie (lime) |        19 | nan     | nan                         |     0.685  |      0.555  |
| opisne – zhoda vysvetlení pri zmene predikcie (shap) |        19 | nan     | nan                         |     0.6136 |      0.459  |