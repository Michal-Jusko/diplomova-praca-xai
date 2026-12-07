| skupina                                              |   n_texts |   share | zmeny_podla_vysledku         |   spearman |   jaccard@k |
|:-----------------------------------------------------|----------:|--------:|:-----------------------------|-----------:|------------:|
| všetky texty                                         |       200 |   1     | nan                          |   nan      |    nan      |
| seedy sa zhodujú (primárna analýza)                  |       183 |   0.915 | nan                          |   nan      |    nan      |
| predikcia sa medzi seedmi mení                       |        17 |   0.085 | {'TP': 11, 'TN': 5, 'FP': 1} |   nan      |    nan      |
| opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        17 | nan     | nan                          |     0.4113 |      0.4426 |
| opisne – zhoda vysvetlení pri zmene predikcie (lime) |        17 | nan     | nan                          |     0.6596 |      0.5139 |
| opisne – zhoda vysvetlení pri zmene predikcie (shap) |        17 | nan     | nan                          |     0.5576 |      0.4813 |