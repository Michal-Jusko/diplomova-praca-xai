| skupina                                              |   n_texts |    share | zmeny_podla_vysledku        |   spearman |   jaccard@k |
|:-----------------------------------------------------|----------:|---------:|:----------------------------|-----------:|------------:|
| všetky texty                                         |       199 |   1      | nan                         |   nan      |    nan      |
| seedy sa zhodujú (primárna analýza)                  |       179 |   0.8995 | nan                         |   nan      |    nan      |
| predikcia sa medzi seedmi mení                       |        20 |   0.1005 | {'TP': 9, 'FP': 7, 'TN': 4} |   nan      |    nan      |
| opisne – zhoda vysvetlení pri zmene predikcie (ig)   |        20 | nan      | nan                         |     0.4912 |      0.435  |
| opisne – zhoda vysvetlení pri zmene predikcie (lime) |        20 | nan      | nan                         |     0.7808 |      0.6653 |
| opisne – zhoda vysvetlení pri zmene predikcie (shap) |        20 | nan      | nan                         |     0.6949 |      0.5653 |