# Porovnanie a validácia metód XAI pre detekciu toxického obsahu v slovenčine

Zdrojové kódy k diplomovej práci (TUKE). Práca porovnáva tri metódy vysvetliteľnej umelej inteligencie (LIME, SHAP, Integrated Gradients) na dvoch transformerových klasifikátoroch toxického obsahu v slovenčine a hodnotí kvalitu vysvetlení z pohľadu vernosti, stability a interpretovateľnosti.

## Čo experiment robí

| Časť | Obsah |
|---|---|
| Modely | SlovakBERT (`gerulata/slovakbert`) a XLM-R base (`FacebookAI/xlm-roberta-base`) |
| Datasety | ToxicSK (`TUKE-KEMT/toxic-sk`) a hate_speech_slovak (`TUKE-KEMT/hate_speech_slovak`) |
| Tréning | ladenie learning rate na validácii, potom 3 seedy (42, 43, 44) → 12 modelov |
| XAI | LIME, SHAP (Partition), Integrated Gradients (baseline `<mask>`) |
| Vernosť | comprehensiveness, sufficiency, AOPC, NAOPC |
| Stabilita | opakovateľnosť, citlivosť na nastavenie, robustnosť na preklepy, stabilita naprieč seedmi |
| Štatistika | McNemar, párový bootstrap, Friedman + Wilcoxon s Holmovou korekciou, Kendallovo W |
| Doplnkový test | vplyv anonymizovaných zmienok `userNNNN` (dáta → model → vysvetlenia) |

Nastavenia XAI boli vybrané iba na validačných dátach a zmrazené (`results/xai_settings_frozen.json`) pred spustením na testovacích dátach.

## Štruktúra repozitára

```
xaisk.py                     knižnica: dáta, tréning, XAI, metriky, testy, tabuľky a grafy
notebooks/
  final_experiment.ipynb     časti A–C v Google Colab (dáta, tréning, pilot na validácii)
  kaggle_cast_C.ipynb        časť C na Kaggle (pilot a výber nastavení XAI)
  kaggle_final_CDE.ipynb     časti C5–E na Kaggle (zmrazenie, XAI na teste na 2 GPU, súhrny)
  kaggle_final_CDE_beh_2026-12-01.ipynb   vykonaný finálny beh s výstupmi
scripts/                     zabalenie a nahratie dát z Google Drive do súkromného Kaggle datasetu
tools/build_notebooks/       skripty, ktoré generujú notebooky z jednotlivých buniek
results/                     súhrnné výsledky: tabuľky, grafy, štatistické testy, manifesty behov
docs/ZMENY_v4.md             prehľad zmien v kóde podľa spätnej väzby školiteľa
```

## Spustenie

1. Otvor `notebooks/final_experiment.ipynb` v Google Colab s GPU a spusti časti A–B (príprava dát a tréning). Výstupy sa ukladajú na Google Drive do `MyDrive/diplomka_xai/k5/`.
2. Časť C (pilot na validácii) a časti D–E (XAI na teste a vyhodnotenie) boli spustené na Kaggle: dáta sa nahrajú skriptami v `scripts/` do súkromného Kaggle datasetu a spustí sa `kaggle_cast_C.ipynb`, potom `kaggle_final_CDE.ipynb` (2× GPU T4).
3. Notebooky sú obnoviteľné: po prerušení pokračujú od posledného dokončeného textu.

Hlavné knižnice (ostatné sú predinštalované v Colabe/Kaggle):

```
pip install -r requirements.txt
```

## Výsledky

Súhrnné výsledky sú v `results/`:

- `rq1_*.csv`, `classification_*.csv` – klasifikácia (RQ1),
- `xai/rq2_tests.csv`, `xai/rq3_*.csv`, `xai/final_vysledky.md` – porovnanie metód a konzistentnosť (RQ2, RQ3),
- `xai/user_token_*.csv` – test zmienok `userNNNN`,
- `dp_tabulky/`, `dp_grafy/` – tabuľky a grafy použité v práci,
- `pilot_val/` – výber nastavení XAI na validácii.

Natrénované modely a vysvetlenia pre jednotlivé texty nie sú súčasťou repozitára pre veľkosť a pretože obsahujú texty z datasetov. Datasety sú verejne dostupné na Hugging Face pod uvedenými identifikátormi.

## Použitie nástrojov umelej inteligencie

Pri tvorbe zdrojového kódu bol ako pomocný nástroj použitý AI asistent Claude (Anthropic); experiment spustil, výsledky overil a interpretoval autor.

## Autor

Michal Jusko, Technická univerzita v Košiciach, 2026
