# xaisk v4 – zmeny podľa feedbacku k 3. konzultácii (30. 11. 2026)

Značky zodpovedajú komentárom v kóde. Značky z v3 ([Bn], [On]) zostávajú. Nové:
- **[Pn]** = n-tý postreh k prezentácii,
- **[Qn]** = odpoveď na n-tú otázku,
- **[Tn]** = n-tá úloha do 4. konzultácie (T9 = písanie kapitol, tabuľky a grafy z výstupov).

## Postrehy k prezentácii

| Bod | Čo bolo (v3) | Čo je teraz (v4) | Kde v kóde |
|---|---|---|---|
| P1 | Záver RQ1 bol „robustný“, iba ak bol smer rovnaký vo všetkých seedoch **a** bootstrap CI v každom seede neobsahoval 0. | Záver stojí na **konzistentnosti smeru** cez 3 seedy a na **súhrnnej veľkosti** rozdielu: priemer cez seedy a pooled bootstrap testovacích textov. CI a McNemar pre jednotlivé seedy sa len reportujú. Variabilita tréningu sa iba opisuje (min–max), nerobí sa z nej inferencia. | `pooled_seed_bootstrap_f1_diff`, `rq1_summary`, bunka B2 |
| P2 | IG bol v opakovateľnosti s 2 behmi „na overenie“, že zhoda = 1. | IG sa v opakovateľnosti nepočíta ani neporovnáva (`repeat_methods = ("lime", "shap")`). Pri IG sa skúma len citlivosť na baseline a n_steps. V tabuľke robustnosť vs. opakovateľnosť má IG „dno šumu“ 0 s označením „deterministická (z definície)“. | `Config.repeat_methods`, `run_xai`, `summarize_xai` |
| P3 | Cross-seed sa počítal na textoch, kde sa *aspoň jeden* iný seed zhodol s hlavným. | Primárna analýza beží iba na textoch, kde **všetky 3 seedy** predikujú tú istú triedu. Pri porovnaní modelov sa použije prienik takých textov pre oba modely. Texty, kde sa predikcia mení, sa evidujú zvlášť: počet, podiel, TP/TN/FP/FN a zhoda vysvetlení iba opisne. | `cross_seed_flag`, `cross_seed_summary`, `compare_models_cross_seed` |
| P4 | RQ3 = porovnanie modelov (Wilcoxon) + poznámka k datasetom. | **Nové znenie RQ3:** konzistentnosť zistení o relatívnej kvalite metód naprieč modelmi a dvoma aplikačnými nastaveniami. Každé nastavenie (dataset × model) sa vyhodnotí zvlášť. Potom sa porovná poradie metód (priemerné poradie, rovnaká najlepšia metóda / celé poradie, Kendallovo W naprieč nastaveniami) a rozsah veľkostí efektu r. **Medzi datasetmi sa nerobí žiadny test.** | `friedman_wilcoxon` (mean_ranks, order), `rq3_consistency`, bunka RQ3 |
| P5 | Krok B: odstránenie a prečíslovanie. | Pribudla **štandardizácia všetkých zmienok na `user`**. Rozklad efektu: identifikátor (originál vs. `user`), prítomnosť zmienky (`user` vs. odstránenie), celkový efekt a prečíslovanie. Pribudla aj kontrola tokenizácie `user` v oboch modeloch. | `user_token_counterfactual`, `user_token_effects`, `user_token_tokenization` |

## Odpovede na otázky

| Bod | Zmena | Kde v kóde |
|---|---|---|
| Q1 | `<mask>` zostáva hlavnou baseline, ale v kóde ani v texte sa neoznačuje za neutrálnu. Na validation sa kontroluje výstup all-mask vstupu: rozdelenie p(toxické \| x′) a podiel extrémnych hodnôt (< 0,1 alebo > 0,9). Zero a pad slúžia ako analýza citlivosti. Po zmrazení sa baseline nemení. | `ig_baseline_diagnostics` (share_extreme), `ig_baseline_check`, bunky C1 a C3 |
| Q2 | Batch size sa neladí. Efektívny batch je rovnaký pre oba modely (16). Ak dôjde pamäť, `BATCH_PER_GPU = 8` a gradient accumulation 2×. Rozvrh lr je prepočítaný na kroky optimalizátora. Efektívny batch sa zapisuje do manifestu aj do ladenia a notebook kontroluje, že sú rovnaké. | `Config.effective_batch_size`, `train_model`, bunky A2 a B1 |
| Q3 | Pevné prahy 0,8 a 0,9 sa zrušili. **LIME/SHAP:** rozpočty ×1, ×2 a ×4 sa porovnajú s referenciou ×8. Vyberie sa najnižší rozpočet, pri ktorom ďalšie zvýšenie zlepší medián ρ o menej ako 0,02 (stopping rule, nie prah kvality). Jeden rozpočet platí pre všetky nastavenia. **IG:** vyberie sa najmenší n_steps z {50, 100, 200, 300}, pri ktorom ≥ 95 % textov v každom nastavení spĺňa toleranciu completeness. Zvyšné texty sa rozdelia podľa nastavenia, triedy a dĺžky a uložia sa na kontrolu. | `budget_pilot`, `select_budget`, `ig_steps_pilot`, `select_ig_steps`, `xai_overrides_from_pilot`, bunky C2 a C3 |
| Q4 | Vyradenie pilotných textov zostáva (39 textov ToxicSK – každý model mal v pilote inú vzorku 20 textov). Opravené sú formulácie v kóde aj v notebooku, nikde sa už netvrdí „test použitý iba raz“. | docstringy `make_split`, `evaluate_checkpoint`, úvodná bunka notebooku |

## Úlohy do 4. konzultácie – čo je pripravené v kóde

| Úloha | Stav |
|---|---|
| T1 zmraziť metodiku na validation | Časť C: C1 kontrola baseline → C2 krivky → C3 výber pravidlami → C4 test celého protokolu → C5 zmrazenie. Zmrazenie obsahuje pravidlá, zvolené hodnoty, výsledok kontroly `<mask>`, čas a hash. **Zmraziť nejde, ak už XAI na teste bežalo.** Zmeniť nastavenia po zmrazení tiež nejde. Každý XAI beh si v manifeste uloží hash zmrazených nastavení. |
| T2 RQ1 komplet | Pribudla per-class F1 (`f1_class0`, `f1_class1`) v metrikách aj v agregácii. Ďalej: mean ± SD, min–max, PR-AUC, ECE, paired bootstrap, McNemar a záver podľa P1. |
| T3, T4 XAI na ToxicSK aj hate_speech_slovak | Rovnaký protokol a tie isté zmrazené nastavenia pre oba datasety, bez ďalšieho ladenia. |
| T5 opakovateľnosť a citlivosť na 200 textoch | Opakovateľnosť len LIME a SHAP. Citlivosť IG: baseline a n_steps. |
| T6 cross-seed + zmeny predikcie | Pozri P3. |
| T7 userNNNN A → B → C | Pozri P5. |
| T8 prvé odpovede na RQ1–RQ3 | Kód pripraví podklady: `rq1_summary`, tabuľky RQ2 s veľkosťami efektu a `rq3_consistency`. Samotné 2–4 vety ku každej RQ sa píšu až z reálnych výsledkov. |
| T9 tabuľky a grafy z výstupov | `export_tables` uloží CSV (otvorí sa v Exceli a dá sa vložiť do Wordu) a Markdown do `final/dp_tabulky`. Šesť grafov (RQ1, NAOPC, comprehensiveness, opakovateľnosť, robustnosť, cross-seed) ide do `final/dp_grafy` a ku každému sa uloží aj tabuľka s číslami. |

## Ďalšie opravy nájdené pri kontrole

- **Prerušenie behu:** ak sa Colab odpojí po zápise výsledkov textu, ale pred zápisom do `done.jsonl`, text sa po reštarte spracoval znova a jeho riadky boli v tabuľkách dvakrát.
  - Súhrny teraz berú iba hotové texty bez duplicít (`load_xai_results`, `_dedup`).
  - Neúplný posledný riadok JSONL sa preskočí (`read_jsonl`).
  - Nový zápis sa už „neprilepí“ k neúplnému riadku (`_append_jsonl`).
- **Pilot v2:** predikcie na validation sa ukladajú na Drive (`val_predictions_*.csv`), takže sa po odpojení nepočítajú znova.
- **Pooled bootstrap** počíta binárne macro-F1 cez numpy. Výsledok je zhodný so sklearn (overené), výpočet je rýchlejší.

## Formulácie do DP (vyplývajú z feedbacku)

- **Baseline:** „`<mask>` bola zvolená vopred ako baseline známa obom modelom z MLM pretrénovania, ktorá zachováva dĺžku sekvencie. Nejde o neutrálnu referenciu – výstup modelu na all-mask vstupe bol skontrolovaný na validačnej množine (tab. X); zero a pad slúžia ako analýza citlivosti.“
- **Test:** „20 testovacích príkladov ToxicSK bolo použitých v skorom metodickom pilote. Následne boli vyradené z finálneho XAI hodnotenia a všetky ďalšie metodické rozhodnutia sa robili výhradne na validačnej množine.“
- **Rozpočty:** „Rozpočet LIME a SHAP bol zvolený vopred stanoveným technickým pravidlom (najnižší rozpočet, pri ktorom ďalšie zdvojnásobenie zlepší medián zhody s referenciou o menej ako 0,02), nie prahom kvality vysvetlenia.“
- **RQ3:** „Do akej miery sú zistenia o relatívnej kvalite XAI metód konzistentné naprieč modelmi a dvoma aplikačnými nastaveniami?“

## Testy

Celý notebook (31 buniek) prebehol na malých náhodne inicializovaných modeloch RoBERTa-architektúry so syntetickými slovenskými dátami na CPU. Gradient accumulation bola nastavená na 8 × 2. Overené:
- celý beh od začiatku po report,
- druhé spustenie všetko hotové preskočí a nastavenia odvodené z pilotu sa zhodujú so zmrazenými,
- prerušenie s neúplným zápisom sa správne doplní, bez duplicít a bez straty riadkov,
- zmrazenie po spustení XAI na teste aj zmena zmrazených nastavení skončia chybou.

Pozor: zhoda celej knižnice s reálnymi modelmi SlovakBERT a XLM-R zatiaľ nie je overená. Na skutočných modeloch kód ešte nebežal.

## Na čo si dať pozor pri behu

- **Čas:** časť C pribudla, odhadom ~1–1,5 h na T4. Ak pilot pre LIME vyberie ×4 (2000 vzoriek), časť D sa citeľne predĺži: citlivosť je potom ×2 a ×4 z nového základu. Na tento krok sa oplatí PERUN.
- **Parametre pravidiel** (prah zlepšenia 0,02, tolerancia completeness 0,05 absolútne v jednotkách pravdepodobnosti, mriežky rozpočtov a n_steps) sú v `Config` a zapíšu sa do zmrazených nastavení. Ak ich chceš zmeniť, urob to **pred** spustením časti C.

## Doplnok v4.1 (1. 12. 2026)

- **C4 iba na 20 textoch** (`N_PILOT_PROTOCOL = 20`): C4 je kontrola behu protokolu, nič sa z neho nevyberá; výber rozpočtov a n_steps (C2) zostáva na 60 textoch.
- **Vernosť podľa predikovanej triedy** (`faithfulness_by_pred`): C1 ukázala, že all-`<mask>` vstup oba modely hodnotia ako netoxický (p ≈ 0,003–0,105), takže IG pri predikcii „netoxické“ rozdeľuje iba malý rozdiel f(x) − f(x′). Vernosť sa preto reportuje aj zvlášť pre predikovanú toxickú a netoxickú triedu.
- **Oprava zobrazenia lr:** v tabuľkách a exporte sa learning rate už nezaokrúhľuje na 0,0.
- **Kaggle verzia časti C** (`kaggle_cast_C.ipynb`) + bunka na zabalenie dát z Drive (`zabalenie_pre_kaggle.py`): rovnaký kód, iné cesty; výsledky sa vracajú na Drive ako `pilot_val.zip`.

## Doplnok v4.2 (1. 12. 2026) – po pilote v2 na validácii

- **Výsledok pilotu (C3):** LIME 1000 vzoriek, SHAP 500 vyhodnotení, IG 300 krokov; pravidlá splnené vo všetkých nastaveniach. All-`<mask>` vstup žiadny model nepredikuje ako toxický (p ≈ 0,003–0,094).
- **Eskalácia IG [Q3, ručná zmena na validácii]:** pri saturovaných predikciách (p ≈ 0,9996, hlavne SlovakBERT/ToxicSK) 300 krokov nestačilo (odchýlka completeness až 0,63). Diagnostika na 4 validačných textoch: pri 1200 krokoch odchýlka < 0,002 (SlovakBERT), pri 4800 krokoch 0,008 (XLM-R). Zmrazené: eskalácia `[1200, 4800]` pre texty mimo tolerancie, citlivosť IG na n_steps = 300 vs. 1200 (`XAI_MANUAL_OVERRIDES` v C5, záznam v `xai_settings_frozen.json`).
- **SHAP pri krátkych textoch:** 500 vyhodnotení prejde celú hierarchiu jednotiek (texty ≤ 60 jednotiek), preto zhoda 1,0 pri všetkých rozpočtoch aj opakovateľnosť ≈ 1 – v DP uviesť ako dôvod, nie ako „výnimočnú stabilitu“ SHAP.
- **Kaggle beh C5 + D + E** (`kaggle_final_CDE.ipynb`): časť D v dvoch procesoch, každý na vlastnom GPU (GPU 0: hss/XLM-R + ToxicSK/SlovakBERT, GPU 1: hss/SlovakBERT + ToxicSK/XLM-R); výsledky rovnaké ako na jednom GPU. Dáta sa nahrajú z Colabu (CPU) do súkromného Kaggle datasetu `diplomka-k5` (`nahratie_na_kaggle.py`), výsledky sa vracajú ako `vysledky_D_E.zip`.
