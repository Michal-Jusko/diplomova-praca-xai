# Obsah buniek notebooku v4 – zoznam (typ, zdroj). Bunka s knižnicou sa doplní zo súboru xaisk.py.
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md(r"""
# Finálny experiment – RQ1 až RQ3 (v4, po feedbacku k 3. konzultácii)

Nadväzuje na pilot (`konzultacia5_pipeline.ipynb`): používa jeho **audit a fixný split** z Drive.
Modely sa trénujú nanovo (ladenie learning rate [B5]). Všetko nové sa ukladá do `k5/final/`, pilot zostáva nedotknutý.

| Časť | Čo robí | Feedback | Odhad času na T4 |
|---|---|---|---|
| A | príprava, dáta a fixný split z pilotu | B3 | minúty |
| B0 | baseline väčšinovej triedy, takmer-duplicity train–test, asociácia userNNNN s labelom | B2, B12, B13 | minúty |
| B1 | ladenie lr {1e-5, 2e-5, 3e-5} na validation, rovnaký rozpočet a **rovnaký efektívny batch** pre oba modely | B5, Q2 | ~4 h |
| B2 | finálne seedy 42/43/44, vyhodnotenie testu pre každý seed, RQ1: konzistentnosť smeru + súhrnný rozdiel | B4, P1, T2 | ~3 h |
| C | **pilot v2 iba na validation**: kontrola `<mask>` baseline, výber rozpočtu LIME/SHAP a n_steps IG, test protokolu, **zmrazenie** | B6, Q1, Q3, T1 | ~2–3 h |
| D | finálny XAI beh na teste (bez pilotných textov) – ToxicSK aj hate_speech_slovak s rovnakými zmrazenými nastaveniami | Q4, T3, T4 | niekoľko hodín, priebežne ukladá |
| E | súhrny, RQ2, RQ3 (konzistentnosť naprieč nastaveniami), cross-seed, userNNNN, tabuľky a grafy pre DP | P2–P5, T5–T9 | minúty |

**Runtime → T4 GPU.** Bezplatný Colab beží max. ~12 h. Všetko sa ukladá priebežne: po odpojení spusti notebook znova od začiatku – hotové kroky sa preskočia.

**Pravidlo pre test [B6, Q4]:** v pilote v1 bolo 20 testovacích textov ToxicSK použitých na skorú metodickú diagnostiku. Tieto texty sa z finálneho XAI hodnotenia vyraďujú a všetky ďalšie rozhodnutia (lr, baseline, rozpočty, n_steps, perturbácie) sa robia **iba na validation**. Test sa použije v B2 (metriky klasifikácie, raz pre každý seed) a v D (XAI), a to až po zmrazení nastavení v časti C.
V DP preto nepísať „test bol použitý iba raz“ ani „úplne blind test“, ale presne tento postup.

Značky v komentároch: [Bn]/[On] = feedback ku konzultácii v 5. týždni (v3), [Pn]/[Qn]/[Tn] = postrehy, odpovede na otázky a úlohy z feedbacku k 3. konzultácii (v4). Prehľad je v `ZMENY_v4.md`.
""")

code(r"""
# A1) Drive + knižnice v pevných verziách
from google.colab import drive
drive.mount('/content/drive')
!pip -q install "transformers==5.20.2" "shap==0.54.1" "captum==0.9.0" "lime==0.2.0.1" datasets
""")

CELLS.append(("code", "__LIBRARY__"))

code(r"""
# A2) Konfigurácia
import sys, os, json, gc, glob, importlib, shutil, hashlib, time
sys.path.insert(0, '/content'); import xaisk as X; importlib.reload(X)
import pandas as pd, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

OUTPUT_ROOT = '/content/drive/MyDrive/diplomka_xai/k5'   # pilot: audit, split, pilotné výstupy
FINAL_ROOT  = f'{OUTPUT_ROOT}/final'                      # všetko nové (v3/v4)
XAI_ROOT    = f'{FINAL_ROOT}/xai'
PILOT2_ROOT = f'{FINAL_ROOT}/pilot_val'                   # pilot v2 – iba validation [B6]
TUNE_CKPT   = '/content/tune_ckpt'                        # checkpointy ladenia iba lokálne (miesto na Drive)
DATASETS = ['toxicsk', 'hss']
MODELS = ['slovakbert', 'xlmr']
SEEDS = [42, 43, 44]      # [B4] iba seedy tréningu; split je fixný [B3]
SEED_MAIN = 42            # model, ktorého predikcie sa vysvetľujú; 43 a 44 na cross-seed stabilitu (RQ3)
XAI_N_STAB = 200          # [O3] texty na stabilitu, robustnosť a cross-seed (na dataset)
N_PILOT_VAL = 60          # texty validation na pilot v2 (na dataset) – výber rozpočtu a n_steps (C2)
N_PILOT_PROTOCOL = 20     # z nich na test celého protokolu (C4) – iba kontrola behu, nič sa z neho nevyberá

# [Q2] Batch size sa neladí. Efektívny batch je rovnaký pre oba modely. Ak XLM-R hlási
# „CUDA out of memory“, nastav BATCH_PER_GPU = 8 (gradient accumulation 2×) – PRE OBA modely
# a ešte pred ladením, aby bol postup rovnaký.
EFFECTIVE_BATCH = 16
BATCH_PER_GPU = 16

# Pripnutie revízie základných modelov (reprodukovateľnosť). Vlož CELÉ commit SHA z HF
# (pilot: SlovakBERT 629d4e16…, XLM-R e73636d4…). 'main' funguje, ale beh potom nie je pripnutý.
MODEL_REVISIONS = {'slovakbert': 'main', 'xlmr': 'main'}
for m, r in MODEL_REVISIONS.items():
    if r == 'main': print(f'POZOR: {m} nie je pripnutý na commit SHA (model_revision="main").')

# max_length z pilotu (manifest behu so seedom 42) – rovnaký pre všetky behy
MAX_LEN = json.load(open(f'{OUTPUT_ROOT}/runs/toxicsk/slovakbert/seed42/manifest.json'))['config']['max_length']
os.makedirs(FINAL_ROOT, exist_ok=True)
print('MAX_LEN =', MAX_LEN, '| efektívny batch =', EFFECTIVE_BATCH, f'({BATCH_PER_GPU} × {EFFECTIVE_BATCH // BATCH_PER_GPU})')
print(json.dumps(X.environment_info(), indent=1))

def make_cfg(ds, m, **kw):
    return X.Config(dataset=ds, model=m, output_root=FINAL_ROOT, max_length=MAX_LEN,
                    model_revision=MODEL_REVISIONS[m], effective_batch_size=EFFECTIVE_BATCH,
                    batch_size=BATCH_PER_GPU, **kw)
""")

code(r"""
# A3) Dáta a split – split sa NEPOČÍTA znova, načíta sa z pilotu a overí sa hash [B3]
data, splits, meta = {}, {}, {}
for ds in DATASETS:
    df, mt = X.load_hf_dataset(ds)
    old = json.load(open(f'{OUTPUT_ROOT}/audit/{ds}/dataset_meta.json'))
    assert mt['resolved_sha'] == old['resolved_sha'], f'{ds}: dataset sa na HF zmenil od pilotu!'
    sp, rep = X.make_split(df, val_fraction=0.10, seed=42)
    saved = pd.read_csv(f'{OUTPUT_ROOT}/splits/{ds}/split.csv')
    assert sp.set_index('id').loc[saved.id, 'split'].tolist() == saved.split.tolist(), f'{ds}: split sa líši od pilotu!'
    data[ds], splits[ds], meta[ds] = df, sp, mt
    print(ds, sp.split.value_counts().to_dict(), 'SHA', mt['resolved_sha'][:8])
""")

md(r"""
## B0 – Referenčné body pred tréningom
* **Baseline väčšinovej triedy** – dolná hranica pre RQ1. TF-IDF baseline sa podľa [B13] nerobí.
* **Takmer-duplicity [B2]:** koľko testovacích textov má veľmi podobný text v train+validation. Iba meranie – split zostáva fixný; v B2 sa RQ1 zopakuje aj bez nich.
* **userNNNN – krok (a) [B12]:** je výskyt zmienky v trénovacích dátach asociovaný s labelom? Ak áno, model sa ju môže naučiť ako shortcut.
""")

code(r"""
maj = pd.DataFrame([{'dataset': ds, **X.majority_baseline(splits[ds])} for ds in DATASETS])
maj.to_csv(f'{FINAL_ROOT}/majority_baseline.csv', index=False); display(maj.round(4))

user_assoc = {}
for ds in DATASETS:
    t = X.user_token_association(splits[ds])
    user_assoc[ds] = {**t.attrs}
    print(ds, '| texty s userNNNN v train+val: {:.1%}'.format(t.attrs['share_texts_with_user']),
          '| odds ratio {:.2f}, Fisher p = {:.2g}'.format(t.attrs['odds_ratio'], t.attrs['fisher_p']))
    display(t.round(4))
json.dump(user_assoc, open(f'{FINAL_ROOT}/user_token_association.json', 'w'), indent=1)

# [B2] Takmer-duplicity test × train+validation – iba meranie, split sa nemení [B3]
near_pairs = {}
for ds in DATASETS:
    summ, pairs = X.near_duplicates(splits[ds])
    pairs.to_csv(f'{FINAL_ROOT}/near_duplicates_{ds}.csv', index=False); near_pairs[ds] = pairs
    print(ds, '– takmer-duplicity (kosínus znakových 3–5-gramov):'); display(summ.round(4))
# Najpodobnejšie dvojice si pozri ručne (CSV) – prah 0,90 je heuristika, preto aj 0,80 a 0,95.
""")

md(r"""
## B1 – Ladenie learning rate [B5, Q2]
Rovnaký postup a rozpočet pre oba modely: mriežka `lr ∈ {1e-5, 2e-5, 3e-5}` (Liu et al., 2019), max. 5 epôch, early stopping (patience 2), seed 42, kritérium = najlepšie **validation** macro-F1; pri zhode sa vyberie menšie lr. Test sa nepoužije.
**Batch size sa neladí [Q2]:** pevný efektívny batch 16 pre oba modely (pri nedostatku pamäte gradient accumulation).
Metriky každého behu sa ukladajú na Drive. Checkpointy sú iba lokálne, víťaz sa v B2 použije ako seed 42 (ak sa Colab medzitým odpojil, seed 42 sa natrénuje znova s tým istým lr).
""")

code(r"""
best_lr, tune_info, tune_tabs = {}, {}, []
for ds in DATASETS:
    for m in MODELS:
        cfg = make_cfg(ds, m)
        lr, tab, info = X.tune_learning_rate(cfg, splits[ds], f'{FINAL_ROOT}/tuning/{ds}/{m}', TUNE_CKPT)
        # ladenie musí byť urobené s tým istým efektívnym batchom ako finálne behy [Q2]
        assert info['train_info'].get('effective_batch_size', EFFECTIVE_BATCH) == EFFECTIVE_BATCH, \
            f'{ds}/{m}: ladenie bežalo s iným efektívnym batchom'
        best_lr[(ds, m)], tune_info[(ds, m)] = lr, info
        tune_tabs.append(tab.assign(dataset=ds, model=m))
        gc.collect(); torch.cuda.empty_cache()
tuning = pd.concat(tune_tabs); tuning.to_csv(f'{FINAL_ROOT}/tuning_all.csv', index=False)
display(tuning.pivot_table(index=['dataset', 'model'], columns='learning_rate', values='best_val_macro_f1').round(4))
print({f'{k[0]}/{k[1]}': v for k, v in best_lr.items()})
""")

md(r"""
## B2 – RQ1: finálne seedy a porovnanie SlovakBERT vs. XLM-R [B4, P1, T2]
Každý seed sa na teste vyhodnotí raz. Reportuje sa: hodnoty jednotlivých seedov, priemer ± SD a min–max (macro-F1, F1 každej triedy, PR-AUC, ECE, accuracy, ROC-AUC), pre každý seed párový bootstrap rozdielu a McNemarov test.

**Pravidlo záveru [P1]:** rozhoduje **konzistentnosť smeru** rozdielu cez 3 seedy a **súhrnná veľkosť** rozdielu (priemer cez seedy, interval z párového bootstrapu testovacích textov). Nepožaduje sa, aby interval neobsahoval nulu v každom seede. Z troch seedov sa nerobia inferenčné závery o variabilite tréningu – tá sa iba opisuje (min–max).
""")

code(r"""
rows = []
for ds in DATASETS:
    for m in MODELS:
        lr = best_lr[(ds, m)]
        for seed in SEEDS:
            cfg = make_cfg(ds, m, learning_rate=lr)
            mpath = f'{cfg.run_dir(seed)}/metrics.json'
            if not os.path.exists(mpath):
                info = tune_info[(ds, m)]
                reuse = info['ckpt'] if (seed == cfg.tune_seed and info['ckpt']) else None
                X.train_and_evaluate(cfg, splits[ds], seed, learning_rate=lr, tuning=info, existing_ckpt=reuse)
                gc.collect(); torch.cuda.empty_cache()
            s = json.load(open(mpath))
            rows.append({'dataset': ds, 'model': m, 'seed': seed, 'learning_rate': lr,
                         **{k: s.get(k) for k in ['macro_f1', 'f1_class0', 'f1_class1', 'accuracy', 'roc_auc',
                                                  'pr_auc', 'ece', 'best_epoch']}})
clf = pd.DataFrame(rows); clf.to_csv(f'{FINAL_ROOT}/classification_all_seeds.csv', index=False)
agg = X.aggregate_seeds(clf); agg.to_csv(f'{FINAL_ROOT}/classification_agg.csv', index=False)
display(clf.round({c: 4 for c in clf.columns if c != 'learning_rate'})); display(agg)
shutil.rmtree(TUNE_CKPT, ignore_errors=True)   # lokálne checkpointy ladenia už netreba
""")

code(r"""
# RQ1 [P1]: (1) párové testy pre každý seed – iba ako opis, nie podmienka záveru,
#           (2) súhrnný rozdiel cez seedy s párovým bootstrapom testovacích textov,
#           (3) záver podľa konzistentnosti smeru a súhrnnej veľkosti rozdielu.
cmp_rows, pooled_rows = [], []
for ds in DATASETS:
    PA, PB = {}, {}
    for seed in SEEDS:
        PA[seed] = pd.read_csv(f'{FINAL_ROOT}/runs/{ds}/slovakbert/seed{seed}/test_predictions.csv')
        PB[seed] = pd.read_csv(f'{FINAL_ROOT}/runs/{ds}/xlmr/seed{seed}/test_predictions.csv')
        cmp_rows.append({'dataset': ds, 'seed': seed, **X.compare_classifiers(PA[seed], PB[seed])})
    pooled_rows.append({'dataset': ds, **X.pooled_seed_bootstrap_f1_diff(PA, PB)})
rq1 = pd.DataFrame(cmp_rows); rq1.to_csv(f'{FINAL_ROOT}/rq1_tests.csv', index=False)
rq1_pooled = pd.DataFrame(pooled_rows); rq1_pooled.to_csv(f'{FINAL_ROOT}/rq1_pooled.csv', index=False)
rq1_summ = X.rq1_summary(rq1, rq1_pooled); rq1_summ.to_csv(f'{FINAL_ROOT}/rq1_summary.csv', index=False)
display(rq1.round(4))      # diff = macro-F1(SlovakBERT) − macro-F1(XLM-R); p = exaktný McNemar
display(rq1_summ)          # A = SlovakBERT, B = XLM-R
""")

code(r"""
# [B2] Citlivosť RQ1 na takmer-duplicity: macro-F1 na celom teste vs. bez nich (prah 0,90)
nd = []
for ds in DATASETS:
    for m in MODELS:
        for seed in SEEDS:
            p = pd.read_csv(f'{FINAL_ROOT}/runs/{ds}/{m}/seed{seed}/test_predictions.csv')
            nd.append({'dataset': ds, 'model': m, 'seed': seed, **X.metrics_without_near_dups(p, near_pairs[ds], 0.90)})
nd = pd.DataFrame(nd); nd.to_csv(f'{FINAL_ROOT}/rq1_near_dup_sensitivity.csv', index=False)
display(nd.groupby(['dataset', 'model'])[['n_kept', 'macro_f1_all', 'macro_f1_without_near_dups']].mean().round(4))
""")

md(r"""
## C – Pilot v2 **iba na validation** – dokončenie a zmrazenie metodiky [B6, Q1, Q3, T1]
Tu sa robia všetky rozhodnutia o XAI. Test sa nepoužíva.
1. **C1 – kontrola `<mask>` baseline [Q1]:** f(x′) pre kandidátne baseline na oboch modeloch. Nič sa nevyberá: hlavná baseline je vopred zvolená `<mask>`, rovnaká pre oba modely; `zero` a `pad` sú analýza citlivosti. `<mask>` sa **neoznačuje za neutrálnu** – kontroluje sa, či all-mask vstup nedáva extrémnu predikciu.
2. **C2 – krivky rozpočtu a n_steps [Q3]:** LIME/SHAP pri rozpočtoch ×1, ×2, ×4 voči referencii ×8; IG pri n_steps 50/100/200/300 bez eskalácie.
3. **C3 – výber podľa vopred stanovených technických pravidiel [Q3]:**
   * LIME/SHAP: najnižší rozpočet, pri ktorom ďalšie zvýšenie zlepší medián Spearmanovho ρ s referenciou o menej ako 0,02 (pravidlo klesajúcich prínosov – stopping rule pre výpočtový rozpočet, **nie** prah „dostatočnej stability“),
   * IG: najmenší n_steps, pri ktorom ≥ 95 % textov spĺňa toleranciu completeness (|Σ atribúcií − (f(x) − f(x′))| ≤ 0,05); zvyšné texty sa skontrolujú, či nejde o systematický problém.
4. **C4 – test celého protokolu** so zvolenými nastaveniami (perturbácie, flip rate, beh bez chýb).
5. **C5 – zmrazenie** do `xai_settings_frozen.json` (s časom a hashom) **pred** otvorením testu pre XAI. Časť D bez tohto súboru nepobeží.
""")

code(r"""
# C1 [Q1, B9-10] Diagnostika IG baseline na 300 validačných textoch – nič sa nevyberá
def load(ds, m, seed):
    path = f'{FINAL_ROOT}/runs/{ds}/{m}/seed{seed}/best_model'
    return AutoModelForSequenceClassification.from_pretrained(path).to('cuda').eval(), AutoTokenizer.from_pretrained(path)

os.makedirs(PILOT2_ROOT, exist_ok=True)
diag_rows = []
for ds in DATASETS:
    val_df = splits[ds][splits[ds].split == 'validation']
    val = val_df.sample(min(300, len(val_df)), random_state=42).text.tolist()
    for m in MODELS:
        p = f'{PILOT2_ROOT}/ig_baseline_diag_{ds}_{m}.csv'
        if os.path.exists(p):
            tab = pd.read_csv(p)
        else:
            mdl, tok = load(ds, m, SEED_MAIN)
            tab = X.ig_baseline_diagnostics(mdl, tok, val, MAX_LEN)
            tab['pad_row_l1'] = tab.attrs['pad_row_l1']; tab.to_csv(p, index=False)
            del mdl; gc.collect(); torch.cuda.empty_cache()
        diag_rows.append(tab.assign(dataset=ds, model=m))
ig_diag = pd.concat(diag_rows); ig_diag.to_csv(f'{PILOT2_ROOT}/ig_baseline_diag_all.csv', index=False)
display(ig_diag.pivot_table(index='baseline', columns=['dataset', 'model'], values=['mean_p1', 'share_extreme']).round(3))
# Interpretácia: p(toxické | baseline) ukazuje, voči čomu IG vysvetľuje. Ak je pri <mask> extrémna
# alebo výrazne iná medzi modelmi, uviesť to pri RQ2/RQ3 ako obmedzenie – baseline sa kvôli tomu NEMENÍ.
""")

code(r"""
# C2 [Q3] Pilotné texty (rovnaké pre oba modely) + krivky rozpočtu LIME/SHAP a n_steps IG – iba validation
pilot_ids, val_preds = {}, {}
for ds in DATASETS:
    for m in MODELS:   # predikcie modelov zo seedu 42 na validation (c* pre pilot)
        p = f'{PILOT2_ROOT}/{ds}/val_predictions_{m}.csv'
        if not os.path.exists(p):
            os.makedirs(f'{PILOT2_ROOT}/{ds}', exist_ok=True)
            X.evaluate_checkpoint(make_cfg(ds, m), splits[ds], f'{FINAL_ROOT}/runs/{ds}/{m}/seed{SEED_MAIN}/best_model',
                                  'validation')[2].to_csv(p, index=False)
        val_preds[(ds, m)] = pd.read_csv(p)
    ipath = f'{PILOT2_ROOT}/{ds}/ids.json'
    if not os.path.exists(ipath):
        prs = {}
        for m in MODELS:
            tok = AutoTokenizer.from_pretrained(f'{FINAL_ROOT}/runs/{ds}/{m}/seed{SEED_MAIN}/best_model')
            prs[m] = type('P', (), {'max_length': MAX_LEN, 'n_tokens': staticmethod(lambda t, tok=tok: len(tok(t)['input_ids']))})()
        f_ids, _, _ = X.select_shared_ids(val_preds[(ds, MODELS[0])], prs, n_faith=N_PILOT_VAL, n_stab=N_PILOT_VAL, seed=42)
        json.dump([int(i) for i in f_ids], open(ipath, 'w'))
    pilot_ids[ds] = json.load(open(ipath))
    print(ds, 'pilotných validačných textov:', len(pilot_ids[ds]))

budget_parts, igsteps_parts = [], []
for ds in DATASETS:
    for m in MODELS:
        cfg = make_cfg(ds, m)                       # VŽDY predvolené (základné) nastavenia – nič z testu
        mdl, tok = load(ds, m, SEED_MAIN)
        b = X.budget_pilot(cfg, X.Predictor(mdl, tok, MAX_LEN), val_preds[(ds, m)], pilot_ids[ds],
                           f'{PILOT2_ROOT}/{ds}/budget_{m}.jsonl')
        g = X.ig_steps_pilot(cfg, mdl, tok, val_preds[(ds, m)], pilot_ids[ds], f'{PILOT2_ROOT}/{ds}/ig_steps_{m}.jsonl')
        budget_parts.append(b.assign(dataset=ds, model=m)); igsteps_parts.append(g.assign(dataset=ds, model=m))
        del mdl; gc.collect(); torch.cuda.empty_cache()
budget_df, igsteps_df = pd.concat(budget_parts), pd.concat(igsteps_parts)
""")

code(r"""
# C3 [Q1, Q3] Výber rozpočtu a n_steps podľa vopred stanovených pravidiel (Config) + kontrola zvyšku
cfg0 = make_cfg(DATASETS[0], MODELS[0])   # tie isté základné nastavenia ako v C2
budget_factors, budget_tab = X.select_budget(budget_df, cfg0.budget_min_gain)
ig_steps, ig_share, ig_fail_groups, ig_fails = X.select_ig_steps(igsteps_df, cfg0.ig_min_ok_share)
mask_check = X.ig_baseline_check(igsteps_df)
for name, t in [('budget_selection', budget_tab), ('ig_steps_share', ig_share), ('ig_fail_groups', ig_fail_groups),
                ('ig_fails', ig_fails), ('ig_mask_baseline_check', mask_check)]:
    t.to_csv(f'{PILOT2_ROOT}/{name}.csv', index=False)

print('LIME/SHAP – medián Spearman ρ s referenciou (×8) pre kandidátne rozpočty:')
display(budget_tab.pivot_table(index=['method', 'factor'], columns=['dataset', 'model'], values='median_spearman').round(3))
print('Zvolené faktory rozpočtu:', budget_factors, '| pravidlo splnené:',
      budget_tab.groupby('method').rule_reached.all().to_dict())
print('IG – podiel textov v tolerancii completeness podľa n_steps:')
display(ig_share.pivot_table(index='n_steps', columns=['dataset', 'model'], values='ok_share').round(3))
print('Zvolené n_steps:', ig_steps, '| pravidlo (≥ 95 % v každom nastavení) splnené:', bool(ig_share.rule_reached.all()))
print('Zlyhania pri zvolenom n_steps podľa skupín (systematický problém = koncentrácia v jednej skupine):')
display(ig_fail_groups[ig_fail_groups.n_fail > 0])
display(ig_fails[['dataset', 'model', 'id', 'label', 'pred', 'n_units', 'n_tokens', 'delta', 'f_x', 'f_baseline']].head(20))
print('[Q1] Výstup modelu na all-<mask> vstupe (validation):'); display(mask_check)

PILOT_OVERRIDES = X.xai_overrides_from_pilot(cfg0, budget_factors, ig_steps)
print('Nastavenia odvodené z pilotu v2:', PILOT_OVERRIDES)
""")

code(r"""
# C4 Test celého protokolu so zvolenými nastaveniami na prvých N_PILOT_PROTOCOL pilotných textoch (bez cross-seed)
for ds in DATASETS:
    for m in MODELS:
        out = f'{PILOT2_ROOT}/{ds}/{m}/protocol'
        os.makedirs(out, exist_ok=True)
        mf = f'{out}/overrides.json'
        if os.path.exists(mf):   # výsledky v priečinku musia patriť k rovnakým nastaveniam
            assert json.load(open(mf)) == json.loads(json.dumps(PILOT_OVERRIDES)), \
                f'{out}: protokol bežal s inými nastaveniami – zmaž priečinok a spusti znova'
        else:
            json.dump(PILOT_OVERRIDES, open(mf, 'w'))
        done = os.path.join(out, 'done.jsonl')
        prot_ids = pilot_ids[ds][:N_PILOT_PROTOCOL]
        if os.path.exists(done) and sum(1 for _ in open(done)) >= len(prot_ids):
            print('hotové:', ds, m); continue
        cfg = make_cfg(ds, m, **PILOT_OVERRIDES)
        mdl, tok = load(ds, m, SEED_MAIN)
        X.run_xai(cfg, mdl, tok, val_preds[(ds, m)], prot_ids, prot_ids, out)
        del mdl; gc.collect(); torch.cuda.empty_cache()

P2 = {(ds, m): X.summarize_xai(X.load_xai_results(f'{PILOT2_ROOT}/{ds}/{m}/protocol')) for ds in DATASETS for m in MODELS}
for k, s in P2.items():
    print('=' * 20, k)
    for name in ['ig_diagnostics', 'repeatability', 'sensitivity', 'model_flip_rate', 'lime_r2_median']:
        if name in s: print('--', name); display(s[name])
# Kontrola (nie výber): beh bez chýb; n v model_flip_rate = koľko textov má danú perturbáciu;
# flip rate nie je extrémny; IG completeness_ok blízko 1 (zvyšok rieši eskalácia); unassigned_share ≈ 0.
""")

code(r"""
# C5 [T1] Zmrazenie nastavení XAI – PRED otvorením testu pre XAI.
# XAI_MANUAL_OVERRIDES: zmeny na základe kontroly na validácii (C3, C4, diagnostika). Každú ručnú
# zmenu zdôvodni v DP; rozhoduje sa výhradne podľa validation.
# Diagnostika na validácii (pilot_val/ig_fails_escalation_check.csv): pri saturovaných predikciách
# (p ≈ 0,9996, SlovakBERT/ToxicSK) 300 krokov nestačilo (odchýlka až 0,63); pri 1200 krokoch
# klesla pod 0,002, pri jednom texte XLM-R až pri 4800 (0,008). Preto eskalácia 1200 -> 4800 pre texty
# mimo tolerancie; citlivosť IG na n_steps = 300 vs. pevných 1200.
XAI_MANUAL_OVERRIDES = {'ig_steps_escalation': [1200, 4800], 'ig_steps_check': 1200}
fpath = f'{FINAL_ROOT}/xai_settings_frozen.json'
overrides = json.loads(json.dumps({**PILOT_OVERRIDES, **XAI_MANUAL_OVERRIDES}))
if os.path.exists(fpath):
    frozen = json.load(open(fpath))
    assert frozen['overrides'] == overrides, 'Nastavenia už boli zmrazené s inými hodnotami – nemeniť po pohľade na test!'
else:
    started = [p for p in glob.glob(f'{XAI_ROOT}/**/done.jsonl', recursive=True) if os.path.getsize(p)]
    assert not started, f'XAI na teste už bežalo ({started[:2]}) – zmrazenie musí byť pred testom.'
    c0 = make_cfg(DATASETS[0], MODELS[0])
    frozen = {'overrides': overrides, 'ig_baseline': c0.ig_baseline,
              'ig_baseline_sensitivity': list(c0.ig_baseline_sensitivity),
              'rules': {'budget_min_gain': c0.budget_min_gain, 'budget_grid_factors': list(c0.budget_grid_factors),
                        'budget_ref_factor': c0.budget_ref_factor, 'ig_steps_grid': list(c0.ig_steps_grid),
                        'ig_min_ok_share': c0.ig_min_ok_share, 'ig_completeness_tol': c0.ig_completeness_tol},
              'budget_rule_reached': budget_tab.groupby('method').rule_reached.all().to_dict(),
              'ig_rule_reached': bool(ig_share.rule_reached.all()),
              'mask_baseline_check': mask_check.to_dict('records'),
              'manual_overrides': XAI_MANUAL_OVERRIDES,
              'effective_batch_size': EFFECTIVE_BATCH,
              'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'basis': 'pilot v2 na validation (PILOT2_ROOT); test pre XAI ešte nebol otvorený'}
    frozen['sha256'] = hashlib.sha256(json.dumps(frozen['overrides'], sort_keys=True).encode()).hexdigest()[:16]
    json.dump(frozen, open(fpath, 'w'), indent=1, default=str)
print(json.dumps({k: frozen[k] for k in ['overrides', 'ig_baseline', 'frozen_utc', 'sha256']}, indent=1))
""")

md(r"""
## D – Finálny XAI beh na teste (RQ2, RQ3) [T3, T4]
Texty sú spoločné pre oba modely a ich zoznam sa uloží na Drive. **20 testovacích textov ToxicSK z pilotu v1 sa vyradí [B6, Q4]** – boli použité ako vývojová diagnostická množina.
Na oba datasety sa použijú tie isté **zmrazené** nastavenia – bez ďalšieho ladenia podľa testovacích výsledkov [T4].
Ak sa Colab odpojí, spusti notebook znova – pokračuje sa od posledného hotového textu.
""")

code(r"""
# [B6, Q4] ID testovacích textov z pilotu v1 (XAI bežal iba na ToxicSK, 20 textov × 2 modely).
# Bunka hľadá výstupy pilotu mimo priečinkov v3/v4; NÁJDENÉ SÚBORY SKONTROLUJ. Ak treba, zadaj cesty ručne.
cands = [p for p in glob.glob(f'{OUTPUT_ROOT}/**/*', recursive=True)
         if os.path.isfile(p) and '/final/' not in p and '/xai_v2/' not in p
         and os.path.basename(p).split('.')[0] in ('explanations', 'faithfulness', 'xai_samples', 'samples')
         and p.endswith(('.csv', '.jsonl', '.json'))]
PILOT_ID_FILES = sorted(cands)          # alebo ručne: ['/content/drive/MyDrive/.../explanations.csv']
print('\n'.join(PILOT_ID_FILES) or 'nič nenájdené')
pilot_ids_v1 = X.collect_pilot_ids(PILOT_ID_FILES)
print('pilotných ID:', len(pilot_ids_v1))
assert 0 < len(pilot_ids_v1) <= 40, 'Očakáva sa 20–40 ID (20 textov na model). Skontroluj PILOT_ID_FILES.'
PILOT_EXCLUDE = {'toxicsk': pilot_ids_v1, 'hss': []}
json.dump({k: [int(i) for i in v] for k, v in PILOT_EXCLUDE.items()}, open(f'{FINAL_ROOT}/pilot_excluded_ids.json', 'w'))
""")

code(r"""
assert os.path.exists(f'{FINAL_ROOT}/xai_settings_frozen.json'), 'Najprv zmraz nastavenia v časti C.'
FROZEN = json.load(open(f'{FINAL_ROOT}/xai_settings_frozen.json'))
XAI_OVERRIDES = FROZEN['overrides']
ids = {}
for ds in DATASETS:
    ipath = f'{XAI_ROOT}/{ds}/ids.json'
    if os.path.exists(ipath):
        ids[ds] = json.load(open(ipath)); continue
    test = pd.read_csv(f'{FINAL_ROOT}/runs/{ds}/slovakbert/seed{SEED_MAIN}/test_predictions.csv')
    prs = {}
    for m in MODELS:
        tok = AutoTokenizer.from_pretrained(f'{FINAL_ROOT}/runs/{ds}/{m}/seed{SEED_MAIN}/best_model')
        prs[m] = type('P', (), {'max_length': MAX_LEN, 'n_tokens': staticmethod(lambda t, tok=tok: len(tok(t)['input_ids']))})()
    f_ids, s_ids, elig = X.select_shared_ids(test, prs, n_faith=None, n_stab=XAI_N_STAB, seed=42,
                                             exclude_ids=PILOT_EXCLUDE[ds])
    os.makedirs(f'{XAI_ROOT}/{ds}', exist_ok=True); elig.to_csv(f'{XAI_ROOT}/{ds}/eligibility.csv', index=False)
    ids[ds] = {'faith': [int(i) for i in f_ids], 'stab': [int(i) for i in s_ids], 'n_test': len(elig),
               'n_eligible': int(elig.eligible.sum()), 'n_pilot_excluded': int(elig.pilot_excluded.sum())}
    json.dump(ids[ds], open(ipath, 'w'))
for ds in DATASETS:
    print(ds, f"spôsobilé {ids[ds]['n_eligible']}/{ids[ds]['n_test']} (vylúčené z pilotu {ids[ds]['n_pilot_excluded']}),",
          f"faithfulness {len(ids[ds]['faith'])}, stabilita {len(ids[ds]['stab'])}")
""")

code(r"""
for ds in DATASETS:
    for m in MODELS:
        out = f'{XAI_ROOT}/{ds}/{m}'
        cfg = make_cfg(ds, m, xai_n_stab=XAI_N_STAB, **XAI_OVERRIDES)
        done = os.path.join(out, 'done.jsonl')
        if os.path.exists(done) and sum(1 for _ in open(done)) >= len(ids[ds]['faith']):
            print('hotové:', ds, m); continue
        mf = f'{out}/manifest.json'      # všetky časti behu musia mať tie isté zmrazené nastavenia
        if os.path.exists(mf):
            assert json.load(open(mf)).get('frozen_sha256') == FROZEN['sha256'], f'{out}: iné zmrazené nastavenia'
        else:
            X.save_run_manifest(mf, cfg, {'frozen_sha256': FROZEN['sha256'], 'seed_main': SEED_MAIN,
                                          'other_seeds': [s for s in SEEDS if s != SEED_MAIN]})
        mdl, tok = load(ds, m, SEED_MAIN)
        others = {s: load(ds, m, s) for s in SEEDS if s != SEED_MAIN}
        preds = pd.read_csv(f'{FINAL_ROOT}/runs/{ds}/{m}/seed{SEED_MAIN}/test_predictions.csv')
        X.run_xai(cfg, mdl, tok, preds, ids[ds]['faith'], ids[ds]['stab'], out, others)
        del mdl, others; gc.collect(); torch.cuda.empty_cache()
""")

md(r"""
## E – Súhrny a štatistické testy
Stabilita je rozdelená [B8]:
* **opakovateľnosť** – porovnáva sa iba **LIME vs. SHAP** [P2]; IG je pri rovnakom modeli, vstupe, baseline a n_steps deterministický, takže sa neporovnáva ani „nedokazuje“ – pri IG sa skúma citlivosť na baseline a n_steps,
* **citlivosť na nastavenie** – reportuje sa po metódach a nečíta sa ako rebríček,
* **robustnosť** – porovnáva sa medzi metódami, **flip rate** je vlastnosť modelu [B11],
* **cross-seed** – primárne iba texty, kde seedy 42/43/44 predikujú tú istú triedu; zmeny predikcie sa evidujú zvlášť [P3, T6].

**RQ3 [P4]:** *Do akej miery sú zistenia o relatívnej kvalite XAI metód konzistentné naprieč modelmi a dvoma aplikačnými nastaveniami?* Každý dataset sa vyhodnotí zvlášť (párové testy iba na tých istých textoch), potom sa porovná poradie metód a veľkosti efektov. **Medzi datasetmi sa nerobí žiadny inferenčný test.**
""")

code(r"""
R = {(ds, m): X.load_xai_results(f'{XAI_ROOT}/{ds}/{m}') for ds in DATASETS for m in MODELS}
S = {k: X.summarize_xai(v) for k, v in R.items()}
for k, s in S.items():
    print('=' * 20, k)
    for name in ['faithfulness', 'faithfulness_by_pred', 'repeatability', 'sensitivity', 'model_flip_rate', 'robustness',
                 'robustness_vs_repeatability', 'cross_seed', 'cross_seed_pred_change', 'method_agreement', 'ig_diagnostics']:
        if name in s: print('--', name); display(s[name])
""")

code(r"""
# RQ2: metódy na tých istých textoch v KAŽDOM nastavení (dataset × model) zvlášť –
# Friedman (+ Kendallovo W) a Wilcoxon/Holm (+ rank-biserial r), priemerné poradie metód [P4]
def rq2_row(ds, m, tname, metric, t):
    return {'dataset': ds, 'model': m, 'table': tname, 'metric': metric, 'n': t['n_blocks'],
            'friedman_p': t.get('friedman_p'), 'kendall_w': t.get('kendall_w'), 'order': t.get('order'),
            **{f'rank_{k}': v for k, v in t.get('mean_ranks', {}).items()},
            **{f'{pair}_p_holm': v['p_holm'] for pair, v in t['wilcoxon_holm'].items()},
            **{f'{pair}_r': v['rank_biserial_r'] for pair, v in t['wilcoxon_holm'].items()}}

rq2 = []
for (ds, m), r in R.items():
    for metric in ['comp_gain', 'suff_gain', 'naopc', 'mask_comp_gain', 'mask_suff_gain']:
        rq2.append(rq2_row(ds, m, 'faithfulness', metric, X.friedman_wilcoxon(r['faithfulness'], metric)))
    # opakovateľnosť (iba LIME vs. SHAP [P2]) a robustnosť sú porovnateľné medzi metódami; citlivosť NIE [B8]
    rep = r['stability'][r['stability'].kind == 'repeatability']
    rob = r['robustness'][~r['robustness'].pred_flip].groupby(['id', 'method'], as_index=False).spearman.mean()
    for tname, tdf in [('repeatability', rep), ('robustness', rob)]:
        rq2.append(rq2_row(ds, m, tname, 'spearman', X.friedman_wilcoxon(tdf, 'spearman')))
rq2 = pd.DataFrame(rq2); rq2.to_csv(f'{XAI_ROOT}/rq2_tests.csv', index=False); display(rq2.round(4))
""")

code(r"""
# RQ3 [P3, P4]: (1) SlovakBERT vs. XLM-R v RÁMCI jedného datasetu (párovo na tých istých textoch),
# (2) konzistentnosť poradia metód a veľkostí efektov naprieč 4 nastaveniami – bez testu medzi datasetmi.
rq3 = []
for ds in DATASETS:
    a, b = R[(ds, 'slovakbert')], R[(ds, 'xlmr')]
    for metric in ['naopc', 'comp_gain']:   # NAOPC je porovnateľné medzi modelmi (Edin et al., 2025)
        t = X.compare_models_xai(a, b, metric); t.insert(0, 'metric', metric); t.insert(0, 'aspect', 'faithfulness')
        t.insert(0, 'dataset', ds); rq3.append(t)
    t = X.compare_models_robustness(a, b, 'spearman'); t.insert(0, 'metric', 'spearman'); t.insert(0, 'aspect', 'robustness (prienik)')
    t.insert(0, 'dataset', ds); rq3.append(t)
    # [P3] cross-seed iba na prieniku textov, kde sa všetky 3 seedy zhodujú pri OBOCH modeloch
    t = X.compare_models_cross_seed(a, b, 'spearman'); t.insert(0, 'metric', 'spearman')
    t.insert(0, 'aspect', 'cross-seed (zhoda 3 seedov, prienik)'); t.insert(0, 'dataset', ds); rq3.append(t)
rq3 = pd.concat(rq3); rq3.to_csv(f'{XAI_ROOT}/rq3_model_comparison.csv', index=False); display(rq3)

rq3_cons = X.rq3_consistency(rq2); rq3_cons.to_csv(f'{XAI_ROOT}/rq3_consistency.csv', index=False)
display(rq3_cons)
# Interpretácia [P4]: hate_speech_slovak je iné aplikačné nastavenie (doména, anotácia, dĺžka,
# vyváženosť, artefakty), nie „ťažší ToxicSK“. Porovnáva sa, či je ZÁVER o poradí metód rovnaký,
# nie veľkosť metrík medzi datasetmi. Pri IG uviesť aj výstup all-<mask> baseline z C3 [Q1].
""")

code(r"""
# [B12, P5] userNNNN – (b) kontrafaktuál na modeli: štandardizácia na `user` / odstránenie / prečíslovanie,
# rozklad na efekt identifikátora a efekt prítomnosti zmienky; (c) XAI a zhoda (b) × (c)
toks = {m: AutoTokenizer.from_pretrained(f'{FINAL_ROOT}/runs/{DATASETS[0]}/{m}/seed{SEED_MAIN}/best_model') for m in MODELS}
user_tok = X.user_token_tokenization(toks); user_tok.to_csv(f'{XAI_ROOT}/user_token_tokenization.csv', index=False)
display(user_tok)
user_out, user_eff = [], []
for ds in DATASETS:
    for m in MODELS:
        preds = pd.read_csv(f'{FINAL_ROOT}/runs/{ds}/{m}/seed{SEED_MAIN}/test_predictions.csv')
        if not preds.text.str.contains(X.USER_RE).any():
            print(ds, m, '– žiadne zmienky userNNNN v teste'); continue
        mdl, tok = load(ds, m, SEED_MAIN)
        cf = X.user_token_counterfactual(X.Predictor(mdl, tok, MAX_LEN), preds)
        del mdl; gc.collect(); torch.cuda.empty_cache()
        cf.to_csv(f'{XAI_ROOT}/{ds}/{m}/user_counterfactual.csv', index=False)
        eff, eff_per = X.user_token_effects(cf)
        eff_per.to_csv(f'{XAI_ROOT}/{ds}/{m}/user_effects_per_text.csv', index=False)
        user_eff.append(eff.assign(dataset=ds, model=m))
        print('=' * 10, ds, m, '| texty so zmienkou:', cf.id.nunique()); display(eff)
        ux = X.user_token_xai(R[(ds, m)]['explanations'])
        if len(ux):
            v = X.user_token_validation(ux, cf); display(v)
            user_out.append(v.assign(dataset=ds, model=m))
user_eff = pd.concat(user_eff) if user_eff else pd.DataFrame()
user_val = pd.concat(user_out) if user_out else pd.DataFrame()
if len(user_eff): user_eff.to_csv(f'{XAI_ROOT}/user_token_effects.csv', index=False)
if len(user_val): user_val.to_csv(f'{XAI_ROOT}/user_token_validation.csv', index=False)
""")

code(r"""
# Podklady pre doplnkovú kvalitatívnu analýzu (pôvodná RQ4): objektívne vybraní kandidáti,
# stĺpec 'jav' sa doplní ručne (irónia / negácia / implicitná / kontextová / iné).
for (ds, m), r in R.items():
    fc = X.failure_cases(r)
    fc.to_csv(f'{XAI_ROOT}/{ds}/{m}/failure_cases.csv', index=False)
    print(ds, m, fc.dovod.value_counts().to_dict())
""")

code(r"""
# [T9] Tabuľky a grafy pre DP – generované priamo z výstupov (nič sa neprepisuje ručne)
TAB_DIR, FIG_DIR = f'{FINAL_ROOT}/dp_tabulky', f'{FINAL_ROOT}/dp_grafy'
os.makedirs(FIG_DIR, exist_ok=True)
def stack(table, extra=None):
    parts = [R[(ds, m)][table].assign(dataset=ds, model=m) for ds in DATASETS for m in MODELS if len(R[(ds, m)][table])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

faith = stack('faithfulness'); stab = stack('stability'); robd = stack('robustness')
csd = pd.concat([X.cross_seed_flag(R[(ds, m)]['cross_seed']).assign(dataset=ds, model=m)
                 for ds in DATASETS for m in MODELS if len(R[(ds, m)]['cross_seed'])], ignore_index=True)
fig_tabs = {
    'rq1_macro_f1_seeds': X.fig_rq1_seeds(clf, f'{FIG_DIR}/rq1_macro_f1.png'),
    'fig_naopc': X.fig_methods_by_model(faith, 'naopc', f'{FIG_DIR}/rq2_naopc.png', 'NAOPC (vyššie = vernejšie)'),
    'fig_comp_gain': X.fig_methods_by_model(faith, 'comp_gain', f'{FIG_DIR}/rq2_comp_gain.png',
                                            'comprehensiveness − náhoda', hline=0.0),
    'fig_repeatability': X.fig_methods_by_model(stab[stab.kind == 'repeatability'].groupby(['dataset', 'model', 'method', 'id'], as_index=False).spearman.mean(),
                                                'spearman', f'{FIG_DIR}/stabilita_opakovatelnost.png', 'Spearman ρ medzi behmi',
                                                methods=('lime', 'shap')),
    'fig_robustness': X.fig_methods_by_model(robd[~robd.pred_flip].groupby(['dataset', 'model', 'method', 'id'], as_index=False).spearman.mean(),
                                             'spearman', f'{FIG_DIR}/stabilita_robustnost.png', 'Spearman ρ (originál vs. perturbácia)'),
    'fig_cross_seed': X.fig_methods_by_model(csd[csd.all_seeds_agree].groupby(['dataset', 'model', 'method', 'id'], as_index=False).spearman.mean(),
                                             'spearman', f'{FIG_DIR}/stabilita_cross_seed.png', 'Spearman ρ medzi seedmi (zhodná predikcia)'),
}
tables = {'rq1_seeds': clf.round({c: 4 for c in clf.columns if c != 'learning_rate'}), 'rq1_agg': agg, 'rq1_per_seed_tests': rq1.round(4), 'rq1_summary': rq1_summ,
          'tuning': tuning.round({c: 4 for c in tuning.columns if c != 'learning_rate'}), 'majority_baseline': maj.round(4),
          'pilot_budget_selection': budget_tab, 'pilot_ig_steps': ig_share, 'pilot_ig_mask_check': mask_check,
          'rq2_tests': rq2.round(4), 'rq3_model_comparison': rq3, 'rq3_consistency': rq3_cons,
          'user_token_effects': user_eff, 'user_token_validation': user_val, **fig_tabs}
for (ds, m), s in S.items():
    for name in ['faithfulness', 'faithfulness_by_pred', 'repeatability', 'sensitivity', 'model_flip_rate', 'robustness', 'cross_seed', 'cross_seed_pred_change']:
        if name in s: tables[f'{name}_{ds}_{m}'] = s[name]
paths = X.export_tables(tables, TAB_DIR)
print(len(paths), 'tabuliek v', TAB_DIR, '|', len(glob.glob(f'{FIG_DIR}/*.png')), 'grafov v', FIG_DIR)
""")

code(r"""
# Report + HTML s ukážkami
lines = ['# Finálne výsledky (v4)', '', '## RQ1 – klasifikácia', '', '### Ladenie lr (validation)', '',
         tuning.round({c: 4 for c in tuning.columns if c != 'learning_rate'}).to_markdown(index=False), '', '### Baseline väčšinovej triedy', '', maj.round(4).to_markdown(index=False), '',
         '### 3 seedy', '', agg.to_markdown(index=False), '', '### Párové testy pre každý seed (opis)', '',
         rq1.round(4).to_markdown(index=False), '', '### Záver RQ1 – konzistentnosť a súhrnný rozdiel [P1]', '',
         rq1_summ.to_markdown(index=False), '',
         '## Pilot v2 (validation)', '', '### Diagnostika IG baseline', '', ig_diag.round(3).to_markdown(index=False), '',
         '### Výstup all-<mask> baseline [Q1]', '', mask_check.to_markdown(index=False), '',
         '### Výber rozpočtu LIME/SHAP [Q3]', '', budget_tab.to_markdown(index=False), '',
         '### IG n_steps [Q3]', '', ig_share.to_markdown(index=False), '',
         '## Zmrazené nastavenia XAI', '', '```', json.dumps(FROZEN, indent=1, default=str), '```', '',
         '## RQ2 – testy', '', rq2.round(4).to_markdown(index=False), '',
         '## RQ3 – porovnanie modelov v rámci datasetu', '', rq3.to_markdown(index=False), '',
         '## RQ3 – konzistentnosť naprieč nastaveniami [P4]', '', rq3_cons.to_markdown(index=False), '']
if len(user_eff):
    lines += ['## userNNNN – rozklad efektu [P5]', '', user_eff.to_markdown(index=False), '']
for (ds, m), s in S.items():
    lines.append(f'## {ds} / {m}')
    for name, t in s.items():
        lines += [f'**{name}**', '', t.to_markdown(), '']
open(f'{XAI_ROOT}/final_vysledky.md', 'w').write('\n'.join(lines))
for (ds, m), r in R.items():
    if len(r['explanations']):
        open(f'{XAI_ROOT}/{ds}/{m}/explanations.html', 'w').write(X.explanations_html(r['explanations'], 40, title=f'{ds} / {m}'))
print('Uložené:', f'{XAI_ROOT}/final_vysledky.md')
""")
