"""Kaggle verzia celého notebooku: zmrazenie (C5), časť D paralelne na 2 GPU a súhrny E v jednom behu.
Dáta: súkromný Kaggle dataset s k5_full.tar (nahratý z Colabu cez Kaggle API)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import CELLS
lib, out = sys.argv[1], sys.argv[2]

K = []
for typ, s in CELLS:
    if s.startswith("# Finálny experiment"):
        K.append(("markdown", r"""
# Finálny experiment na Kaggle – C5 (zmrazenie), D na 2 GPU, E (súhrny)

Rovnaký kód ako `final_experiment.ipynb`; líšia sa iba cesty a časť D, ktorá beží v dvoch procesoch naraz (jeden na každom GPU). Hotové časti (tréning, RQ1, pilot C1–C4) sa iba načítajú z dát.

**Nastavenia notebooku:** Accelerator = **GPU T4 x2**, Internet = **On**, vpravo *Add Input* → súkromný dataset **diplomka-k5**.
**Spustenie:** *Save Version → Save & Run All* (beží na pozadí, ~4–5 h).
**Výsledok:** v Output `vysledky_D_E.zip` → rozbaliť do `diplomka_xai/k5/final/` na Drive (obsahuje `xai/`, `dp_tabulky/`, `dp_grafy/`, `xai_settings_frozen.json`).
"""))
    elif s.startswith("# A1)"):
        K.append(("code", r"""
# K1) Knižnice v pevných verziách + dáta z pripojeného Kaggle datasetu (k5_full.tar) do /tmp/k5
!pip -q install "transformers==5.20.2" "shap==0.54.1" "captum==0.9.0" "lime==0.2.0.1" datasets
import os, glob, tarfile, shutil
DATA_PARENT = '/tmp'
if not os.path.exists(f'{DATA_PARENT}/k5/splits'):
    tars = glob.glob('/kaggle/input/**/k5_full.tar', recursive=True)
    dirs = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/k5/splits', recursive=True)]
    if tars:                                   # dataset obsahuje tar -> rozbaliť
        with tarfile.open(tars[0]) as t:
            try:
                t.extractall(DATA_PARENT, filter='data')
            except TypeError:
                t.extractall(DATA_PARENT)
    elif dirs:                                 # Kaggle tar rozbalil sám -> malé súbory kopírovať, veľké iba odkázať
        src = os.path.join(dirs[0], 'k5')
        def cp(a, b):
            if os.path.getsize(a) > 50e6: os.symlink(a, b)
            else: shutil.copy2(a, b)
        shutil.copytree(src, f'{DATA_PARENT}/k5', copy_function=cp)
    else:
        raise FileNotFoundError('Nenašiel som k5_full.tar ani priečinok k5 v /kaggle/input – pridaj dataset (Add Input).')
for d in ['audit', 'splits', 'runs', 'final/runs', 'final/pilot_val']:
    assert os.path.exists(f'{DATA_PARENT}/k5/{d}'), f'chýba k5/{d}'
n_models = len(glob.glob(f'{DATA_PARENT}/k5/final/runs/*/*/seed*/best_model/model.safetensors'))
assert n_models == 12, f'očakávam 12 modelov, našiel som {n_models}'
print('Dáta pripravené v', f'{DATA_PARENT}/k5', '| modelov:', n_models)
"""))
    elif s == "__LIBRARY__":
        K.append(("code", "__LIBRARY__"))
    elif s.startswith("# A2)"):
        a2 = s.replace("sys.path.insert(0, '/content'); import xaisk as X", "sys.path.insert(0, '/kaggle/working'); import xaisk as X")
        a2 = a2.replace("OUTPUT_ROOT = '/content/drive/MyDrive/diplomka_xai/k5'   # pilot: audit, split, pilotné výstupy",
                        "OUTPUT_ROOT = f'{DATA_PARENT}/k5'   # Kaggle: rozbalené dáta (namiesto /content/drive/...)")
        a2 = a2.replace("TUNE_CKPT   = '/content/tune_ckpt'", "TUNE_CKPT   = '/tmp/tune_ckpt'")
        assert "DATA_PARENT}/k5'" in a2
        K.append(("code", a2))
    elif s.startswith("for ds in DATASETS:\n    for m in MODELS:\n        out = f'{XAI_ROOT}"):
        K.append(("code", r'''
# D [T3, T4] Finálny XAI beh – dva procesy naraz, každý na vlastnom GPU, každý do vlastných priečinkov.
# Rozdelenie vyrovnáva záťaž (XLM-R je pomalší, hate_speech_slovak má viac textov). Výsledky sú rovnaké
# ako pri behu na jednom GPU – mení sa iba to, ktoré GPU počíta ktorú kombináciu dataset × model.
import subprocess, time, dataclasses
RUNNER = '/kaggle/working/run_d.py'
open(RUNNER, 'w').write(r"""
import sys, json, os, gc
sys.path.insert(0, '/kaggle/working')
import pandas as pd, torch
import xaisk as X
from transformers import AutoTokenizer, AutoModelForSequenceClassification
spec = json.load(open(sys.argv[1]))
def load(ds, m, s):
    p = f"{spec['FINAL_ROOT']}/runs/{ds}/{m}/seed{s}/best_model"
    return AutoModelForSequenceClassification.from_pretrained(p).to('cuda').eval(), AutoTokenizer.from_pretrained(p)
for ds, m in spec['combos']:
    out = f"{spec['XAI_ROOT']}/{ds}/{m}"
    cfg = X.Config(**spec['cfgs'][f'{ds}|{m}'])
    ids = spec['ids'][ds]
    done = os.path.join(out, 'done.jsonl')
    if os.path.exists(done) and sum(1 for _ in open(done)) >= len(ids['faith']):
        print('hotové:', ds, m, flush=True); continue
    mf = f'{out}/manifest.json'
    if os.path.exists(mf):
        assert json.load(open(mf)).get('frozen_sha256') == spec['FROZEN_SHA'], f'{out}: iné zmrazené nastavenia'
    else:
        X.save_run_manifest(mf, cfg, {'frozen_sha256': spec['FROZEN_SHA'], 'seed_main': spec['SEED_MAIN'],
                                      'other_seeds': [s for s in spec['SEEDS'] if s != spec['SEED_MAIN']],
                                      'gpu_process': os.environ.get('CUDA_VISIBLE_DEVICES')})
    mdl, tok = load(ds, m, spec['SEED_MAIN'])
    others = {s: load(ds, m, s) for s in spec['SEEDS'] if s != spec['SEED_MAIN']}
    preds = pd.read_csv(f"{spec['FINAL_ROOT']}/runs/{ds}/{m}/seed{spec['SEED_MAIN']}/test_predictions.csv")
    X.run_xai(cfg, mdl, tok, preds, ids['faith'], ids['stab'], out, others, log=lambda *a: print(*a, flush=True))
    del mdl, others; gc.collect(); torch.cuda.empty_cache()
print('PROCES HOTOVÝ', flush=True)
""")

GPU_PLAN = {0: [('hss', 'xlmr'), ('toxicsk', 'slovakbert')], 1: [('hss', 'slovakbert'), ('toxicsk', 'xlmr')]}
if torch.cuda.device_count() < 2:          # záloha: jedno GPU -> všetko v jednom procese
    GPU_PLAN = {0: GPU_PLAN[0] + GPU_PLAN[1]}
jobs = {}
for g, combos in GPU_PLAN.items():
    spec = {'combos': combos, 'ids': ids, 'SEEDS': SEEDS, 'SEED_MAIN': SEED_MAIN, 'XAI_ROOT': XAI_ROOT,
            'FINAL_ROOT': FINAL_ROOT, 'FROZEN_SHA': FROZEN['sha256'],
            'cfgs': {f'{ds}|{m}': dataclasses.asdict(make_cfg(ds, m, xai_n_stab=XAI_N_STAB, **XAI_OVERRIDES)) for ds, m in combos}}
    sp = f'/kaggle/working/d_spec_gpu{g}.json'; json.dump(spec, open(sp, 'w'), default=list)
    logf = open(f'/kaggle/working/d_log_gpu{g}.txt', 'a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    jobs[g] = (subprocess.Popen([sys.executable, '-u', RUNNER, sp], stdout=logf, stderr=subprocess.STDOUT, env=env), logf)
    print(f'GPU {g}:', combos)

def tail(g, n=1):
    lines = [l.strip() for l in open(f'/kaggle/working/d_log_gpu{g}.txt', errors='ignore') if l.strip()]
    return lines[-n:] if lines else ['(zatiaľ bez výpisu)']
t0 = time.time()
while any(p.poll() is None for p, _ in jobs.values()):
    time.sleep(300)
    print(f'[{(time.time() - t0) / 60:.0f} min]', ' | '.join(f'GPU {g}: {tail(g)[0]}' for g in jobs), flush=True)
for g, (p, logf) in jobs.items():
    logf.close()
    if p.returncode != 0:
        print('\n'.join(tail(g, 40)))
        raise RuntimeError(f'Proces na GPU {g} skončil chybou – celý výpis je v /kaggle/working/d_log_gpu{g}.txt')
print(f'Časť D hotová za {(time.time() - t0) / 3600:.2f} h')
'''))
    else:
        K.append((typ, s))
K.append(("code", r"""
# K3) Výsledky na stiahnutie: všetko nové z final/ okrem modelov (runs/, tuning/ sú už na Drive)
import zipfile
zip_path = '/kaggle/working/vysledky_D_E.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(FINAL_ROOT):
        rel_root = os.path.relpath(root, FINAL_ROOT)
        if rel_root.split(os.sep)[0] in ('runs', 'tuning'):
            continue
        for f in files:
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, FINAL_ROOT))
for g in (0, 1):
    p = f'/kaggle/working/d_log_gpu{g}.txt'
    if os.path.exists(p):
        with zipfile.ZipFile(zip_path, 'a') as z: z.write(p, f'xai/{os.path.basename(p)}')
print('Hotovo:', zip_path, f'({os.path.getsize(zip_path)/1e6:.1f} MB)')
"""))

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
libsrc = open(lib).read()
for typ, s in K:
    s = s.strip("\n")
    if s == "__LIBRARY__":
        s = "%%writefile /kaggle/working/xaisk.py\n" + libsrc.rstrip("\n")
    c = {"cell_type": typ, "metadata": {}, "source": s.splitlines(keepends=True)}
    if typ == "code":
        c["execution_count"] = None; c["outputs"] = []
    nb["cells"].append(c)
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print(len(nb["cells"]), "buniek")
