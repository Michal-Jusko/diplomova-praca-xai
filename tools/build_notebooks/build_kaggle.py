"""Kaggle verzia: iba časť C (C1–C4) nad dátami stiahnutými z Drive cez zdieľaný odkaz."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import CELLS
lib, out = sys.argv[1], sys.argv[2]
src = {s.split('\n', 1)[0]: (t, s) for t, s in CELLS}
def find(prefix):
    hits = [(t, s) for t, s in CELLS if s.startswith(prefix)]
    assert len(hits) == 1, prefix
    return hits[0]

K = []
K.append(("markdown", r"""
# Časť C na Kaggle – pilot v2 na validácii (C1–C4)

Rovnaký kód a nastavenia ako `final_experiment.ipynb` v Colabe; líšia sa iba cesty. Dáta (split, audit, 4 modely so seedom 42, výsledky z `final`) sa stiahnu z Google Drive cez zdieľaný odkaz na `k5_data.tar`.

**Nastavenia notebooku vpravo:** Accelerator = **GPU T4 x2**, Internet = **On** (treba overené telefónne číslo).

**Spustenie:** do prvej bunky vlož `FILE_ID`, potom *Save Version → Save & Run All* (beží na pozadí, aj so zatvoreným prehliadačom) alebo spúšťaj bunky postupne.

**Výsledok:** `pilot_val.zip` v Output. Rozbaľ ho a priečinok `pilot_val` nahraj na Drive do `diplomka_xai/k5/final/`. Zmrazenie (C5) a časť D sa robia až po spoločnej kontrole C3.
"""))
K.append(("code", r"""
# K1) Knižnice v pevných verziách + stiahnutie dát z Drive (iba ak ešte nie sú rozbalené)
FILE_ID = 'SEM_VLOZ_ID'   # z odkazu https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing
DATA_PARENT = '/tmp'      # sem sa rozbalí priečinok k5 (modely sa tak neukladajú do Output)
!pip -q install "transformers==5.20.2" "shap==0.54.1" "captum==0.9.0" "lime==0.2.0.1" datasets gdown
import os, tarfile
if not os.path.exists(f'{DATA_PARENT}/k5/splits'):
    assert FILE_ID != 'SEM_VLOZ_ID', 'Vlož FILE_ID zdieľaného súboru k5_data.tar'
    import gdown
    tar_path = f'{DATA_PARENT}/k5_data.tar'
    gdown.download(id=FILE_ID, output=tar_path, quiet=False)
    with tarfile.open(tar_path) as t:
        try:
            t.extractall(DATA_PARENT, filter='data')
        except TypeError:          # staršie Python bez parametra filter
            t.extractall(DATA_PARENT)
    os.remove(tar_path)
for d in ['audit', 'splits', 'runs', 'final/runs']:
    assert os.path.exists(f'{DATA_PARENT}/k5/{d}'), f'chýba k5/{d} – skontroluj balík'
print('Dáta pripravené v', f'{DATA_PARENT}/k5')
"""))
K.append(("code", "__LIBRARY__"))
t, a2 = find("# A2) Konfigurácia")
a2 = a2.replace("sys.path.insert(0, '/content'); import xaisk as X",
                "sys.path.insert(0, '/kaggle/working'); import xaisk as X")
a2 = a2.replace("OUTPUT_ROOT = '/content/drive/MyDrive/diplomka_xai/k5'   # pilot: audit, split, pilotné výstupy",
                "OUTPUT_ROOT = f'{DATA_PARENT}/k5'   # Kaggle: rozbalené dáta z Drive (namiesto /content/drive/...)")
a2 = a2.replace("TUNE_CKPT   = '/content/tune_ckpt'", "TUNE_CKPT   = '/tmp/tune_ckpt'")
assert "DATA_PARENT}/k5'" in a2 and "/kaggle/working'" in a2
K.append(("code", a2))
K.append(find("# A3) Dáta a split"))
K.append(find("## C – Pilot v2"))
for p in ["# C1 ", "# C2 ", "# C3 ", "# C4 "]:
    K.append(find(p))
K.append(("code", r"""
# K2) Výsledky časti C na stiahnutie: Output -> pilot_val.zip -> rozbaliť -> nahrať na Drive do k5/final/
import shutil
for name, t in [('budget_selection', budget_tab), ('ig_steps_share', ig_share), ('ig_mask_baseline_check', mask_check)]:
    print('==', name); display(t)
json.dump(PILOT_OVERRIDES, open(f'{PILOT2_ROOT}/pilot_overrides_navrh.json', 'w'), indent=1)
zip_path = shutil.make_archive('/kaggle/working/pilot_val', 'zip', root_dir=FINAL_ROOT, base_dir='pilot_val')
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
