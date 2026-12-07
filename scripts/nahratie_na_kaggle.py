# Nahratie všetkých dát pre časť D do SÚKROMNÉHO Kaggle datasetu "diplomka-k5"
# Spusti v Colabe s runtime CPU (GPU netreba). Balík sa vytvorí na disku Colabu, nie na Drive.
from google.colab import drive, files
drive.mount('/content/drive')
import os, tarfile, json, subprocess
K5 = '/content/drive/MyDrive/diplomka_xai/k5'
DS_DIR = '/content/kds'; os.makedirs(DS_DIR, exist_ok=True)
OUT = f'{DS_DIR}/k5_full.tar'

def keep(rel):
    if rel.endswith('.tar'): return False
    if rel.startswith(('final/xai/', 'final/dp_')): return False          # výsledky D/E sa ešte len vytvoria
    if rel.startswith('runs/') and '/best_model/' in rel: return False     # pilotné modely netreba
    return True

assert os.path.exists(f'{K5}/final/pilot_val/budget_selection.csv'), 'Najprv nahraj pilot_val z Kaggle do k5/final/'
n, size = 0, 0
with tarfile.open(OUT, 'w') as tar:
    for root, dirs, fs in os.walk(K5):
        for f in fs:
            p = os.path.join(root, f); rel = os.path.relpath(p, K5).replace(os.sep, '/')
            if keep(rel):
                tar.add(p, arcname='k5/' + rel); n += 1; size += os.path.getsize(p)
models = [m for m in tarfile.open(OUT).getnames() if m.endswith('model.safetensors')]
print(f'{n} súborov, {size/1e9:.2f} GB, modelov: {len(models)}')
assert len(models) == 12, 'očakávam 12 modelov (2 datasety × 2 modely × 3 seedy)'

# Kaggle API: nahraj kaggle.json (Kaggle -> Settings -> API -> Create New Token)
up = files.upload()
cred = json.loads(list(up.values())[0])
for d in [os.path.expanduser('~/.kaggle'), os.path.expanduser('~/.config/kaggle')]:
    os.makedirs(d, exist_ok=True)
    with open(f'{d}/kaggle.json', 'w') as fh: json.dump(cred, fh)
    os.chmod(f'{d}/kaggle.json', 0o600)
subprocess.run(['pip', '-q', 'install', '-U', 'kaggle'], check=True)
json.dump({'title': 'diplomka-k5', 'id': f"{cred['username']}/diplomka-k5", 'licenses': [{'name': 'CC0-1.0'}]},
          open(f'{DS_DIR}/dataset-metadata.json', 'w'))
r = subprocess.run(['kaggle', 'datasets', 'create', '-p', DS_DIR], capture_output=True, text=True)   # súkromný (bez --public)
print(r.stdout, r.stderr)
if r.returncode != 0 and 'already' in (r.stdout + r.stderr).lower():
    r = subprocess.run(['kaggle', 'datasets', 'version', '-p', DS_DIR, '-m', 'aktualizacia'], capture_output=True, text=True)
    print(r.stdout, r.stderr)
print('Dataset:', f"https://www.kaggle.com/datasets/{cred['username']}/diplomka-k5")
