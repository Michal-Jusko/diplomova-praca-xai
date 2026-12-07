# Zabalenie dát pre Kaggle (časť C) – spusti v Colabe s runtime CPU (GPU netreba)
from google.colab import drive
drive.mount('/content/drive')
import os, tarfile
K5 = '/content/drive/MyDrive/diplomka_xai/k5'
OUT = f'{K5}/k5_data.tar'

def keep(path):
    rel = os.path.relpath(path, K5).replace(os.sep, '/')
    if rel.endswith('.tar'): return False
    if rel.startswith(('final/pilot_val', 'final/xai', 'final/dp_')): return False
    if rel.startswith('runs/') and '/best_model/' in rel: return False      # pilotné modely netreba
    if '/best_model/' in rel and ('/seed43/' in rel or '/seed44/' in rel): return False   # pre C iba seed 42
    return True

n, size = 0, 0
with tarfile.open(OUT, 'w') as tar:
    for sub in ['audit', 'splits', 'runs', 'final']:
        for root, dirs, files in os.walk(f'{K5}/{sub}'):
            for f in files:
                p = os.path.join(root, f)
                if keep(p):
                    tar.add(p, arcname=os.path.join('k5', os.path.relpath(p, K5)))
                    n += 1; size += os.path.getsize(p)
print(f'{n} súborov, {size/1e9:.2f} GB -> {OUT}')
models = [m.name for m in tarfile.open(OUT).getmembers() if m.name.endswith('model.safetensors')]
print('modely v balíku:', len(models)); print('\n'.join(sorted(models)))
