# Archive reconstruction of successful first Kaggle cell; not exported from live editor.
import sys, os, json, zipfile, hashlib, subprocess, importlib.util, time, shutil
from pathlib import Path
from urllib.request import urlretrieve

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

manifests = list(Path('/kaggle/input').rglob('amgm_manifest.json'))
assert len(manifests) == 1, 'Expected exactly one AMGM resource manifest'
source = manifests[0].parent
repo = Path('/kaggle/working/amgm-code')
shutil.copytree(source, repo, dirs_exist_ok=True)
print('AMGM resources loaded:', source)
manifest = repo / 'amgm_manifest.json'
assert sha(manifest) == '15a39ad65f6d62b99077ca1e5e8ff628cdfc0eb5dc14464b22fac1dccad8930e', 'Notebook/resource mismatch'
vocab = repo / 'third_party/open_clip/bpe_simple_vocab_16e6.txt.gz'
if not vocab.exists():
    vocab.parent.mkdir(parents=True, exist_ok=True)
    existing = list(Path('/kaggle/input').rglob('bpe_simple_vocab_16e6.txt.gz'))
    if existing:
        shutil.copy2(existing[0], vocab)
    else:
        urlretrieve('https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz', vocab)
    print('CLIP vocabulary restored')
for r in json.loads(manifest.read_text(encoding='utf-8'))['files']:
    assert sha(repo / r['path']) == r['sha256'], r['path']
missing = [p for p,m in [('ftfy','ftfy'),('regex','regex'),('einops','einops'),('einops-exts','einops_exts'),('packaging','packaging'),('nbformat','nbformat')] if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([sys.executable,'-m','pip','install',*missing],check=True)
try:
    from pkg_resources import packaging as legacy_packaging
except ImportError:
    subprocess.run([sys.executable,'-m','pip','install','setuptools>=65,<70'],check=True)
import torch
assert torch.cuda.is_available(), 'Enable GPU'
print(torch.__version__,torch.cuda.get_device_name(0))
print('Resource verification passed')
