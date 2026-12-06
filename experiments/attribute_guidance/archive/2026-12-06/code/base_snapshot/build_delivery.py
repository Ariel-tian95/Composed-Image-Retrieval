"""Source + small six-head assets only; originals and weights never go to Git."""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
import nbformat
import bootstrap
from feature_cache import digest

SETUP='''import sys, os, json, zipfile, hashlib, subprocess, importlib.util, time
from pathlib import Path
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
archives=list(Path('/kaggle/input').rglob('amgm_resources.zip'))
assert len(archives)==1, 'Attach exactly one matching amgm_resources.zip'
repo=Path('/kaggle/working/amgm-code');repo.mkdir(exist_ok=True)
with zipfile.ZipFile(archives[0]) as z:
    for name in z.namelist():
        if not (repo/name).resolve().is_relative_to(repo.resolve()):raise ValueError('Unsafe archive path')
    z.extractall(repo)
manifest=repo/'amgm_manifest.json'
assert sha(manifest)=='__MANIFEST__', 'Notebook/resource mismatch'
for r in json.loads(manifest.read_text(encoding='utf-8'))['files']:assert sha(repo/r['path'])==r['sha256'],r['path']
missing=[p for p,m in [('ftfy','ftfy'),('regex','regex'),('einops','einops'),('einops-exts','einops_exts'),('packaging','packaging'),('nbformat','nbformat')] if importlib.util.find_spec(m) is None]
if missing:subprocess.run([sys.executable,'-m','pip','install',*missing],check=True)
try:
    from pkg_resources import packaging as legacy_packaging
except ImportError:
    subprocess.run([sys.executable,'-m','pip','install','setuptools>=65,<70'],check=True)
import torch
assert torch.cuda.is_available(), 'Enable GPU; do not install another Torch build'
print(torch.__version__,torch.cuda.get_device_name(0))
'''
ASSETS='''# No pixel, encoder or head downloads. Only reuse mounted resources.
roots=[Path('/kaggle/input'),repo]
checkpoints=[p for root in roots for name in ('epoch_30.pt','official_checkpoint.pt') for p in root.rglob(name)]
expected='155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4'
checkpoint=next((p for p in checkpoints if p.stat().st_size==2532409369 and sha(p)==expected),None)
assert checkpoint,'Mount the existing official checkpoint'
data=repo/'annotations'
image_dirs=[p for root in roots for p in root.rglob('images') if p.is_dir()]
assert image_dirs,'Mount FashionIQ pixels in images/ folders (unpacked)'
images=Path('/kaggle/working/amgm-images');images.mkdir(exist_ok=True)
protocol=json.loads((repo/'experiments/attribute_transition/protocol_frozen.json').read_text(encoding='utf-8'))
PHASES=['smoke_shirt','multi_shirt','regression32','independent64']
needed=set()
for phase in PHASES:
    for q in protocol['phases'][phase]:needed.add(q['reference_id'])
    category=protocol['phases'][phase][0]['category']
    needed.update(json.loads((data/'image_splits'/f'split.{category}.val.json').read_text(encoding='utf-8')))
for image_id in needed:
    if any((images/(image_id+e)).exists() for e in ('.png','.jpg','.jpeg')):continue
    src=next((d/(image_id+e) for d in image_dirs for e in ('.png','.jpg','.jpeg') if (d/(image_id+e)).exists()),None)
    if src is None:raise FileNotFoundError(image_id)
    (images/src.name).symlink_to(src)
cache=Path('/kaggle/working/amgm-cache');cache.mkdir(exist_ok=True)
# Only import candidates here; runtime validates all metadata before reuse.
import shutil
for p in Path('/kaggle/input').rglob('images_*.pt'):
    if not (cache/p.name).exists():shutil.copy2(p,cache/p.name)
RESUME_OUTPUT=None # Optional mounted prior amgm-analysis folder, same exact source/config.
output=Path('/kaggle/working')/('amgm-analysis-'+time.strftime('%Y%m%d-%H%M%S'))
if RESUME_OUTPUT:
    shutil.copytree(Path(RESUME_OUTPUT),output)
script=repo/'experiments/attribute_guidance'
print('Data:',data,'Output:',output)
'''
TESTS='''tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(script/'tests'),'-v'],cwd=repo,capture_output=True,text=True)
print(tests.stdout[-3000:]);print(tests.stderr[-3000:])
output.mkdir(exist_ok=True)
(output/'logic_tests.log').write_text(tests.stdout+tests.stderr)
assert tests.returncode==0,'Logic tests failed'
subprocess.run([sys.executable,'-B',str(script/'synthetic.py'),'--output',str(output/'synthetic.json')],cwd=repo,check=True,stdout=subprocess.DEVNULL)
display(json.loads((output/'synthetic.json').read_text(encoding='utf-8')))
'''
RUN='''# Protocol B only: 3 AdamW steps per query/method; original model always frozen.
# A baseline; D deterministic; E learned; F no attention; G shuffled teacher.
cmd=[sys.executable,'-B','-u',str(script/'run.py'),'--data',str(data),'--images',str(images),'--checkpoint',str(checkpoint),'--package',str(repo/'attribute_recognition'),'--output',str(output/'retrieval'),'--cache',str(cache),'--device','cuda','--phases',*PHASES]
if RESUME_OUTPUT:cmd.append('--resume')
with (output/'run.log').open('w') as log:
    child=subprocess.Popen(cmd,cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in child.stdout:print(line,end='');log.write(line);log.flush()
    return_code=child.wait()
print('Exit code:',return_code)
'''
EXPORT='''# Export partial logs even on model execution failure. Save Version to persist.
shutil.make_archive('/kaggle/working/amgm-analysis','zip',output)
shutil.make_archive('/kaggle/working/amgm-features','zip',cache)
from IPython.display import FileLink,display
display(FileLink('/kaggle/working/amgm-analysis.zip'));display(FileLink('/kaggle/working/amgm-features.zip'))
assert return_code==0,'Execution failed; download logs. No partial-stage Recall reported.'
for p in (output/'retrieval').rglob('metrics.json'):print(p.parent.name,json.loads(p.read_text(encoding='utf-8')))
'''

def build(destination,package,data):
    root=bootstrap.ROOT;destination.mkdir(parents=True,exist_ok=True)
    from protocol import verify
    verify(json.loads((root/'experiments/attribute_transition/protocol_frozen.json').read_text(encoding='utf-8')),data)
    with tempfile.TemporaryDirectory() as temp:
        stage=Path(temp);files=[]
        def add(src,rel):
            target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
            files.append(dict(path=str(rel).replace('\\','/'),sha256=digest(target),bytes=target.stat().st_size))
        for directory in ('model','third_party/open_clip','attribute_recognition','experiments/attribute_transition','experiments/pilot_study/scripts','experiments/attribute_guidance'):
            for p in (root/directory).rglob('*'):
                if not p.is_file() or p.name=='delivery_validation.json' or any(x in p.parts for x in ('__pycache__','runs','cache_local')):continue
                if p.suffix in ('.py','.json','.md','.txt','.gz') and p.stat().st_size<3_000_000 and 'heads' not in p.parts:add(p,p.relative_to(root))
        frozen=json.loads((root/'attribute_recognition/frozen_heads.json').read_text(encoding='utf-8'))
        for r in frozen['models'].values():
            p=package/r['file']
            if digest(p)!=r['sha256']:raise ValueError('Six-head hash mismatch')
            add(p,Path('attribute_recognition')/r['file'])
        for p in data.rglob('*.json'):add(p,Path('annotations')/p.relative_to(data))
        add(root/'LICENSE',Path('LICENSE'))
        # Unambiguous manifest: each relative path appears exactly once.
        if len(files)!=len({r['path'] for r in files}):raise ValueError('Duplicate resource path')
        manifest=stage/'amgm_manifest.json';manifest.write_text(json.dumps(dict(files=files),indent=2),encoding='utf-8')
        with zipfile.ZipFile(destination/'amgm_resources.zip','w',zipfile.ZIP_DEFLATED) as z:
            for r in files:z.write(stage/r['path'],r['path'])
            z.write(manifest,manifest.name)
        cells=[nbformat.v4.new_markdown_cell('# AMGM: 独立属性操作引导\n没有预填真实检索成绩。外部监督六头固定，Context-I2W全部冻结。协议B为逐查询测试时优化，非完全training-free。先smoke再正式；不按目标名次调参。'),
               nbformat.v4.new_markdown_cell('## 1. 环境和来源核验'),nbformat.v4.new_code_cell(SETUP.replace('__MANIFEST__',digest(manifest))),
               nbformat.v4.new_markdown_cell('## 2. 复用已有输入及冻结协议'),nbformat.v4.new_code_cell(ASSETS),
               nbformat.v4.new_markdown_cell('## 3. 本地逻辑回归与已知轴合成实验'),nbformat.v4.new_code_cell(TESTS),
               nbformat.v4.new_markdown_cell('## 4. 真查询smoke与A/D/E/F/G完整图库实验\n缺证查询保留分母。F关闭局部门控；G只打乱可靠候选反馈，操作Token保持不变。'),nbformat.v4.new_code_cell(RUN),
               nbformat.v4.new_markdown_cell('## 5. 下载与保存\n缓存与分析分包；已完成阶段才输出指标。恢复命令见README的--resume，必须保持源码、配置和协议指纹。'),nbformat.v4.new_code_cell(EXPORT)]
        nb=nbformat.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type=='code':compile(c.source,'<amgm-notebook>','exec')
        notebook=root/'experiments/attribute_guidance/attribute_guidance_kaggle.ipynb';nbformat.write(nb,notebook);shutil.copy2(notebook,destination/notebook.name)
        receipt=dict(notebook_sha256=digest(notebook),archive_sha256=digest(destination/'amgm_resources.zip'),manifest_sha256=digest(manifest),files=len(files),code_cells=5,status='built_and_static_validated_not_GPU_executed')
        (destination/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--data',type=Path,required=True);a=p.parse_args();build(a.destination,a.package,a.data)
