"""Freeze known exposure, stage verified heads, and build a self-contained Kaggle notebook."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import nbformat

from common import ROOT,STUDY,write_json
from feature_cache import digest
from suite_protocol import freeze_protocol,inputs_from_captions,verify_protocol

SCRIPTS=['common.py','parse_attributes.py','sleeve_pilot.py','feature_cache.py','memberb_adapter.py',
         'suite_protocol.py','suite_evaluation.py','suite_runtime.py','run_sleeve_suite.py']

SETUP='''import os, sys, json, zipfile, hashlib, shutil, subprocess, importlib.util
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
required = [('ftfy','ftfy'), ('regex','regex'), ('einops','einops'), ('einops-exts','einops_exts'), ('packaging','packaging')]
missing = [package for package, module in required if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
# Official legacy tokenizer imports pkg_resources. Install compatibility only if missing.
if importlib.util.find_spec('pkg_resources') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'setuptools<81'], check=True)
import torch
print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select Kaggle Settings > Accelerator > GPU before Run All'
input_root = Path('/kaggle/input')
working = Path('/kaggle/working')
repo = working / 'sleeve-suite-code'
EXPECTED_RESOURCE_MANIFEST_SHA = '__RESOURCE_MANIFEST_SHA__'

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def safe_extract(archive, destination):
    destination = Path(destination)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive path: ' + item.filename)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Archive symlink is not allowed')
        bundle.extractall(destination)

archives = sorted(input_root.rglob('sleeve_suite_resources.zip'))
if archives:
    if len(archives) != 1: raise ValueError('Mount exactly one sleeve_suite_resources.zip version')
    safe_extract(archives[0], repo)
else:
    manifests = sorted(input_root.rglob('sleeve_suite_resource_manifest.json'))
    if len(manifests) != 1:
        raise FileNotFoundError('Mount sleeve_suite_resources.zip or its extracted contents as one Kaggle Dataset')
    source = manifests[0].parent
    repo.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifests[0].read_text())
    for record in manifest['files']:
        target = repo / record['path']
        if not target.resolve().is_relative_to(repo.resolve()): raise ValueError('Unsafe resource path')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / record['path'], target)
    shutil.copy2(manifests[0], repo / manifests[0].name)
manifest = json.loads((repo / 'sleeve_suite_resource_manifest.json').read_text())
if sha(repo / 'sleeve_suite_resource_manifest.json') != EXPECTED_RESOURCE_MANIFEST_SHA:
    raise ValueError('Notebook and resource archive are from different versions; mount the supplied matching pair')
for record in manifest['files']:
    path = repo / record['path']
    if not path.resolve().is_relative_to(repo.resolve()) or sha(path) != record['sha256']:
        raise ValueError('Resource fingerprint mismatch: ' + record['path'])
print('Verified bundled source and six real heads:', len(manifest['files']), 'files')
'''

ASSETS='''# Reuse historical image/checkpoint datasets; do not download them again.
asset_archives = sorted(input_root.rglob('context_i2w_assets.zip'))
roots = [input_root]
for feature_zip in sorted(input_root.rglob('sleeve_suite_features.zip')):
    imported_cache = working / ('imported-cache-' + sha(feature_zip)[:12])
    if not imported_cache.exists(): safe_extract(feature_zip, imported_cache)
    roots.append(imported_cache)
for legacy_zip in sorted(input_root.rglob('sleeve-results.zip')):
    imported_legacy = working / ('imported-sleeve-results-' + sha(legacy_zip)[:12])
    if not imported_legacy.exists(): safe_extract(legacy_zip, imported_legacy)
    roots.append(imported_legacy)
if asset_archives:
    assets = working / 'sleeve-suite-historical-assets'
    assets.mkdir(exist_ok=True)
    marker = assets / '.archive_sha256'
    archive_sha = sha(asset_archives[0])
    if not marker.exists() or marker.read_text() != archive_sha:
        safe_extract(asset_archives[0], assets)
        marker.write_text(archive_sha)
    roots.append(assets)
sys.path.insert(0, str(repo / 'experiments/pilot_study/scripts'))
from suite_protocol import inputs_from_captions, fingerprint
protocol_path = repo / 'experiments/pilot_study/configs/sleeve_suite_frozen.json'
protocol = json.loads(protocol_path.read_text())
captions = sorted({p for root in roots for p in root.rglob('cap.shirt.val.json')})
matched = [p for p in captions if fingerprint(inputs_from_captions(p)) == protocol['inputs_sha256']]
if not matched: raise FileNotFoundError('Mount original FashionIQ shirt captions matching the frozen protocol')
caption = matched[0]
data = caption.parent.parent
split = data / 'image_splits/split.shirt.val.json'
if not split.is_file() or fingerprint(json.loads(split.read_text())) != protocol['gallery_ids_sha256']:
    split_candidates = [p for root in roots for p in root.rglob('split.shirt.val.json')
                        if fingerprint(json.loads(p.read_text())) == protocol['gallery_ids_sha256']]
    if not split_candidates: raise FileNotFoundError('Matching shirt validation split is missing')
    # Stage small annotations only if the source splits and captions live apart.
    staged = working / 'sleeve-suite-data'
    (staged / 'json').mkdir(parents=True, exist_ok=True)
    (staged / 'image_splits').mkdir(exist_ok=True)
    shutil.copy2(caption, staged / 'json/cap.shirt.val.json')
    shutil.copy2(split_candidates[0], staged / 'image_splits/split.shirt.val.json')
    data = staged
gallery_ids = json.loads((data / 'image_splits/split.shirt.val.json').read_text())
from common import resolve_image
test_ids = [protocol['phases']['smoke2'][0]['reference_id'], gallery_ids[0], gallery_ids[-1]]
image_dirs = list(dict.fromkeys([caption.parent.parent / 'images'] +
             [p for root in roots for p in root.rglob('images') if p.is_dir()]))
images = None
for directory in image_dirs:
    try:
        for image_id in test_ids: resolve_image(directory, image_id)
        images = directory
        break
    except FileNotFoundError:
        continue
if images is None:
    raise FileNotFoundError('Mount original FashionIQ images/ directory; review grids are not original images')
checkpoint_paths = sorted({p for root in roots for name in ('epoch_30.pt','official_checkpoint.pt') for p in root.rglob(name)})
checkpoint = next((p for p in checkpoint_paths if p.stat().st_size == 2532409369 and sha(p) ==
    '155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4'), None)
if checkpoint is None: raise FileNotFoundError('Mount the existing verified epoch_30.pt / official_checkpoint.pt')
print('Data:', data, '\\nImages:', images, '\\nCheckpoint:', checkpoint)
print('Frozen protocol:', protocol['protocol_sha256'])
print('Query counts:', {k:len(v) for k,v in protocol['phases'].items()})
print('Independent64 reference clusters:', protocol['independent_reference_clusters'])
'''

RUN='''# One process loads one encoder; shared union features are prepared once.
from datetime import datetime, timezone
run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
output = working / 'sleeve-suite-analysis' / run_id
cache = working / 'sleeve-suite-cache'
output.mkdir(parents=True, exist_ok=True)
cache.mkdir(exist_ok=True)
command = [sys.executable, '-B', '-u', str(repo / 'experiments/pilot_study/scripts/run_sleeve_suite.py'),
    '--data', str(data), '--images', str(images), '--checkpoint', str(checkpoint),
    '--protocol', str(protocol_path), '--output', str(output), '--cache', str(cache),
    '--memberb-package', str(repo / 'attribute_recognition'), '--device', 'cuda', '--batch-size', '4']
for root in roots: command += ['--cache-input', str(root)]
environment = dict(os.environ, PYTHONUNBUFFERED='1')
with (output / 'run.log').open('w', encoding='utf-8') as log:
    process = subprocess.Popen(command, cwd=repo, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    for line in process.stdout:
        print(line, end=''); log.write(line); log.flush()
    return_code = process.wait()
print('Exit code:', return_code)
# Leave failure non-raising here so the following download cell always runs.
'''

DOWNLOAD='''from IPython.display import display, FileLink
from run_sleeve_suite import make_archives
files = make_archives(output, cache, working)
for path in files:
    display(FileLink(str(path)))
    print(path.name, round(path.stat().st_size / 1024**2, 2), 'MiB')
print('Analysis zip: metrics, paired statistics, predictions, ranks, protocol and logs.')
print('Feature zip: verified image/query features and full six-head distributions, reusable next run.')
print('Use Save Version > Save & Run All, then download these two files from Output.')
if return_code != 0:
    raise RuntimeError('Experiment stopped; download analysis zip and inspect run.log. No missing-stage metrics were fabricated.')
'''

SUMMARY='''import pandas as pd
tables = []
for phase in ('smoke2','regression32','independent64'):
    path = output / phase / 'metrics.json'
    if path.exists():
        m = json.loads(path.read_text())
        tables.extend(dict(phase=phase, method=method, **row) for method,row in m['methods'].items())
if tables:
    table = pd.DataFrame(tables)
    display(table)
    # Render only real completed results, never placeholders for unrun stages.
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ['R@10','MRR@100']):
        view = table[table.phase != 'smoke2'].pivot(index='method', columns='phase', values=metric)
        if not view.empty: view.plot.bar(ax=ax)
        ax.set_ylabel('Percent' if metric.startswith('R@') else 'Reciprocal rank')
        ax.set_title(metric); ax.set_ylim(bottom=0); ax.tick_params(axis='x',rotation=0)
    fig.tight_layout(); display(fig); plt.close(fig)
print('Image forward success is interface evidence, not classification accuracy.')
print('Historical B training-feature encoder equivalence and FashionIQ attribute accuracy remain unverified.')
'''


def build(data, destination):
    data=Path(data);destination=Path(destination)
    caption=next(data/f/'cap.shirt.val.json' for f in ('json','captions') if (data/f/'cap.shirt.val.json').exists())
    rows=inputs_from_captions(caption);gallery=json.loads((data/'image_splits/split.shirt.val.json').read_text())
    known=[Path.home()/'Downloads/pilot_E1_E2_results/query_inputs_sampled.csv',
           Path.home()/'Downloads/pilot_E3_E4_results/per_query_target_ranks.csv']
    exposure=[];exposed=set()
    for path in known:
        if not path.exists():raise FileNotFoundError('Known exposure record missing: '+str(path))
        with path.open(encoding='utf-8-sig') as f:exposed.update(r['query_id'] for r in csv.DictReader(f))
        exposure.append(dict(name=path.name,sha256=digest(path)))
    protocol=freeze_protocol(rows,gallery,exposed,exposure)
    frozen=STUDY/'configs/sleeve_suite_frozen.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8'))!=protocol:
        raise ValueError('Existing protocol differs: do not silently replace a frozen validation sample')
    verify_protocol(protocol,rows,gallery);write_json(frozen,protocol)
    staged=destination/'sleeve_suite_resources';staged.mkdir(parents=True,exist_ok=True)
    sources=[STUDY/'scripts'/name for name in SCRIPTS]+[frozen]
    for directory in (ROOT/'model',ROOT/'third_party/open_clip'):
        sources += [p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.gz')]
    package=ROOT/'attribute_recognition'
    frozen_heads=json.loads((package/'frozen_heads.json').read_text(encoding='utf-8'))
    for attribute,record in frozen_heads['models'].items():
        head=package/record['file']
        if not head.is_file() or digest(head)!=record['sha256']:
            raise ValueError('Required real head missing or changed: '+attribute)
    sources += [p for p in package.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                and p.suffix in ('.py','.json','.pt','.txt','.md')]
    for p in (ROOT/'LICENSE',ROOT/'third_party/open_clip/LICENSE'):
        if p.exists():sources.append(p)
    records=[]
    for path in sorted(set(sources)):
        rel=path.relative_to(ROOT);target=staged/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        records.append(dict(path=rel.as_posix(),sha256=digest(target),bytes=target.stat().st_size))
    manifest=dict(protocol_sha256=protocol['protocol_sha256'],files=records,
                  excluded_assets='No FashionIQ images or 2.5GB official checkpoint bundled; reuse Kaggle datasets')
    write_json(staged/'sleeve_suite_resource_manifest.json',manifest)
    archive=destination/'sleeve_suite_resources.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(staged.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(staged))
    cells=[nbformat.v4.new_markdown_cell('''# 袖长反馈比较：真实图片联调 → 2 / 32 / 64 查询

挂载原 FashionIQ 图片与核验检查点，以及随附 sleeve_suite_resources.zip 后，启用 GPU，直接 Run All。无需改源码、补缓存或移动单元格。

固定 A=原始 Context-I2W；B=三类 CLIP 袖长反馈；C=成员 B 三类袖长头反馈；D=打乱 C 反馈；额外 B4=原四类 CLIP 词表对照。
Top-100 不变，权重 0.02，证据阈值 0.35 / 0.06。没有目标训练或调参，不更新 IVS/VTE，不引入 SoFT。

32 条为已暴露回归样本；64 条在运行前固定，排除已知旧开发样本、相同参考/文本及旧样本的参考图。64 条内部共享参考图按参考图聚类配对分析。
本文件尚未执行真实 GPU 实验，没有填入任何新实验成绩。历史结果仍在原 Notebook 及 evidence 目录中。
'''),
           nbformat.v4.new_markdown_cell('## 1. 环境与交付包校验'),nbformat.v4.new_code_cell(SETUP.replace('__RESOURCE_MANIFEST_SHA__',digest(staged/'sleeve_suite_resource_manifest.json'))),
           nbformat.v4.new_markdown_cell('## 2. 自动定位历史资产与冻结方案'),nbformat.v4.new_code_cell(ASSETS),
           nbformat.v4.new_markdown_cell('''## 3. 顺序执行

先对 3 张原始图片实际编码并核对六属性结构、L2 范数、公开 API 与批处理一致性，再做一次小候选重排序功能检查。它不测分类准确率。
之后共享同一图库依次执行全图库 2 条、原 32 条、独立 64 条；各组使用相同初始 Top-100。完整图库缺失部分只编码一次。
'''),nbformat.v4.new_code_cell(RUN),
           nbformat.v4.new_markdown_cell('## 4. 分别下载分析文件与可复用缓存'),nbformat.v4.new_code_cell(DOWNLOAD),
           nbformat.v4.new_markdown_cell('''## 5. 已完成的实际结果

仅在实际执行成功后显示成绩。Recall 单位为百分比；MRR@100 对 Top100 外目标计 0。配对统计按参考图聚类重采样，主比较为 C−A、C−B、C−D，并对同阶段 12 项检验做 Holm 校正。
反馈不足、冲突、混合约束或三类空间不支持七分袖时贡献 0；保留约束还要求参考图证据充分。不按正确目标筛样本。
'''),nbformat.v4.new_code_cell(SUMMARY)]
    notebook=nbformat.v4.new_notebook(cells=cells,metadata=dict(
        kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),experiment_protocol_sha256=protocol['protocol_sha256']))
    nbformat.validate(notebook)
    for cell in cells:
        if cell.cell_type=='code':compile(cell.source,'<suite-notebook>','exec')
    path=STUDY/'sleeve_comparison_kaggle.ipynb';nbformat.write(notebook,path)
    shutil.copy2(path,destination/path.name)
    guide=STUDY/'SLEEVE_SUITE_DELIVERY.md'
    if guide.exists():shutil.copy2(guide,destination/'README_使用说明.md')
    print(json.dumps(dict(notebook=str(path),upload_archive=str(archive),archive_bytes=archive.stat().st_size,
                         protocol_sha256=protocol['protocol_sha256'],independent_reference_clusters=protocol['independent_reference_clusters']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--destination',type=Path,default=ROOT.parent/'memberb-assets/kaggle_sleeve_suite_upload')
    args=parser.parse_args();build(args.data,args.destination)
