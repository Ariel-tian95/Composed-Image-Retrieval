"""Build matching manifest-verified resource archive and Run All notebook."""
import bootstrap
import argparse
import json
import shutil
import zipfile
from pathlib import Path
import nbformat
from common import write_json,ROOT
from feature_cache import digest
from build_suite_delivery import SETUP

ASSETS = '''# Only reuse existing checkpoints/images; all small annotations are bundled.
roots = [input_root]
for filename in ('context_i2w_assets.zip','sleeve_suite_features.zip','sleeve-results.zip','attribute_transition_features.zip'):
    for archive in sorted(input_root.rglob(filename)):
        target = working / ('imported-' + sha(archive)[:12])
        if not target.exists(): safe_extract(archive, target)
        roots.append(target)
sys.path.insert(0, str(repo / 'experiments/attribute_transition'))
from protocol import verify
protocol_path = repo / 'experiments/attribute_transition/protocol_frozen.json'
protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
data = repo / 'annotations'
verify(protocol, data)
checkpoints = sorted({p for root in roots for name in ('epoch_30.pt','official_checkpoint.pt') for p in root.rglob(name)})
checkpoint = next((p for p in checkpoints if p.stat().st_size == 2532409369 and sha(p) ==
    '155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4'), None)
if checkpoint is None: raise FileNotFoundError('Mount existing verified epoch_30.pt / official_checkpoint.pt')
from common import resolve_image
# Merge split image mounts using symlinks; never re-download/copy original pixels.
directories = list(dict.fromkeys(p for root in roots for p in root.rglob('images') if p.is_dir()))
images = working / 'transition-images'; images.mkdir(exist_ok=True)
required = set()
for category in protocol['sources']:
    required.update(json.loads((data / 'image_splits' / f'split.{category}.val.json').read_text()))
for records in protocol['phases'].values(): required.update(q['reference_id'] for q in records)
missing_images = []
for image_id in sorted(required):
    try: resolve_image(images,image_id); continue
    except FileNotFoundError: pass
    source = None
    for directory in directories:
        try: source = resolve_image(directory,image_id); break
        except FileNotFoundError: pass
    if source is None: missing_images.append(image_id)
    else: (images / (image_id + source.suffix)).symlink_to(source)
if missing_images:
    raise FileNotFoundError(f'Missing {len(missing_images)} original FashionIQ images; first IDs: {missing_images[:10]}. Mount all three categories.')
print('Verified protocol:', protocol['protocol_sha256'])
print('Images:', len(required), 'Checkpoint:', checkpoint)
print('Phases:', {k: len(v) for k,v in protocol['phases'].items()})
'''

RUN = '''from datetime import datetime, timezone
run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
output = working / 'attribute-transition-analysis' / run_id
cache = working / 'attribute-transition-cache'
output.mkdir(parents=True, exist_ok=True); cache.mkdir(exist_ok=True)
command = [sys.executable, '-B', '-u', str(repo / 'experiments/attribute_transition/run.py'),
    '--data', str(data), '--images', str(images), '--checkpoint', str(checkpoint),
    '--protocol', str(protocol_path), '--output', str(output), '--cache', str(cache),
    '--memberb-package', str(repo / 'attribute_recognition'), '--device', 'cuda', '--batch-size', '4']
for root in roots: command += ['--cache-input', str(root)]
with (output / 'run.log').open('w', encoding='utf-8') as log:
    process = subprocess.Popen(command,cwd=repo,env=dict(os.environ,PYTHONUNBUFFERED='1'),
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    for line in process.stdout:
        print(line,end=''); log.write(line); log.flush()
    return_code = process.wait()
print('Exit code:', return_code)
# Do not raise before the export cell: partial real results must remain downloadable.
'''

EXPORT = '''from IPython.display import display, FileLink
for name, directory in [('attribute_transition_analysis',output),('attribute_transition_features',cache)]:
    archive = working / (name + '.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as bundle:
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix != '.tmp' and '.rejected' not in path.name:
                bundle.write(path,path.relative_to(directory))
    display(FileLink(str(archive)))
print('Completed inference and failures are saved separately; no scores fabricated for incomplete phases.')
'''

RESULTS = '''import pandas as pd
tables = []
for phase in protocol['phases']:
    path = output / phase / 'metrics.json'
    if path.exists():
        report = json.loads(path.read_text())
        tables.extend(dict(phase=phase,method=m,**values) for m,values in report['methods'].items())
if tables:
    display(pd.DataFrame(tables))
else:
    print('No complete phase; inspect run.log and phase failure.json. Partial query artifacts are retained.')
if return_code:
    raise RuntimeError('At least one phase failed; download archives above and inspect failure logs.')
print('Attribute satisfaction is an uncalibrated head proxy; use evaluation_private/manual_review.csv for human review.')
'''


def build(destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    stage=destination/'transition_resources';stage.mkdir(exist_ok=True)
    sources=[]
    for directory in (ROOT/'model',ROOT/'third_party/open_clip',ROOT/'attribute_recognition',ROOT/'experiments/attribute_transition'):
        sources += [p for p in directory.rglob('*') if p.is_file() and p.name!='delivery_validation.json' and '__pycache__' not in p.parts and 'runs' not in p.parts
                    and p.suffix in ('.py','.json','.pt','.gz','.txt','.md')]
    sources += [ROOT/'experiments/pilot_study/scripts'/name for name in
        ('common.py','feature_cache.py','memberb_adapter.py','suite_runtime.py','suite_protocol.py','suite_evaluation.py','parse_attributes.py','sleeve_pilot.py')]
    sources += [ROOT/'experiments/pilot_study/configs/sleeve_suite_frozen.json',ROOT/'LICENSE']
    package=ROOT/'attribute_recognition';frozen=json.loads((package/'frozen_heads.json').read_text(encoding='utf-8'))
    for a,r in frozen['models'].items():
        if digest(package/r['file'])!=r['sha256']:raise ValueError('Head mismatch '+a)
    records=[]
    for p in sorted(set(sources)):
        relative=p.relative_to(ROOT);target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        records.append(dict(path=relative.as_posix(),sha256=digest(target),bytes=target.stat().st_size))
    for p in sorted((ROOT/'local_assets/fashion-iq').rglob('*.json')):
        relative=Path('annotations')/p.relative_to(ROOT/'local_assets/fashion-iq');target=stage/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        records.append(dict(path=relative.as_posix(),sha256=digest(target),bytes=target.stat().st_size))
    manifest=stage/'transition_resource_manifest.json'
    write_json(manifest,dict(files=records,no_images_or_encoder_bundled=True,
        annotations='official metadata bundled; target IDs used only by offline evaluation',
        protocol_sha256=json.loads((ROOT/'experiments/attribute_transition/protocol_frozen.json').read_text(encoding='utf-8'))['protocol_sha256']))
    with zipfile.ZipFile(destination/'transition_resources.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        # Archive only manifest-listed files, so rebuilt stages never add stale files.
        for r in records:archive.write(stage/r['path'],r['path'])
        archive.write(manifest,manifest.name)
    setup=SETUP.replace('sleeve_suite_resource_manifest','transition_resource_manifest').replace('sleeve_suite_resources','transition_resources').replace('sleeve-suite-code','attribute-transition-code').replace('__RESOURCE_MANIFEST_SHA__',digest(manifest))
    cells=[nbformat.v4.new_markdown_cell('''# 属性状态转移反馈与 IVS 自适应实验

这是尚未执行完整 GPU 实验的实验交付 Notebook。挂载随附 `transition_resources.zip`、已有 Context-I2W 检查点和 FashionIQ 三类别原图，启用 GPU 后 Run All。没有预填实验成绩。

A 原始；B 状态转移重排序；C SoFT-inspired 双向约束重排序（独立实现，非论文复现）；D IVS；E 去门控；F 去查询锚点；G 在可靠候选内置乱反馈。

冻结协议包含每类别 64 条均匀文本抽样（不按目标排名选择，保留解析失败），以及历史 32 / 独立 64 袖长样本。先运行各类 2 条真实查询功能检查；不根据检查结果调参。新多属性样本不宣称未暴露的独立确认集。'''),
        nbformat.v4.new_markdown_cell('## 1. 环境与资源包核验'),nbformat.v4.new_code_cell(setup),
        nbformat.v4.new_markdown_cell('## 2. 复用资产与冻结协议'),nbformat.v4.new_code_cell(ASSETS),
        nbformat.v4.new_markdown_cell('''## 3. 功能验证、正式实验和消融

冻结 CLIP、VTE、伪词映射和六属性头，仅选 W_R.weight_g / weight_v。单步梯度、参数与查询漂移约束、固定无标签回溯；每条查询及每个方法结束恢复参数。

B/C 只重排初始 Top100；D/E/F/G 在完整图库重新检索。缺证、跳过和回退查询保留在所有方法分母中。目标 ID 在阶段排名全部写出后才用于离线评价。

单查询结果增量保存，各阶段失败继续其他独立阶段。GPU 断电后可用相同代码、协议和 `--resume` 接续，禁止混入不同版本产物。'''),nbformat.v4.new_code_cell(RUN),
        nbformat.v4.new_markdown_cell('## 4. 下载实际结果、日志和复用缓存'),nbformat.v4.new_code_cell(EXPORT),
        nbformat.v4.new_markdown_cell('''## 5. 查看已完成阶段

Recall 为百分比；MRR@100 对 Top100 外目标计零。目标排名变化使用全图库精确排名。配对检验和 95% CI 按参考图聚类；同阶段全部预设比较 × 指标使用 Holm 校正，CI 未作多重校正。属性满足度是未经校准分类头的代理指标，不能代表识别准确率。'''),nbformat.v4.new_code_cell(RESULTS)]
    notebook=nbformat.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')))
    nbformat.validate(notebook)
    for cell in cells:
        if cell.cell_type=='code':compile(cell.source,'<transition-notebook>','exec')
    path=destination/'attribute_transition_kaggle.ipynb';nbformat.write(notebook,path)
    shutil.copy2(path,ROOT/'experiments/attribute_transition'/path.name)
    for name in ('README.md','METHOD.md','VALIDATION.md','SOURCES.md'):
        p=ROOT/'experiments/attribute_transition'/name
        if p.exists():shutil.copy2(p,destination/name)
    write_json(destination/'delivery_receipt.json',dict(notebook_sha256=digest(path),archive_sha256=digest(destination/'transition_resources.zip'),manifest_sha256=digest(manifest)))
    print(path,destination/'transition_resources.zip')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,default=ROOT/'delivery');a=p.parse_args();build(a.destination)
