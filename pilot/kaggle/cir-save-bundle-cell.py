# Cell 8：保存第一轮真实实验资源（在原会话执行，无需重新计算）
from pathlib import Path
import json, zipfile, subprocess, hashlib
WORK = Path('/kaggle/working/learned_attribute_reranker')
REPO = Path('/kaggle/working/Composed-Image-Retrieval')
BUNDLE = Path('/kaggle/working/cir-stage3-bundle-v1.zip')
config_file = WORK / 'config.json'
assert config_file.is_file(), '原会话资源不存在；请不要创建空包，改用02恢复'
cfg = json.loads(config_file.read_text())
cache = Path(cfg['cache_dir']); out = Path(cfg['training_output_dir'])
needed = [cache/'metadata.json', cache/'row_mapping.json', cache/'supervision_coverage.json', out/'best.pt', out/'last.pt', out/'evaluation.json', out/'training.jsonl', WORK/'prepared/conditional_contrast_supervision.json']
assert all(p.is_file() for p in needed), f'缺失资源：{[str(p) for p in needed if not p.is_file()]}'
assert all(list((cache/d).glob('part-*.pt')) for d in ('gallery','model_inputs','mapping','supervision')), '缓存分片缺失'
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip() == '34012855e65d40d4167daf78132c020fb04f8540', '代码版本与本轮不一致，请先核实'
meta=json.loads((cache/'metadata.json').read_text())
assert meta['split_query_counts']=={'train':500,'validation':100,'test':100}
paths={}
for folder in [cache,out,WORK/'prepared',WORK/'reference_images_sleeve_modify_v1']:
    for p in folder.rglob('*'):
        if p.is_file(): paths[p.relative_to(WORK).as_posix()]=p
for p in WORK.glob('*.json'):
    paths[p.name]=p
for p in WORK.glob('*.csv'):
    paths[p.name]=p
for p in (REPO/'experiments/learned_attribute_reranker').glob('*.py'):
    paths['source/'+p.relative_to(REPO).as_posix()]=p
vocab=Path(cfg['memberb']['vocabulary_path'])
paths['source/image_attribute_vocabulary.json']=vocab
assert sum(1 for p in (WORK/'reference_images_sleeve_modify_v1').glob('*.jpg'))==697, '原图数不符'
# 存储模式：避免压缩特征时重复消耗CPU；先写临时文件再原子替换。
tmp=BUNDLE.with_suffix('.zip.tmp')
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
    for name,p in sorted(paths.items()): z.write(p,name)
    z.writestr('bundle_provenance.json',json.dumps({'commit':'34012855e65d40d4167daf78132c020fb04f8540','files':len(paths),'query_counts':meta['split_query_counts']},ensure_ascii=False))
tmp.replace(BUNDLE)
with zipfile.ZipFile(BUNDLE) as z:
    assert z.testzip() is None, 'ZIP CRC校验失败'
print('已保存：',BUNDLE, '大小MiB：',round(BUNDLE.stat().st_size/2**20,2))
print('请将此ZIP下载到本地，或将含ZIP的Notebook输出保存并挂载至03；确认可访问后再停止旧会话。')
