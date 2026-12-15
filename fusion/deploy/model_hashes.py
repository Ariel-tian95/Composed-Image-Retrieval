"""流式核验真实模型文件；保留源仓库版本，不转换或伪装revision。"""
from pathlib import Path
import argparse, fnmatch, json, re
from vlm_common import P, atomic, identity, now, read, sha

PATTERNS=('*.json','*.safetensors','*.txt','*.model','*.jinja')
# 此文件仅为ModelScope框架描述，原始推理调用的是Transformers的Qwen类。
AUXILIARY={'configuration.json'}

def scan(root,provenance=None,declared_revision=None,source=None):
    root=Path(root).absolute()
    if not root.is_dir(): raise ValueError('模型目录不存在')
    files=[]
    for path in sorted(root.rglob('*')):
        if path.is_file() and '.cache' not in path.relative_to(root).parts and any(fnmatch.fnmatch(path.name,p) for p in PATTERNS):
            files.append({'name':path.relative_to(root).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)})
    names={f['name'] for f in files}
    if 'config.json' not in names or not any(n.endswith('.safetensors') for n in names): raise ValueError('缺少模型配置或权重')
    index=root/'model.safetensors.index.json'
    if index.exists() and not set(read(index)['weight_map'].values())<=names: raise ValueError('模型权重分片不完整')
    evidence={'kind':'现场逐文件SHA256；尚未核实仓库版本'}
    manifest_sha=None
    if provenance:
        meta=read(provenance)
        if meta.get('model')!=P['VLM_ID'] or not meta.get('complete'): raise ValueError('模型来源清单不完整')
        expected={f['name']:(f['bytes'],f['sha256']) for f in meta['files']}
        actual={f['name']:(f['bytes'],f['sha256']) for f in files}
        if expected!=actual: raise ValueError('现场模型文件与来源清单不一致')
        if declared_revision is not None and declared_revision!=meta['revision']: raise ValueError('声明版本与真实清单不一致')
        declared_revision=meta['revision']; source=meta['source']; manifest_sha=sha(provenance)
        evidence={'kind':'来源清单全部文件SHA256核验通过','manifest_sha256':manifest_sha,'revision_kind':meta.get('revision_kind')}
    elif declared_revision:
        # Kaggle旧分段中的真实generation字段直接保留；不根据文件哈希编造版本。
        matches=root.name==declared_revision and root.parent.name=='snapshots'
        evidence={'kind':'分段generation原样声明；同时核查实际缓存路径','snapshot_path_matches_declared_revision':matches}
    full=identity(files); operational=[f for f in files if f['name'] not in AUXILIARY]
    return {'format':'cir_model_file_hashes_v1','model':P['VLM_ID'],'source':source,
            'declared_revision':declared_revision,'revision_evidence':evidence,'model_manifest_sha256':manifest_sha,
            'root_observed':str(root),'created_utc':now(),'files':files,'all_files_sha256':full,
            'inference_files_sha256':identity(operational),
            'excluded_auxiliary_files':sorted(names&AUXILIARY),
            'exclusion_reason':'configuration.json为ModelScope框架元信息；未传给原Transformers推理接口'}

def validate(fingerprint):
    if fingerprint.get('format')!='cir_model_file_hashes_v1' or fingerprint.get('model')!=P['VLM_ID']: raise ValueError('模型哈希包类型错误')
    files=fingerprint['files']; names=[f['name'] for f in files]
    if len(set(names))!=len(names): raise ValueError('模型哈希包包含重复文件')
    if files!=sorted(files,key=lambda f:f['name']): raise ValueError('模型文件清单顺序无效')
    if any(not re.fullmatch('[0-9a-f]{64}',f['sha256']) or type(f['bytes']) is not int or f['bytes']<=0 for f in files): raise ValueError('模型文件哈希格式错误')
    if fingerprint['all_files_sha256']!=identity(files) or fingerprint['inference_files_sha256']!=identity([f for f in files if f['name'] not in AUXILIARY]): raise ValueError('模型哈希包内容校验失败')
    return fingerprint

def compare(left,right):
    validate(left); validate(right)
    a={f['name']:f for f in left['files']}; b={f['name']:f for f in right['files']}
    different=[n for n in sorted(a.keys()|b.keys()) if a.get(n)!=b.get(n)]
    critical=[n for n in different if n not in AUXILIARY]
    return {'all_files_equal':not different,'inference_files_equal':not critical,'different_files':different,
            'inference_differences':critical,'left_source':left['source'],'right_source':right['source'],
            'left_declared_revision':left['declared_revision'],'right_declared_revision':right['declared_revision'],
            'revision_strings_equal':left['declared_revision']==right['declared_revision'],
            'note':'文件相同不改变仓库真实版本标识，也不豁免原始分段generation的一致性检查'}

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('scan'); s.add_argument('--model-dir'); s.add_argument('--manifest'); s.add_argument('--revision'); s.add_argument('--source'); s.add_argument('--output',required=True); s.add_argument('--sha256sums')
    c=sub.add_parser('compare'); c.add_argument('--left',required=True); c.add_argument('--right',required=True); c.add_argument('--output',required=True)
    a=p.parse_args()
    if a.action=='scan':
        root=a.model_dir or (read(a.manifest)['path'] if a.manifest else None)
        if not root: raise ValueError('需要--model-dir或--manifest')
        result=scan(root,a.manifest,a.revision,a.source)
        if a.sha256sums:
            dest=Path(a.sha256sums); dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(''.join(f'{f["sha256"]}  {f["name"]}\n' for f in result['files']),encoding='utf-8',newline='\n')
    else: result=compare(read(a.left),read(a.right))
    atomic(a.output,result); print(json.dumps(result if a.action=='compare' else {k:v for k,v in result.items() if k!='files'},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
