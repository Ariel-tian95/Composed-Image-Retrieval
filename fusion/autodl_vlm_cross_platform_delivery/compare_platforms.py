"""只读比较Kaggle/AutoDL真实输出与来源证据，不改变任何真实版本信息。"""
from pathlib import Path
import argparse, json
from vlm_common import P, Store, atomic, identity, now, read, read_export, sha
from platform_common import GEN_KEYS, canonical_row, compare_rows, kaggle_segment, query_identity
from model_hashes import compare as compare_models

def main():
    p=argparse.ArgumentParser(); p.add_argument('--kaggle-segment',required=True)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--autodl-run'); g.add_argument('--autodl-export')
    p.add_argument('--kaggle-evidence'); p.add_argument('--autodl-model-hashes'); p.add_argument('--autodl-images')
    p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int,default=200); p.add_argument('--output',required=True)
    a=p.parse_args(); k=kaggle_segment(a.kaggle_segment)
    if k['meta']['category']!='dress' or (k['meta']['start'],k['meta']['end'])!=(0,200): raise ValueError('本工具默认要求原始Dress第一段[0,200)结果包')
    if not 0<=a.start<a.end<=200: raise ValueError('比较区间必须在Dress第一段内')
    if a.autodl_run:
        root=Path(a.autodl_run); run=read(root/'run.json'); rows=Store(root,run).all()
        if not a.autodl_images:
            candidate=root.parent.parent/'manifests/images.json'
            if candidate.exists(): a.autodl_images=str(candidate)
    else:
        package=read_export(a.autodl_export); run=package['payload']['run']; rows=package['payload']['records']
    rows=[canonical_row(r,r['category']) for r in rows]
    outputs=compare_rows(k['rows'],rows,'dress',a.start,a.end)
    kg=k['meta']['generation']; ag=run['generation']
    if not set(GEN_KEYS)<=kg.keys() or not set(GEN_KEYS)<=ag.keys(): raise ValueError('真实生成配置记录不完整，不能认定参数一致')
    all_keys=sorted(kg.keys()|ag.keys())
    differences={key:{'kaggle':kg.get(key),'autodl':ag.get(key)} for key in all_keys if kg.get(key)!=ag.get(key)}
    images_result={'status':'缺少平台参考图哈希证据，不能认定图片字节相同'}
    models_result={'status':'缺少平台模型哈希证据，不能仅凭相同模型名称认定权重相同'}
    if a.kaggle_evidence:
        evidence=read(a.kaggle_evidence)
        if evidence.get('format')!='kaggle_cir_evidence_v1' or evidence['segment_sha256']!=k['segment_sha256'] or evidence['generation']!=kg or evidence['query_identity_sha256']!=identity([query_identity(r) for r in k['rows']]): raise ValueError('Kaggle证据包不属于该真实分段')
        if a.autodl_model_hashes:
            hashes=read(a.autodl_model_hashes)
            if hashes.get('model_manifest_sha256')!=run['model_manifest_sha256'] or hashes['declared_revision']!=ag['revision']: raise ValueError('AutoDL模型哈希清单没有绑定该真实推理运行')
            models_result=compare_models(evidence['model_hashes'],hashes)
        if a.autodl_images:
            if sha(a.autodl_images)!=run['data_identity']['images_manifest_sha256']: raise ValueError('AutoDL参考图清单与真实推理运行身份不符')
            images=read(a.autodl_images); ids={r['candidate'] for r in k['rows'] if a.start<=r['index']<a.end}
            unequal=[i for i in sorted(ids) if i not in images or i not in evidence['reference_images'] or images[i]['sha256']!=evidence['reference_images'][i]['sha256']]
            images_result={'reference_ids':len(ids),'all_sha256_equal':not unequal,'different_or_missing_reference_ids':unequal}
    parameters_match=all(kg.get(key)==ag.get(key) for key in GEN_KEYS)
    report={'format':'cir_cross_platform_comparison_v1','created_utc':now(),'kaggle_segment_sha256':k['segment_sha256'],
            'autodl_run_identity':identity(run),'outputs':outputs,'generation_differences':differences,
            'generation_parameters_match':parameters_match,'strict_generation_signature_equal':kg==ag,
            'model_files':models_result,'reference_images':images_result,
            'tested_raw_outputs_identical':outputs['exact_raw_matches']==outputs['queries'],
            'controlled_inputs_verified':parameters_match and models_result.get('inference_files_equal') is True and images_result.get('all_sha256_equal') is True,
            'note':'即使实测输出相同，也不更改revision、torch或transformers版本，且不绕过原始known_generation检查；版本不同的分段不会由本工具混入融合缓存。'}
    atomic(a.output,report); print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
