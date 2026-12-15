"""从真实Kaggle视觉元数据与云端顺序核对Dress测试段，不将target带入输入。"""
from pathlib import Path
import argparse, hashlib, json
from vlm_common import P, ORIGINAL_SHA, atomic, identity, now, read, sha

def main():
    p=argparse.ArgumentParser(); p.add_argument('--visual-meta',required=True); p.add_argument('--queries',required=True); p.add_argument('--images',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); visual=read(a.visual_meta); queries=read(a.queries); images=read(a.images)
    if visual['version']!=P['VERSION'] or visual['category']!='dress' or visual['team_commit']!=P['TEAM_COMMIT']: raise ValueError('视觉包不是原始Dress实验')
    expected=queries['dress']
    if len(visual['caps'])!=2017 or len(expected)!=2017: raise ValueError('Dress查询数量不符')
    for i,(left,right) in enumerate(zip(visual['caps'],expected)):
        query={'category':'dress','index':i,'candidate':left['candidate'],'captions':left['captions']}
        if query!=right: raise ValueError('Kaggle与AutoDL查询编号或输入不一致: '+str(i))
    first=expected[:200]
    plan={'format':'cir_dress_first_segment_plan_v1','created_utc':now(),'source_sha256':ORIGINAL_SHA,
          'visual_meta_sha256':sha(a.visual_meta),'queries_manifest_sha256':sha(a.queries),'images_manifest_sha256':sha(a.images),
          'all_2017_dress_queries_aligned':True,'category':'dress','start':0,'end':200,'query_identity_sha256':identity(first),
          'queries':[{**q,'reference_sha256':images[q['candidate']]['sha256']} for q in first],
          'generation_parameters':{'model':P['VLM_ID'],'prompt_sha':hashlib.sha256(P['PROMPT'].encode()).hexdigest(),
              'precision':'float16','attention':'sdpa','min_pixels':4*28*28,'max_pixels':512*28*28,'max_new_tokens':192,'do_sample':False,'batch_size':1,'use_cache':True},
          'batch_benchmark_subset':{'category':'dress','start':0,'end':32,'batch_sizes':[1,2,4,8]},
          'kaggle_vlm_output_status':'指定归档中尚未找到第一段VLM输出；本清单仅证明查询输入已对齐，不代表输出已比较'}
    atomic(a.output,plan); print('全部2017条Dress输入已对齐；已固定[0,200)跨平台段与[0,32)批大小测试子集:',a.output)

if __name__=='__main__': main()
