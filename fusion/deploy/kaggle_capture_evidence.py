"""在已有Kaggle Dress分段旁采集实际模型及参考图哈希；不运行VLM。"""
from pathlib import Path
import argparse, json
from vlm_common import P, atomic, environment, identity, now, sha
from platform_common import kaggle_segment, query_identity
from model_hashes import scan

def capture(segment_path,model_dir,images_root,output):
    segment=kaggle_segment(segment_path); meta=segment['meta']; rows=segment['rows']; gen=meta['generation']
    needed={r['candidate'] for r in rows}; found={}
    for p in Path(images_root).rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.webp') and p.stem in needed:
            checksum=sha(p)
            if p.stem in found and found[p.stem]['sha256']!=checksum: raise ValueError('存在不同字节的同ID参考图: '+p.stem)
            found[p.stem]={'sha256':checksum,'bytes':p.stat().st_size}
    if set(found)!=needed: raise ValueError('Kaggle参考图不完整')
    fingerprint=scan(model_dir,declared_revision=gen['revision'],source='旧分段未记录来源；保留现场缓存路径证据')
    capsule={'format':'kaggle_cir_evidence_v1','created_utc':now(),'segment_sha256':segment['segment_sha256'],
             'generation':gen,'category':meta['category'],'start':meta['start'],'end':meta['end'],
             'query_identity_sha256':identity([query_identity(r) for r in rows]),'reference_images':found,
             'model_hashes':fingerprint,'capture_environment':environment(),
             'note':'采集环境只代表执行本工具时的环境。实际生成版本始终使用原分段generation字段；没有补写未知的历史运行信息。'}
    atomic(output,capsule); print('已采集实际模型与参考图哈希:',output,'查询:',len(rows))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--segment',required=True); p.add_argument('--model-dir',required=True); p.add_argument('--images-root',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); capture(a.segment,a.model_dir,a.images_root,a.output)

if __name__=='__main__': main()
