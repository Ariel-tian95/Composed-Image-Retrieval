"""只读显示部署、下载字节、磁盘和已落盘推理进度。"""
from pathlib import Path
import json, subprocess
from vlm_common import now, read

root=Path('/root/autodl-fs/cir_project'); man=root/'manifests'
print('检查时间(UTC):',now())
for name in ('deployment_status.json','model_download_progress.json','prepare_verified.json'):
    p=man/name
    print(name+':',json.dumps(read(p),ensure_ascii=False) if p.exists() else '尚未生成')
plan=man/'model_download_plan.json'
if plan.exists():
    obj=read(plan); total=sum(f.get('size') or 0 for f in obj['files'])
    actual=sum(p.stat().st_size for p in Path('/root/autodl-tmp/models').rglob('*') if p.is_file() and '.sha256失败_' not in p.name)
    print('模型文件已传输字节/清单总字节:',actual,'/',total,'约',round(100*actual/total,2) if total else '?','%')
for p in sorted((root/'checkpoints').glob('*/progress.json')):
    print('推理进度:',p.parent.name,json.dumps(read(p),ensure_ascii=False))
for cmd in (['screen','-ls'],['df','-hT','/','/root/autodl-tmp','/root/autodl-fs']):
    subprocess.run(cmd,check=False)

