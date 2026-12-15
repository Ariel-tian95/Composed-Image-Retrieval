"""在本机网络后台取得官方原权重；校验完成后才能传至新机。"""
from pathlib import Path
import subprocess,sys,runpy,hashlib,json
ROOT=Path(__file__).resolve().parent
deps=ROOT/'download_tools'
subprocess.run([sys.executable,'-m','pip','install','--target',str(deps),'gdown'],check=True)
sys.path.insert(0,str(deps))
dest=ROOT/'official_download'
sys.argv=[str(ROOT/'download_context_checkpoint.py'),'--root',str(dest)]
print('开始下载官方原文件；未修改校验要求。',flush=True)
runpy.run_path(str(ROOT/'download_context_checkpoint.py'),run_name='__main__')
p=dest/'checkpoints/context_i2w/official_checkpoint.pt'
with p.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
assert p.stat().st_size==2532409369 and actual=='155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4'
(dest/'VERIFIED.json').write_text(json.dumps(dict(bytes=p.stat().st_size,sha256=actual),indent=2),encoding='utf-8')
print('官方权重大小和SHA256全部通过。',flush=True)
