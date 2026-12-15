"""新机独立恢复与串行实测；保留原机所有清单，不更换CUDA/PyTorch。"""
from pathlib import Path
import concurrent.futures as cf, json, os, shutil, subprocess, sys, time
BASE=Path('/root/autodl-fs/cir_project')
ROOT=BASE/'instances/rtx6000d'
sys.path.insert(0,str(ROOT/'code'))
import cloud_prepare as cp
from vlm_common import atomic,read,sha,now
cp.PROJECT=ROOT; cp.MAN=ROOT/'manifests'
ROOT.mkdir(parents=True,exist_ok=True)
for name in ['manifests','results','logs','checkpoints']: (ROOT/name).mkdir(exist_ok=True)
def status(stage): atomic(ROOT/'manifests/migration_status.json',dict(stage=stage,time_utc=now(),hourly_rate_cny=6.46))
def main():
    cp.mount_check()
    import torch
    assert torch.__version__.startswith('2.8.') and torch.version.cuda=='12.8'
    assert torch.cuda.is_available()
    atomic(ROOT/'manifests/gpu.json',dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),memory=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,cuda=torch.version.cuda,time_utc=now()))
    status('恢复依赖，保留Blackwell环境')
    if not shutil.which('7z'):
        subprocess.run(['apt-get','update'],check=True)
        subprocess.run(['apt-get','install','-y','--no-install-recommends','p7zip-full'],check=True)
    cp.dependencies()
    original=read(BASE/'manifests/model.json')
    def restore_model():
        dest=Path(original['path']); dest.mkdir(parents=True,exist_ok=True)
        def one(f): cp.download(f['url'],dest/f['name'],f['sha256'],f['bytes'])
        with cf.ThreadPoolExecutor(max_workers=3) as pool: list(pool.map(one,original['files']))
        for f in original['files']: assert sha(dest/f['name'])==f['sha256']
        atomic(cp.MAN/'model.json',original)
    status('恢复模型与数据，使用原实际revision和SHA256')
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(restore_model),pool.submit(cp.data)]
        for j in jobs: j.result()
    cp.verify()
    status('真实GPU串行测速')
    begin=time.monotonic(); runs=[]
    for bs in [1,4,8,16]:
        rid=f'bench6000_b{bs}'; t=time.monotonic()
        cmd=[sys.executable,'-u','infer_vlm.py','--project',str(ROOT),'--category','dress','--start','0','--end','32','--batch-size',str(bs),'--run-id',rid]
        with (ROOT/'logs'/f'{rid}.log').open('a') as log:
            result=subprocess.run(cmd,cwd=ROOT/'code',stdout=log,stderr=subprocess.STDOUT)
        runs.append(dict(batch_size=bs,exit_code=result.returncode,wall_seconds=time.monotonic()-t,run=str(ROOT/'checkpoints'/rid)))
        atomic(ROOT/'results/benchmark_progress.json',dict(runs=runs,elapsed_seconds=time.monotonic()-begin,estimated_cost_cny=(time.monotonic()-begin)*6.46/3600))
    status('测速已完成，等待结果审阅；不混用不同环境输出')
if __name__=='__main__':
    try: main()
    except BaseException as e:
        atomic(ROOT/'manifests/migration_error.json',dict(error=repr(e),time_utc=now())); raise
