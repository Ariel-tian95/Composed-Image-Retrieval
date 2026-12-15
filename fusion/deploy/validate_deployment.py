"""在真实文件存储校验写入与无卡保护，不加载完整模型。"""
from pathlib import Path
import json, os, subprocess, sys, time
from vlm_common import P, Store, atomic, identity, now, read, read_export, sha
from cloud_prepare import mount_check

def main():
    mount=mount_check(); project=Path('/root/autodl-fs/cir_project'); code=Path(__file__).parent
    evidence={'time_utc':now(),'mount':mount,'checks':{}}
    checks=evidence['checks']
    for f in ('deploy_background.sh','start_inference.sh','benchmark_batches.sh','start_toptee.sh','start_dress_comparison.sh'):
        r=subprocess.run(['bash','-n',str(code/f)],capture_output=True,text=True)
        checks['shell_'+f]={'passed':r.returncode==0,'stderr':r.stderr}
    unit=subprocess.run([sys.executable,'-m','unittest','test_recovery','test_platform_tools','-v'],cwd=code,capture_output=True,text=True)
    (project/'logs/recovery_tests_cloud_latest.log').write_text('以下为合成数据安全测试，不是真实VLM结果。\n'+unit.stdout+unit.stderr,encoding='utf-8')
    checks['recovery_tests']={'passed':unit.returncode==0,'log':str(project/'logs/recovery_tests_cloud_latest.log')}
    # 在真正的fuse文件存储上执行fsync、原子提交、重开读取、ZIP校验。
    run={'test_only':'真实持久化存储上的合成I/O测试，不是真实推理','source_sha256':sha(code/'original/run_staged.py')}
    root=project/'results'/f'deployment_selftest_{time.time_ns()}'
    store=Store(root,run)
    query={'category':'dress','index':0,'candidate':'SYNTHETIC_IO_REFERENCE','captions':['合成I/O测试一','合成I/O测试二']}
    record=store.save(query,'合成测试输出，不计入实验 {"color":["red"]}')
    resumed=Store(root,run)
    if resumed.load(query)!=record: raise RuntimeError('文件存储重开读取失败')
    backup=resumed.backup(force=True)
    if read_export(backup)['payload']['records']!=[record]: raise RuntimeError('文件存储备份校验失败')
    checks['persistent_atomic_io']={'passed':True,'synthetic_artifact':str(root)}
    # 在GPU不可用时验证入口拒绝模型加载；如以后处于GPU模式，绝不意外启动推理。
    import torch
    if not torch.cuda.is_available():
        guard=subprocess.run([sys.executable,str(code/'infer_vlm.py'),'--category','dress','--end','1','--run-id','SHOULD_NOT_BE_CREATED'],cwd=code,capture_output=True,text=True)
        msg=guard.stdout+guard.stderr
        log=project/'logs/no_gpu_guard.log'; log.write_text('预期结果：在加载模型前明确拒绝无GPU推理。\n'+msg,encoding='utf-8')
        checks['no_gpu_guard']={'passed':guard.returncode!=0 and '已拒绝加载模型' in msg and not (project/'checkpoints/SHOULD_NOT_BE_CREATED').exists(),'log':str(log)}
    else: checks['no_gpu_guard']={'passed':False,'note':'当前有GPU，为避免未经授权的真实推理，没有运行无卡保护实测'}
    manifest=read(code/'local_source_manifest.json')
    changed=[p for p,h in manifest.items() if sha(code/p)!=h]
    checks['uploaded_source_hashes']={'passed':not changed,'changed':changed}
    evidence['passed']=all(c['passed'] for c in checks.values())
    atomic(project/'manifests/code_validation.json',evidence)
    print(json.dumps(evidence,ensure_ascii=False,indent=2),flush=True)
    if not evidence['passed']: raise RuntimeError('部署代码验证未通过')

if __name__=='__main__': main()
