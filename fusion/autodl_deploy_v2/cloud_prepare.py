"""无卡云端准备；只下载与校验文件，不实例化完整模型。"""
from pathlib import Path
import argparse, ast, hashlib, importlib.metadata as md, json, os, platform
import re, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = Path(__file__).resolve().parent
PROJECT = Path('/root/autodl-fs/cir_project')
DATA = Path('/root/autodl-tmp/datasets')
MODELS = Path('/root/autodl-tmp/models')
MAN = PROJECT / 'manifests'

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def atomic(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    fd = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def stamp(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def command(args, timeout=60):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {'code': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}
    except Exception as e: return {'error': str(e)}

def mount_check():
    fs = Path('/root/autodl-fs')
    if not fs.exists() or not os.path.ismount(fs.resolve()):
        raise RuntimeError('文件存储未真实挂载。请在AutoDL控制台→文件存储初始化西北B区，检查账号设置中的挂载开关；必要时手动关机后以无卡模式开机。禁止mkdir冒充存储。')
    info = command(['findmnt', '-J', '-T', str(fs.resolve()), '-o', 'TARGET,SOURCE,FSTYPE,OPTIONS'])
    rows = json.loads(info['stdout'])['filesystems']
    m = rows[0]
    if not (m['fstype'].startswith(('fuse.', 'nfs', 'ceph')) or m['source'].startswith('AutoFS:')):
        raise RuntimeError('文件存储类型不是已确认的远程文件系统，请人工核验: ' + str(m))
    data = command(['findmnt', '-J', '-T', '/root/autodl-tmp'])
    if not os.path.ismount('/root/autodl-tmp'):
        raise RuntimeError('数据盘未挂载，拒绝下载大文件到系统盘')
    print('已确认真实持久化存储:', m, flush=True)
    return {'persistent': m, 'data': data, 'real_path': str(fs.resolve())}

def constants():
    tree = ast.parse((HERE/'original/run_staged.py').read_text(encoding='utf-8'))
    keep = {'TEAM_COMMIT','COMMIT','MIRROR','MIRROR_SHA','VLM_ID','EXPECTED','DRESS_FILES','OTHER_FILES','PROMPT','VERSION','BLOCK'}
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for dest in node.targets:
                if isinstance(dest, ast.Name) and dest.id in keep | {'RAW','BASE'}:
                    exec(compile(ast.Module(body=[node], type_ignores=[]), '<原始常量>', 'exec'), {}, env)
    return env

def versions():
    names = ['torch','torchvision','torchaudio','transformers','huggingface-hub','modelscope','Pillow','safetensors','tokenizers','accelerate','requests']
    out = {}
    for name in names:
        try: out[name] = md.version(name)
        except md.PackageNotFoundError: out[name] = None
    return out

def inspect():
    mount = mount_check()
    cmds = {
        'os': ['cat','/etc/os-release'], 'python': [sys.executable,'--version'],
        'pip': [sys.executable,'-m','pip','--version'], 'conda': ['conda','env','list'],
        'disk': ['df','-hT','/','/root/autodl-tmp','/root/autodl-fs'],
        'memory_host': ['free','-h'], 'cpu': ['lscpu'], 'gpu': ['nvidia-smi'],
        'cuda': ['nvcc','--version'], 'pip_check': [sys.executable,'-m','pip','check'],
        'crontab': ['crontab','-l'], 'at_queue': ['atq'],
        'systemd_timers': ['systemctl','list-timers','--all','--no-pager'],
        'processes': ['ps','-eo','pid,comm,args'],
    }
    info = {'time_utc': stamp(), 'mount': mount, 'versions': versions(), 'python': sys.version,
            'commands': {k: command(v,120 if k=='pip_check' else 30) for k,v in cmds.items()},
            'tools': {x: shutil.which(x) for x in ['git','wget','curl','tmux','screen','7z','ssh']}}
    for f in ['/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current','/run/systemd/shutdown/scheduled']:
        p=Path(f); info[f]=p.read_text() if p.exists() else None
    for label, url in {'huggingface':'https://huggingface.co','modelscope':'https://modelscope.cn','github':'https://github.com','github_raw':'https://raw.githubusercontent.com'}.items():
        info[label] = command(['curl','-I','-L','--max-time','15','-sS',url],20)
    # 只导入torch，不加载权重；可用性检查不会安装或修改CUDA。
    info['torch_runtime'] = command([sys.executable,'-c','import torch,json; print(json.dumps(dict(version=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.is_available())))'],60)
    cron_locations = [Path('/etc/crontab'), *Path('/etc/cron.d').glob('*')]
    info['shutdown_cron_matches'] = {str(p): [s for s in p.read_text(errors='replace').splitlines() if re.search(r'\b(shutdown|poweroff|halt|reboot)\b',s) and not s.lstrip().startswith('#')] for p in cron_locations if p.is_file()}
    atomic(MAN/'environment_latest.json',info)
    atomic(MAN/f'environment_{time.time_ns()}.json',info)
    print('环境检查已保存；cgroup资源限额:',info.get('/sys/fs/cgroup/cpu.max'),info.get('/sys/fs/cgroup/memory.max'),flush=True)
    print('已检查系统内定时关机。平台控制台设置无法通过容器内命令充分核验，需单独核实。',flush=True)

def dependencies():
    before = versions(); atomic(MAN/'dependencies_before.json',before)
    # 保留镜像torch，并通过约束禁止pip间接替换现有GPU运行库。
    protected = []
    for dist in md.distributions():
        name = dist.metadata.get('Name','')
        if name.lower() in {'torch','torchvision','torchaudio','triton'} or name.lower().startswith('nvidia-'):
            protected.append(f'{name}=={dist.version}')
    constraint = MAN/'protected_constraints.txt'
    constraint.write_text('\n'.join(protected)+'\n',encoding='utf-8')
    req = ['transformers==4.51.3','huggingface-hub==0.30.2','accelerate==1.6.0','Pillow>=10.0,<12','requests>=2.31,<3','safetensors>=0.4.5,<1']
    # 原Kaggle有生成记录时需匹配其真实版本。这里建立独立AutoDL实验环境，不能伪造已有记录。
    for attempt in range(4):
        r = subprocess.run([sys.executable,'-m','pip','install','--prefer-binary','-c',str(constraint),*req])
        if r.returncode==0: break
        if attempt==3: raise RuntimeError('依赖安装失败')
        time.sleep(10)
    after=versions()
    for k in ('torch','torchvision','torchaudio'):
        if before[k]!=after[k]: raise RuntimeError('镜像运行库被改变: '+k)
    subprocess.run([sys.executable,'-c','from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration; from PIL import Image; print("模型类及图像依赖导入成功，未加载权重")'],check=True)
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    atomic(MAN/'dependencies_after.json',after)
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (MAN/'pip_freeze.txt').write_text(freeze,encoding='utf-8')
    print('必要依赖已准备，PyTorch和CUDA保持镜像原样',flush=True)

def get_json(url):
    req = urllib.request.Request(url, headers={'User-Agent':'cir-reproducible-deployment/1'})
    with urllib.request.urlopen(req, timeout=25) as response: return json.load(response)

def modelscope_commit(model_id):
    evidence=command(['git','ls-remote',f'https://www.modelscope.cn/{model_id}.git','HEAD'],30)
    commit=evidence.get('stdout','').split()
    if evidence.get('code')!=0 or not commit or not re.fullmatch('[0-9a-f]{40}',commit[0]):
        raise RuntimeError('无法核实ModelScope仓库真实Git commit，停止而不是编造revision')
    return commit[0],evidence

def download(url, dest, expected=None, size=None):
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file() and (not expected or sha(dest)==expected) and (size is None or dest.stat().st_size==size): return
    if dest.exists(): raise RuntimeError('已存在文件校验失败，保留原文件并停止: '+str(dest))
    part=dest.with_name(dest.name+'.part')
    for attempt in range(6):
        print('下载:',dest.name,'重试:',attempt,'已有字节:',part.stat().st_size if part.exists() else 0,flush=True)
        args=['curl','--fail','--location','--connect-timeout','20','--max-time','7200','--speed-limit','1024','--speed-time','180','--retry','3','--retry-delay','5','--continue-at','-','--output',str(part),url]
        r=subprocess.run(args)
        if r.returncode==0:
            if expected and sha(part)!=expected:
                # 不删除失败文件，避免不断追加到损坏文件。
                part.rename(part.with_name(part.name+f'.sha256失败_{time.time_ns()}'))
                print('校验失败，已保留损坏副本，重新下载',flush=True)
            elif size is not None and part.stat().st_size!=size:
                print('文件大小不匹配，保留断点重试',flush=True)
            else:
                with part.open('rb') as f: os.fsync(f.fileno())
                os.replace(part,dest); return
        time.sleep(10)
    raise RuntimeError('下载重试次数耗尽，保留断点: '+str(dest))

def data():
    c=constants(); DATA.mkdir(parents=True,exist_ok=True)
    raw=DATA/'metadata'; raw.mkdir(exist_ok=True)
    query_rows={}; sources=[]
    for cat, expected in c['EXPECTED'].items():
        if cat=='dress':
            rel, blob=c['DRESS_FILES']['cap.dress.val.json']
        else: rel,blob=f'data/diagnostics/raw/cap.{cat}.val.json',c['OTHER_FILES'][cat][0]
        p=raw/f'cap.{cat}.val.json'
        download(c['RAW']+rel,p)
        content=p.read_bytes()
        actual=hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()
        if actual!=blob: raise RuntimeError('查询Git blob与原Kaggle脚本不一致: '+cat)
        caps=json.loads(content)
        if len(caps)!=expected[0]: raise RuntimeError('查询数量不符: '+cat)
        rows=[]
        for i,r in enumerate(caps):
            if len(r['captions'])!=2 or not all(isinstance(x,str) for x in r['captions']): raise ValueError('修改文本格式错误')
            rows.append({'category':cat,'index':i,'candidate':str(r['candidate']),'captions':list(r['captions'])})
        query_rows[cat]=rows
        sources.append({'category':cat,'url':c['RAW']+rel,'git_blob_sha1':actual,'sha256':sha(p),'queries':len(rows)})
    # 推理文件不包含target；原始元数据仅用于来源核验，不传给VLM。
    atomic(MAN/'queries.json',query_rows)
    archive=DATA/'fashion-iq.7z'
    source=c['MIRROR']
    probe=command(['curl','-I','-L','-sS','--max-time','12','--output','/dev/null',source],15)
    if probe.get('code')!=0:
        source=source.replace('https://huggingface.co/','https://hf-mirror.com/')
        print('HF官方数据入口不可达，使用同一WISER仓库的传输镜像；仍强制原源码SHA256，不接受其他数据集',flush=True)
    download(source,archive,c['MIRROR_SHA'])
    raw_images=DATA/'fashioniq_raw'; raw_images.mkdir(exist_ok=True)
    outer=raw_images/'.outer_done'
    if not outer.exists():
        subprocess.run(['7z','x',str(archive),'-o'+str(raw_images),'-y'],check=True)
        outer.touch()
    # 外层经源码固定SHA256验证；嵌套归档仍检查路径。
    for p in list(raw_images.rglob('*')):
        if not p.is_file() or not p.name.lower().endswith(('.tar.gz','.tgz','.tar','.zip')): continue
        dest=p.parent/(p.name+'__extracted'); marker=dest/'.done'
        if marker.exists(): continue
        dest.mkdir(exist_ok=True)
        if p.suffix=='.zip':
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    if Path(name).is_absolute() or '..' in Path(name).parts: raise ValueError('归档路径越界')
                z.extractall(dest)
        else:
            with tarfile.open(p) as z: z.extractall(dest,filter='data')
        marker.touch()
    needed={r['candidate'] for rows in query_rows.values() for r in rows}
    found={}
    for p in raw_images.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.webp') and p.stem in needed:
            found.setdefault(p.stem,p)
    if needed-found.keys(): raise RuntimeError(f'缺少参考图: {len(needed-found.keys())}')
    from PIL import Image
    images={}
    for i,(image_id,p) in enumerate(sorted(found.items()),1):
        with Image.open(p) as im: im.verify()
        images[image_id]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
        if i%200==0: print('已校验参考图:',i,'/',len(found),flush=True)
    atomic(MAN/'images.json',images)
    atomic(MAN/'data.json',{'time_utc':stamp(),'archive':str(archive),'archive_sha256':sha(archive),'source':c['MIRROR'],'transport_source':source,'queries_sha256':sha(MAN/'queries.json'),'images_manifest_sha256':sha(MAN/'images.json'),'metadata':sources,'counts':{k:len(v) for k,v in query_rows.items()},'reference_images':len(found)})
    print('数据准备完成，共6016条查询，顺序与两条修改文本均经原Git blob校验',flush=True)

def model():
    from huggingface_hub import HfApi
    c=constants(); MODELS.mkdir(parents=True,exist_ok=True)
    existing=MAN/'model.json'
    if existing.exists():
        m=json.loads(existing.read_text())
        if m.get('complete') and all(sha(Path(m['path'])/f['name'])==f['sha256'] for f in m['files']):
            print('已存在完整模型，复用原清单与文件，不改变版本身份',flush=True); return
    # 首选HF官方API固定真实commit。元数据不可达时采用ModelScope官方文件API；两者版本命名不互相冒充。
    plan_path=MAN/'model_download_plan.json'
    if plan_path.exists(): plan=json.loads(plan_path.read_text())
    else:
        try:
            info=HfApi().model_info(c['VLM_ID'],files_metadata=True,timeout=25)
            rev=info.sha
            if not re.fullmatch('[0-9a-f]{40}',rev or ''): raise ValueError('HF未提供真实commit')
            files=[]
            for s in info.siblings:
                if not s.rfilename.endswith(('.json','.safetensors','.txt','.model','.jinja')): continue
                checksum=s.lfs.sha256 if s.lfs else None
                files.append({'name':s.rfilename,'size':s.size,'expected_sha256':checksum,'url':f'https://huggingface.co/{c["VLM_ID"]}/resolve/{rev}/{s.rfilename}'})
            plan={'model':c['VLM_ID'],'source':'huggingface','revision':rev,'files':files,'resolved_utc':stamp()}
        except Exception as e:
            print('HF元数据不可用，尝试ModelScope官方源:',type(e).__name__,flush=True)
            from urllib.parse import quote
            actual_commit,git_evidence=modelscope_commit(c['VLM_ID'])
            base=f'https://modelscope.cn/api/v1/models/{c["VLM_ID"]}/repo/files?Revision={actual_commit}&Recursive=true'
            response=get_json(base)
            payload=response.get('Data',{})
            rows=payload.get('Files',[])
            files=[]
            for s in rows:
                name=s.get('Path') or s.get('Name','')
                if not name.endswith(('.json','.safetensors','.txt','.model','.jinja')): continue
                checksum=s.get('Sha256')
                rev=s.get('Revision')
                if not checksum or not rev: raise RuntimeError('ModelScope文件缺少真实Revision/SHA256，停止而不是伪造')
                files.append({'name':name,'size':s.get('Size'),'expected_sha256':checksum,'file_revision':rev,'url':f'https://modelscope.cn/api/v1/models/{c["VLM_ID"]}/repo?Revision={quote(rev)}&FilePath={quote(name)}'})
            if not any(x['name'].endswith('.safetensors') for x in files): raise RuntimeError('ModelScope没有返回权重文件列表')
            plan={'model':c['VLM_ID'],'source':'modelscope','revision':actual_commit,'revision_kind':'ModelScope仓库真实Git commit；不冒充HF commit','git_evidence':git_evidence,'files':files,'resolved_utc':stamp(),'api_response':response}
        atomic(plan_path,plan)
    revision=plan['revision']; dest=MODELS/('Qwen2.5-VL-3B-Instruct_'+hashlib.sha256(revision.encode()).hexdigest()[:12]); dest.mkdir(exist_ok=True)
    records=[]
    for f in plan['files']:
        name=f['name']; rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts: raise ValueError('模型文件路径越界')
        p=dest/rel
        download(f['url'],p,f.get('expected_sha256'),f.get('size'))
        records.append({**f,'sha256':sha(p),'bytes':p.stat().st_size})
        atomic(MAN/'model_download_progress.json',{'time_utc':stamp(),'completed':len(records),'total':len(plan['files']),'last_file':name,'revision':revision})
    atomic(MAN/'model.json',{**plan,'path':str(dest),'files':records,'complete':True,'time_utc':stamp()})
    print('模型文件已下载并校验，未加载模型；真实版本:',revision,flush=True)

def verify():
    mount_check()
    m=json.loads((MAN/'model.json').read_text())
    for f in m['files']:
        if sha(Path(m['path'])/f['name'])!=f['sha256']: raise RuntimeError('模型校验失败: '+f['name'])
    if m['source']=='modelscope' and not re.fullmatch('[0-9a-f]{40}',m.get('revision','')):
        # 兼容首轮已开始的逐文件下载：用真实仓库commit核验全部文件后绑定真实revision。
        # 内容指纹不是远程版本号，单独存档，绝不拿它绕过原脚本检查。
        commit,evidence=modelscope_commit(m['model'])
        response=get_json(f'https://modelscope.cn/api/v1/models/{m["model"]}/repo/files?Revision={commit}&Recursive=true')
        listed={f['Path']:f for f in response['Data']['Files'] if f.get('Type')=='blob'}
        for f in m['files']:
            remote=listed.get(f['name'])
            if not remote or remote.get('Sha256')!=f['sha256'] or remote.get('Size')!=f['bytes']:
                raise RuntimeError('正在下载的逐文件集合与当前真实commit不一致，请保留全部文件人工核验')
        atomic(MAN/'model_file_set_initial.json',m)
        m['content_manifest_identity']=m['revision']; m['revision']=commit
        m['revision_kind']='ModelScope仓库真实Git commit，经固定commit文件清单逐项SHA256核验；不冒充HF commit'
        m['revision_evidence']={'git':evidence,'api_response':response,'verified_utc':stamp()}
        atomic(MAN/'model.json',m)
    index=Path(m['path'])/'model.safetensors.index.json'
    if index.exists():
        names=set(json.loads(index.read_text())['weight_map'].values())
        if not names <= {f['name'] for f in m['files']}: raise RuntimeError('缺少模型分片')
    d=json.loads((MAN/'data.json').read_text())
    if d['archive_sha256']!=constants()['MIRROR_SHA']: raise RuntimeError('数据来源校验不一致')
    if sha(MAN/'queries.json')!=d['queries_sha256'] or sha(MAN/'images.json')!=d['images_manifest_sha256']: raise RuntimeError('数据清单被改变')
    # 只加载配置和处理器，验证Python 3.12实际兼容性；绝不构造模型权重对象。
    from transformers import AutoConfig, AutoProcessor
    from PIL import Image
    cfg=AutoConfig.from_pretrained(m['path'],local_files_only=True)
    if cfg.model_type!='qwen2_5_vl': raise RuntimeError('下载内容不是原指定Qwen2.5-VL模型')
    proc=AutoProcessor.from_pretrained(m['path'],min_pixels=4*28*28,max_pixels=512*28*28,local_files_only=True)
    proc.tokenizer.padding_side='left'
    image=Image.new('RGB',(64,64),'white')
    msg=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':constants()['PROMPT']+'\n\nModification instruction: 合成处理器兼容性测试，不计入实验'}]}]
    text=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    batch=proc(text=[text],images=[image],padding=True,return_tensors='pt')
    atomic(MAN/'processor_smoke.json',{'time_utc':stamp(),'model_type':cfg.model_type,'tensor_shapes':{k:list(v.shape) for k,v in batch.items()},'note':'仅加载配置和处理器，合成图像验证输入格式；未实例化模型、未生成描述'})
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    atomic(MAN/'prepare_verified.json',{'time_utc':stamp(),'model_manifest_sha256':sha(MAN/'model.json'),'data_manifest_sha256':sha(MAN/'data.json'),'status':'无卡准备完成，GPU推理未验证'})

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['mount-check','inspect','dependencies','data','model','verify','status']); parser.add_argument('stage',nargs='?'); parser.add_argument('message',nargs='?',default=''); a=parser.parse_args()
    if a.action=='status':
        obj={'stage':a.stage,'message':a.message,'time_utc':stamp(),'pid':os.getppid()}
        atomic(MAN/'deployment_status.json',obj)
        with (PROJECT/'logs/deployment_events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(obj,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
        print(obj,flush=True)
    else: globals()[a.action.replace('-','_')]()

if __name__=='__main__': main()
