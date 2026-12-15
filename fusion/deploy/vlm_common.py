"""无重型依赖的源码适配、原子化结果存储与导出校验。"""
from pathlib import Path
import ast, contextlib, hashlib, importlib.metadata as md, json, os, platform
import tempfile, time, zipfile

HERE = Path(__file__).resolve().parent
ORIGINAL_SHA = '44e2b8773e254a4196f96af7add8f1ea7632b6d04b531271c42857fb12ce13b6'
FORMAT = 'autodl_vlm_descriptions_v1'

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def identity(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def sync_dir(path):
    if os.name != 'posix': return
    fd=os.open(path,os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def atomic(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(obj,f,ensure_ascii=False,indent=2); f.flush(); os.fsync(f.fileno())
        os.replace(name,path); sync_dir(path.parent)
    finally:
        if os.path.exists(name): os.unlink(name)

def now(): return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())

def protocol():
    path=HERE/'original/run_staged.py'
    if sha(path)!=ORIGINAL_SHA: raise ValueError('原始run_staged.py校验失败，禁止继续')
    tree=ast.parse(path.read_text(encoding='utf-8'))
    names={'PROMPT','VLM_ID','EXPECTED','CATS','VERSION','TEAM_COMMIT','BLOCK'}
    nodes=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and all(isinstance(t,ast.Name) and t.id in names for t in node.targets):
            # BLOCK与VIS_BATCH、VERSION同一行，AST仍为独立Assign。
            nodes.append(node)
        if isinstance(node,ast.FunctionDef) and node.name in {'parse_json','describe'}: nodes.append(node)
    env={'json':json}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    for name in names | {'parse_json','describe'}:
        if name not in env: raise ValueError('原始源码缺少协议对象: '+name)
    return env

P=protocol()

def generation(model,env,batch_size):
    return {'model':P['VLM_ID'],'revision':model['revision'],
            'transformers_version':env['packages']['transformers'],'torch_version':env['packages']['torch'],
            'prompt_sha':hashlib.sha256(P['PROMPT'].encode()).hexdigest(),
            'precision':'float16','attention':'sdpa','min_pixels':4*28*28,'max_pixels':512*28*28,
            'max_new_tokens':192,'do_sample':False,'batch_size':batch_size}

def environment():
    packages={}
    for dist in md.distributions():
        name=dist.metadata.get('Name')
        if name: packages[name.lower().replace('_','-')]=dist.version
    return {'python':platform.python_version(),'platform':platform.platform(),'packages':packages}

def validate_query(row):
    if set(row) != {'category','index','candidate','captions'}: raise ValueError('推理输入包含协议以外字段，禁止目标信息进入推理')
    if row['category'] not in P['CATS'] or type(row['index']) is not int: raise ValueError('查询身份错误')
    if not 0<=row['index']<P['EXPECTED'][row['category']][0]: raise ValueError('查询编号越界')
    if not isinstance(row['candidate'],str) or len(row['captions'])!=2 or not all(isinstance(s,str) for s in row['captions']): raise ValueError('参考图或修改文本无效')

def validate_record(record,run,query=None):
    sig=record.get('record_sha256'); plain={k:v for k,v in record.items() if k!='record_sha256'}
    if sig!=identity(plain): raise ValueError('记录校验值不符')
    if record.get('run_identity')!=identity(run) or record.get('format')!=FORMAT: raise ValueError('模型、环境或生成配置不一致')
    q={k:record[k] for k in ('category','index','candidate','captions')}; validate_query(q)
    if query is not None and q!=query: raise ValueError('查询编号、参考图或修改文本不符')
    if record.get('status')!='complete' or not isinstance(record.get('raw'),str): raise ValueError('记录未完整生成')
    js=P['parse_json'](record['raw'])
    if record.get('json')!=js or record.get('parsed')!=(js is not None) or record.get('description')!=P['describe'](js,q['category']): raise ValueError('原始解析规则或description不一致')
    return record

class Store:
    def __init__(self,root,run):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True); self.run=run
        self.records=self.root/'records'; self.records.mkdir(exist_ok=True)
        self.backups=self.root/'backups'; self.backups.mkdir(exist_ok=True)
        manifest=self.root/'run.json'
        if manifest.exists():
            if read(manifest)!=run: raise ValueError('结果目录已属于其他模型、批大小或运行环境，请使用新的run-id')
        else: atomic(manifest,run)

    def path(self,cat,index): return self.records/cat/f'{index:05d}.json'

    def load(self,query):
        p=self.path(query['category'],query['index'])
        return validate_record(read(p),self.run,query) if p.exists() else None

    def save(self,query,raw,elapsed=None):
        validate_query(query)
        existing=self.load(query)
        if existing is not None:
            if existing['raw']!=raw: raise ValueError('禁止覆盖已经完成的不同输出')
            return existing
        js=P['parse_json'](raw)
        record={'format':FORMAT,'run_identity':identity(self.run),**query,'status':'complete',
                'raw':raw,'json':js,'parsed':js is not None,'description':P['describe'](js,query['category']),
                'saved_utc':now(),'batch_elapsed_seconds':elapsed}
        record['record_sha256']=identity(record)
        atomic(self.path(query['category'],query['index']),record)
        return record

    def all(self):
        records=[]
        for p in sorted(self.records.glob('*/*.json')):
            r=validate_record(read(p),self.run)
            if p!=self.path(r['category'],r['index']): raise ValueError('结果文件路径与查询身份不一致')
            records.append(r)
        return records

    def backup(self,force=False):
        records=self.all(); count=len(records)
        if not count or (not force and count%200): return None
        dest=self.backups/f'backup_{count:05d}.zip'
        if dest.exists():
            if read_export(dest)['manifest']['run']!=self.run: raise ValueError('备份身份冲突')
            return dest
        write_export(dest,self.run,records)
        return dest

    def repair_backups(self):
        # 即使进程在第200条原子提交之后、创建ZIP之前断电，也能补齐缺失的独立备份。
        records=self.all()
        for count in range(200,len(records)+1,200):
            dest=self.backups/f'backup_{count:05d}.zip'
            if dest.exists():
                if read_export(dest)['manifest']['run']!=self.run: raise ValueError('备份来自其他运行')
            else: write_export(dest,self.run,records[:count])

@contextlib.contextmanager
def exclusive(root):
    if os.name!='posix': raise RuntimeError('正式运行需要Linux文件锁')
    import fcntl
    path=Path(root)/'writer.lock'; path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('同一结果目录已有写入进程')
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)

def write_export(path,run,records):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    for record in records:
        validate_record(record,run)
        key=(record['category'],record['index'])
        if key in seen: raise ValueError('导出存在重复查询')
        seen.add(key)
    payload={'format':FORMAT,'run':run,'records':records}
    manifest={'format':FORMAT,'run':run,'records':len(records),'payload_sha256':identity(payload),'created_utc':now()}
    if path.exists():
        old=read_export(path)
        if old['payload']!=payload: raise ValueError('禁止覆盖其他导出包: '+str(path))
        return path
    tmp=path.with_name('.'+path.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr('descriptions.json',json.dumps(payload,ensure_ascii=False,indent=2))
    read_export(tmp)
    with tmp.open('r+b') as f: os.fsync(f.fileno())
    os.replace(tmp,path); sync_dir(path.parent)
    return path

def read_export(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None: raise ValueError('导出包CRC失败')
        manifest=json.loads(z.read('manifest.json')); payload=json.loads(z.read('descriptions.json'))
    if manifest['format']!=FORMAT or payload['format']!=FORMAT or manifest['run']!=payload['run'] or manifest['payload_sha256']!=identity(payload) or manifest['records']!=len(payload['records']): raise ValueError('导出包内容或身份校验失败')
    seen=set()
    for row in payload['records']:
        validate_record(row,payload['run']); key=(row['category'],row['index'])
        if key in seen: raise ValueError('导出包有重复查询')
        seen.add(key)
    return {'manifest':manifest,'payload':payload}
