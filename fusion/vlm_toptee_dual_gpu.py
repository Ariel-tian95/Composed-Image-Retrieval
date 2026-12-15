# -*- coding: utf-8 -*-
import os, sys, json, time, hashlib, subprocess, urllib.request, shutil, io
from pathlib import Path

CATEGORY, START, LIMIT = 'toptee', 0, 1961
RESUME_FROM = None  # 跨会话恢复时填已挂载的旧输出目录（含 manifest.json 和 checkpoints）
MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
PARQ = 'royokong/fashioniq_val_imgs'
WORK = Path('/kaggle/working')
OUT = WORK / f'vlm_{CATEGORY}_{START}_{START+LIMIT}'
CK = OUT / 'checkpoints'
PROMPT = '''You are shown a REFERENCE garment photo and a short modification instruction.

Think silently:
1) Note the reference's visible attributes.
2) Apply the instruction to imagine the TARGET garment.
3) Report the TARGET's attributes.

Output ONLY a JSON object. No markdown, no explanation, no text before or after.

Schema (use exactly these keys):
{"color": [..], "sleeve": "...", "neckline": "...", "silhouette": "...", "length": "...", "details": [..]}

Hard rules:
- Describe what is VISIBLE. The instruction only tells you WHAT CHANGED.
- NEVER copy the instruction's words into a field. If the instruction says "shorter",
  report the resulting value such as "short sleeve", not the word "shorter".
- color: at most 3 dominant colors. details: at most 4 short phrases.
- If a field cannot be determined, use "" for strings and [] for lists. Never guess.
- Every phrase must be at most 5 words.

Worked example:
Instruction: "is red with long sleeves"
Output: {"color": ["red"], "sleeve": "long sleeve", "neckline": "round neck", "silhouette": "A-line", "length": "knee length", "details": ["belted waist"]}

Instruction: "{inst}"
Output:'''

def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def parse(txt):
    i, j = txt.find('{'), txt.rfind('}')
    if i < 0 or j < i: return None
    try: raw = json.loads(txt[i:j+1])
    except Exception: return None
    if not isinstance(raw, dict): return None
    out = {}
    for k in ('color', 'sleeve', 'neckline', 'silhouette', 'length', 'details'):
        v = raw.get(k, '')
        if isinstance(v, list):
            v = [str(x).strip().lower() for x in v if str(x).strip()]
        else:
            v = str(v).strip().lower()
            v = [v] if v and v != 'none' else []
        out[k] = v
    return out

def checkpoint(i):
    return CK / f'{i:06d}.json'

def identity(c):
    return c['candidate'], ' and '.join(c['captions'])

def valid(row, c):
    return isinstance(row, dict) and (row.get('candidate'), row.get('instruction')) == identity(c) and isinstance(row.get('json'), dict) and row['json'] == parse(row.get('raw', '')) and not row.get('error')

def existing(i, c):
    p = checkpoint(i)
    if not p.exists(): return None
    r = read_json(p)
    if (r.get('candidate'), r.get('instruction')) != identity(c):
        raise RuntimeError(f'Checkpoint identity mismatch: {p}')
    return r

def worker(gpu, n_gpu, pq_path, model_path):
    import torch
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    sample = read_json(OUT / 'queries.json')
    indices = [i for i in range(gpu, len(sample), n_gpu) if not valid(existing(i, sample[i]), sample[i])]
    if not indices:
        print(f'GPU {gpu}: nothing to resume', flush=True); return
    torch.cuda.set_device(gpu)
    device = torch.device(f'cuda:{gpu}')
    need = {sample[i]['candidate'] for i in indices}
    tbl = pq.read_table(pq_path, columns=['id', 'img'])
    tbl = tbl.filter(pc.is_in(tbl['id'], value_set=pa.array(sorted(need))))
    imgs = {}
    for item in tbl.to_pylist():
        rec = item['img']; raw = rec.get('bytes') if isinstance(rec, dict) else rec
        if raw is not None: imgs[item['id']] = raw
    del tbl
    print(f'GPU {gpu}: {len(indices)} pending, {len(imgs)}/{len(need)} images', flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float16, device_map={'': str(device)}, low_cpu_mem_usage=True).eval()
    proc = AutoProcessor.from_pretrained(model_path, min_pixels=256*28*28, max_pixels=1024*28*28)
    print(f'GPU {gpu}: model ready {torch.cuda.get_device_name(gpu)}', flush=True)
    errors = 0
    for n, i in enumerate(indices, 1):
        cid, inst = identity(sample[i]); t = time.time()
        row = {'candidate': cid, 'instruction': inst, 'raw': '', 'json': None, 'error': ''}
        try:
            if cid not in imgs: raise FileNotFoundError('image missing')
            with Image.open(io.BytesIO(imgs[cid])) as im: img = im.convert('RGB')
            msgs = [{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT.replace('{inst}',inst)}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors='pt').to(device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=220, do_sample=False)
            row['raw'] = proc.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            row['json'] = parse(row['raw'])
            if row['json'] is None: row['error'] = 'PARSE_FAIL'
            del inputs, out
        except Exception as e:
            row['error'] = f'{type(e).__name__}: {e}'
            if isinstance(e, torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
        write_json(checkpoint(i), row)
        errors += bool(row['error'])
        line = f'GPU {gpu} [{n}/{len(indices)}] query={START+i} {cid} {time.time()-t:.1f}s {row["error"] or "OK"}'
        with (OUT/f'gpu{gpu}.log').open('a', encoding='utf-8') as f: f.write(line+'\n')
        if n == 1 or n % 25 == 0 or n == len(indices) or row['error']: print(line, flush=True)
        if n == 3 and errors == 3:
            raise RuntimeError('First three queries failed; inspect GPU log before retrying')

def main():
    import torch, transformers
    from huggingface_hub import hf_hub_download, snapshot_download
    n_gpu = torch.cuda.device_count()
    if n_gpu < 1: raise RuntimeError('Enable Kaggle GPU T4 x2 first')
    n_gpu = min(n_gpu, 2)
    print(f'Using {n_gpu} GPU(s)', flush=True)
    OUT.mkdir(parents=True, exist_ok=True); CK.mkdir(exist_ok=True)
    cap = WORK / f'cap.{CATEGORY}.val.json'
    if not cap.exists():
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/XiaoxiaoGuo/fashion-iq/master/captions/cap.{CATEGORY}.val.json', cap)
    sample = read_json(cap)[START:START+LIMIT]
    if len(sample) != LIMIT: raise RuntimeError(f'Expected {LIMIT} queries, got {len(sample)}')
    pq_path = hf_hub_download(PARQ, 'data/val-00000-of-00001.parquet', repo_type='dataset')
    model_path = snapshot_download(MODEL_ID)
    manifest = {'category':CATEGORY,'start':START,'limit':LIMIT,'queries_sha256':hashlib.sha256(json.dumps(sample, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'model_id':MODEL_ID,'model_revision':Path(model_path).name,'dataset_revision':Path(pq_path).parent.parent.name,'dtype':'float16','min_pixels':256*28*28,'max_pixels':1024*28*28,'max_new_tokens':220,'do_sample':False,'torch':torch.__version__,'transformers':transformers.__version__}
    mp = OUT / 'manifest.json'
    if mp.exists() and read_json(mp) != manifest: raise RuntimeError('Existing manifest differs; do not mix runs')
    if not mp.exists() and any(CK.glob('*.json')): raise RuntimeError('Checkpoints without manifest')
    write_json(mp, manifest); write_json(OUT/'queries.json',sample)
    if RESUME_FROM:
        src = Path(RESUME_FROM)
        if read_json(src/'manifest.json') != manifest: raise RuntimeError('Resume manifest differs; do not mix runs')
        for i,c in enumerate(sample):
            p = src/'checkpoints'/checkpoint(i).name
            if p.exists() and not valid(existing(i,c),c):
                r=read_json(p)
                if valid(r,c): write_json(checkpoint(i),r)
    procs = []
    try:
        for gpu in range(n_gpu):
            procs.append(subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(gpu),str(n_gpu),pq_path,model_path]))
        codes = [p.wait() for p in procs]
    finally:
        for p in procs:
            if p.poll() is None: p.terminate()
        for p in procs: p.wait()
    rows = [existing(i,c) for i,c in enumerate(sample)]
    finished = sum(r is not None for r in rows)
    ok = sum(valid(r,c) for r,c in zip(rows,sample))
    report = {'expected':LIMIT,'finished':finished,'json_parsed_successfully':ok,'worker_exit_codes':codes,'failed_or_missing_indices':[START+i for i,(r,c) in enumerate(zip(rows,sample)) if not valid(r,c)]}
    write_json(OUT/'summary.json',report)
    # Preserve all partial checkpoints, never present incomplete rows as a finished result.
    if ok == LIMIT and all(code == 0 for code in codes):
        write_json(OUT/'descriptions.json',rows)
    else:
        write_json(OUT/'descriptions_partial.json', [dict(r, query_index=START+i) for i,r in enumerate(rows) if r is not None])
    print(json.dumps(report,ensure_ascii=False),flush=True)
    print('Output:',OUT,flush=True)
    if ok != LIMIT or any(codes): raise RuntimeError('Incomplete run; preserve checkpoints and inspect summary.json')

if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker': worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
    else: main()
