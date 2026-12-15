"""仅根据参考图及两条修改文本进行Linux VLM推理，不进行检索或融合。"""
from pathlib import Path
import argparse, gc, hashlib, json, os, signal, sys, time, traceback
from vlm_common import P, ORIGINAL_SHA, Store, atomic, environment, exclusive, generation, identity, now, read, sha

STOP=False
def stop(signum,frame):
    global STOP
    STOP=True
    print('收到停止信号，将保存当前批次的每条结果后退出。',flush=True)

def assets(project,verify_model=True):
    from cloud_prepare import mount_check
    mount_check()
    man=project/'manifests'; prepared=read(man/'prepare_verified.json')
    if sha(man/'model.json')!=prepared['model_manifest_sha256'] or sha(man/'data.json')!=prepared['data_manifest_sha256']: raise ValueError('准备清单变化，请重新校验')
    model=read(man/'model.json'); data=read(man/'data.json')
    if not model.get('complete'): raise ValueError('模型未完整下载')
    if sha(man/'queries.json')!=data['queries_sha256'] or sha(man/'images.json')!=data['images_manifest_sha256']: raise ValueError('查询或图像清单变化')
    if verify_model:
        for f in model['files']:
            if sha(Path(model['path'])/f['name'])!=f['sha256']: raise ValueError('模型文件变化: '+f['name'])
    queries=read(man/'queries.json'); images=read(man/'images.json')
    for cat,rows in queries.items():
        if len(rows)!=P['EXPECTED'][cat][0] or [r['index'] for r in rows]!=list(range(len(rows))): raise ValueError('查询数量或原始顺序不符')
        from vlm_common import validate_query
        for r in rows: validate_query(r)
    return model,data,queries,images

def run(a):
    project=Path(a.project)
    # 首先检查GPU，绝不在无卡模式下实例化完整模型。
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('当前无GPU；已拒绝加载模型。请继续使用无卡准备功能。')
    torch.set_num_threads(2)
    model_meta,data,queries,images=assets(project)
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    proc=AutoProcessor.from_pretrained(model_meta['path'],min_pixels=4*28*28,max_pixels=512*28*28,local_files_only=True)
    proc.tokenizer.padding_side='left'
    env=environment()
    env['gpu']={'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),
                'total_memory':torch.cuda.get_device_properties(0).total_memory,'torch_cuda':torch.version.cuda}
    gen=generation(model_meta,env,a.batch_size)
    run_meta={'format':'autodl_vlm_run_v1','generation':gen,'model_manifest_sha256':sha(project/'manifests/model.json'),
              'data_identity':{'queries_sha256':data['queries_sha256'],'images_manifest_sha256':data['images_manifest_sha256']},
              'source_sha256':ORIGINAL_SHA,'runner_sha256':sha(__file__),'common_sha256':sha(Path(__file__).parent/'vlm_common.py'),
              'environment':env,'model_source':model_meta['source'],'explicit_generate_kwargs':{'max_new_tokens':192,'do_sample':False,'use_cache':True},
              'processor_runtime':{'image_processor_class':type(proc.image_processor).__name__,'tokenizer_class':type(proc.tokenizer).__name__,
                                   'padding_side':proc.tokenizer.padding_side,'image_processor_config_sha256':identity(proc.image_processor.to_dict())}}
    if a.run_id and (Path(a.run_id).name!=a.run_id or a.run_id in ('.','..')): raise ValueError('run-id必须为单个目录名')
    run_id=a.run_id or 'run_'+identity(run_meta)[:16]
    root=project/'checkpoints'/run_id
    if a.end is not None and a.end<=a.start: raise ValueError('end必须大于start，区间为左闭右开')
    selected=[]
    cats=P['CATS'] if a.category=='all' else [a.category]
    for cat in cats:
        end=len(queries[cat]) if a.end is None else a.end
        if not 0<=a.start<end<=len(queries[cat]): raise ValueError('查询区间越界: '+cat)
        selected.extend(queries[cat][a.start:end])
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    with exclusive(root):
        store=Store(root,run_meta)
        known={ (r['category'],r['index']):r for r in store.all() }
        for r in known.values():
            if {k:r[k] for k in ('category','index','candidate','captions')}!=queries[r['category']][r['index']]: raise ValueError('已有记录查询错位')
        jobs=[q for q in selected if (q['category'],q['index']) not in known]
        print('运行目录:',root,'已完成:',len(known),'本次待生成:',len(jobs),flush=True)
        atomic(root/'pid.json',{'pid':os.getpid(),'started_utc':now(),'run_identity':identity(run_meta)})
        progress={'status':'准备模型','selected':len(selected),'pending':len(jobs),'completed_total':len(known),'run_identity':identity(run_meta)}
        def update(status):
            progress.update(status=status,time_utc=now()); atomic(root/'progress.json',progress)
        # 启动时补做上一次恰在第200条保存后中断所缺失的备份。
        store.repair_backups()
        if not jobs: store.backup(force=True); update('区间已完整完成'); return
        if STOP or (root/'STOP').exists(): update('已优雅停止'); return
        from PIL import Image
        try:
            model=Qwen2_5_VLForConditionalGeneration.from_pretrained(model_meta['path'],torch_dtype=torch.float16,attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval()
        except BaseException as e:
            update('模型加载失败，可断点恢复')
            atomic(root/f'error_{time.time_ns()}.json',{'error_type':type(e).__name__,'message':str(e),'time_utc':now()})
            raise
        # 记录模型文件隐式提供的生成配置，不更改原脚本依赖的默认项。
        effective=model.generation_config.to_dict()
        effective_path=root/'effective_generation_config.json'
        if effective_path.exists() and read(effective_path)!=effective: raise ValueError('模型默认生成配置变化')
        atomic(effective_path,effective)
        started=time.perf_counter(); generated=0; batch_stats=[]
        try:
            for off in range(0,len(jobs),a.batch_size):
                if STOP or (root/'STOP').exists(): break
                group=jobs[off:off+a.batch_size]; ims=[]; texts=[]
                for q in group:
                    entry=images[q['candidate']]; p=Path(entry['path'])
                    if sha(p)!=entry['sha256']: raise ValueError('参考图内容校验失败: '+q['candidate'])
                    with Image.open(p) as im: img=im.convert('RGB').copy()
                    instruction=' and '.join(str(s).strip() for s in q['captions'])
                    msgs=[{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':P['PROMPT']+'\n\nModification instruction: '+instruction}]}]
                    texts.append(proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)); ims.append(img)
                torch.cuda.synchronize(); t=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
                batch=proc(text=texts,images=ims,padding=True,return_tensors='pt').to('cuda:0')
                with torch.inference_mode(): out=model.generate(**batch,max_new_tokens=192,do_sample=False,use_cache=True)
                answers=proc.batch_decode(out[:,batch['input_ids'].shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                torch.cuda.synchronize(); elapsed=time.perf_counter()-t
                if len(answers)!=len(group): raise ValueError('批量输出数量不符')
                for q,answer in zip(group,answers):
                    store.save(q,answer,elapsed); generated+=1
                    progress['completed_total']+=1; progress['pending']-=1
                    # 每条先完成fsync+rename，再更新进度；每200条生成独立备份。
                    if progress['completed_total']%200==0: store.backup()
                    update('推理中')
                    print(q['category'],q['index'],'已落盘',progress['completed_total'],'剩余',progress['pending'],flush=True)
                batch_stats.append({'offset':off,'count':len(group),'seconds':elapsed,'peak_memory_bytes':torch.cuda.max_memory_allocated()})
                for im in ims: im.close()
                del batch,out
            store.backup(force=True)
            atomic(root/'performance.json',{'generated':generated,'wall_seconds':time.perf_counter()-started,'batches':batch_stats,'batch_size':a.batch_size,'note':'包含预处理与生成；首批作为预热单列，正式批大小需对比真实输出'})
            update('已优雅停止' if STOP or (root/'STOP').exists() else '本次区间完成')
        except BaseException as e:
            # 已落盘记录保持有效；不自动减小batch size或改变生成配置。
            store.backup(force=True); update('异常退出，可断点恢复')
            atomic(root/f'error_{time.time_ns()}.json',{'error_type':type(e).__name__,'message':str(e),'time_utc':now()})
            raise
        finally:
            del model; gc.collect(); torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description='独立VLM推理，所有索引均从0开始，end为不包含的上界')
    p.add_argument('--project',default='/root/autodl-fs/cir_project'); p.add_argument('--category',choices=[*P['CATS'],'all'],default='all')
    p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int); p.add_argument('--batch-size',type=int,choices=[1,2,4,8,16,32],default=1)
    p.add_argument('--run-id'); a=p.parse_args()
    from cloud_prepare import mount_check
    mount_check()
    with exclusive(Path(a.project)/'checkpoints/_gpu_executor'): run(a)

if __name__=='__main__': main()
