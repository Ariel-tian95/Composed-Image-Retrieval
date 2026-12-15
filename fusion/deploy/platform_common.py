"""跨平台比较只读适配，严格校验旧Kaggle分段，不写入融合缓存。"""
from pathlib import Path
import hashlib, json, zipfile
from vlm_common import P, identity, sha

GEN_KEYS=('model','prompt_sha','precision','attention','min_pixels','max_pixels','max_new_tokens','do_sample','batch_size')

def canonical_row(row,category):
    r={k:row[k] for k in ('index','candidate','captions','raw','json','parsed','description')}
    if type(r['index']) is not int or not 0<=r['index']<P['EXPECTED'][category][0]: raise ValueError('分段查询索引越界')
    if not isinstance(r['candidate'],str) or not isinstance(r['captions'],list) or len(r['captions'])!=2 or not all(isinstance(c,str) for c in r['captions']): raise ValueError('查询输入字段错误')
    if not isinstance(r['raw'],str): raise ValueError('原始输出不是文本')
    js=P['parse_json'](r['raw'])
    if r['json']!=js or r['parsed']!=(js is not None) or r['description']!=P['describe'](js,category): raise ValueError('分段解析规则与原始源码不一致')
    return {'category':category,**r}

def kaggle_segment(path):
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())!=len(set(z.namelist())): raise ValueError('ZIP存在重复成员')
        meta=json.loads(z.read('meta.json'))
        if meta.get('version')!=P['VERSION'] or meta.get('category') not in P['CATS']: raise ValueError('不是原始staged_team_v1 VLM结果包')
        for member,key in [('descriptions.json','descriptions_sha'),('ranks.csv','ranks_sha'),('vlm_features.npz','vlm_features_sha')]:
            # 流式读取校验，避免大特征文件整块载入内存。
            with z.open(member) as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=meta.get(key): raise ValueError('Kaggle分段成员SHA256不符: '+member)
        rows=[canonical_row(r,meta['category']) for r in json.loads(z.read('descriptions.json'))]
    if not 0<=meta['start']<meta['end']<=P['EXPECTED'][meta['category']][0] or [r['index'] for r in rows]!=list(range(meta['start'],meta['end'])) or meta['n']!=len(rows): raise ValueError('Kaggle分段顺序或查询区间不完整')
    if sum(r['parsed'] for r in rows)!=meta['parsed']: raise ValueError('JSON解析计数不符')
    return {'segment_sha256':sha(path),'meta':meta,'rows':rows}

def query_identity(row): return {k:row[k] for k in ('category','index','candidate','captions')}

def compare_rows(left,right,category,start,end):
    a={r['index']:r for r in left if r['category']==category and start<=r['index']<end}
    b={r['index']:r for r in right if r['category']==category and start<=r['index']<end}
    if len(a)!=sum(r['category']==category and start<=r['index']<end for r in left) or len(b)!=sum(r['category']==category and start<=r['index']<end for r in right): raise ValueError('存在重复查询，拒绝按编号覆盖')
    if sorted(a)!=list(range(start,end)) or sorted(b)!=list(range(start,end)): raise ValueError('指定跨平台测试区间不完整')
    mismatches=[]
    for i in range(start,end):
        if query_identity(a[i])!=query_identity(b[i]): raise ValueError(f'查询身份、参考图或caption顺序不对应: {i}')
        fields=[k for k in ('raw','json','description') if a[i][k]!=b[i][k]]
        if fields: mismatches.append({'index':i,'fields':fields,'kaggle':{k:a[i][k] for k in fields},'autodl':{k:b[i][k] for k in fields}})
    return {'queries':end-start,'category':category,'start':start,'end':end,
            'query_identity_sha256':identity([query_identity(a[i]) for i in range(start,end)]),
            'exact_raw_matches':sum(a[i]['raw']==b[i]['raw'] for i in a),'json_matches':sum(a[i]['json']==b[i]['json'] for i in a),
            'description_matches':sum(a[i]['description']==b[i]['description'] for i in a),'differences':mismatches,
            'kaggle_parsed':sum(a[i]['parsed'] for i in a),'autodl_parsed':sum(b[i]['parsed'] for i in b),
            'limitation':'结论只覆盖指定的实测查询；不能据此宣称所有6016条或不同批大小完全一致'}
